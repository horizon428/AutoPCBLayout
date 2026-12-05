//! M4-2 (Phase 2): 1D Geodesic High-Frequency RF Chain Macro Synthesizer (`rf_macro.rs`).
//!
//! Instead of letting RF matching components (`L8`, `C37`, `L4`, `L6`, `JP1`, `L7`, `C38`, `L3`, `L5`)
//! drift independently or get bounced by discrete slot collisions, this module:
//! 1. Extracts every directed 1D RF feed chain from each `RfModule` high-priority RF pad (`si_w >= 10`)
//!    across series matching passives, shunt matching stubs, and RF test jacks to the `Antenna`.
//! 2. Places & orients the `RfModule` at the exact constrained geodesic optimum facing the `Antenna`
//!    feed pad with a calibrated inline launch corridor (`~4–7 mm`) outside `RF_ANTENNA_KEEPOUT`.
//! 3. Places every series element, shunt stub, and RF jack monotonically along the 1D geodesic segment
//!    `g(t) = (1-t)*p_src + t*p_dst` with exact pad-polarity orientation (`in_pad -> src`, `out_pad -> dst`)
//!    and zero overlap, locking the synthesized macro BEFORE the ePlace 2D-DCT solver runs on the rest
//!    of the board.

use crate::geometry::{BoardPolygon, KeepoutBox};
use crate::gpu_evo::GpuCompState;
use crate::legalize::{
    has_full_collision, rotate_offset, snap_grid, transform_opp_keepouts, CompPlacementMeta,
    LegalizedComp, WorldKeepoutBoxes,
};
use autopcb_ir::BoardSide;
use autopcb_semantic::ComponentRole;
use std::collections::{HashMap, HashSet};

/// One topological stage along a directed 1D RF feed chain.
#[derive(Clone, Debug)]
pub struct RfChainStage {
    pub net_id: u32,
    /// Shunt elements (1 RF pad + GND) attached to `net_id`.
    pub shunts: Vec<usize>,
    /// Branch RF test jacks (e.g. U.FL / IPEX) attached to `net_id`.
    pub jacks: Vec<usize>,
    /// Optional series 2-pin element stepping from `net_id` to the next stage's RF net.
    pub series_next: Option<(usize, u32)>,
}

/// Complete directed 1D RF feed chain rooted at an `RfModule` pad.
#[derive(Clone, Debug)]
pub struct RfGeodesicChain {
    pub rf_module_idx: usize,
    pub src_pad_local: (f32, f32),
    pub src_net_id: u32,
    pub stages: Vec<RfChainStage>,
    pub antenna_idx: Option<usize>,
    pub antenna_pad_local: Option<(f32, f32)>,
}

impl RfGeodesicChain {
    pub fn total_matching_parts(&self) -> usize {
        self.stages
            .iter()
            .map(|s| s.shunts.len() + s.jacks.len() + usize::from(s.series_next.is_some()))
            .sum()
    }
}

/// Topologically extracts all directed 1D RF feed chains from every `RfModule` pad whose
/// net carries supreme RF priority (`net_si_weights[nid] >= 10.0`).
pub fn extract_rf_geodesic_chains(
    metas: &[CompPlacementMeta],
    net_si_weights: &[f32],
) -> Vec<RfGeodesicChain> {
    let n = metas.len();
    let mut net_to_comps: HashMap<u32, Vec<usize>> = HashMap::new();
    for (ci, meta) in metas.iter().enumerate() {
        let mut seen = Vec::new();
        for &(_, _, nid) in &meta.local_pads {
            if !seen.contains(&nid) {
                seen.push(nid);
                net_to_comps.entry(nid).or_default().push(ci);
            }
        }
    }

    let is_rf_net = |nid: u32| -> bool {
        net_si_weights.get(nid as usize).copied().unwrap_or(1.0) >= 10.0
    };

    let mut chains = Vec::new();
    for (rf_idx, rf_meta) in metas.iter().enumerate() {
        if rf_meta.role != ComponentRole::RfModule {
            continue;
        }
        let mut seen_src_nets: HashSet<u32> = HashSet::new();
        for &(lx, ly, src_nid) in &rf_meta.local_pads {
            if !is_rf_net(src_nid) || !seen_src_nets.insert(src_nid) {
                continue;
            }
            let mut visited_nets: HashSet<u32> = HashSet::new();
            let mut visited_comps: HashSet<usize> = HashSet::new();
            visited_comps.insert(rf_idx);

            let mut cur_net = src_nid;
            let mut stages = Vec::new();
            let mut antenna_idx = None;
            let mut antenna_pad_local = None;

            for _hop in 0..8 {
                if !visited_nets.insert(cur_net) {
                    break;
                }
                let peers = net_to_comps.get(&cur_net).cloned().unwrap_or_default();
                let mut shunts = Vec::new();
                let mut jacks = Vec::new();
                let mut series_cand: Option<(usize, u32)> = None;

                for p in peers {
                    if visited_comps.contains(&p) {
                        continue;
                    }
                    let pm = &metas[p];
                    match pm.role {
                        ComponentRole::Antenna => {
                            antenna_idx = Some(p);
                            antenna_pad_local = pm
                                .local_pads
                                .iter()
                                .find(|&&(_, _, pnid)| pnid == cur_net)
                                .map(|&(dx, dy, _)| (dx, dy));
                            visited_comps.insert(p);
                        }
                        ComponentRole::RfJack => {
                            jacks.push(p);
                            visited_comps.insert(p);
                        }
                        ComponentRole::Passive
                        | ComponentRole::DecouplingCap
                        | ComponentRole::Inductor => {
                            // Check if this passive bridges to ANOTHER unvisited RF net (series!)
                            // or only touches `cur_net` (shunt to GND!).
                            let other_rf_net = pm
                                .local_pads
                                .iter()
                                .map(|&(_, _, pnid)| pnid)
                                .find(|&pnid| pnid != cur_net && is_rf_net(pnid) && !visited_nets.contains(&pnid));
                            if let Some(next_nid) = other_rf_net {
                                if series_cand.is_none() {
                                    series_cand = Some((p, next_nid));
                                    visited_comps.insert(p);
                                }
                            } else {
                                shunts.push(p);
                                visited_comps.insert(p);
                            }
                        }
                        _ => {}
                    }
                }

                // Deterministic ordering for shunts & jacks
                shunts.sort_by(|&a, &b| metas[a].designator.cmp(&metas[b].designator));
                jacks.sort_by(|&a, &b| metas[a].designator.cmp(&metas[b].designator));

                let next_net_opt = series_cand.map(|(_, nn)| nn);
                stages.push(RfChainStage {
                    net_id: cur_net,
                    shunts,
                    jacks,
                    series_next: series_cand,
                });

                if let Some(nn) = next_net_opt {
                    cur_net = nn;
                } else {
                    break;
                }
            }

            if !stages.is_empty() && (antenna_idx.is_some() || stages.iter().any(|s| s.series_next.is_some() || !s.jacks.is_empty() || !s.shunts.is_empty())) {
                chains.push(RfGeodesicChain {
                    rf_module_idx: rf_idx,
                    src_pad_local: (lx, ly),
                    src_net_id: src_nid,
                    stages,
                    antenna_idx,
                    antenna_pad_local,
                });
            }
        }
    }

    // Primary antenna-terminated chains first, then secondary chains
    chains.sort_by(|a, b| {
        b.antenna_idx
            .is_some()
            .cmp(&a.antenna_idx.is_some())
            .then_with(|| b.total_matching_parts().cmp(&a.total_matching_parts()))
            .then_with(|| a.src_net_id.cmp(&b.src_net_id))
    });
    let _ = n;
    chains
}

/// Synthesizes & commits 1D Geodesic RF Chain Macros (`RfModule` + inline Pi/T matching + RF jacks)
/// directly into `(placed, placed_opp)` immediately after Stages 0-3 anchors, returning the set of
/// locked component indices so ePlace flows the rest of the board cleanly around the RF launch corridor.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_rf_geodesic_macros(
    raw: &[GpuCompState],
    metas: &[CompPlacementMeta],
    net_si_weights: &[f32],
    poly: &BoardPolygon,
    placed: &mut [Option<LegalizedComp>],
    placed_opp: &mut [WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) -> Vec<usize> {
    let chains = extract_rf_geodesic_chains(metas, net_si_weights);
    if chains.is_empty() {
        return Vec::new();
    }

    let mut locked = Vec::new();
    let mut commit = |ci: usize,
                      lc: LegalizedComp,
                      placed: &mut [Option<LegalizedComp>],
                      placed_opp: &mut [WorldKeepoutBoxes]| {
        placed_opp[ci] = transform_opp_keepouts(lc.x_mm, lc.y_mm, lc.rot_deg, lc.side, &metas[ci]);
        placed[ci] = Some(lc);
        locked.push(ci);
    };

    // 1. Anchor each RfModule at the constrained geodesic optimum facing its primary Antenna!
    let mut placed_rf_mods: HashSet<usize> = HashSet::new();
    for ch in &chains {
        let rf_idx = ch.rf_module_idx;
        if placed[rf_idx].is_some() || !placed_rf_mods.insert(rf_idx) {
            continue;
        }
        let Some(ant_idx) = ch.antenna_idx else {
            continue;
        };
        let Some(ant_lc) = placed[ant_idx] else {
            continue;
        };

        // Exact world coordinate of the Antenna's RF feed pad
        let ant_pad_world = if let Some((adx, ady)) = ch.antenna_pad_local {
            let (rx, ry) = rotate_offset(adx, ady, ant_lc.rot_deg, ant_lc.side != metas[ant_idx].orig_side);
            (ant_lc.x_mm + rx, ant_lc.y_mm + ry)
        } else {
            (ant_lc.x_mm, ant_lc.y_mm)
        };

        // Find the RF_ANTENNA_KEEPOUT border facing board interior
        let ant_ko = keepouts.iter().find(|k| k.owner_comp_idx == Some(ant_idx));
        let ant_at_top = ant_lc.y_mm > poly.height * 0.5;
        let ko_inner_y = if let Some(ko) = ant_ko {
            if ant_at_top { ko.min_y } else { ko.max_y }
        } else if ant_at_top {
            ant_lc.y_mm - ant_lc.hh_mm - 1.2
        } else {
            ant_lc.y_mm + ant_lc.hh_mm + 1.2
        };

        // Calibrate desired inline launch corridor depth between RfModule RF edge and Antenna keepout
        let has_jack = ch.stages.iter().any(|s| !s.jacks.is_empty());
        let corridor_target_mm: f32 = if has_jack {
            5.6
        } else if ch.total_matching_parts() >= 2 {
            4.2
        } else {
            1.6
        };

        let meta = &metas[rf_idx];
        let base_hw = raw[rf_idx].hw;
        let base_hh = raw[rf_idx].hh;
        let flip_x = BoardSide::Top != meta.orig_side;

        let mut best_pose: Option<(f32, LegalizedComp)> = None;

        for rot_deg in [0, 90, 180, 270] {
            let (hw, hh) = if rot_deg == 90 || rot_deg == 270 {
                (base_hh, base_hw)
            } else {
                (base_hw, base_hh)
            };
            let (pad_rx, pad_ry) = rotate_offset(ch.src_pad_local.0, ch.src_pad_local.1, rot_deg, flip_x);

            // Only accept rotations where the RF pad is on the side facing the Antenna!
            let faces_ant = if ant_at_top { pad_ry > 0.0 } else { pad_ry < 0.0 };
            if !faces_ant && ch.src_pad_local.0.hypot(ch.src_pad_local.1) > 1.0 {
                continue;
            }

            // Ideal RfModule Y puts its RF edge `corridor_target_mm` away from Antenna keepout border
            let ideal_y = if ant_at_top {
                ko_inner_y - corridor_target_mm - hh
            } else {
                ko_inner_y + corridor_target_mm + hh
            };
            // Ideal RfModule X aligns its RF pad directly with the Antenna feed pad X (slightly biased inward)
            let ideal_x = ant_pad_world.0 - pad_rx;

            // Fine 0.5 mm 2D grid search around `(ideal_x, ideal_y)`
            let y_steps: &[f32] = &[0.0, -0.5, 0.5, -1.0, 1.0, -1.5, 1.5, -2.5, 2.5, -4.0, 4.0, -6.0, 6.0];
            for &dy_off in y_steps {
                let cy = snap_grid((ideal_y + dy_off).clamp(edge_margin + hh, (poly.height - edge_margin - hh).max(edge_margin)));
                for ix in -24i32..=24i32 {
                    let cx = snap_grid((ideal_x + ix as f32 * 0.8).clamp(edge_margin + hw, (poly.width - edge_margin - hw).max(edge_margin)));
                    if !poly.box_strictly_inside(cx, cy, hw, hh, edge_margin) {
                        continue;
                    }
                    if has_full_collision(
                        rf_idx,
                        cx,
                        cy,
                        hw,
                        hh,
                        rot_deg,
                        BoardSide::Top,
                        meta,
                        placed,
                        placed_opp,
                        keepouts,
                        gap_mm,
                    ) {
                        continue;
                    }
                    let rf_px = cx + pad_rx;
                    let rf_py = cy + pad_ry;
                    let euclid = (rf_px - ant_pad_world.0).hypot(rf_py - ant_pad_world.1);
                    let corridor_actual = if ant_at_top {
                        ko_inner_y - (cy + hh)
                    } else {
                        (cy - hh) - ko_inner_y
                    };
                    let corridor_pen = (corridor_actual - corridor_target_mm).abs() * 1.15
                        + (corridor_target_mm * 0.65 - corridor_actual).max(0.0) * 3.5;
                    let center_bias = (cx - poly.width * 0.5).abs() * 0.08;
                    let cost = euclid + corridor_pen + center_bias;

                    if best_pose.map(|(bc, _)| cost < bc).unwrap_or(true) {
                        best_pose = Some((
                            cost,
                            LegalizedComp {
                                x_mm: cx,
                                y_mm: cy,
                                hw_mm: hw,
                                hh_mm: hh,
                                rot_deg,
                                side: BoardSide::Top,
                                occupies_both_sides: meta.occupies_both_sides,
                                edge_flushed: false,
                                in_aligned_strip: false,
                            },
                        ));
                    }
                }
            }
        }

        if let Some((_, lc)) = best_pose {
            commit(rf_idx, lc, placed, placed_opp);
        }
    }

    // 2. Place every RF chain's matching passives & test jacks monotonically along the 1D Geodesic!
    for ch in &chains {
        let Some(rf_lc) = placed[ch.rf_module_idx] else {
            continue;
        };
        let rf_flip = rf_lc.side != metas[ch.rf_module_idx].orig_side;
        let (prx, pry) = rotate_offset(ch.src_pad_local.0, ch.src_pad_local.1, rf_lc.rot_deg, rf_flip);
        let p_src = (rf_lc.x_mm + prx, rf_lc.y_mm + pry);

        // Determine geodesic destination: exact Antenna pad (primary) OR short outward ray (secondary)
        let p_dst = if let Some(ant_idx) = ch.antenna_idx {
            if let Some(ant_lc) = placed[ant_idx] {
                if let Some((adx, ady)) = ch.antenna_pad_local {
                    let (arx, ary) = rotate_offset(adx, ady, ant_lc.rot_deg, ant_lc.side != metas[ant_idx].orig_side);
                    (ant_lc.x_mm + arx, ant_lc.y_mm + ary)
                } else {
                    (ant_lc.x_mm, ant_lc.y_mm)
                }
            } else {
                continue;
            }
        } else {
            // Secondary RF chain (e.g. NETC38_1 -> C38 -> L3/L5): project 5.5 mm straight outward from RF pad!
            let norm = prx.hypot(pry).max(1e-3);
            let ux = if prx.abs() > pry.abs() { prx.signum() } else { 0.0 };
            let uy = if pry.abs() >= prx.abs() { pry.signum() } else { 0.0 };
            let _ = norm;
            (
                (p_src.0 + ux * 5.8).clamp(edge_margin + 2.0, poly.width - edge_margin - 2.0),
                (p_src.1 + uy * 5.8).clamp(edge_margin + 2.0, poly.height - edge_margin - 2.0),
            )
        };

        let vx = p_dst.0 - p_src.0;
        let vy = p_dst.1 - p_src.1;
        let seg_len = vx.hypot(vy).max(1.0);
        let tx = vx / seg_len;
        let ty = vy / seg_len;
        let nx_dir = -ty;
        let ny_dir = tx;

        let num_stages = ch.stages.len().max(1);
        let mut prev_anchor = p_src;

        for (si, stg) in ch.stages.iter().enumerate() {
            let t_stage = ((si as f32) + 0.35) / (num_stages as f32 + 0.25);
            let t_series = ((si as f32) + 0.62) / (num_stages as f32 + 0.25);

            // 2a. Place Series element first (strictly ON the 1D geodesic line, exact pad polarity!)
            let mut series_pos = (
                p_src.0 + vx * t_series.clamp(0.18, 0.82),
                p_src.1 + vy * t_series.clamp(0.18, 0.82),
            );
            if let Some((ser_ci, next_nid)) = stg.series_next {
                if placed[ser_ci].is_none() {
                    if let Some(lc) = place_geodesic_element(
                        ser_ci,
                        series_pos,
                        prev_anchor,
                        p_dst,
                        stg.net_id,
                        Some(next_nid),
                        raw,
                        metas,
                        poly,
                        placed,
                        placed_opp,
                        keepouts,
                        edge_margin,
                        gap_mm,
                    ) {
                        series_pos = (lc.x_mm, lc.y_mm);
                        commit(ser_ci, lc, placed, placed_opp);
                    }
                } else if let Some(lc) = placed[ser_ci] {
                    series_pos = (lc.x_mm, lc.y_mm);
                }
            }

            // 2b. Place Branch RF Jacks (e.g. JP1) tightly next to the geodesic segment
            let leg_end = if stg.series_next.is_some() { series_pos } else { p_dst };
            let leg_mid = (
                (prev_anchor.0 + leg_end.0) * 0.5,
                (prev_anchor.1 + leg_end.1) * 0.5,
            );
            for (ji, &jack_ci) in stg.jacks.iter().enumerate() {
                if placed[jack_ci].is_some() {
                    continue;
                }
                let sign = if ji % 2 == 0 { 1.0f32 } else { -1.0f32 };
                let target = (
                    leg_mid.0 + nx_dir * sign * (raw[jack_ci].hw.max(raw[jack_ci].hh) + 0.6),
                    leg_mid.1 + ny_dir * sign * (raw[jack_ci].hw.max(raw[jack_ci].hh) + 0.6),
                );
                if let Some(lc) = place_geodesic_element(
                    jack_ci,
                    target,
                    leg_mid,
                    leg_end,
                    stg.net_id,
                    None,
                    raw,
                    metas,
                    poly,
                    placed,
                    placed_opp,
                    keepouts,
                    edge_margin,
                    gap_mm,
                ) {
                    commit(jack_ci, lc, placed, placed_opp);
                }
            }

            // 2c. Place Shunt Matching Stubs (L8, L4, L6, L7, L3, L5) perpendicular-adjacent to the geodesic!
            for (shi, &sh_ci) in stg.shunts.iter().enumerate() {
                if placed[sh_ci].is_some() {
                    continue;
                }
                let sign = if shi % 2 == 0 { 1.0f32 } else { -1.0f32 };
                let frac = if stg.shunts.len() == 1 {
                    0.50
                } else {
                    0.35 + 0.30 * (shi as f32 / (stg.shunts.len() - 1) as f32)
                };
                let along = (
                    prev_anchor.0 * (1.0 - frac) + leg_end.0 * frac,
                    prev_anchor.1 * (1.0 - frac) + leg_end.1 * frac,
                );
                let _ = t_stage;
                let target = (
                    along.0 + nx_dir * sign * 1.45,
                    along.1 + ny_dir * sign * 1.45,
                );
                if let Some(lc) = place_geodesic_element(
                    sh_ci,
                    target,
                    along,
                    leg_end,
                    stg.net_id,
                    None,
                    raw,
                    metas,
                    poly,
                    placed,
                    placed_opp,
                    keepouts,
                    edge_margin,
                    gap_mm,
                ) {
                    commit(sh_ci, lc, placed, placed_opp);
                }
            }

            prev_anchor = series_pos;
        }
    }

    locked
}

/// Finds the closest collision-free slot around `target` across all 4 orthogonal orientations,
/// selecting the exact pad-polarity orientation that aligns `in_net` toward `src_pt` and
/// `out_net` (if series) toward `dst_pt`!
#[allow(clippy::too_many_arguments)]
fn place_geodesic_element(
    ci: usize,
    target: (f32, f32),
    src_pt: (f32, f32),
    dst_pt: (f32, f32),
    in_net: u32,
    out_net: Option<u32>,
    raw: &[GpuCompState],
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) -> Option<LegalizedComp> {
    let meta = &metas[ci];
    let base_hw = raw[ci].hw;
    let base_hh = raw[ci].hh;
    let flip_x = BoardSide::Top != meta.orig_side;

    let in_pad = meta
        .local_pads
        .iter()
        .find(|&&(_, _, nid)| nid == in_net)
        .map(|&(dx, dy, _)| (dx, dy));
    let out_pad = out_net.and_then(|on| {
        meta.local_pads
            .iter()
            .find(|&&(_, _, nid)| nid == on)
            .map(|&(dx, dy, _)| (dx, dy))
    });

    let mut best: Option<(f32, LegalizedComp)> = None;

    // Expanding fine concentric search around `target` (0.0 .. 12.0 mm)
    let radii: &[f32] = &[
        0.0, 0.4, 0.8, 1.2, 1.6, 2.2, 2.8, 3.6, 4.5, 5.5, 6.8, 8.2, 10.0, 12.0,
    ];
    for &r in radii {
        let n_ang = if r < 0.01 { 1 } else { 16 };
        for ai in 0..n_ang {
            let ang = (ai as f32) * std::f32::consts::TAU / (n_ang as f32);
            let cx = snap_grid(target.0 + r * ang.cos());
            let cy = snap_grid(target.1 + r * ang.sin());

            for rot_deg in [0, 90, 180, 270] {
                let (hw, hh) = if rot_deg == 90 || rot_deg == 270 {
                    (base_hh, base_hw)
                } else {
                    (base_hw, base_hh)
                };
                if !poly.box_strictly_inside(cx, cy, hw, hh, edge_margin) {
                    continue;
                }
                if has_full_collision(
                    ci,
                    cx,
                    cy,
                    hw,
                    hh,
                    rot_deg,
                    BoardSide::Top,
                    meta,
                    placed,
                    placed_opp,
                    keepouts,
                    gap_mm,
                ) {
                    continue;
                }

                // Exact electrical pad-polarity + geodesic proximity cost
                let mut cost = (cx - target.0).hypot(cy - target.1) * 1.2;
                if let Some((idx, idy)) = in_pad {
                    let (rx, ry) = rotate_offset(idx, idy, rot_deg, flip_x);
                    cost += (cx + rx - src_pt.0).hypot(cy + ry - src_pt.1);
                }
                if let Some((odx, ody)) = out_pad {
                    let (rx, ry) = rotate_offset(odx, ody, rot_deg, flip_x);
                    cost += (cx + rx - dst_pt.0).hypot(cy + ry - dst_pt.1);
                }

                if best.map(|(bc, _)| cost < bc).unwrap_or(true) {
                    best = Some((
                        cost,
                        LegalizedComp {
                            x_mm: cx,
                            y_mm: cy,
                            hw_mm: hw,
                            hh_mm: hh,
                            rot_deg,
                            side: BoardSide::Top,
                            occupies_both_sides: meta.occupies_both_sides,
                            edge_flushed: false,
                            in_aligned_strip: false,
                        },
                    ));
                }
            }
        }
        // Early exit as soon as we find a clean tight placement within `r <= 2.2 mm`
        if best.is_some() && r >= 1.6 {
            break;
        }
    }

    best.map(|(_, lc)| lc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_semantic::EdgePreference;

    fn mk_meta(
        des: &str,
        role: ComponentRole,
        pads: Vec<(f32, f32, u32)>,
    ) -> CompPlacementMeta {
        CompPlacementMeta {
            designator: des.into(),
            footprint: "TEST".into(),
            role,
            edge_pref: EdgePreference::None,
            parent_idx: None,
            block_id: None,
            orig_side: BoardSide::Top,
            has_th_pads: false,
            has_both_copper_sides: false,
            prefer_bottom_mech: false,
            occupies_both_sides: false,
            bottom_side_friendly: false,
            hard_edge_flush: false,
            power_dissipation_mw: None,
            local_pads: pads,
            local_opp_keepouts: vec![],
        }
    }

    #[test]
    fn rf_geodesic_extractor_orders_pi_matching_chain_monotonically() {
        // Net 0: RF leg 1 (U11 -> L8, C37); Net 1: RF leg 2 (C37 -> L4, JP1, E1)
        let net_si_weights = vec![16.0f32, 16.0f32, 1.0f32];
        let metas = vec![
            mk_meta("U11", ComponentRole::RfModule, vec![(-2.0, 8.0, 0), (0.0, -8.0, 2)]),
            mk_meta("L8", ComponentRole::Inductor, vec![(0.0, 0.5, 0)]),
            mk_meta("C37", ComponentRole::Passive, vec![(0.0, -0.5, 0), (0.0, 0.5, 1)]),
            mk_meta("L4", ComponentRole::Inductor, vec![(0.0, -0.5, 1)]),
            mk_meta("JP1", ComponentRole::RfJack, vec![(0.0, 0.0, 1)]),
            mk_meta("E1", ComponentRole::Antenna, vec![(0.0, 0.0, 1)]),
        ];

        let chains = extract_rf_geodesic_chains(&metas, &net_si_weights);
        assert_eq!(chains.len(), 1);
        let ch = &chains[0];
        assert_eq!(ch.rf_module_idx, 0);
        assert_eq!(ch.antenna_idx, Some(5));
        assert_eq!(ch.stages.len(), 2);
        assert_eq!(ch.stages[0].net_id, 0);
        assert_eq!(ch.stages[0].shunts, vec![1]); // L8
        assert_eq!(ch.stages[0].series_next, Some((2, 1))); // C37 -> net 1
        assert_eq!(ch.stages[1].net_id, 1);
        assert_eq!(ch.stages[1].shunts, vec![3]); // L4
        assert_eq!(ch.stages[1].jacks, vec![4]); // JP1
    }

    #[test]
    fn rf_geodesic_macro_places_module_facing_antenna_with_inline_matching() {
        let poly = BoardPolygon {
            verts: vec![(0.0, 0.0), (50.0, 0.0), (50.0, 90.0), (0.0, 90.0)],
            width: 50.0,
            height: 90.0,
        };
        let net_si_weights = vec![16.0f32, 16.0f32];
        let metas = vec![
            mk_meta("U11", ComponentRole::RfModule, vec![(-2.0, -8.0, 0)]),
            mk_meta("L8", ComponentRole::Inductor, vec![(0.0, 0.5, 0)]),
            mk_meta("C37", ComponentRole::Passive, vec![(0.0, -0.5, 0), (0.0, 0.5, 1)]),
            mk_meta("E1", ComponentRole::Antenna, vec![(0.0, 0.0, 1)]),
        ];
        let raw = vec![
            GpuCompState { x: 25.0, y: 45.0, vx: 0.0, vy: 0.0, hw: 8.0, hh: 9.0, flags: 0, _pad: 0 },
            GpuCompState { x: 25.0, y: 45.0, vx: 0.0, vy: 0.0, hw: 0.5, hh: 0.8, flags: 0, _pad: 0 },
            GpuCompState { x: 25.0, y: 45.0, vx: 0.0, vy: 0.0, hw: 0.5, hh: 0.8, flags: 0, _pad: 0 },
            GpuCompState { x: 20.0, y: 86.0, vx: 0.0, vy: 0.0, hw: 10.0, hh: 2.5, flags: 2, _pad: 0 },
        ];
        let mut placed = vec![None; 4];
        let mut placed_opp = vec![Vec::new(); 4];
        placed[3] = Some(LegalizedComp {
            x_mm: 20.0,
            y_mm: 86.0,
            hw_mm: 10.0,
            hh_mm: 2.5,
            rot_deg: 0,
            side: BoardSide::Top,
            occupies_both_sides: true,
            edge_flushed: true,
            in_aligned_strip: false,
        });
        let keepouts = vec![KeepoutBox {
            name: "RF_ANTENNA_KEEPOUT_E1".into(),
            min_x: 8.8,
            min_y: 82.3,
            max_x: 31.2,
            max_y: 90.0,
            owner_comp_idx: Some(3),
        }];

        let locked = synthesize_rf_geodesic_macros(
            &raw,
            &metas,
            &net_si_weights,
            &poly,
            &mut placed,
            &mut placed_opp,
            &keepouts,
            0.6,
            0.35,
        );
        assert_eq!(locked.len(), 3); // U11, C37, L8 all locked!
        let u11 = placed[0].unwrap();
        let c37 = placed[2].unwrap();
        // U11's RF pad (0,-8) MUST be rotated 180 deg so it faces UP (+8) toward E1 at y=86!
        assert_eq!(u11.rot_deg, 180);
        // C37 MUST sit cleanly in the launch corridor between U11 top edge and E1 keepout!
        assert!(c37.y_mm > u11.y_mm + u11.hh_mm - 0.1);
        assert!(c37.y_mm < keepouts[0].min_y);
    }
}
