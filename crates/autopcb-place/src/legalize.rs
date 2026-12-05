use crate::blocks::{place_in_aligned_strip, snap_passives_to_rows_and_cols};
use crate::geometry::{BoardPolygon, KeepoutBox};
use crate::gpu_evo::{GpuCompState, GpuPlaceEdge};
use autopcb_geom::{MicroDeg, Nm, Point2, PolygonWithHoles};
use autopcb_ir::{
    BoardSide, CanonicalBoard, ComponentId, CopperLayerMask, KeepoutKind, KeepoutRegion,
};
use autopcb_semantic::{ComponentRole, EdgePreference, PriorityTier};
use std::collections::HashMap;

/// Transformed opposite-side exclusion boxes `[cx, cy, hw, hh]` in local board mm.
pub type WorldKeepoutBoxes = Vec<[f32; 4]>;

/// Static per-component craft metadata shared across all 64 populations during legalization.
#[derive(Clone, Debug)]
pub struct CompPlacementMeta {
    pub designator: String,
    pub footprint: String,
    pub role: ComponentRole,
    pub edge_pref: EdgePreference,
    pub parent_idx: Option<usize>,
    pub block_id: Option<usize>,
    pub orig_side: BoardSide,
    pub has_th_pads: bool,
    pub has_both_copper_sides: bool,
    pub prefer_bottom_mech: bool,
    pub occupies_both_sides: bool,
    pub bottom_side_friendly: bool,
    /// True if this component MUST be locked flush against a board perimeter edge (USB-C, Antenna, SIM, edge-card).
    pub hard_edge_flush: bool,
    /// Optional explicit power dissipation in mW from `Component::power_dissipation_mw`.
    pub power_dissipation_mw: Option<f64>,
    /// Non-GND pad offsets `(dx_mm, dy_mm, net_dense_id)` relative to unrotated local courtyard center.
    pub local_pads: Vec<(f32, f32, u32)>,
    /// Local boxes `[dx, dy, hw, hh]` (relative to courtyard center) that physically occupy the OPPOSITE copper side
    /// (individual TH drill pads for TH parts, or full courtyard for MountingHole/Antenna/double-sided connectors).
    pub local_opp_keepouts: Vec<[f32; 4]>,
}

/// Functional block definition indexed in dense component indices `0..n`.
#[derive(Clone, Debug)]
pub struct DenseFunctionalBlock {
    pub id: usize,
    pub priority_tier: PriorityTier,
    pub anchor_idx: usize,
    pub member_indices: Vec<usize>,
    pub total_area_mm2: f64,
}

/// Legalized placement coordinate for a single component (local mm relative to `board_bbox.min`).
#[derive(Copy, Clone, Debug)]
pub struct LegalizedComp {
    pub x_mm: f32,
    pub y_mm: f32,
    pub hw_mm: f32,
    pub hh_mm: f32,
    pub rot_deg: i32, // 0, 90, 180, 270
    pub side: BoardSide,
    pub occupies_both_sides: bool,
    pub edge_flushed: bool,
    pub in_aligned_strip: bool,
}

/// Metrics evaluating a legalized candidate placement.
#[derive(Clone, Debug)]
pub struct LegalizedCandidate {
    pub pop_index: usize,
    pub comps: Vec<LegalizedComp>,
    pub keepouts: Vec<KeepoutBox>,
    pub total_hpwl_mm: f64,
    pub pin_hpwl_mm: f64,
    pub weighted_hpwl_mm: f64,
    pub overlap_count: usize,
    pub out_of_bounds_count: usize,
    pub polygon_oob_count: usize,
    pub edge_connectors_flushed: usize,
    pub edge_connectors_total: usize,
    pub passive_alignment_pct: f64,
    pub top_component_count: usize,
    pub bottom_component_count: usize,
    pub avg_decap_to_parent_mm: f64,
    pub max_decap_to_parent_mm: f64,
    pub crystal_to_mcu_mm: Option<f64>,
    pub rf_to_antenna_mm: Option<f64>,
    pub top_utilization: f64,
    pub bottom_utilization: f64,
    pub rudy_overflow_mm2: f64,
    pub rudy_peak_ratio: f64,
    pub peak_temp_c: f64,
    pub crystal_temp_c: f64,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn boxes_overlap(
    ax: f32,
    ay: f32,
    ahw: f32,
    ahh: f32,
    bx: f32,
    by: f32,
    bhw: f32,
    bhh: f32,
    gap: f32,
) -> bool {
    (ax - bx).abs() < (ahw + bhw + gap - 1e-4) && (ay - by).abs() < (ahh + bhh + gap - 1e-4)
}

#[inline]
pub fn snap_grid(v: f32) -> f32 {
    (v * 10.0).round() * 0.1
}

#[inline]
pub fn rotate_offset(dx: f32, dy: f32, rot_deg: i32, flip_x: bool) -> (f32, f32) {
    let lx = if flip_x { -dx } else { dx };
    let ly = dy;
    match rot_deg.rem_euclid(360) {
        90 => (-ly, lx),
        180 => (-lx, -ly),
        270 => (ly, -lx),
        _ => (lx, ly),
    }
}

/// Computes world-space opposite-side keepout boxes for component `meta` placed at `(x, y, rot_deg, side)`.
pub fn transform_opp_keepouts(
    x: f32,
    y: f32,
    rot_deg: i32,
    side: BoardSide,
    meta: &CompPlacementMeta,
) -> WorldKeepoutBoxes {
    if meta.local_opp_keepouts.is_empty() {
        return Vec::new();
    }
    let flip_x = side != meta.orig_side;
    let swap_dims = rot_deg.rem_euclid(180) == 90;
    meta.local_opp_keepouts
        .iter()
        .map(|&[lx, ly, lhw, lhh]| {
            let (rx, ry) = rotate_offset(lx, ly, rot_deg, flip_x);
            let (whw, whh) = if swap_dims { (lhh, lhw) } else { (lhw, lhh) };
            [x + rx, y + ry, whw, whh]
        })
        .collect()
}

/// Exact two-side collision checker:
/// - Same side: full courtyard vs full courtyard (`gap_mm`).
/// - Opposite side: full courtyard vs opposite component's `WorldKeepoutBoxes` (ONLY actual TH drill pads
///   or double-sided copper fingers — NEVER blocking empty space behind a TH plastic body like `BT1`!).
/// - Global keepouts: checks against all active RF Antenna `KeepoutBox`es.
#[allow(clippy::too_many_arguments)]
pub fn has_full_collision(
    ci: usize,
    x: f32,
    y: f32,
    hw: f32,
    hh: f32,
    rot_deg: i32,
    side: BoardSide,
    meta: &CompPlacementMeta,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    gap_mm: f32,
) -> bool {
    if keepouts.iter().any(|k| k.overlaps_box(x, y, hw, hh, ci)) {
        return true;
    }
    let my_opp = if meta.local_opp_keepouts.is_empty() {
        None
    } else {
        Some(transform_opp_keepouts(x, y, rot_deg, side, meta))
    };

    for (oj, other_opt) in placed.iter().enumerate() {
        let Some(other) = other_opt else {
            continue;
        };
        if oj == ci {
            continue;
        }
        if other.side == side {
            if boxes_overlap(
                x, y, hw, hh, other.x_mm, other.y_mm, other.hw_mm, other.hh_mm, gap_mm,
            ) {
                return true;
            }
        } else {
            // Check my body against other's opposite-side drill pins / fingers
            for &[ox, oy, ohw, ohh] in &placed_opp[oj] {
                if boxes_overlap(x, y, hw, hh, ox, oy, ohw, ohh, gap_mm) {
                    return true;
                }
            }
            // Check my opposite-side drill pins / fingers against other's body
            if let Some(ref my_boxes) = my_opp {
                for &[kx, ky, khw, khh] in my_boxes {
                    if boxes_overlap(
                        kx, ky, khw, khh, other.x_mm, other.y_mm, other.hw_mm, other.hh_mm, gap_mm,
                    ) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// M1.8 Hierarchical Functional-Block Floorplanner & Legalizer:
/// 1. Stage 0: Exact polygon-safe Corner Mounting Holes (`LS2..LS5`).
/// 2. Stage 1: Antenna (`E1`) + automatic Both-Sides RF Keepout Zone.
/// 3. Stage 2: Hard Edge-Flush Peripherals (`USB1`, `P1`, `CARD1`, `CN1`, `P3`).
/// 4. Stage 3: Bulky Bottom Mechanical/TH Macros (`BT1` BatteryHolder + elongated `S2/S3/S4` aligned parallel to long edges)
///    — freeing >1,100 mm² on Top while blocking opposite-side copper ONLY at actual TH drill pins!
/// 5. Stage 4: Hierarchical Functional Blocks (`FunctionalBlock` Rooms) placed Block-by-Block on Top:
///    Anchor first, then all block satellites packed immediately into crisp collinear rows/columns via `place_in_aligned_strip`!
/// 6. Stage 5: Remaining standalone parts packed into aligned strips beside their strongest connected neighbor.
/// 7. Stage 6: Collinear Row/Column Alignment Snap + Pin-Level 4-Orientation (`0/90/180/270 deg`) Polish!
pub(crate) type AnchorStageResult = (
    Vec<Option<LegalizedComp>>,
    Vec<WorldKeepoutBoxes>,
    Vec<KeepoutBox>,
    Option<usize>,
    bool,
);

/// Shared Stages 0-3 anchor placement (fixed holes, antenna + keepout, edge-flush, bottom macros).
#[allow(clippy::too_many_arguments)]
pub(crate) fn anchor_fixed_edge_and_bottom_macros(
    raw: &[GpuCompState],
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    edge_margin: f32,
    gap_mm: f32,
    allow_bottom_spillover: bool,
) -> AnchorStageResult {
    let n = raw.len();
    let board_w = poly.width;
    let board_h = poly.height;
    let mut placed: Vec<Option<LegalizedComp>> = vec![None; n];
    let mut placed_opp: Vec<WorldKeepoutBoxes> = vec![Vec::new(); n];
    let mut keepouts: Vec<KeepoutBox> = Vec::new();

    let commit = |ci: usize,
                  lc: LegalizedComp,
                  placed: &mut [Option<LegalizedComp>],
                  placed_opp: &mut [WorldKeepoutBoxes]| {
        placed_opp[ci] = transform_opp_keepouts(lc.x_mm, lc.y_mm, lc.rot_deg, lc.side, &metas[ci]);
        placed[ci] = Some(lc);
    };

    // --- STAGE 0: Fixed Corner Mounting Holes ---
    for ci in 0..n {
        if (raw[ci].flags & 2) != 0 || metas[ci].role == ComponentRole::MountingHole {
            let st = raw[ci];
            let lc = LegalizedComp {
                x_mm: snap_grid(st.x),
                y_mm: snap_grid(st.y),
                hw_mm: st.hw,
                hh_mm: st.hh,
                rot_deg: 0,
                side: BoardSide::Top,
                occupies_both_sides: true,
                edge_flushed: false,
                in_aligned_strip: false,
            };
            commit(ci, lc, &mut placed, &mut placed_opp);
        }
    }

    // --- STAGE 1: Antenna (Hard RF Edge Lock + Automatic RF Keepout Zone!) ---
    let mut antenna_idx: Option<usize> = None;
    for ci in 0..n {
        if placed[ci].is_some() || metas[ci].role != ComponentRole::Antenna {
            continue;
        }
        let st = raw[ci];
        let prefer_top = ((st.flags >> 2) & 3) != 2;
        let lc = place_antenna_on_edge(
            ci,
            st,
            &metas[ci],
            poly,
            &placed,
            &placed_opp,
            &keepouts,
            gap_mm,
            prefer_top,
        );
        let pad_k = 1.2f32;
        let (ky_min, ky_max) = if lc.y_mm > board_h * 0.5 {
            ((lc.y_mm - lc.hh_mm - pad_k).max(0.0), board_h)
        } else {
            (0.0, (lc.y_mm + lc.hh_mm + pad_k).min(board_h))
        };
        keepouts.push(KeepoutBox {
            name: format!("RF_ANTENNA_KEEPOUT_{}", metas[ci].designator),
            min_x: (lc.x_mm - lc.hw_mm - pad_k).max(0.0),
            min_y: ky_min,
            max_x: (lc.x_mm + lc.hw_mm + pad_k).min(board_w),
            max_y: ky_max,
            owner_comp_idx: Some(ci),
        });
        commit(ci, lc, &mut placed, &mut placed_opp);
        antenna_idx = Some(ci);
    }

    // --- STAGE 2: Hard Edge-Flush Peripherals (USB1, P1, CARD1, CN1, P3) ---
    let mut edge_parts: Vec<usize> = (0..n)
        .filter(|&ci| placed[ci].is_none() && metas[ci].hard_edge_flush)
        .collect();
    edge_parts.sort_by(|&a, &b| {
        let usb_a = metas[a].designator.to_ascii_uppercase().starts_with("USB");
        let usb_b = metas[b].designator.to_ascii_uppercase().starts_with("USB");
        usb_b
            .cmp(&usb_a)
            .then_with(|| (raw[b].hw * raw[b].hh).total_cmp(&(raw[a].hw * raw[a].hh)))
    });
    let ant_at_top = antenna_idx.is_none_or(|ai| placed[ai].unwrap().y_mm > board_h * 0.5);
    for ci in edge_parts {
        let mut st = raw[ci];
        let meta = &metas[ci];
        // Keep SIM Card on the SAME end of the board as the Antenna/RF Module!
        if meta.role == ComponentRole::SimCard {
            st.y = if ant_at_top {
                board_h * 0.72
            } else {
                board_h * 0.28
            };
        }
        let pref_side = if allow_bottom_spillover && meta.prefer_bottom_mech {
            BoardSide::Bottom
        } else {
            BoardSide::Top
        };
        let pref_edge = if meta.designator.eq_ignore_ascii_case("P1")
            || meta.designator.to_ascii_uppercase().starts_with("USB")
        {
            if ant_at_top { 2 } else { 1 }
        } else {
            (st.flags >> 2) & 3
        };
        if let Some(lc) = place_edge_flush(
            ci,
            st,
            meta,
            pref_side,
            pref_edge,
            poly,
            &placed,
            &placed_opp,
            &keepouts,
            gap_mm,
            allow_bottom_spillover && !meta.has_both_copper_sides && !meta.has_th_pads,
        ) {
            commit(ci, lc, &mut placed, &mut placed_opp);
        }
    }

    // --- STAGE 3: Bulky Bottom Mechanical/TH Macros (`BT1`, elongated `S2`/`S3`/`S4`) ---
    let mut bottom_mechs: Vec<usize> = (0..n)
        .filter(|&ci| placed[ci].is_none() && allow_bottom_spillover && metas[ci].prefer_bottom_mech)
        .collect();
    bottom_mechs.sort_by(|&a, &b| (raw[b].hw * raw[b].hh).total_cmp(&(raw[a].hw * raw[a].hh)));

    for ci in bottom_mechs {
        let st = raw[ci];
        let meta = &metas[ci];
        let aspect = st.hw.max(st.hh) / st.hw.min(st.hh).max(0.3);
        let lc_opt = if aspect >= 2.5 && meta.role != ComponentRole::BatteryHolder {
            place_elongated_along_long_edge(
                ci,
                st,
                meta,
                BoardSide::Bottom,
                poly,
                &placed,
                &placed_opp,
                &keepouts,
                gap_mm,
            )
        } else {
            let target_y = if antenna_idx.is_some_and(|ai| placed[ai].unwrap().y_mm > board_h * 0.5)
            {
                (board_h * 0.28).clamp(edge_margin + st.hh, board_h - edge_margin - st.hh)
            } else {
                (board_h * 0.72).clamp(edge_margin + st.hh, board_h - edge_margin - st.hh)
            };
            search_free_slot_with_rot(
                ci,
                board_w * 0.5,
                target_y,
                st.hw,
                st.hh,
                &[BoardSide::Bottom, BoardSide::Top],
                meta,
                poly,
                &placed,
                &placed_opp,
                &keepouts,
                edge_margin,
                gap_mm,
                false,
                meta.role != ComponentRole::BatteryHolder,
            )
        };
        if let Some(lc) = lc_opt {
            commit(ci, lc, &mut placed, &mut placed_opp);
        }
    }

    (placed, placed_opp, keepouts, antenna_idx, ant_at_top)
}

#[allow(clippy::too_many_arguments)]
pub fn legalize_population(
    pop_index: usize,
    raw: &[GpuCompState],
    metas: &[CompPlacementMeta],
    blocks: &[DenseFunctionalBlock],
    hub_idx: Option<usize>,
    net_si_weights: &[f32],
    poly: &BoardPolygon,
    edge_offsets: &[u32],
    edges: &[GpuPlaceEdge],
    edge_margin: f32,
    gap_mm: f32,
    allow_bottom_spillover: bool,
) -> LegalizedCandidate {
    let n = raw.len();
    let board_w = poly.width;
    let board_h = poly.height;
    let (mut placed, mut placed_opp, keepouts, antenna_idx, ant_at_top) =
        anchor_fixed_edge_and_bottom_macros(
            raw,
            metas,
            poly,
            edge_margin,
            gap_mm,
            allow_bottom_spillover,
        );

    let commit = |ci: usize,
                  lc: LegalizedComp,
                  placed: &mut [Option<LegalizedComp>],
                  placed_opp: &mut [WorldKeepoutBoxes]| {
        placed_opp[ci] = transform_opp_keepouts(lc.x_mm, lc.y_mm, lc.rot_deg, lc.side, &metas[ci]);
        placed[ci] = Some(lc);
    };

    // --- STAGE 3.5: Central Hub IC Placement (e.g. MCU U10) + Optimal 4-Way Hub Orientation ---
    // Placing the highest-connectivity Hub near board center spine and orienting its 4 pin faces
    // toward USB/P1/RF BEFORE placing surrounding blocks eliminates cross-board wire tangles!
    if let Some(h_idx) = hub_idx {
        if placed[h_idx].is_none() {
            let st = raw[h_idx];
            let meta = &metas[h_idx];
            // Center spine slightly offset away from RF Antenna edge so RF Module + Antenna have clean headroom
            let spine_x = board_w * 0.5;
            let spine_y = if ant_at_top {
                board_h * 0.42
            } else {
                board_h * 0.58
            };
            let tx = spine_x * 0.72 + st.x * 0.28;
            let ty = spine_y * 0.72 + st.y * 0.28;
            if let Some(mut hub_lc) = search_free_slot(
                h_idx,
                tx,
                ty,
                st.hw,
                st.hh,
                &[BoardSide::Top],
                meta,
                poly,
                &placed,
                &placed_opp,
                &keepouts,
                edge_margin,
                gap_mm,
                false,
            ) {
                // Immediately select optimal 0/90/180/270 deg orientation of Hub facing already-placed
                // edge connectors (P1, USB1, E1, CARD1, CN1) using exact pin coordinates!
                let mut best_rot = hub_lc.rot_deg;
                let mut best_hw = hub_lc.hw_mm;
                let mut best_hh = hub_lc.hh_mm;
                let mut best_cost = f32::MAX;
                for &cand_rot in &[0, 90, 180, 270] {
                    let (chw, chh) = if cand_rot == 90 || cand_rot == 270 {
                        (st.hh, st.hw)
                    } else {
                        (st.hw, st.hh)
                    };
                    if !poly.box_strictly_inside(hub_lc.x_mm, hub_lc.y_mm, chw, chh, edge_margin) {
                        continue;
                    }
                    if has_full_collision(
                        h_idx,
                        hub_lc.x_mm,
                        hub_lc.y_mm,
                        chw,
                        chh,
                        cand_rot,
                        hub_lc.side,
                        meta,
                        &placed,
                        &placed_opp,
                        &keepouts,
                        gap_mm,
                    ) {
                        continue;
                    }
                    let cost = score_hub_rotation_against_placed(
                        h_idx,
                        hub_lc.x_mm,
                        hub_lc.y_mm,
                        cand_rot,
                        hub_lc.side,
                        metas,
                        net_si_weights,
                        &placed,
                    );
                    if cost < best_cost {
                        best_cost = cost;
                        best_rot = cand_rot;
                        best_hw = chw;
                        best_hh = chh;
                    }
                }
                hub_lc.rot_deg = best_rot;
                hub_lc.hw_mm = best_hw;
                hub_lc.hh_mm = best_hh;
                commit(h_idx, hub_lc, &mut placed, &mut placed_opp);
            }
        }
    }

    // --- STAGE 4: Priority-Ordered Hub-Radial Functional Blocks (`FunctionalBlock` Rooms) on Top ---
    // Priority: Edge-Anchored bus pairs (P1+P2) -> P0 Critical SI/RF (MCU+Crystal+Flash, RF+Match) ->
    // P1 Power Trunks -> P2 Bus Interfaces -> P3 General!
    let mut block_order: Vec<usize> = (0..blocks.len()).collect();
    block_order.sort_by(|&a, &b| {
        let prio = |bi: usize| -> u8 {
            let role = metas[blocks[bi].anchor_idx].role;
            if matches!(role, ComponentRole::EdgeConnector | ComponentRole::SimCard) {
                0
            } else {
                match blocks[bi].priority_tier {
                    PriorityTier::P0CriticalSiRf => 1,
                    PriorityTier::P1PowerTrunk => 2,
                    PriorityTier::P2BusInterface => 3,
                    PriorityTier::P3Standard => 4,
                }
            }
        };
        prio(a)
            .cmp(&prio(b))
            .then_with(|| blocks[b].total_area_mm2.total_cmp(&blocks[a].total_area_mm2))
    });

    for bi in block_order {
        let blk = &blocks[bi];
        let anc = blk.anchor_idx;

        // 4a. Place block Anchor on Top (if not already placed in Stage 2 / 3.5)
        if placed[anc].is_none() {
            let st = raw[anc];
            let meta = &metas[anc];
            let (mut tx, mut ty) = (st.x, st.y);

            // Pin-Sector Radial Projection from Hub IC (`U10`): project this block directly outward
            // from the EXACT pins on `hub_idx` that connect to this block!
            let hub_sector = hub_idx.and_then(|h_idx| {
                let h_lc = placed[h_idx]?;
                compute_hub_pin_sector_target(
                    h_idx,
                    h_lc,
                    &blk.member_indices,
                    st.hw.max(st.hh),
                    metas,
                    net_si_weights,
                )
            });

            // Also compute electrical barycenter over all already-placed connected peers
            let mut sum_wx = 0.0f32;
            let mut sum_wy = 0.0f32;
            let mut sum_w = 0.0f32;
            for &mi in &blk.member_indices {
                for &edge in &edges[(edge_offsets[mi] as usize)..(edge_offsets[mi + 1] as usize)] {
                    if edge.is_repel == 0 {
                        let oi = edge.other_comp as usize;
                        if let Some(olc) = placed[oi] {
                            sum_wx += olc.x_mm * edge.weight;
                            sum_wy += olc.y_mm * edge.weight;
                            sum_w += edge.weight;
                        }
                    }
                }
            }
            if let Some((sx, sy)) = hub_sector {
                if sum_w > 0.5 {
                    let bx = sum_wx / sum_w;
                    let by = sum_wy / sum_w;
                    tx = sx * 0.65 + bx * 0.25 + st.x * 0.10;
                    ty = sy * 0.65 + by * 0.25 + st.y * 0.10;
                } else {
                    tx = sx * 0.85 + st.x * 0.15;
                    ty = sy * 0.85 + st.y * 0.15;
                }
            } else if sum_w > 0.5 {
                let bx = sum_wx / sum_w;
                let by = sum_wy / sum_w;
                tx = bx * 0.85 + st.x * 0.15;
                ty = by * 0.85 + st.y * 0.15;
            }

            if meta.role == ComponentRole::RfModule {
                if let Some(aidx) = antenna_idx {
                    if let Some(ant_lc) = placed[aidx] {
                        tx = ant_lc.x_mm;
                        ty = if ant_lc.y_mm > board_h * 0.5 {
                            (ant_lc.y_mm - ant_lc.hh_mm - st.hh - 2.2)
                                .clamp(edge_margin + st.hh, board_h - edge_margin - st.hh)
                        } else {
                            (ant_lc.y_mm + ant_lc.hh_mm + st.hh + 2.2)
                                .clamp(edge_margin + st.hh, board_h - edge_margin - st.hh)
                        };
                    }
                }
            }
            let sides = if allow_bottom_spillover && !meta.has_both_copper_sides {
                vec![BoardSide::Top, BoardSide::Bottom]
            } else {
                vec![BoardSide::Top]
            };
            let mut chosen = search_free_slot(
                anc,
                tx,
                ty,
                st.hw,
                st.hh,
                &sides,
                meta,
                poly,
                &placed,
                &placed_opp,
                &keepouts,
                edge_margin,
                gap_mm,
                false,
            )
            .unwrap_or_else(|| fallback_comp(st, meta, BoardSide::Top, board_w, board_h, edge_margin));

            // If this Anchor is an RfModule and the Antenna (`E1`) is already placed, immediately
            // orient the RfModule (`0/90/180/270 deg`) so its highest-weight RF feed pads face
            // DIRECTLY toward the Antenna BEFORE placing RF Pi-matching passives & test jacks!
            if meta.role == ComponentRole::RfModule {
                if let Some(aidx) = antenna_idx {
                    if let Some(ant_lc) = placed[aidx] {
                        let base_hw = st.hw;
                        let base_hh = st.hh;
                        let flip_x = chosen.side != meta.orig_side;
                        let mut best_rot = chosen.rot_deg;
                        let mut best_hw = chosen.hw_mm;
                        let mut best_hh = chosen.hh_mm;
                        let mut best_dist = f32::MAX;
                        for cand_rot in [0, 90, 180, 270] {
                            let (chw, chh) = if cand_rot == 90 || cand_rot == 270 {
                                (base_hh, base_hw)
                            } else {
                                (base_hw, base_hh)
                            };
                            if !poly.box_strictly_inside(chosen.x_mm, chosen.y_mm, chw, chh, edge_margin) {
                                continue;
                            }
                            if has_full_collision(
                                anc,
                                chosen.x_mm,
                                chosen.y_mm,
                                chw,
                                chh,
                                cand_rot,
                                chosen.side,
                                meta,
                                &placed,
                                &placed_opp,
                                &keepouts,
                                gap_mm,
                            ) {
                                continue;
                            }
                            let mut rf_dist = 0.0f32;
                            let mut rf_w_sum = 0.0f32;
                            for &(dx, dy, pnid) in &meta.local_pads {
                                let w = net_si_weights.get(pnid as usize).copied().unwrap_or(1.0);
                                if w >= 10.0 {
                                    let (rx, ry) = rotate_offset(dx, dy, cand_rot, flip_x);
                                    let wx = chosen.x_mm + rx;
                                    let wy = chosen.y_mm + ry;
                                    rf_dist += ((wx - ant_lc.x_mm).hypot(wy - ant_lc.y_mm)) * w;
                                    rf_w_sum += w;
                                }
                            }
                            if rf_w_sum > 0.0 && rf_dist < best_dist {
                                best_dist = rf_dist;
                                best_rot = cand_rot;
                                best_hw = chw;
                                best_hh = chh;
                            }
                        }
                        chosen.rot_deg = best_rot;
                        chosen.hw_mm = best_hw;
                        chosen.hh_mm = best_hh;
                    }
                }
            }
            commit(anc, chosen, &mut placed, &mut placed_opp);
        }

        let anc_lc = placed[anc].unwrap();

        // 4b. Place all Block Satellites immediately around the Anchor!
        // Order: Critical sub-macros first (P2 bus-mate, Crystal, Memory, Inductor, RfJack), then passives by descending area.
        let mut sats: Vec<usize> = blk
            .member_indices
            .iter()
            .copied()
            .filter(|&m| m != anc && placed[m].is_none())
            .collect();
        sats.sort_by(|&a, &b| {
            let sprio = |i: usize| -> u8 {
                match metas[i].role {
                    ComponentRole::EdgeConnector => 0,
                    ComponentRole::Crystal => 1,
                    ComponentRole::Memory | ComponentRole::Inductor | ComponentRole::RfJack => 2,
                    ComponentRole::DecouplingCap => 3,
                    _ => 4,
                }
            };
            sprio(a)
                .cmp(&sprio(b))
                .then_with(|| (raw[b].hw * raw[b].hh).total_cmp(&(raw[a].hw * raw[a].hh)))
                .then_with(|| metas[a].designator.cmp(&metas[b].designator))
        });

        for ci in sats {
            let st = raw[ci];
            let meta = &metas[ci];
            // Single-Side SMT Reflow Economy: keep satellites on the SAME side as their Anchor (Top!) first!
            let primary_side = anc_lc.side;
            let alt_side = if primary_side == BoardSide::Top {
                BoardSide::Bottom
            } else {
                BoardSide::Top
            };

            // Compute Pin-Exact hint pointing toward the SPECIFIC pins on the Anchor (e.g. XIN/XOUT for Y1,
            // QSPI pins for U9!) + other already-placed connected peers!
            let (mut hx, mut hy) = (st.x, st.y);
            if let Some((psx, psy)) = compute_hub_pin_sector_target(
                anc,
                anc_lc,
                &[ci],
                st.hw.max(st.hh),
                metas,
                net_si_weights,
            ) {
                hx = psx;
                hy = psy;
            } else {
                let mut hsum_x = 0.0f32;
                let mut hsum_y = 0.0f32;
                let mut hsum_w = 0.0f32;
                for &edge in &edges[(edge_offsets[ci] as usize)..(edge_offsets[ci + 1] as usize)] {
                    if edge.is_repel == 0 {
                        let oi = edge.other_comp as usize;
                        if oi != anc {
                            if let Some(olc) = placed[oi] {
                                hsum_x += olc.x_mm * edge.weight;
                                hsum_y += olc.y_mm * edge.weight;
                                hsum_w += edge.weight;
                            }
                        }
                    }
                }
                if hsum_w > 0.2 {
                    hx = hsum_x / hsum_w;
                    hy = hsum_y / hsum_w;
                }
            }

            // If this satellite is on a supreme-priority RF chain (si_weight >= 10.0), target the
            // direct launch corridor between the RfModule's RF pad and the Antenna (`E1`)!
            let is_rf_sat = meta
                .local_pads
                .iter()
                .any(|&(_, _, pnid)| net_si_weights.get(pnid as usize).copied().unwrap_or(1.0) >= 10.0);
            if is_rf_sat {
                if let Some(aidx) = antenna_idx {
                    if let Some(ant_lc) = placed[aidx] {
                        hx = hx * 0.50 + ant_lc.x_mm * 0.50;
                        hy = hy * 0.50 + ant_lc.y_mm * 0.50;
                    }
                }
            }

            // For RF chain components, use direct corridor free-slot search FIRST (electrical shortness
            // overrides cosmetic strip alignment!); otherwise try aligned strip around Anchor.
            let chosen = if is_rf_sat {
                search_free_slot(
                    ci,
                    hx,
                    hy,
                    st.hw,
                    st.hh,
                    &[primary_side],
                    meta,
                    poly,
                    &placed,
                    &placed_opp,
                    &keepouts,
                    edge_margin,
                    gap_mm,
                    false,
                )
            } else {
                place_in_aligned_strip(
                    ci,
                    st.hw,
                    st.hh,
                    hx,
                    hy,
                    anc_lc,
                    primary_side,
                    meta,
                    poly,
                    &placed,
                    &placed_opp,
                    &keepouts,
                    edge_margin,
                    gap_mm,
                )
            }
            .or_else(|| {
                // Fallback 1: tight ring search on primary side centered on Anchor
                search_free_slot(
                    ci,
                    anc_lc.x_mm * 0.85 + st.x * 0.15,
                    anc_lc.y_mm * 0.85 + st.y * 0.15,
                    st.hw,
                    st.hh,
                    &[primary_side],
                    meta,
                    poly,
                    &placed,
                    &placed_opp,
                    &keepouts,
                    edge_margin,
                    gap_mm,
                    true,
                )
            })
            .or_else(|| {
                // Fallback 2: opposite side only if Top is genuinely full
                if allow_bottom_spillover && !meta.has_both_copper_sides {
                    place_in_aligned_strip(
                        ci,
                        st.hw,
                        st.hh,
                        st.x,
                        st.y,
                        anc_lc,
                        alt_side,
                        meta,
                        poly,
                        &placed,
                        &placed_opp,
                        &keepouts,
                        edge_margin,
                        gap_mm,
                    )
                    .or_else(|| {
                        search_free_slot(
                            ci,
                            anc_lc.x_mm,
                            anc_lc.y_mm,
                            st.hw,
                            st.hh,
                            &[alt_side],
                            meta,
                            poly,
                            &placed,
                            &placed_opp,
                            &keepouts,
                            edge_margin,
                            gap_mm,
                            true,
                        )
                    })
                } else {
                    None
                }
            })
            .unwrap_or_else(|| fallback_comp(st, meta, primary_side, board_w, board_h, edge_margin));

            commit(ci, chosen, &mut placed, &mut placed_opp);
        }
    }

    // --- STAGE 5: Remaining Standalone Components (switches, LEDs, stray passives) ---
    let mut rem: Vec<usize> = (0..n).filter(|&ci| placed[ci].is_none()).collect();
    rem.sort_by(|&a, &b| (raw[b].hw * raw[b].hh).total_cmp(&(raw[a].hw * raw[a].hh)));
    for ci in rem {
        let st = raw[ci];
        let meta = &metas[ci];
        let sides = if allow_bottom_spillover && !meta.has_both_copper_sides {
            vec![BoardSide::Top, BoardSide::Bottom]
        } else {
            vec![BoardSide::Top]
        };

        // Find strongest already-placed connected neighbor to align alongside
        let best_neighbor = edges[(edge_offsets[ci] as usize)..(edge_offsets[ci + 1] as usize)]
            .iter()
            .filter(|e| e.is_repel == 0)
            .filter_map(|e| placed[e.other_comp as usize].map(|lc| (e.weight, lc)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, lc)| lc);

        let chosen = best_neighbor
            .and_then(|nb| {
                place_in_aligned_strip(
                    ci,
                    st.hw,
                    st.hh,
                    st.x,
                    st.y,
                    nb,
                    BoardSide::Top,
                    meta,
                    poly,
                    &placed,
                    &placed_opp,
                    &keepouts,
                    edge_margin,
                    gap_mm,
                )
            })
            .or_else(|| {
                search_free_slot(
                    ci,
                    st.x,
                    st.y,
                    st.hw,
                    st.hh,
                    &sides,
                    meta,
                    poly,
                    &placed,
                    &placed_opp,
                    &keepouts,
                    edge_margin,
                    gap_mm,
                    false,
                )
            })
            .unwrap_or_else(|| fallback_comp(st, meta, BoardSide::Top, board_w, board_h, edge_margin));
        commit(ci, chosen, &mut placed, &mut placed_opp);
    }

    let mut comps: Vec<LegalizedComp> = placed.into_iter().map(Option::unwrap).collect();

    // --- STAGE 6a: Post-Placement Collinear Row/Column Alignment Snap ---
    snap_passives_to_rows_and_cols(
        &mut comps,
        &mut placed_opp,
        metas,
        poly,
        &keepouts,
        edge_margin,
        gap_mm,
    );

    // --- STAGE 6b: All-Pairs Same-Size Component Swap (Eliminates Placement-Order Detours!) ---
    // Instantly swaps same-dimension SMD passives/drivers across blocking obstacles to minimize
    // SI-weighted Pin-to-Pin HPWL with 0 overlap risk and 100% preserved row/column alignment!
    swap_same_size_components_for_pin_hpwl(&mut comps, raw, metas, net_si_weights);

    // --- STAGE 6c: Post-Legalization Pin-Level 4-Orientation (0/90/180/270 deg) Polish ---
    // Passives in aligned strips only test 180-degree flips so Pin-to-Pin HPWL drops WITHOUT breaking row/col alignment!
    polish_orientations_pin_hpwl(
        &mut comps,
        &mut placed_opp,
        raw,
        metas,
        net_si_weights,
        poly,
        &keepouts,
        edge_margin,
        gap_mm,
    );

    evaluate_candidate(
        pop_index,
        comps,
        placed_opp,
        keepouts,
        metas,
        net_si_weights,
        poly,
        edge_offsets,
        edges,
    )
}

/// Scores a candidate rotation of the central Hub IC against all already-placed edge peripherals
/// using SI-weighted exact Pin-to-Pin Manhattan distance.
#[allow(clippy::too_many_arguments)]
fn score_hub_rotation_against_placed(
    hub_idx: usize,
    hx: f32,
    hy: f32,
    rot_deg: i32,
    side: BoardSide,
    metas: &[CompPlacementMeta],
    net_si_weights: &[f32],
    placed: &[Option<LegalizedComp>],
) -> f32 {
    let hmeta = &metas[hub_idx];
    let hflip = side != hmeta.orig_side;
    let mut total = 0.0f32;
    for &(dx, dy, nid) in &hmeta.local_pads {
        let (rx, ry) = rotate_offset(dx, dy, rot_deg, hflip);
        let px = hx + rx;
        let py = hy + ry;
        let w = net_si_weights.get(nid as usize).copied().unwrap_or(1.0);
        for (oi, olc_opt) in placed.iter().enumerate() {
            if oi == hub_idx {
                continue;
            }
            let Some(olc) = olc_opt else {
                continue;
            };
            let oflip = olc.side != metas[oi].orig_side;
            for &(odx, ody, onid) in &metas[oi].local_pads {
                if onid == nid {
                    let (orx, ory) = rotate_offset(odx, ody, olc.rot_deg, oflip);
                    total += ((px - (olc.x_mm + orx)).abs() + (py - (olc.y_mm + ory)).abs()) * w;
                }
            }
        }
    }
    total
}

/// Computes the radial Pin-Sector target coordinate projecting outward from the exact pins on
/// `anchor_idx` that electrically connect to `target_members`.
fn compute_hub_pin_sector_target(
    anchor_idx: usize,
    anc_lc: LegalizedComp,
    target_members: &[usize],
    target_radius_mm: f32,
    metas: &[CompPlacementMeta],
    net_si_weights: &[f32],
) -> Option<(f32, f32)> {
    let mut member_nets: Vec<u32> = Vec::new();
    for &mi in target_members {
        for &(_, _, nid) in &metas[mi].local_pads {
            if !member_nets.contains(&nid) {
                member_nets.push(nid);
            }
        }
    }
    if member_nets.is_empty() {
        return None;
    }
    let ameta = &metas[anchor_idx];
    let aflip = anc_lc.side != ameta.orig_side;
    let mut sum_wx = 0.0f32;
    let mut sum_wy = 0.0f32;
    let mut sum_w = 0.0f32;
    for &(dx, dy, nid) in &ameta.local_pads {
        if member_nets.contains(&nid) {
            let (rx, ry) = rotate_offset(dx, dy, anc_lc.rot_deg, aflip);
            let w = net_si_weights.get(nid as usize).copied().unwrap_or(1.0);
            sum_wx += (anc_lc.x_mm + rx) * w;
            sum_wy += (anc_lc.y_mm + ry) * w;
            sum_w += w;
        }
    }
    if sum_w <= 0.01 {
        return None;
    }
    let pin_cx = sum_wx / sum_w;
    let pin_cy = sum_wy / sum_w;
    let vx = pin_cx - anc_lc.x_mm;
    let vy = pin_cy - anc_lc.y_mm;
    let vlen = vx.hypot(vy);
    if vlen < 0.15 {
        return Some((pin_cx, pin_cy));
    }
    let push = target_radius_mm + 1.6;
    Some((pin_cx + (vx / vlen) * push, pin_cy + (vy / vlen) * push))
}

/// Fast All-Pairs Same-Size Component Swap (`< 2 ms`):
/// Eliminates placement-order detours & crossing-over-obstacles by swapping identical-size
/// non-fixed SMD components (`|Δw| <= 0.15 mm && |Δh| <= 0.15 mm`) on the same layer whenever
/// swapping strictly lowers SI-weighted Pin-to-Pin HPWL — preserving 0 overlaps and 100% of
/// row/column alignment!
pub(crate) fn swap_same_size_components_for_pin_hpwl(
    comps: &mut [LegalizedComp],
    raw: &[GpuCompState],
    metas: &[CompPlacementMeta],
    net_si_weights: &[f32],
) {
    let n = comps.len();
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

    // Only swap pure single-side SMD movable components (no TH pins, not fixed/edge-flushed)
    let swappable: Vec<usize> = (0..n)
        .filter(|&i| {
            (raw[i].flags & 2) == 0
                && !comps[i].edge_flushed
                && !metas[i].has_th_pads
                && !metas[i].has_both_copper_sides
                && !metas[i].local_pads.is_empty()
        })
        .collect();

    let eval_pair_nets = |a: usize, b: usize, comps: &[LegalizedComp]| -> f32 {
        let mut nets = Vec::new();
        for &(_, _, nid) in &metas[a].local_pads {
            if !nets.contains(&nid) {
                nets.push(nid);
            }
        }
        for &(_, _, nid) in &metas[b].local_pads {
            if !nets.contains(&nid) {
                nets.push(nid);
            }
        }
        let mut sum = 0.0f32;
        for nid in nets {
            let Some(peers) = net_to_comps.get(&nid) else {
                continue;
            };
            if peers.len() < 2 || peers.len() > 24 {
                continue;
            }
            let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            for &pi in peers {
                let lc = comps[pi];
                let flip = lc.side != metas[pi].orig_side;
                for &(dx, dy, pnid) in &metas[pi].local_pads {
                    if pnid == nid {
                        let (rx, ry) = rotate_offset(dx, dy, lc.rot_deg, flip);
                        let wx = lc.x_mm + rx;
                        let wy = lc.y_mm + ry;
                        x0 = x0.min(wx);
                        x1 = x1.max(wx);
                        y0 = y0.min(wy);
                        y1 = y1.max(wy);
                    }
                }
            }
            let w = net_si_weights.get(nid as usize).copied().unwrap_or(1.0);
            sum += ((x1 - x0) + (y1 - y0)) * w;
        }
        sum
    };

    for _pass in 0..3 {
        let mut swapped_any = false;
        for idx_a in 0..swappable.len() {
            let a = swappable[idx_a];
            for &b in swappable.iter().skip(idx_a + 1) {
                if comps[a].side != comps[b].side {
                    continue;
                }
                // Identical world box dimensions -> swap is 100% guaranteed collision-free & alignment-preserving!
                if (comps[a].hw_mm - comps[b].hw_mm).abs() > 0.15
                    || (comps[a].hh_mm - comps[b].hh_mm).abs() > 0.15
                {
                    continue;
                }
                let before = eval_pair_nets(a, b, comps);
                let old_a = comps[a];
                let old_b = comps[b];

                // Swap positions (keeping each slot's aligned orientation!)
                comps[a].x_mm = old_b.x_mm;
                comps[a].y_mm = old_b.y_mm;
                comps[a].rot_deg = old_b.rot_deg;
                comps[a].hw_mm = old_b.hw_mm;
                comps[a].hh_mm = old_b.hh_mm;

                comps[b].x_mm = old_a.x_mm;
                comps[b].y_mm = old_a.y_mm;
                comps[b].rot_deg = old_a.rot_deg;
                comps[b].hw_mm = old_a.hw_mm;
                comps[b].hh_mm = old_a.hh_mm;

                let after = eval_pair_nets(a, b, comps);
                if after + 0.35 < before {
                    swapped_any = true;
                } else {
                    comps[a] = old_a;
                    comps[b] = old_b;
                }
            }
        }
        if !swapped_any {
            break;
        }
    }
}

pub(crate) fn fallback_comp(
    st: GpuCompState,
    meta: &CompPlacementMeta,
    side: BoardSide,
    board_w: f32,
    board_h: f32,
    edge_margin: f32,
) -> LegalizedComp {
    let min_x = edge_margin + st.hw;
    let max_x = (board_w - edge_margin - st.hw).max(min_x);
    let min_y = edge_margin + st.hh;
    let max_y = (board_h - edge_margin - st.hh).max(min_y);
    LegalizedComp {
        x_mm: snap_grid(st.x.clamp(min_x, max_x)),
        y_mm: snap_grid(st.y.clamp(min_y, max_y)),
        hw_mm: st.hw,
        hh_mm: st.hh,
        rot_deg: 0,
        side,
        occupies_both_sides: meta.has_both_copper_sides,
        edge_flushed: false,
        in_aligned_strip: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn place_antenna_on_edge(
    ci: usize,
    st: GpuCompState,
    meta: &CompPlacementMeta,
    poly: &BoardPolygon,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    gap_mm: f32,
    prefer_top: bool,
) -> LegalizedComp {
    let flush = 0.35f32;
    let hw = st.hw;
    let hh = st.hh;
    let y_top = snap_grid(poly.height - flush - hh);
    let y_bot = snap_grid(flush + hh);
    let y_candidates = if prefer_top { [y_top, y_bot] } else { [y_bot, y_top] };

    for y in y_candidates {
        let mut best: Option<(f32, f32)> = None;
        let x_start = flush + hw;
        let x_end = poly.width - flush - hw;
        let steps = (((x_end - x_start) / 0.5).ceil() as i32).max(0);
        let rot = if y > poly.height * 0.5 { 0 } else { 180 };
        for k in 0..=steps {
            let x = snap_grid((x_start + k as f32 * 0.5).min(x_end));
            if poly.box_strictly_inside(x, y, hw, hh, 0.25)
                && !has_full_collision(
                    ci,
                    x,
                    y,
                    hw,
                    hh,
                    rot,
                    BoardSide::Top,
                    meta,
                    placed,
                    placed_opp,
                    keepouts,
                    gap_mm,
                )
            {
                let d = (x - poly.width * 0.5).abs();
                if best.map(|b| d < b.0).unwrap_or(true) {
                    best = Some((d, x));
                }
            }
        }
        if let Some((_, bx)) = best {
            return LegalizedComp {
                x_mm: bx,
                y_mm: y,
                hw_mm: hw,
                hh_mm: hh,
                rot_deg: rot,
                side: BoardSide::Top,
                occupies_both_sides: true,
                edge_flushed: true,
                in_aligned_strip: false,
            };
        }
    }
    LegalizedComp {
        x_mm: snap_grid(poly.width * 0.5),
        y_mm: y_top,
        hw_mm: hw,
        hh_mm: hh,
        rot_deg: 0,
        side: BoardSide::Top,
        occupies_both_sides: true,
        edge_flushed: true,
        in_aligned_strip: false,
    }
}

/// Aligns elongated slim mechanical/TH components (like 23.5×2.8 mm reed switches `S3`/`S4` or slide switch `S2`)
/// parallel to the Left/Right long board edges so they never cut across the board like roadblocks!
#[allow(clippy::too_many_arguments)]
fn place_elongated_along_long_edge(
    ci: usize,
    st: GpuCompState,
    meta: &CompPlacementMeta,
    side: BoardSide,
    poly: &BoardPolygon,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    gap_mm: f32,
) -> Option<LegalizedComp> {
    let flush = 0.55f32;
    let portrait = poly.height >= poly.width;
    let (rot_deg, hw, hh) = if portrait {
        if st.hw > st.hh {
            (270, st.hh, st.hw)
        } else {
            (0, st.hw, st.hh)
        }
    } else if st.hh > st.hw {
        (90, st.hh, st.hw)
    } else {
        (0, st.hw, st.hh)
    };

    let mut best: Option<(f32, LegalizedComp)> = None;
    if portrait {
        let xs = [snap_grid(flush + hw), snap_grid(poly.width - flush - hw)];
        let y_start = flush + hh;
        let y_end = poly.height - flush - hh;
        let steps = (((y_end - y_start) / 1.0).ceil() as i32).max(0);
        for &x in &xs {
            for k in 0..=steps {
                let y = snap_grid((y_start + k as f32 * 1.0).min(y_end));
                if !poly.box_strictly_inside(x, y, hw, hh, 0.35) {
                    continue;
                }
                if has_full_collision(
                    ci, x, y, hw, hh, rot_deg, side, meta, placed, placed_opp, keepouts, gap_mm,
                ) {
                    continue;
                }
                let d = (x - st.x).hypot(y - st.y) + (y - poly.height * 0.5).abs() * 0.25;
                if best.as_ref().map(|b| d < b.0).unwrap_or(true) {
                    best = Some((
                        d,
                        LegalizedComp {
                            x_mm: x,
                            y_mm: y,
                            hw_mm: hw,
                            hh_mm: hh,
                            rot_deg,
                            side,
                            occupies_both_sides: meta.has_both_copper_sides,
                            edge_flushed: false,
                            in_aligned_strip: false,
                        },
                    ));
                }
            }
        }
    }
    best.map(|(_, lc)| lc)
}

#[allow(clippy::too_many_arguments)]
fn place_edge_flush(
    ci: usize,
    st: GpuCompState,
    meta: &CompPlacementMeta,
    pref_side: BoardSide,
    pref_edge: u32,
    poly: &BoardPolygon,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    gap_mm: f32,
    allow_flip_side: bool,
) -> Option<LegalizedComp> {
    let flush = 0.35f32;
    let poly_margin = 0.25f32;
    let des_u = meta.designator.to_ascii_uppercase();
    let is_usb = des_u.starts_with("USB");
    let is_sim = meta.role == ComponentRole::SimCard;

    let edge_order: [u32; 4] = if is_usb || des_u == "P1" {
        if pref_edge == 1 {
            [1, 3, 4, 2]
        } else {
            [2, 3, 4, 1]
        }
    } else if is_sim {
        [3, 4, 1, 2]
    } else {
        [2, 3, 4, 1]
    };

    let sides: Vec<BoardSide> = if allow_flip_side {
        let other = if pref_side == BoardSide::Top {
            BoardSide::Bottom
        } else {
            BoardSide::Top
        };
        vec![pref_side, other]
    } else {
        vec![pref_side]
    };

    let mut global_best: Option<(f32, LegalizedComp)> = None;

    for (s_rank, &side) in sides.iter().enumerate() {
        for (e_rank, &edge_id) in edge_order.iter().enumerate() {
            let is_horizontal_edge = edge_id == 1 || edge_id == 2;
            let (rot_deg, hw, hh) = if is_horizontal_edge {
                if st.hw >= st.hh || is_sim {
                    let rot = if edge_id == 2 { 0 } else { 180 };
                    (rot, st.hw, st.hh)
                } else {
                    let rot = if edge_id == 2 { 90 } else { 270 };
                    (rot, st.hh, st.hw)
                }
            } else if st.hw >= st.hh {
                let rot = if edge_id == 3 { 90 } else { 270 };
                (rot, st.hh, st.hw)
            } else {
                let rot = if edge_id == 3 { 0 } else { 180 };
                (rot, st.hw, st.hh)
            };

            let edge_penalty = e_rank as f32 * 8.0 + s_rank as f32 * 18.0;

            if is_horizontal_edge {
                let y = if edge_id == 2 {
                    snap_grid(flush + hh)
                } else {
                    snap_grid(poly.height - flush - hh)
                };
                let x_start = flush + hw;
                let x_end = poly.width - flush - hw;
                if x_end < x_start {
                    continue;
                }
                let steps = ((x_end - x_start) / 0.5).ceil() as i32;
                for k in 0..=steps {
                    let x = snap_grid((x_start + k as f32 * 0.5).min(x_end));
                    if !poly.box_strictly_inside(x, y, hw, hh, poly_margin) {
                        continue;
                    }
                    if has_full_collision(
                        ci, x, y, hw, hh, rot_deg, side, meta, placed, placed_opp, keepouts, gap_mm,
                    ) {
                        continue;
                    }
                    let dist = (x - st.x).hypot(y - st.y) + edge_penalty;
                    if global_best.as_ref().map(|b| dist < b.0).unwrap_or(true) {
                        global_best = Some((
                            dist,
                            LegalizedComp {
                                x_mm: x,
                                y_mm: y,
                                hw_mm: hw,
                                hh_mm: hh,
                                rot_deg,
                                side,
                                occupies_both_sides: meta.has_both_copper_sides,
                                edge_flushed: true,
                                in_aligned_strip: false,
                            },
                        ));
                    }
                }
            } else {
                let x = if edge_id == 4 {
                    snap_grid(flush + hw)
                } else {
                    snap_grid(poly.width - flush - hw)
                };
                let y_start = flush + hh;
                let y_end = poly.height - flush - hh;
                if y_end < y_start {
                    continue;
                }
                let steps = ((y_end - y_start) / 0.5).ceil() as i32;
                for k in 0..=steps {
                    let y = snap_grid((y_start + k as f32 * 0.5).min(y_end));
                    if !poly.box_strictly_inside(x, y, hw, hh, poly_margin) {
                        continue;
                    }
                    if has_full_collision(
                        ci, x, y, hw, hh, rot_deg, side, meta, placed, placed_opp, keepouts, gap_mm,
                    ) {
                        continue;
                    }
                    let dist = (x - st.x).hypot(y - st.y) + edge_penalty;
                    if global_best.as_ref().map(|b| dist < b.0).unwrap_or(true) {
                        global_best = Some((
                            dist,
                            LegalizedComp {
                                x_mm: x,
                                y_mm: y,
                                hw_mm: hw,
                                hh_mm: hh,
                                rot_deg,
                                side,
                                occupies_both_sides: meta.has_both_copper_sides,
                                edge_flushed: true,
                                in_aligned_strip: false,
                            },
                        ));
                    }
                }
            }
        }
    }

    global_best.map(|(_, lc)| lc)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_free_slot(
    ci: usize,
    target_x: f32,
    target_y: f32,
    raw_hw: f32,
    raw_hh: f32,
    sides_to_try: &[BoardSide],
    meta: &CompPlacementMeta,
    poly: &BoardPolygon,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
    is_tight_satellite: bool,
) -> Option<LegalizedComp> {
    search_free_slot_with_rot(
        ci,
        target_x,
        target_y,
        raw_hw,
        raw_hh,
        sides_to_try,
        meta,
        poly,
        placed,
        placed_opp,
        keepouts,
        edge_margin,
        gap_mm,
        is_tight_satellite,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_free_slot_with_rot(
    ci: usize,
    target_x: f32,
    target_y: f32,
    raw_hw: f32,
    raw_hh: f32,
    sides_to_try: &[BoardSide],
    meta: &CompPlacementMeta,
    poly: &BoardPolygon,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
    is_tight_satellite: bool,
    allow_90_rot: bool,
) -> Option<LegalizedComp> {
    let rots: &[(i32, f32, f32)] = if !allow_90_rot || (raw_hw - raw_hh).abs() < 0.05 {
        &[(0, raw_hw, raw_hh)]
    } else {
        &[(0, raw_hw, raw_hh), (90, raw_hh, raw_hw)]
    };

    let step = if is_tight_satellite {
        0.45f32
    } else if raw_hw.min(raw_hh) >= 4.0 {
        0.9f32
    } else {
        0.6f32
    };
    let max_ring = ((poly.width.max(poly.height) / step).ceil() as i32).min(180);

    for &try_side in sides_to_try {
        for &(rot, hw, hh) in rots {
            let min_x = edge_margin + hw;
            let max_x = (poly.width - edge_margin - hw).max(min_x);
            let min_y = edge_margin + hh;
            let max_y = (poly.height - edge_margin - hh).max(min_y);
            let tx = snap_grid(target_x.clamp(min_x, max_x)).clamp(min_x, max_x);
            let ty = snap_grid(target_y.clamp(min_y, max_y)).clamp(min_y, max_y);

            if poly.box_strictly_inside(tx, ty, hw, hh, edge_margin)
                && !has_full_collision(
                    ci, tx, ty, hw, hh, rot, try_side, meta, placed, placed_opp, keepouts, gap_mm,
                )
            {
                return Some(LegalizedComp {
                    x_mm: tx,
                    y_mm: ty,
                    hw_mm: hw,
                    hh_mm: hh,
                    rot_deg: rot,
                    side: try_side,
                    occupies_both_sides: meta.has_both_copper_sides,
                    edge_flushed: false,
                    in_aligned_strip: false,
                });
            }
        }

        for ring in 1..=max_ring {
            let r = ring as f32 * step;
            let mut best_in_ring: Option<(f32, f32, f32, i32, f32, f32)> = None;

            for &(rot, hw, hh) in rots {
                let min_x = edge_margin + hw;
                let max_x = (poly.width - edge_margin - hw).max(min_x);
                let min_y = edge_margin + hh;
                let max_y = (poly.height - edge_margin - hh).max(min_y);
                if min_x > poly.width - edge_margin || min_y > poly.height - edge_margin {
                    continue;
                }
                let cx0 = snap_grid(target_x.clamp(min_x, max_x));
                let cy0 = snap_grid(target_y.clamp(min_y, max_y));

                for k in -ring..=ring {
                    let kf = k as f32 * step;
                    let candidates = [
                        (cx0 + kf, cy0 - r),
                        (cx0 + kf, cy0 + r),
                        (cx0 - r, cy0 + kf),
                        (cx0 + r, cy0 + kf),
                    ];
                    for (px, py) in candidates {
                        let x = snap_grid(px);
                        let y = snap_grid(py);
                        if x < min_x - 1e-3
                            || x > max_x + 1e-3
                            || y < min_y - 1e-3
                            || y > max_y + 1e-3
                        {
                            continue;
                        }
                        let xc = x.clamp(min_x, max_x);
                        let yc = y.clamp(min_y, max_y);
                        if poly.box_strictly_inside(xc, yc, hw, hh, edge_margin)
                            && !has_full_collision(
                                ci, xc, yc, hw, hh, rot, try_side, meta, placed, placed_opp,
                                keepouts, gap_mm,
                            )
                        {
                            let d2 = (xc - target_x).powi(2) + (yc - target_y).powi(2);
                            if best_in_ring.map(|b| d2 < b.0).unwrap_or(true) {
                                best_in_ring = Some((d2, xc, yc, rot, hw, hh));
                            }
                        }
                    }
                }
            }

            if let Some((_, bx, by, rot, hw, hh)) = best_in_ring {
                return Some(LegalizedComp {
                    x_mm: bx,
                    y_mm: by,
                    hw_mm: hw,
                    hh_mm: hh,
                    rot_deg: rot,
                    side: try_side,
                    occupies_both_sides: meta.has_both_copper_sides,
                    edge_flushed: false,
                    in_aligned_strip: false,
                });
            }
        }
    }
    None
}

pub(crate) fn compute_pin_hpwl(comps: &[LegalizedComp], metas: &[CompPlacementMeta]) -> f64 {
    let mut net_bounds: HashMap<u32, (f32, f32, f32, f32, u32)> = HashMap::new();
    for (ci, lc) in comps.iter().enumerate() {
        let meta = &metas[ci];
        let flip_x = lc.side != meta.orig_side;
        for &(dx, dy, nid) in &meta.local_pads {
            let (rx, ry) = rotate_offset(dx, dy, lc.rot_deg, flip_x);
            let wx = lc.x_mm + rx;
            let wy = lc.y_mm + ry;
            net_bounds
                .entry(nid)
                .and_modify(|b| {
                    b.0 = b.0.min(wx);
                    b.1 = b.1.max(wx);
                    b.2 = b.2.min(wy);
                    b.3 = b.3.max(wy);
                    b.4 += 1;
                })
                .or_insert((wx, wx, wy, wy, 1));
        }
    }
    net_bounds
        .values()
        .filter(|b| b.4 >= 2)
        .map(|b| ((b.1 - b.0) + (b.3 - b.2)) as f64)
        .sum()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn polish_orientations_pin_hpwl(
    comps: &mut [LegalizedComp],
    placed_opp: &mut [WorldKeepoutBoxes],
    raw: &[GpuCompState],
    metas: &[CompPlacementMeta],
    net_si_weights: &[f32],
    poly: &BoardPolygon,
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) {
    let n = comps.len();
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

    type NetBBoxEntry = (u32, Option<[f32; 4]>);

    for _pass in 0..2 {
        let mut improved_any = false;
        for ci in 0..n {
            if (raw[ci].flags & 2) != 0 || comps[ci].edge_flushed || metas[ci].local_pads.len() < 2 {
                continue;
            }
            let cur = comps[ci];
            let base_hw = raw[ci].hw;
            let base_hh = raw[ci].hh;

            let mut my_nets: Vec<u32> = Vec::new();
            for &(_, _, nid) in &metas[ci].local_pads {
                if !my_nets.contains(&nid) {
                    my_nets.push(nid);
                }
            }
            if my_nets.is_empty() {
                continue;
            }

            let mut other_net_boxes: Vec<NetBBoxEntry> = Vec::with_capacity(my_nets.len());
            for &nid in &my_nets {
                let mut bb: Option<[f32; 4]> = None;
                if let Some(peers) = net_to_comps.get(&nid) {
                    for &pj in peers {
                        if pj == ci {
                            continue;
                        }
                        let plc = comps[pj];
                        let pflip = plc.side != metas[pj].orig_side;
                        for &(dx, dy, pnid) in &metas[pj].local_pads {
                            if pnid != nid {
                                continue;
                            }
                            let (rx, ry) = rotate_offset(dx, dy, plc.rot_deg, pflip);
                            let wx = plc.x_mm + rx;
                            let wy = plc.y_mm + ry;
                            bb = Some(match bb {
                                Some([x0, x1, y0, y1]) => [x0.min(wx), x1.max(wx), y0.min(wy), y1.max(wy)],
                                None => [wx, wx, wy, wy],
                            });
                        }
                    }
                }
                other_net_boxes.push((nid, bb));
            }

            let score_rot = |rot_deg: i32| -> f32 {
                let flip_x = cur.side != metas[ci].orig_side;
                let mut total = 0.0f32;
                for &(nid, other_bb) in &other_net_boxes {
                    let Some([mut x0, mut x1, mut y0, mut y1]) = other_bb else {
                        continue;
                    };
                    for &(dx, dy, pnid) in &metas[ci].local_pads {
                        if pnid != nid {
                            continue;
                        }
                        let (rx, ry) = rotate_offset(dx, dy, rot_deg, flip_x);
                        let wx = cur.x_mm + rx;
                        let wy = cur.y_mm + ry;
                        x0 = x0.min(wx);
                        x1 = x1.max(wx);
                        y0 = y0.min(wy);
                        y1 = y1.max(wy);
                    }
                    let si_w = net_si_weights.get(nid as usize).copied().unwrap_or(1.0);
                    total += ((x1 - x0) + (y1 - y0)) * si_w;
                }
                // Subtle cosmetic tie-breaker (+0.35mm) if breaking aligned-strip orientation,
                // never blocking a true electrical SI/RF wirelength reduction!
                if cur.in_aligned_strip && (rot_deg - cur.rot_deg).rem_euclid(180) != 0 {
                    total += 0.35;
                }
                total
            };

            // Allow ALL 4 orientations (0/90/180/270 deg) for every component so electrical SI/RF
            // wirelength always overrides cosmetic micro-passive alignment!
            let cand_rots: Vec<i32> = vec![0, 90, 180, 270];

            let mut best_rot = cur.rot_deg;
            let mut best_hw = cur.hw_mm;
            let mut best_hh = cur.hh_mm;
            let mut best_score = score_rot(cur.rot_deg);

            let placed_view: Vec<Option<LegalizedComp>> = comps
                .iter()
                .enumerate()
                .map(|(idx, &c)| if idx == ci { None } else { Some(c) })
                .collect();

            for cand_rot in cand_rots {
                if cand_rot == cur.rot_deg {
                    continue;
                }
                let (chw, chh) = if cand_rot == 90 || cand_rot == 270 {
                    (base_hh, base_hw)
                } else {
                    (base_hw, base_hh)
                };
                let dims_changed =
                    (chw - cur.hw_mm).abs() > 1e-3 || (chh - cur.hh_mm).abs() > 1e-3;
                if dims_changed || !metas[ci].local_opp_keepouts.is_empty() {
                    if !poly.box_strictly_inside(cur.x_mm, cur.y_mm, chw, chh, edge_margin) {
                        continue;
                    }
                    if has_full_collision(
                        ci,
                        cur.x_mm,
                        cur.y_mm,
                        chw,
                        chh,
                        cand_rot,
                        cur.side,
                        &metas[ci],
                        &placed_view,
                        placed_opp,
                        keepouts,
                        gap_mm,
                    ) {
                        continue;
                    }
                }
                let sc = score_rot(cand_rot);
                if sc + 0.05 < best_score {
                    best_score = sc;
                    best_rot = cand_rot;
                    best_hw = chw;
                    best_hh = chh;
                }
            }

            if best_rot != cur.rot_deg {
                comps[ci].rot_deg = best_rot;
                comps[ci].hw_mm = best_hw;
                comps[ci].hh_mm = best_hh;
                placed_opp[ci] = transform_opp_keepouts(
                    cur.x_mm, cur.y_mm, best_rot, cur.side, &metas[ci],
                );
                improved_any = true;
            }
        }
        if !improved_any {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_candidate(
    pop_index: usize,
    comps: Vec<LegalizedComp>,
    placed_opp: Vec<WorldKeepoutBoxes>,
    keepouts: Vec<KeepoutBox>,
    metas: &[CompPlacementMeta],
    net_si_weights: &[f32],
    poly: &BoardPolygon,
    edge_offsets: &[u32],
    edges: &[GpuPlaceEdge],
) -> LegalizedCandidate {
    let n = comps.len();
    let mut overlap_count = 0usize;
    let mut out_of_bounds_count = 0usize;
    let mut polygon_oob_count = 0usize;
    let mut edge_connectors_flushed = 0usize;
    let mut edge_connectors_total = 0usize;
    let mut top_area = 0.0f64;
    let mut bot_area = 0.0f64;
    let mut top_component_count = 0usize;
    let mut bottom_component_count = 0usize;

    for i in 0..n {
        let a = comps[i];
        let area = (2.0 * a.hw_mm as f64) * (2.0 * a.hh_mm as f64);
        if a.side == BoardSide::Top {
            top_area += area;
            top_component_count += 1;
        } else {
            bot_area += area;
            bottom_component_count += 1;
        }
        if metas[i].hard_edge_flush {
            edge_connectors_total += 1;
            if a.edge_flushed {
                edge_connectors_flushed += 1;
            }
        }
        if a.x_mm - a.hw_mm < -0.05
            || a.x_mm + a.hw_mm > poly.width + 0.05
            || a.y_mm - a.hh_mm < -0.05
            || a.y_mm + a.hh_mm > poly.height + 0.05
        {
            out_of_bounds_count += 1;
        }
        if !poly.box_strictly_inside(a.x_mm, a.y_mm, a.hw_mm, a.hh_mm, 0.0) {
            polygon_oob_count += 1;
        }
        for j in (i + 1)..n {
            let b = comps[j];
            if a.side == b.side {
                if boxes_overlap(
                    a.x_mm, a.y_mm, a.hw_mm, a.hh_mm, b.x_mm, b.y_mm, b.hw_mm, b.hh_mm, 0.0,
                ) {
                    overlap_count += 1;
                }
            } else {
                let opp_hit = placed_opp[j].iter().any(|&[ox, oy, ohw, ohh]| {
                    boxes_overlap(a.x_mm, a.y_mm, a.hw_mm, a.hh_mm, ox, oy, ohw, ohh, 0.0)
                }) || placed_opp[i].iter().any(|&[ox, oy, ohw, ohh]| {
                    boxes_overlap(b.x_mm, b.y_mm, b.hw_mm, b.hh_mm, ox, oy, ohw, ohh, 0.0)
                });
                if opp_hit {
                    overlap_count += 1;
                }
            }
        }
    }

    // Small R/C row/column alignment percentage (same metric as Human Craft Scorecard!)
    let small_rc: Vec<usize> = (0..n)
        .filter(|&i| {
            let d = metas[i].designator.as_bytes().first().copied().unwrap_or(0);
            (d == b'R' || d == b'C') && (comps[i].hw_mm * comps[i].hh_mm * 4.0) < 6.0
        })
        .collect();
    let mut aligned_rc = 0usize;
    for &i in &small_rc {
        let a = comps[i];
        let has_al = small_rc.iter().any(|&j| {
            if j == i || comps[j].side != a.side {
                return false;
            }
            let b = comps[j];
            let d = (a.x_mm - b.x_mm).hypot(a.y_mm - b.y_mm);
            d < 5.0 && ((a.x_mm - b.x_mm).abs() <= 0.15 || (a.y_mm - b.y_mm).abs() <= 0.15)
        });
        if has_al {
            aligned_rc += 1;
        }
    }
    let passive_alignment_pct = if small_rc.is_empty() {
        100.0
    } else {
        100.0 * aligned_rc as f64 / small_rc.len() as f64
    };

    let mut total_hpwl_mm = 0.0f64;
    let mut weighted_hpwl_mm = 0.0f64;
    for ci in 0..n {
        let a = comps[ci];
        for &edge in &edges[(edge_offsets[ci] as usize)..(edge_offsets[ci + 1] as usize)] {
            if edge.is_repel == 0 && (edge.other_comp as usize) > ci {
                let b = comps[edge.other_comp as usize];
                let d = ((a.x_mm - b.x_mm).abs() + (a.y_mm - b.y_mm).abs()) as f64;
                total_hpwl_mm += d;
                weighted_hpwl_mm += d * edge.weight as f64;
            }
        }
    }

    let pin_hpwl_mm = compute_pin_hpwl(&comps, metas);

    let mut decap_sum = 0.0f64;
    let mut decap_cnt = 0usize;
    let mut decap_max = 0.0f64;
    let mut crystal_to_mcu_mm: Option<f64> = None;
    let mut rf_to_antenna_mm: Option<f64> = None;

    let ant_idx = metas.iter().position(|m| m.role == ComponentRole::Antenna);
    let rf_idx = metas.iter().position(|m| m.role == ComponentRole::RfModule);
    if let (Some(ai), Some(ri)) = (ant_idx, rf_idx) {
        let d = (comps[ai].x_mm - comps[ri].x_mm).hypot(comps[ai].y_mm - comps[ri].y_mm) as f64;
        rf_to_antenna_mm = Some(d);
    }

    for i in 0..n {
        if let Some(pidx) = metas[i].parent_idx {
            let d =
                (comps[i].x_mm - comps[pidx].x_mm).hypot(comps[i].y_mm - comps[pidx].y_mm) as f64;
            if metas[i].role == ComponentRole::DecouplingCap {
                decap_sum += d;
                decap_cnt += 1;
                decap_max = decap_max.max(d);
            } else if metas[i].role == ComponentRole::Crystal
                && metas[pidx].role == ComponentRole::Mcu
            {
                crystal_to_mcu_mm = Some(d);
            }
        }
    }
    let avg_decap_to_parent_mm = if decap_cnt > 0 {
        decap_sum / decap_cnt as f64
    } else {
        0.0
    };

    let rudy = crate::rudy::evaluate_legalized_rudy(
        &comps,
        metas,
        net_si_weights,
        poly.width as f64,
        poly.height as f64,
    );
    let therm = crate::thermal_adjoint::evaluate_legalized_thermal(
        &comps,
        metas,
        poly.width as f64,
        poly.height as f64,
    );

    let board_area = (poly.width as f64 * poly.height as f64).max(1.0);
    LegalizedCandidate {
        pop_index,
        comps,
        keepouts,
        total_hpwl_mm,
        pin_hpwl_mm,
        weighted_hpwl_mm,
        overlap_count,
        out_of_bounds_count,
        polygon_oob_count,
        edge_connectors_flushed,
        edge_connectors_total,
        passive_alignment_pct,
        top_component_count,
        bottom_component_count,
        avg_decap_to_parent_mm,
        max_decap_to_parent_mm: decap_max,
        crystal_to_mcu_mm,
        rf_to_antenna_mm,
        top_utilization: top_area / board_area,
        bottom_utilization: bot_area / board_area,
        rudy_overflow_mm2: rudy.overflow_mm2,
        rudy_peak_ratio: rudy.peak_ratio,
        peak_temp_c: therm.peak_temp_c,
        crystal_temp_c: therm.crystal_temp_c,
    }
}

/// Applies a legalized placement back onto `CanonicalBoard`, updating every component's
/// `origin`, `rotation`, `side`, `courtyard`, transforming all owned `Pad` world positions,
/// rotations, and SMD copper layers (`F.Cu <-> B.Cu`) atomically, AND registering generated
/// `KeepoutKind::RfAntenna` keepout zones (trimmed clear of TH feed pins) into `board.keepouts`.
pub fn apply_placement_to_board(
    board: &mut CanonicalBoard,
    ordered_ids: &[ComponentId],
    candidate: &LegalizedCandidate,
) {
    let board_origin = board
        .board_bbox()
        .map(|b| b.min)
        .unwrap_or(Point2::ORIGIN);
    let num_layers = board.stackup.copper_layer_count().max(2);

    for (idx, &cid) in ordered_ids.iter().enumerate() {
        let target = candidate.comps[idx];
        let Some(comp) = board.components.get(cid) else {
            continue;
        };
        let old_origin = comp.origin;
        let old_rot = comp.rotation;
        let old_side = comp.side;
        let pad_ids = comp.pads.clone();

        let courtyard_center = comp
            .courtyard
            .map(|c| c.center())
            .unwrap_or(Point2::ORIGIN);
        let new_rot = MicroDeg::from_deg(target.rot_deg);
        let flip_side = old_side != target.side;
        let rotated_cc = if flip_side {
            Point2::new(-courtyard_center.x, courtyard_center.y).rotate(new_rot)
        } else {
            courtyard_center.rotate(new_rot)
        };

        let target_world_center = Point2::new(
            Nm(board_origin.x.0 + Nm::from_mm_f64(target.x_mm as f64).0),
            Nm(board_origin.y.0 + Nm::from_mm_f64(target.y_mm as f64).0),
        );
        let new_origin = target_world_center - rotated_cc;

        if let Some(c_mut) = board.components.get_mut(cid) {
            c_mut.origin = new_origin;
            c_mut.rotation = new_rot;
            c_mut.side = target.side;
            if flip_side {
                if let Some(c) = c_mut.courtyard {
                    c_mut.courtyard = Some(autopcb_geom::BBox2::from_points(
                        Point2::new(-c.max.x, c.min.y),
                        Point2::new(-c.min.x, c.max.y),
                    ));
                }
            }
        }

        for pid in pad_ids {
            if let Some(pad) = board.pads.get_mut(pid) {
                let local_pos = (pad.position - old_origin).rotate(-old_rot);
                let local_rot = pad.rotation - old_rot;
                let adjusted_local = if flip_side {
                    Point2::new(-local_pos.x, local_pos.y)
                } else {
                    local_pos
                };
                pad.position = new_origin + adjusted_local.rotate(new_rot);
                pad.rotation = if flip_side {
                    (new_rot - local_rot).normalized()
                } else {
                    (new_rot + local_rot).normalized()
                };

                if flip_side && pad.drill.is_none() {
                    pad.copper_layers = match target.side {
                        BoardSide::Top => CopperLayerMask::single(0),
                        BoardSide::Bottom => CopperLayerMask::single(num_layers - 1),
                    };
                }
            }
        }
    }

    board
        .keepouts
        .retain(|_, k| !k.name.starts_with("RF_ANTENNA_KEEPOUT_"));
    for kb in &candidate.keepouts {
        let mut kx0 = kb.min_x;
        let mut kx1 = kb.max_x;
        if let Some(owner_idx) = kb.owner_comp_idx {
            let owner_cid = ordered_ids[owner_idx];
            if let Some(owner_comp) = board.components.get(owner_cid) {
                for &pid in &owner_comp.pads {
                    if let Some(pad) = board.pads.get(pid) {
                        if pad.drill.is_some() {
                            let px = (pad.position.x.0 - board_origin.x.0) as f64 / 1_000_000.0;
                            let r_mm = (pad
                                .shape
                                .world_bbox(pad.position, pad.rotation)
                                .width()
                                .to_mm_f64()
                                * 0.5) as f32
                                + 0.35;
                            let px_f = px as f32;
                            if (px_f - kx0).abs() < (kx1 - px_f).abs() {
                                kx0 = kx0.max(px_f + r_mm);
                            } else {
                                kx1 = kx1.min(px_f - r_mm);
                            }
                        }
                    }
                }
            }
        }
        if kx1 <= kx0 + 1.0 {
            continue;
        }
        let p0 = Point2::new(
            Nm(board_origin.x.0 + Nm::from_mm_f64(kx0 as f64).0),
            Nm(board_origin.y.0 + Nm::from_mm_f64(kb.min_y as f64).0),
        );
        let p1 = Point2::new(
            Nm(board_origin.x.0 + Nm::from_mm_f64(kx1 as f64).0),
            Nm(board_origin.y.0 + Nm::from_mm_f64(kb.min_y as f64).0),
        );
        let p2 = Point2::new(
            Nm(board_origin.x.0 + Nm::from_mm_f64(kx1 as f64).0),
            Nm(board_origin.y.0 + Nm::from_mm_f64(kb.max_y as f64).0),
        );
        let p3 = Point2::new(
            Nm(board_origin.x.0 + Nm::from_mm_f64(kx0 as f64).0),
            Nm(board_origin.y.0 + Nm::from_mm_f64(kb.max_y as f64).0),
        );
        board.keepouts.insert(KeepoutRegion {
            name: kb.name.clone(),
            kind: KeepoutKind::RfAntenna,
            layers: CopperLayerMask::range(1, num_layers - 1),
            polygon: PolygonWithHoles {
                outer: vec![p0, p1, p2, p3],
                holes: vec![],
            },
        });
    }
}
