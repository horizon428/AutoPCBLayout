//! Fast Whole-Board Signal Integrity (SI) & Routing Neatness Energy Model (`si_model.rs`).
//! Evaluates a routed (or partially placed) board in `< 1 ms` across 6 physical axes:
//! 1. Priority-weighted completion & DRC conflict energy (`P0 > P1 > P2 > P3`)
//! 2. SI-weighted routed length & detour ratio penalty
//! 3. SI-weighted via discontinuity & top-layer RF/clock return-path penalty
//! 4. Trace neatness / bend-count & jagged-staircase penalty
//! 5. Same-layer parallel crosstalk proximity coupling energy (`overlap / spacing^2`)
//! 6. Exact Pin-to-Pin SI-weighted HPWL (also used for sub-millisecond pre-route shove scoring)

use crate::router::{NetRouteMetric, RouteReport};
use autopcb_ir::{CanonicalBoard, NetId, TrackGeometry};
use autopcb_semantic::{PriorityTier, SemanticAnalysis};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Quantitative whole-board SI & routing-neatness telemetry for each co-optimization round.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BoardSiMetrics {
    /// Human-readable 0..100 whole-board SI & layout-neatness score (higher is better).
    pub si_score: f64,
    /// Composite minimization energy (lower is strictly better; drives Forward/Reverse search).
    pub si_energy: f64,
    pub unrouted_penalty: f64,
    pub weighted_wire_mm: f64,
    pub weighted_via_penalty: f64,
    pub total_bends: usize,
    pub avg_bends_per_conn: f64,
    pub crosstalk_energy: f64,
    pub pin_hpwl_mm: f64,
}

#[derive(Copy, Clone)]
struct SegInfo {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    net: NetId,
    si_w: f64,
    /// 0 = Horizontal, 1 = Vertical, 2 = +45°, 3 = -45°, 4 = Other
    orient: u8,
}

/// Evaluates the complete whole-board SI & trace-neatness energy in `< 1 ms`.
pub fn evaluate_board_si(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    route_report: &RouteReport,
    net_metrics: &[NetRouteMetric],
) -> BoardSiMetrics {
    // Map net name -> NetId & SI rule weight
    let mut name_to_rule: HashMap<&str, (PriorityTier, f64, bool)> =
        HashMap::with_capacity(board.nets.len());
    let mut nid_to_weight: HashMap<NetId, f64> = HashMap::with_capacity(board.nets.len());
    for (nid, net) in &board.nets {
        if let Some(r) = semantics.net_rules.get(&nid) {
            name_to_rule.insert(net.name.as_str(), (r.tier, r.si_weight as f64, r.top_only_preferred));
            nid_to_weight.insert(nid, r.si_weight as f64);
        } else {
            name_to_rule.insert(net.name.as_str(), (PriorityTier::P3Standard, 1.0, false));
            nid_to_weight.insert(nid, 1.0);
        }
    }

    // 1. Completion, SI-weighted length/detour, and SI-weighted via discontinuity energy
    let mut unrouted_penalty = route_report.conflict_cells as f64 * 40.0;
    let mut weighted_wire_mm = 0.0f64;
    let mut detour_penalty = 0.0f64;
    let mut weighted_via_penalty = 0.0f64;

    for m in net_metrics {
        let (tier, si_w, top_pref) = name_to_rule
            .get(m.net_name.as_str())
            .copied()
            .unwrap_or((PriorityTier::P3Standard, 1.0, false));
        let miss = m.total_connections.saturating_sub(m.routed_connections) as f64;
        let tier_miss_w = match tier {
            PriorityTier::P0CriticalSiRf => 65.0,
            PriorityTier::P1PowerTrunk => 32.0,
            PriorityTier::P2BusInterface => 22.0,
            PriorityTier::P3Standard => 14.0,
        };
        unrouted_penalty += miss * tier_miss_w;
        if m.conflicted {
            unrouted_penalty += 20.0 * si_w;
        }
        weighted_wire_mm += m.routed_len_mm * si_w;
        if m.routed_connections > 0 && m.detour_ratio > 1.12 {
            detour_penalty += (m.detour_ratio - 1.12) * 16.0 * si_w;
        }
        let via_mult = if top_pref { 6.5 } else { 2.2 };
        weighted_via_penalty += m.via_count as f64 * via_mult * si_w;
    }

    // 2. Track bend count (trace neatness) & parallel same-layer crosstalk coupling energy
    let mut segs_by_layer: [Vec<SegInfo>; 2] = [Vec::new(), Vec::new()];
    let mut net_seg_counts: HashMap<NetId, usize> = HashMap::new();
    for tr in board.tracks.values() {
        let Some(nid) = tr.net else { continue };
        if semantics.global_gnd_nets.contains(&nid) {
            continue;
        }
        *net_seg_counts.entry(nid).or_insert(0) += 1;
        if let TrackGeometry::Line(seg) = tr.geometry {
            let [x0, y0] = seg.p0.to_mm();
            let [x1, y1] = seg.p1.to_mm();
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = dx.hypot(dy);
            if len < 0.18 {
                continue;
            }
            let orient = if dy.abs() < 0.02 {
                0
            } else if dx.abs() < 0.02 {
                1
            } else if (dx.abs() - dy.abs()).abs() < 0.05 {
                if dx * dy > 0.0 { 2 } else { 3 }
            } else {
                4
            };
            let l_idx = usize::from(tr.layer != 0);
            let si_w = nid_to_weight.get(&nid).copied().unwrap_or(1.0);
            segs_by_layer[l_idx].push(SegInfo {
                x0,
                y0,
                x1,
                y1,
                net: nid,
                si_w,
                orient,
            });
        }
    }

    // Estimate bends = total non-trivial track segments minus routed connections (each clean straight
    // connection needs ~1-2 segments; excess segments indicate bends/staircases)
    let total_segs = route_report.total_track_segments;
    let total_bends = total_segs.saturating_sub(route_report.routed_connections);
    let avg_bends_per_conn = if route_report.routed_connections > 0 {
        total_bends as f64 / route_report.routed_connections as f64
    } else {
        0.0
    };
    let bend_penalty = total_bends as f64 * 0.18;

    // Fast parallel crosstalk scan per layer (only H-H and V-V parallel tracks within 0.65 mm!)
    let mut crosstalk_energy = 0.0f64;
    for layer_segs in &segs_by_layer {
        let mut h_segs: Vec<&SegInfo> = layer_segs.iter().filter(|s| s.orient == 0).collect();
        let mut v_segs: Vec<&SegInfo> = layer_segs.iter().filter(|s| s.orient == 1).collect();

        h_segs.sort_by(|a, b| a.y0.total_cmp(&b.y0));
        for i in 0..h_segs.len() {
            let a = h_segs[i];
            let ax0 = a.x0.min(a.x1);
            let ax1 = a.x0.max(a.x1);
            for b in h_segs.iter().skip(i + 1) {
                let dy = (b.y0 - a.y0).abs();
                if dy > 0.65 {
                    break;
                }
                if a.net == b.net {
                    continue;
                }
                let bx0 = b.x0.min(b.x1);
                let bx1 = b.x0.max(b.x1);
                let ov = ax1.min(bx1) - ax0.max(bx0);
                if ov > 0.30 {
                    let s = dy.max(0.18);
                    crosstalk_energy += (ov / (s * s)) * a.si_w.max(b.si_w) * 0.06;
                }
            }
        }

        v_segs.sort_by(|a, b| a.x0.total_cmp(&b.x0));
        for i in 0..v_segs.len() {
            let a = v_segs[i];
            let ay0 = a.y0.min(a.y1);
            let ay1 = a.y0.max(a.y1);
            for b in v_segs.iter().skip(i + 1) {
                let dx = (b.x0 - a.x0).abs();
                if dx > 0.65 {
                    break;
                }
                if a.net == b.net {
                    continue;
                }
                let by0 = b.y0.min(b.y1);
                let by1 = b.y0.max(b.y1);
                let ov = ay1.min(by1) - ay0.max(by0);
                if ov > 0.30 {
                    let s = dx.max(0.18);
                    crosstalk_energy += (ov / (s * s)) * a.si_w.max(b.si_w) * 0.06;
                }
            }
        }
    }

    // 3. Exact Pin-to-Pin SI-weighted HPWL across all non-GND nets
    let pin_hpwl_mm = compute_whole_board_pin_hpwl(board, semantics);

    let si_energy = unrouted_penalty
        + weighted_wire_mm * 0.14
        + detour_penalty
        + weighted_via_penalty
        + bend_penalty
        + crosstalk_energy
        + pin_hpwl_mm * 0.06;

    // Normalize into an intuitive 0..100 SI score:
    // - Base 100
    // - Deduct for unrouted rate, conflicts, excess detour, excess bends/conn, and crosstalk density
    let miss_frac = if route_report.total_connections > 0 {
        route_report
            .total_connections
            .saturating_sub(route_report.routed_connections) as f64
            / route_report.total_connections as f64
    } else {
        0.0
    };
    let conflict_deduct = (route_report.conflict_cells as f64 * 2.5).min(20.0);
    let detour_deduct = ((route_report.avg_detour_ratio - 1.05).max(0.0) * 18.0).min(15.0);
    let bend_deduct = ((avg_bends_per_conn - 4.0).max(0.0) * 1.4).min(12.0);
    let xtalk_deduct = (crosstalk_energy / 35.0).min(12.0);
    let via_per_conn = if route_report.routed_connections > 0 {
        route_report.total_vias as f64 / route_report.routed_connections as f64
    } else {
        0.0
    };
    let via_deduct = ((via_per_conn - 0.55).max(0.0) * 10.0).min(10.0);
    let si_score = (100.0
        - miss_frac * 55.0
        - conflict_deduct
        - detour_deduct
        - bend_deduct
        - xtalk_deduct
        - via_deduct)
        .clamp(0.0, 100.0);

    BoardSiMetrics {
        si_score,
        si_energy,
        unrouted_penalty,
        weighted_wire_mm,
        weighted_via_penalty,
        total_bends,
        avg_bends_per_conn,
        crosstalk_energy,
        pin_hpwl_mm,
    }
}

/// Computes exact non-GND pin-to-pin SI-weighted HPWL across the whole board (`< 0.3 ms`).
pub fn compute_whole_board_pin_hpwl(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
) -> f64 {
    let mut net_boxes: HashMap<NetId, [f64; 4]> = HashMap::new();
    let mut net_cnt: HashMap<NetId, usize> = HashMap::new();
    for pad in board.pads.values() {
        let Some(nid) = pad.net else { continue };
        if semantics.global_gnd_nets.contains(&nid) {
            continue;
        }
        let [x, y] = pad.position.to_mm();
        net_boxes
            .entry(nid)
            .and_modify(|b| {
                b[0] = b[0].min(x);
                b[1] = b[1].max(x);
                b[2] = b[2].min(y);
                b[3] = b[3].max(y);
            })
            .or_insert([x, x, y, y]);
        *net_cnt.entry(nid).or_insert(0) += 1;
    }
    let mut sum = 0.0f64;
    for (nid, b) in net_boxes {
        if net_cnt.get(&nid).copied().unwrap_or(0) >= 2 {
            let w = semantics
                .net_rules
                .get(&nid)
                .map(|r| r.si_weight as f64)
                .unwrap_or(1.0);
            sum += ((b[1] - b[0]) + (b[3] - b[2])) * w;
        }
    }
    sum
}

/// Fast local SI HPWL delta evaluator for a group of moved/shoved components (`< 0.05 ms`).
pub fn eval_subset_si_hpwl(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    affected_nets: &HashSet<NetId>,
    trouble_nids: &HashSet<NetId>,
) -> f64 {
    let mut net_boxes: HashMap<NetId, ([f64; 4], usize)> =
        HashMap::with_capacity(affected_nets.len());
    for pad in board.pads.values() {
        let Some(nid) = pad.net else { continue };
        if !affected_nets.contains(&nid) {
            continue;
        }
        let [x, y] = pad.position.to_mm();
        net_boxes
            .entry(nid)
            .and_modify(|(b, c)| {
                b[0] = b[0].min(x);
                b[1] = b[1].max(x);
                b[2] = b[2].min(y);
                b[3] = b[3].max(y);
                *c += 1;
            })
            .or_insert(([x, x, y, y], 1));
    }
    let mut sum = 0.0f64;
    for (nid, (b, c)) in net_boxes {
        if c >= 2 {
            let base_w = semantics
                .net_rules
                .get(&nid)
                .map(|r| r.si_weight as f64)
                .unwrap_or(1.0);
            let boost = if trouble_nids.contains(&nid) { 2.2 } else { 1.0 };
            sum += ((b[1] - b[0]) + (b[3] - b[2])) * base_w * boost;
        }
    }
    sum
}
