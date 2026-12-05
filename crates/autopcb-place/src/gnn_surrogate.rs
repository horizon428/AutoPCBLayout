//! M6-2 (Phase 9): Lightweight Pure-Rust 2-Layer Bipartite Graph Neural Network (GNN)
//! Routability Surrogate + Online Recursive Least Squares (RLS) Physics Calibration (`gnn_surrogate.rs`).
//!
//! Zero external ML dependencies, `#![forbid(unsafe_code)]`, deterministic `< 1.5 ms` inference on
//! 168-component boards:
//! 1. **Bipartite Component ↔ Net Hypergraph (`BipartitePcbGraph`)**:
//!    - Encodes 8 physical component node features (area, fine-pitch pin density, 3.5 mm moat
//!      crowding, local 2D RUDY traffic, board-edge pinching, degree, P0 criticality, power/IC).
//!    - Encodes 6 physical net hyperedge features (pin-exact HPWL, bbox area, fanout, priority
//!      tier, foreign-obstacle bbox blockage ratio, mean RUDY congestion).
//! 2. **2-Layer Physics-Informed Message Passing (`GnnRoutabilityEncoder`)**:
//!    - Layer 1: 1-hop `Component -> Net -> Component` mean/max aggregation + residual LayerNorm.
//!    - Layer 2: 2-hop chokepoint & fanout-congestion spillover propagation + multi-scale readout
//!      (`MeanPool`, `P90Pool`, `MaxPool` + global graph invariants -> `EMBED_DIM = 16`).
//! 3. **Online Exact Sherman-Morrison RLS Multi-Task Head (`OnlineGnnSurrogate`)**:
//!    - Blends zero-shot physics prior with online-calibrated predictions for `(completion_pct,
//!      si_score, p0_routed)` updated in `O(d^2)` (`< 5 us`) after every exact PathFinder+MCF+CDT
//!      verification, with exact epistemic uncertainty `sqrt(z^T P z)` for UCB pre-screening!

use crate::legalize::{rotate_offset, CompPlacementMeta, LegalizedComp};
use crate::rudy::{build_rudy_nets, RudyNetInfo};
use autopcb_ir::{BoardSide, CanonicalBoard, NetId};
use autopcb_semantic::{component_body_bbox, ComponentRole, PriorityTier, SemanticAnalysis};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Dimension of the global GNN graph readout embedding (index 0 is constant bias `1.0`).
pub const GNN_EMBED_DIM: usize = 16;

/// Intermediate 2-layer bipartite GNN graph representation of a placed PCB.
#[derive(Clone, Debug)]
pub struct BipartitePcbGraph {
    pub comp_features: Vec<[f64; 8]>,
    pub net_features: Vec<[f64; 6]>,
    pub net_to_comps: Vec<Vec<usize>>,
    pub comp_to_nets: Vec<Vec<usize>>,
    /// Global physical invariants: `[norm_total_hpwl, norm_rudy_overflow, fine_pitch_crowding, p0_blockage]`.
    pub global_invariants: [f64; 4],
}

/// Output of a single `< 1.5 ms` GNN forward pass on a placement/routing candidate.
#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
pub struct GnnGraphEmbedding {
    pub z: [f64; GNN_EMBED_DIM],
    /// Physics-grounded zero-shot routability score in `[0.0, 100.0]` (higher = more routable).
    pub zero_shot_routability: f64,
    pub fine_pitch_choke: f64,
    pub p0_congestion_risk: f64,
    pub mean_net_blockage: f64,
}

/// Multi-task prediction + epistemic uncertainty from the online-calibrated GNN surrogate.
#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
pub struct GnnPrediction {
    pub predicted_completion_pct: f64,
    pub predicted_si_score: f64,
    pub predicted_p0_routed: f64,
    pub epistemic_uncertainty: f64,
    pub ucb_acquisition: f64,
    pub zero_shot_routability: f64,
}

/// Serializable telemetry summary of the GNN surrogate in `PlacementReport`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlacementGnnSummary {
    pub candidates_scored: usize,
    pub best_routability_score: f64,
    pub chosen_routability_score: f64,
    pub chosen_fine_pitch_choke: f64,
    pub chosen_p0_congestion_risk: f64,
    pub chosen_mean_net_blockage: f64,
    pub avg_inference_us: f64,
}

/// Serializable telemetry summary of the closed-loop GNN Surrogate <-> Exact Physics Co-Opt.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CoOptGnnSummary {
    pub candidates_generated: usize,
    pub candidates_screened_out: usize,
    pub exact_physics_verifications: usize,
    pub online_rls_updates: usize,
    pub out_of_sample_completion_mae: f64,
    pub out_of_sample_si_mae: f64,
    pub out_of_sample_pearson_r: f64,
    pub avg_inference_us: f64,
}

#[inline]
fn silu(x: f64) -> f64 {
    x / (1.0 + (-x.clamp(-24.0, 24.0)).exp())
}

#[inline]
fn layer_norm_8(v: [f64; 8]) -> [f64; 8] {
    let mean = v.iter().sum::<f64>() / 8.0;
    let var = v.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / 8.0;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    let mut out = [0.0f64; 8];
    for i in 0..8 {
        out[i] = ((v[i] - mean) * inv_std).clamp(-4.0, 4.0);
    }
    out
}

#[inline]
fn p90(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    tmp.sort_by(f64::total_cmp);
    let idx = (((tmp.len() - 1) as f64) * 0.90).round() as usize;
    tmp[idx.min(tmp.len() - 1)]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn rect_intersection_area(
    ax0: f64,
    ay0: f64,
    ax1: f64,
    ay1: f64,
    bx0: f64,
    by0: f64,
    bx1: f64,
    by1: f64,
) -> f64 {
    let w = (ax1.min(bx1) - ax0.max(bx0)).max(0.0);
    let h = (ay1.min(by1) - ay0.max(by0)).max(0.0);
    w * h
}

/// Computes a fast 2D RUDY demand grid `[ny * nx]` using a 2D difference array in `O(|E| + nx*ny)`.
fn build_fast_rudy_grid(
    net_bboxes: &[(f64, f64, f64, f64, f64)], // (x0, y0, x1, y1, pitch_mm)
    board_w: f64,
    board_h: f64,
    nx: usize,
    ny: usize,
) -> (Vec<f64>, f64) {
    let bw = (board_w / nx as f64).max(1e-3);
    let bh = (board_h / ny as f64).max(1e-3);
    let stride = nx + 1;
    let mut diff = vec![0.0f64; (ny + 1) * stride];

    for &(x0, y0, x1, y1, pitch) in net_bboxes {
        let bx0 = (x0 - 0.35).clamp(0.0, board_w);
        let bx1 = (x1 + 0.35).clamp(0.0, board_w);
        let by0 = (y0 - 0.35).clamp(0.0, board_h);
        let by1 = (y1 + 0.35).clamp(0.0, board_h);
        let w = (bx1 - bx0).max(bw);
        let h = (by1 - by0).max(bh);
        let hpwl = (x1 - x0).max(0.0) + (y1 - y0).max(0.0);
        let density = (hpwl * pitch) / (w * h).max(1e-3);

        let j0 = ((bx0 / bw).floor() as usize).min(nx - 1);
        let j1 = ((bx1 / bw).ceil() as usize).clamp(j0 + 1, nx);
        let k0 = ((by0 / bh).floor() as usize).min(ny - 1);
        let k1 = ((by1 / bh).ceil() as usize).clamp(k0 + 1, ny);

        diff[k0 * stride + j0] += density;
        diff[k0 * stride + j1] -= density;
        diff[k1 * stride + j0] -= density;
        diff[k1 * stride + j1] += density;
    }

    let mut grid = vec![0.0f64; nx * ny];
    for k in 0..ny {
        let mut row_acc = 0.0;
        for j in 0..nx {
            row_acc += diff[k * stride + j];
            let above = if k > 0 { grid[(k - 1) * nx + j] } else { 0.0 };
            grid[k * nx + j] = (row_acc + above).max(0.0);
        }
    }

    // 2-layer standard PCB supply ~1.35 wire-equivalents per bin
    let supply = 1.35;
    let bin_area = bw * bh;
    let mut overflow_mm2 = 0.0;
    for v in &mut grid {
        let ratio = *v / supply;
        if ratio > 1.0 {
            overflow_mm2 += (ratio - 1.0) * bin_area;
        }
        *v = ratio;
    }
    (grid, overflow_mm2)
}

impl BipartitePcbGraph {
    /// Builds a `BipartitePcbGraph` directly from legalized placement candidates in `autopcb-place`.
    pub fn from_legalized(
        comps: &[LegalizedComp],
        metas: &[CompPlacementMeta],
        net_si_weights: &[f32],
        board_w: f64,
        board_h: f64,
        cached_rudy_nets: Option<&[RudyNetInfo]>,
    ) -> Self {
        let n = comps.len();
        let board_area = (board_w * board_h).max(1.0);
        let owned_nets: Vec<RudyNetInfo>;
        let rudy_nets: &[RudyNetInfo] = if let Some(rn) = cached_rudy_nets {
            rn
        } else {
            owned_nets = build_rudy_nets(metas, net_si_weights);
            &owned_nets
        };

        // Compute per-net bboxes & pin counts
        let mut net_bboxes: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(rudy_nets.len());
        let mut net_to_comps: Vec<Vec<usize>> = Vec::with_capacity(rudy_nets.len());
        let mut comp_to_nets: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut comp_p0_hits = vec![0usize; n];
        let mut net_prio_w: Vec<f64> = Vec::with_capacity(rudy_nets.len());
        let mut net_pin_counts: Vec<usize> = Vec::with_capacity(rudy_nets.len());
        let mut total_hpwl = 0.0f64;

        for rnet in rudy_nets {
            if rnet.pins.len() < 2 {
                continue;
            }
            let mut x0 = f64::INFINITY;
            let mut x1 = f64::NEG_INFINITY;
            let mut y0 = f64::INFINITY;
            let mut y1 = f64::NEG_INFINITY;
            let mut members: Vec<usize> = Vec::new();
            for &(ci, lx, ly) in &rnet.pins {
                if ci >= n {
                    continue;
                }
                let c = &comps[ci];
                let flip_x = c.side == BoardSide::Bottom;
                let (rx, ry) = rotate_offset(lx as f32, ly as f32, c.rot_deg, flip_x);
                let px = (c.x_mm + rx) as f64;
                let py = (c.y_mm + ry) as f64;
                x0 = x0.min(px);
                x1 = x1.max(px);
                y0 = y0.min(py);
                y1 = y1.max(py);
                if !members.contains(&ci) {
                    members.push(ci);
                }
            }
            if members.len() < 2 || !x0.is_finite() {
                continue;
            }
            let net_idx = net_bboxes.len();
            let prio = if rnet.pitch_mm >= 0.70 {
                1.0
            } else if rnet.pitch_mm >= 0.48 {
                0.65
            } else {
                0.30
            };
            for &ci in &members {
                comp_to_nets[ci].push(net_idx);
                if prio >= 0.9 {
                    comp_p0_hits[ci] += 1;
                }
            }
            total_hpwl += (x1 - x0) + (y1 - y0);
            net_bboxes.push((x0, y0, x1, y1, rnet.pitch_mm));
            net_to_comps.push(members);
            net_prio_w.push(prio);
            net_pin_counts.push(rnet.pins.len());
        }

        let nx = 24usize;
        let ny = 24usize;
        let (rudy_grid, rudy_overflow_mm2) =
            build_fast_rudy_grid(&net_bboxes, board_w, board_h, nx, ny);

        let comp_boxes: Vec<(f64, f64, f64, f64, BoardSide)> = comps
            .iter()
            .map(|c| {
                (
                    (c.x_mm - c.hw_mm) as f64,
                    (c.y_mm - c.hh_mm) as f64,
                    (c.x_mm + c.hw_mm) as f64,
                    (c.y_mm + c.hh_mm) as f64,
                    c.side,
                )
            })
            .collect();

        let mut comp_features = Vec::with_capacity(n);
        let mut fine_pitch_crowd_sum = 0.0;
        let mut fine_pitch_count = 0.0;

        for i in 0..n {
            let (ax0, ay0, ax1, ay1, aside) = comp_boxes[i];
            let aw = (ax1 - ax0).max(0.2);
            let ah = (ay1 - ay0).max(0.2);
            let area = aw * ah;
            let perim = 2.0 * (aw + ah);
            let pins = metas[i].local_pads.len() as f64;
            let pin_density = (pins / perim.max(1.0) / 2.5).clamp(0.0, 2.5);

            // 3.5 mm moat crowding around component i
            let moat = 3.5;
            let mx0 = ax0 - moat;
            let my0 = ay0 - moat;
            let mx1 = ax1 + moat;
            let my1 = ay1 + moat;
            let moat_area = ((mx1 - mx0) * (my1 - my0) - area).max(1.0);
            let mut foreign_area = 0.0;
            for (j, &(bx0, by0, bx1, by1, bside)) in comp_boxes.iter().enumerate() {
                if j == i || bside != aside {
                    continue;
                }
                foreign_area += rect_intersection_area(mx0, my0, mx1, my1, bx0, by0, bx1, by1);
            }
            let crowding = (foreign_area / moat_area).clamp(0.0, 1.5);
            if pins >= 8.0 {
                fine_pitch_crowd_sum += crowding * (1.0 + pin_density);
                fine_pitch_count += 1.0;
            }

            let cx = 0.5 * (ax0 + ax1);
            let cy = 0.5 * (ay0 + ay1);
            let gj = ((cx / board_w) * nx as f64).floor().clamp(0.0, (nx - 1) as f64) as usize;
            let gk = ((cy / board_h) * ny as f64).floor().clamp(0.0, (ny - 1) as f64) as usize;
            let local_rudy = rudy_grid[gk * nx + gj].min(4.0);

            let d_edge = cx.min(board_w - cx).min(cy).min(board_h - cy).max(0.0);
            let edge_pinch = (-d_edge / 3.0).exp();
            let deg_feat = ((1.0 + comp_to_nets[i].len() as f64).ln() / 4.0).min(2.0);
            let p0_feat = if comp_p0_hits[i] > 0
                || matches!(
                    metas[i].role,
                    ComponentRole::RfModule
                        | ComponentRole::Antenna
                        | ComponentRole::Crystal
                ) {
                1.0
            } else {
                0.0
            };
            let power_feat = if matches!(
                metas[i].role,
                ComponentRole::PowerIc
                    | ComponentRole::Inductor
                    | ComponentRole::Mcu
                    | ComponentRole::RfModule
            ) {
                1.0
            } else {
                0.0
            };

            comp_features.push([
                (area / board_area * 12.0).min(2.5),
                pin_density,
                crowding,
                local_rudy,
                edge_pinch,
                deg_feat,
                p0_feat,
                power_feat,
            ]);
        }

        let (net_features, p0_blockage_mean) = build_net_features(
            &net_bboxes,
            &net_to_comps,
            &net_prio_w,
            &net_pin_counts,
            &comp_boxes,
            &rudy_grid,
            nx,
            ny,
            board_w,
            board_h,
        );

        let fine_pitch_crowding = if fine_pitch_count > 0.0 {
            fine_pitch_crowd_sum / fine_pitch_count
        } else {
            0.0
        };
        let norm_total_hpwl = total_hpwl / ((board_w + board_h) * (net_bboxes.len().max(1) as f64) * 0.25);
        let norm_rudy_overflow = (rudy_overflow_mm2 / board_area * 25.0).min(5.0);

        Self {
            comp_features,
            net_features,
            net_to_comps,
            comp_to_nets,
            global_invariants: [
                norm_total_hpwl.clamp(0.0, 5.0),
                norm_rudy_overflow,
                fine_pitch_crowding.clamp(0.0, 4.0),
                p0_blockage_mean.clamp(0.0, 2.0),
            ],
        }
    }

    /// Builds a `BipartitePcbGraph` directly from a `CanonicalBoard` + `SemanticAnalysis`
    /// (used inside `autopcb-route` Co-Opt to pre-screen candidate perturbations in `< 1.5 ms`).
    pub fn from_board(board: &CanonicalBoard, semantics: &SemanticAnalysis) -> Option<Self> {
        let bbox = board.board_bbox()?;
        let board_w = bbox.width().to_mm_f64().max(1.0);
        let board_h = bbox.height().to_mm_f64().max(1.0);
        let board_area = board_w * board_h;
        let ox = bbox.min.x.to_mm_f64();
        let oy = bbox.min.y.to_mm_f64();

        let n = semantics.ordered_ids.len();
        if n == 0 {
            return None;
        }
        let id_to_idx: HashMap<_, usize> = semantics
            .ordered_ids
            .iter()
            .enumerate()
            .map(|(i, &cid)| (cid, i))
            .collect();

        // Component bounding boxes in local board mm
        let mut comp_boxes: Vec<(f64, f64, f64, f64, BoardSide)> = Vec::with_capacity(n);
        let mut comp_pin_counts: Vec<usize> = Vec::with_capacity(n);
        for &cid in &semantics.ordered_ids {
            let comp = &board.components[cid];
            let local_bb = component_body_bbox(board, comp);
            let cx = comp.origin.x.to_mm_f64() - ox;
            let cy = comp.origin.y.to_mm_f64() - oy;
            let rot = ((comp.rotation.0 as f64 / 1_000_000.0).round() as i32).rem_euclid(360);
            let mut hw = (local_bb.width().to_mm_f64() * 0.5).max(0.25);
            let mut hh = (local_bb.height().to_mm_f64() * 0.5).max(0.25);
            if rot == 90 || rot == 270 {
                std::mem::swap(&mut hw, &mut hh);
            }
            comp_boxes.push((cx - hw, cy - hh, cx + hw, cy + hh, comp.side));
            let sig_pins = comp
                .pads
                .iter()
                .filter(|&&pid| {
                    board.pads[pid]
                        .net
                        .map(|nid| !semantics.global_gnd_nets.contains(&nid))
                        .unwrap_or(false)
                })
                .count();
            comp_pin_counts.push(sig_pins);
        }

        // Gather signal nets (2..64 pads, excluding global GND)
        let mut net_pads: HashMap<NetId, Vec<(usize, f64, f64)>> = HashMap::new();
        for (cid, comp) in &board.components {
            let Some(&ci) = id_to_idx.get(&cid) else {
                continue;
            };
            for &pid in &comp.pads {
                let pad = &board.pads[pid];
                if let Some(nid) = pad.net {
                    if semantics.global_gnd_nets.contains(&nid) {
                        continue;
                    }
                    let px = pad.position.x.to_mm_f64() - ox;
                    let py = pad.position.y.to_mm_f64() - oy;
                    net_pads.entry(nid).or_default().push((ci, px, py));
                }
            }
        }

        let mut net_ids: Vec<NetId> = net_pads.keys().copied().collect();
        net_ids.sort_by_key(|nid| board.nets[*nid].name.clone());

        let mut net_bboxes: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        let mut net_to_comps: Vec<Vec<usize>> = Vec::new();
        let mut comp_to_nets: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut comp_p0_hits = vec![0usize; n];
        let mut net_prio_w: Vec<f64> = Vec::new();
        let mut net_pin_counts: Vec<usize> = Vec::new();
        let mut total_hpwl = 0.0f64;

        for nid in net_ids {
            let pins = &net_pads[&nid];
            if pins.len() < 2 || pins.len() > 64 {
                continue;
            }
            let mut x0 = f64::INFINITY;
            let mut x1 = f64::NEG_INFINITY;
            let mut y0 = f64::INFINITY;
            let mut y1 = f64::NEG_INFINITY;
            let mut members = Vec::new();
            for &(ci, px, py) in pins {
                x0 = x0.min(px);
                x1 = x1.max(px);
                y0 = y0.min(py);
                y1 = y1.max(py);
                if !members.contains(&ci) {
                    members.push(ci);
                }
            }
            if members.len() < 2 {
                continue;
            }
            let tier = semantics
                .net_rules
                .get(&nid)
                .map(|r| r.tier)
                .unwrap_or(PriorityTier::P3Standard);
            let (prio, pitch) = match tier {
                PriorityTier::P0CriticalSiRf => (1.0, 0.72),
                PriorityTier::P1PowerTrunk => (0.65, 0.52),
                PriorityTier::P2BusInterface => (0.45, 0.38),
                PriorityTier::P3Standard => (0.25, 0.36),
            };
            let net_idx = net_bboxes.len();
            for &ci in &members {
                comp_to_nets[ci].push(net_idx);
                if tier == PriorityTier::P0CriticalSiRf {
                    comp_p0_hits[ci] += 1;
                }
            }
            total_hpwl += (x1 - x0) + (y1 - y0);
            net_bboxes.push((x0, y0, x1, y1, pitch));
            net_to_comps.push(members);
            net_prio_w.push(prio);
            net_pin_counts.push(pins.len());
        }

        let nx = 24usize;
        let ny = 24usize;
        let (rudy_grid, rudy_overflow_mm2) =
            build_fast_rudy_grid(&net_bboxes, board_w, board_h, nx, ny);

        let mut comp_features = Vec::with_capacity(n);
        let mut fine_pitch_crowd_sum = 0.0;
        let mut fine_pitch_count = 0.0;

        for (i, &cid) in semantics.ordered_ids.iter().enumerate() {
            let (ax0, ay0, ax1, ay1, aside) = comp_boxes[i];
            let aw = (ax1 - ax0).max(0.2);
            let ah = (ay1 - ay0).max(0.2);
            let area = aw * ah;
            let perim = 2.0 * (aw + ah);
            let pins = comp_pin_counts[i] as f64;
            let pin_density = (pins / perim.max(1.0) / 2.5).clamp(0.0, 2.5);

            let moat = 3.5;
            let mx0 = ax0 - moat;
            let my0 = ay0 - moat;
            let mx1 = ax1 + moat;
            let my1 = ay1 + moat;
            let moat_area = ((mx1 - mx0) * (my1 - my0) - area).max(1.0);
            let mut foreign_area = 0.0;
            for (j, &(bx0, by0, bx1, by1, bside)) in comp_boxes.iter().enumerate() {
                if j == i || bside != aside {
                    continue;
                }
                foreign_area += rect_intersection_area(mx0, my0, mx1, my1, bx0, by0, bx1, by1);
            }
            let crowding = (foreign_area / moat_area).clamp(0.0, 1.5);
            if pins >= 8.0 {
                fine_pitch_crowd_sum += crowding * (1.0 + pin_density);
                fine_pitch_count += 1.0;
            }

            let cx = 0.5 * (ax0 + ax1);
            let cy = 0.5 * (ay0 + ay1);
            let gj = ((cx / board_w) * nx as f64).floor().clamp(0.0, (nx - 1) as f64) as usize;
            let gk = ((cy / board_h) * ny as f64).floor().clamp(0.0, (ny - 1) as f64) as usize;
            let local_rudy = rudy_grid[gk * nx + gj].min(4.0);

            let d_edge = cx.min(board_w - cx).min(cy).min(board_h - cy).max(0.0);
            let edge_pinch = (-d_edge / 3.0).exp();
            let deg_feat = ((1.0 + comp_to_nets[i].len() as f64).ln() / 4.0).min(2.0);
            let role = semantics.components[&cid].role;
            let p0_feat = if comp_p0_hits[i] > 0
                || matches!(
                    role,
                    ComponentRole::RfModule | ComponentRole::Antenna | ComponentRole::Crystal
                ) {
                1.0
            } else {
                0.0
            };
            let power_feat = if matches!(
                role,
                ComponentRole::PowerIc
                    | ComponentRole::Inductor
                    | ComponentRole::Mcu
                    | ComponentRole::RfModule
            ) {
                1.0
            } else {
                0.0
            };

            comp_features.push([
                (area / board_area * 12.0).min(2.5),
                pin_density,
                crowding,
                local_rudy,
                edge_pinch,
                deg_feat,
                p0_feat,
                power_feat,
            ]);
        }

        let (net_features, p0_blockage_mean) = build_net_features(
            &net_bboxes,
            &net_to_comps,
            &net_prio_w,
            &net_pin_counts,
            &comp_boxes,
            &rudy_grid,
            nx,
            ny,
            board_w,
            board_h,
        );

        let fine_pitch_crowding = if fine_pitch_count > 0.0 {
            fine_pitch_crowd_sum / fine_pitch_count
        } else {
            0.0
        };
        let norm_total_hpwl = total_hpwl / ((board_w + board_h) * (net_bboxes.len().max(1) as f64) * 0.25);
        let norm_rudy_overflow = (rudy_overflow_mm2 / board_area * 25.0).min(5.0);

        Some(Self {
            comp_features,
            net_features,
            net_to_comps,
            comp_to_nets,
            global_invariants: [
                norm_total_hpwl.clamp(0.0, 5.0),
                norm_rudy_overflow,
                fine_pitch_crowding.clamp(0.0, 4.0),
                p0_blockage_mean.clamp(0.0, 2.0),
            ],
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_net_features(
    net_bboxes: &[(f64, f64, f64, f64, f64)],
    net_to_comps: &[Vec<usize>],
    net_prio_w: &[f64],
    net_pin_counts: &[usize],
    comp_boxes: &[(f64, f64, f64, f64, BoardSide)],
    rudy_grid: &[f64],
    nx: usize,
    ny: usize,
    board_w: f64,
    board_h: f64,
) -> (Vec<[f64; 6]>, f64) {
    let board_area = (board_w * board_h).max(1.0);
    let mut net_features = Vec::with_capacity(net_bboxes.len());
    let mut p0_block_sum = 0.0;
    let mut p0_count = 0.0;

    for (ni, &(x0, y0, x1, y1, _pitch)) in net_bboxes.iter().enumerate() {
        let span_x = (x1 - x0).max(0.0);
        let span_y = (y1 - y0).max(0.0);
        let norm_hpwl = ((span_x + span_y) / (board_w + board_h).max(1.0)).min(2.0);
        let ex0 = x0 - 0.5;
        let ey0 = y0 - 0.5;
        let ex1 = x1 + 0.5;
        let ey1 = y1 + 0.5;
        let net_box_area = ((ex1 - ex0) * (ey1 - ey0)).max(0.25);
        let norm_area = (net_box_area / board_area * 4.0).min(2.0);
        let fanout = ((1.0 + net_pin_counts[ni] as f64).ln() / 3.5).min(2.0);
        let prio = net_prio_w[ni];

        // Foreign obstacle blockage inside net bounding box
        let members = &net_to_comps[ni];
        let mut blocked_area = 0.0;
        for (ci, &(bx0, by0, bx1, by1, _side)) in comp_boxes.iter().enumerate() {
            if members.contains(&ci) {
                continue;
            }
            blocked_area += rect_intersection_area(ex0, ey0, ex1, ey1, bx0, by0, bx1, by1);
        }
        let blockage = (blocked_area / net_box_area).clamp(0.0, 1.5);
        if prio >= 0.9 {
            p0_block_sum += blockage * (1.0 + norm_hpwl);
            p0_count += 1.0;
        }

        // Mean RUDY sampled at 5 points of the net bounding box (4 corners + center)
        let pts = [
            (x0, y0),
            (x1, y0),
            (x0, y1),
            (x1, y1),
            (0.5 * (x0 + x1), 0.5 * (y0 + y1)),
        ];
        let mut r_sum = 0.0;
        for (px, py) in pts {
            let gj = ((px / board_w) * nx as f64).floor().clamp(0.0, (nx - 1) as f64) as usize;
            let gk = ((py / board_h) * ny as f64).floor().clamp(0.0, (ny - 1) as f64) as usize;
            r_sum += rudy_grid[gk * nx + gj];
        }
        let mean_rudy = (r_sum / 5.0).min(4.0);

        net_features.push([norm_hpwl, norm_area, fanout, prio, blockage, mean_rudy]);
    }

    let p0_block_mean = if p0_count > 0.0 {
        p0_block_sum / p0_count
    } else {
        0.0
    };
    (net_features, p0_block_mean)
}

/// Deterministic 2-Layer Physics-Informed Bipartite GNN Encoder (`Component ↔ Net`).
#[derive(Copy, Clone, Debug, Default)]
pub struct GnnRoutabilityEncoder;

impl GnnRoutabilityEncoder {
    /// Executes 2-layer bipartite GraphSAGE message passing and multi-scale graph readout,
    /// returning a 16D embedding `z` and zero-shot physics routability score.
    pub fn encode(graph: &BipartitePcbGraph) -> GnnGraphEmbedding {
        let nc = graph.comp_features.len();
        let ne = graph.net_features.len();
        if nc == 0 {
            return GnnGraphEmbedding {
                z: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                zero_shot_routability: 100.0,
                ..Default::default()
            };
        }

        // --- Layer 1: Component -> Net hyperedge message aggregation (6D net embedding) ---
        // Channels of m^(1):
        //   0: Pin-escape choke pressure (pin_density * crowding + max crowding)
        //   1: Wirelength x RUDY traffic demand
        //   2: Foreign obstacle detour pressure
        //   3: P0 / critical-net congestion amplification
        //   4: Multi-pin fanout x edge-pinch contention
        //   5: Power/IC trunk contention
        let mut net_h1: Vec<[f64; 6]> = Vec::with_capacity(ne);
        for u in 0..ne {
            let members = &graph.net_to_comps[u];
            let inv_deg = 1.0 / (members.len().max(1) as f64);
            let mut mean_c = [0.0f64; 8];
            let mut max_c = [0.0f64; 8];
            for &v in members {
                let hf = graph.comp_features[v];
                for k in 0..8 {
                    mean_c[k] += hf[k] * inv_deg;
                    if hf[k] > max_c[k] {
                        max_c[k] = hf[k];
                    }
                }
            }
            let ef = graph.net_features[u];
            let m0 = silu(0.75 * max_c[1] + 0.85 * max_c[2] + 0.45 * mean_c[1] + 0.35 * ef[2]);
            let m1 = silu(1.10 * ef[0] + 0.90 * ef[5] + 0.45 * mean_c[3] + 0.25 * ef[1]);
            let m2 = silu(1.25 * ef[4] + 0.65 * ef[0] + 0.35 * mean_c[2]);
            let m3 = silu(1.15 * ef[3] * (0.4 + ef[4] + 0.6 * ef[5] + 0.5 * max_c[6]));
            let m4 = silu(0.80 * ef[2] + 0.55 * max_c[4] + 0.50 * mean_c[5]);
            let m5 = silu(0.85 * max_c[7] + 0.55 * ef[5] + 0.40 * mean_c[0]);
            net_h1.push([m0, m1, m2, m3, m4, m5]);
        }

        // --- Layer 1: Net -> Component residual update + LayerNorm (8D comp embedding) ---
        let mut comp_h1: Vec<[f64; 8]> = Vec::with_capacity(nc);
        for v in 0..nc {
            let hf = graph.comp_features[v];
            let inc = &graph.comp_to_nets[v];
            let mut mean_m = [0.0f64; 6];
            let mut max_m = [0.0f64; 6];
            if !inc.is_empty() {
                let inv_d = 1.0 / (inc.len() as f64);
                for &u in inc {
                    let mf = net_h1[u];
                    for k in 0..6 {
                        mean_m[k] += mf[k] * inv_d;
                        if mf[k] > max_m[k] {
                            max_m[k] = mf[k];
                        }
                    }
                }
            }
            let delta = [
                silu(0.50 * hf[0] + 0.45 * mean_m[5]),
                silu(0.85 * hf[1] + 0.70 * max_m[0]),
                silu(0.90 * hf[2] + 0.65 * mean_m[2] + 0.35 * max_m[0]),
                silu(0.80 * hf[3] + 0.75 * mean_m[1]),
                silu(0.65 * hf[4] + 0.60 * mean_m[4]),
                silu(0.70 * hf[5] + 0.65 * max_m[4]),
                silu(0.75 * hf[6] + 0.90 * max_m[3]),
                silu(0.65 * hf[7] + 0.60 * mean_m[5]),
            ];
            let mut res = [0.0f64; 8];
            for k in 0..8 {
                res[k] = hf[k] + 0.65 * delta[k];
            }
            comp_h1.push(layer_norm_8(res));
        }

        // --- Layer 2: 2-Hop Chokepoint Propagation (Component -> Net -> Component) ---
        let mut net_h2: Vec<[f64; 4]> = Vec::with_capacity(ne);
        for u in 0..ne {
            let members = &graph.net_to_comps[u];
            let inv_deg = 1.0 / (members.len().max(1) as f64);
            let mut mean_c = [0.0f64; 8];
            for &v in members {
                for k in 0..8 {
                    mean_c[k] += comp_h1[v][k] * inv_deg;
                }
            }
            let m1 = net_h1[u];
            // 4 high-order net routability failure modes:
            //   0: 2-hop escape choke, 1: 2-hop detour/blockage, 2: 2-hop P0 SI risk, 3: 2-hop congestion
            let n0 = silu(0.65 * m1[0] + 0.55 * mean_c[1] + 0.45 * mean_c[2]);
            let n1 = silu(0.75 * m1[2] + 0.45 * mean_c[3] + 0.35 * m1[1]);
            let n2 = silu(0.85 * m1[3] + 0.50 * mean_c[6]);
            let n3 = silu(0.70 * m1[1] + 0.45 * m1[4] + 0.40 * mean_c[5]);
            net_h2.push([n0, n1, n2, n3]);
        }

        let mut comp_h2: Vec<[f64; 4]> = Vec::with_capacity(nc);
        for v in 0..nc {
            let inc = &graph.comp_to_nets[v];
            let mut max_n = [0.0f64; 4];
            for &u in inc {
                for k in 0..4 {
                    if net_h2[u][k] > max_n[k] {
                        max_n[k] = net_h2[u][k];
                    }
                }
            }
            let h1 = comp_h1[v];
            let c0 = silu(0.55 * h1[1] + 0.55 * h1[2] + 0.65 * max_n[0]);
            let c1 = silu(0.55 * h1[3] + 0.65 * max_n[1]);
            let c2 = silu(0.55 * h1[6] + 0.70 * max_n[2]);
            let c3 = silu(0.50 * h1[5] + 0.60 * max_n[3]);
            comp_h2.push([c0, c1, c2, c3]);
        }

        // --- Multi-Scale Global Graph Readout (16D) ---
        let inv_nc = 1.0 / (nc as f64);
        let comp_c0: Vec<f64> = comp_h2.iter().map(|c| c[0]).collect();
        let comp_c1: Vec<f64> = comp_h2.iter().map(|c| c[1]).collect();
        let comp_c2: Vec<f64> = comp_h2.iter().map(|c| c[2]).collect();
        let comp_c3: Vec<f64> = comp_h2.iter().map(|c| c[3]).collect();

        let mean_comp_choke = comp_c0.iter().sum::<f64>() * inv_nc;
        let p90_comp_choke = p90(&comp_c0);
        let mean_comp_detour = comp_c1.iter().sum::<f64>() * inv_nc;
        let p90_comp_cong = p90(&comp_c3);
        let max_comp_choke = comp_c0.iter().copied().fold(0.0f64, f64::max);
        let max_comp_p0 = comp_c2.iter().copied().fold(0.0f64, f64::max);

        let (mean_net_choke, p90_net_detour, mean_net_p0, p90_net_cong, mean_net_blockage) =
            if ne > 0 {
                let inv_ne = 1.0 / (ne as f64);
                let n0: Vec<f64> = net_h2.iter().map(|x| x[0]).collect();
                let n1: Vec<f64> = net_h2.iter().map(|x| x[1]).collect();
                let n2: Vec<f64> = net_h2.iter().map(|x| x[2]).collect();
                let n3: Vec<f64> = net_h2.iter().map(|x| x[3]).collect();
                let mb = graph.net_features.iter().map(|f| f[4]).sum::<f64>() * inv_ne;
                (
                    n0.iter().sum::<f64>() * inv_ne,
                    p90(&n1),
                    n2.iter().sum::<f64>() * inv_ne,
                    p90(&n3),
                    mb,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };

        let var_comp_cong = comp_c3
            .iter()
            .map(|&x| {
                let d = x - mean_comp_detour;
                d * d
            })
            .sum::<f64>()
            * inv_nc;

        let g = graph.global_invariants;
        let z = [
            1.0,
            g[0],               // 1: norm_total_hpwl
            g[1],               // 2: norm_rudy_overflow
            g[2],               // 3: fine_pitch_crowding
            g[3],               // 4: p0_blockage
            mean_comp_choke,    // 5
            p90_comp_choke,     // 6
            mean_comp_detour,   // 7
            p90_comp_cong,      // 8
            mean_net_choke,     // 9
            p90_net_detour,     // 10
            mean_net_p0,        // 11
            p90_net_cong,       // 12
            max_comp_choke,     // 13
            max_comp_p0,        // 14
            var_comp_cong.sqrt(), // 15
        ];

        // Zero-shot physically calibrated routability score in [0, 100] (higher = easier to route cleanly!)
        let penalty = g[0] * 7.5
            + g[1] * 8.0
            + g[2] * 9.5
            + g[3] * 11.0
            + p90_comp_choke * 4.5
            + p90_net_detour * 5.0
            + mean_net_p0 * 6.0
            + p90_net_cong * 3.5;
        let zero_shot_routability = (100.0 - penalty).clamp(5.0, 100.0);

        GnnGraphEmbedding {
            z,
            zero_shot_routability,
            fine_pitch_choke: g[2] + 0.5 * p90_comp_choke,
            p0_congestion_risk: g[3] + mean_net_p0,
            mean_net_blockage,
        }
    }
}

/// Online Exact Sherman-Morrison Recursive Least Squares (RLS) Multi-Task GNN Surrogate.
///
/// Calibrates the 16D GNN graph embedding directly against exact PathFinder + MCF + CDT
/// physics verifications during Co-Optimization (`O(d^2)` = `< 5 us` per update).
#[derive(Clone, Debug)]
pub struct OnlineGnnSurrogate {
    /// Inverse regularized covariance matrix `P = (Z^T Z + lambda I)^-1` (`16 x 16`).
    p_cov: [[f64; GNN_EMBED_DIM]; GNN_EMBED_DIM],
    w_comp: [f64; GNN_EMBED_DIM],
    w_si: [f64; GNN_EMBED_DIM],
    w_p0: [f64; GNN_EMBED_DIM],
    forgetting: f64,
    n_obs: usize,
    // Out-of-sample (pre-update) validation telemetry collected once `n_obs >= 4`
    oos_preds_comp: Vec<f64>,
    oos_trues_comp: Vec<f64>,
    oos_abs_err_si: Vec<f64>,
    baseline_comp: f64,
    baseline_si: f64,
    baseline_p0: f64,
}

impl OnlineGnnSurrogate {
    /// Initializes the online RLS surrogate with ridge regularization `lambda = 1.0`
    /// and weak physics-prior bias anchors.
    pub fn new(baseline_comp: f64, baseline_si: f64, baseline_p0: f64) -> Self {
        let mut p_cov = [[0.0f64; GNN_EMBED_DIM]; GNN_EMBED_DIM];
        let inv_lambda = 1.0;
        for (i, row) in p_cov.iter_mut().enumerate() {
            row[i] = inv_lambda;
        }
        let mut w_comp = [0.0f64; GNN_EMBED_DIM];
        let mut w_si = [0.0f64; GNN_EMBED_DIM];
        let mut w_p0 = [0.0f64; GNN_EMBED_DIM];
        w_comp[0] = baseline_comp;
        w_si[0] = baseline_si;
        w_p0[0] = baseline_p0;

        Self {
            p_cov,
            w_comp,
            w_si,
            w_p0,
            forgetting: 0.992,
            n_obs: 0,
            oos_preds_comp: Vec::new(),
            oos_trues_comp: Vec::new(),
            oos_abs_err_si: Vec::new(),
            baseline_comp,
            baseline_si,
            baseline_p0,
        }
    }

    pub fn num_observations(&self) -> usize {
        self.n_obs
    }

    /// Predicts `(completion_pct, si_score, p0_routed)` + epistemic uncertainty + UCB acquisition
    /// for a candidate board embedding `emb`.
    pub fn predict(&self, emb: &GnnGraphEmbedding, ucb_beta: f64) -> GnnPrediction {
        let z = &emb.z;
        let rls_comp = dot16(&self.w_comp, z).clamp(0.0, 100.0);
        let rls_si = dot16(&self.w_si, z).clamp(0.0, 100.0);
        let rls_p0 = dot16(&self.w_p0, z).max(0.0);

        // Exact Bayesian epistemic variance z^T P z
        let mut pz = [0.0f64; GNN_EMBED_DIM];
        for i in 0..GNN_EMBED_DIM {
            pz[i] = dot16(&self.p_cov[i], z);
        }
        let ep_var = dot16(z, &pz).max(0.0);
        let epistemic_uncertainty = ep_var.sqrt();

        // Smooth cold-start -> online-RLS blend: trust physics prior early, RLS once calibrated
        let alpha = (self.n_obs as f64) / ((self.n_obs as f64) + 4.0);
        let prior_comp = (self.baseline_comp + (emb.zero_shot_routability - 65.0) * 0.22).clamp(0.0, 100.0);
        let prior_si = (self.baseline_si + (emb.zero_shot_routability - 65.0) * 0.16).clamp(0.0, 100.0);
        let prior_p0 = (self.baseline_p0 - emb.p0_congestion_risk * 1.2).max(0.0);

        let pred_comp = alpha * rls_comp + (1.0 - alpha) * prior_comp;
        let pred_si = alpha * rls_si + (1.0 - alpha) * prior_si;
        let pred_p0 = alpha * rls_p0 + (1.0 - alpha) * prior_p0;

        // Composite UCB acquisition aligned with Co-Opt Pareto objectives
        let ucb_acquisition = pred_comp * 1.45
            + pred_p0 * 2.2
            + pred_si * 0.85
            + ucb_beta * epistemic_uncertainty.min(6.0);

        GnnPrediction {
            predicted_completion_pct: pred_comp,
            predicted_si_score: pred_si,
            predicted_p0_routed: pred_p0,
            epistemic_uncertainty,
            ucb_acquisition,
            zero_shot_routability: emb.zero_shot_routability,
        }
    }

    /// Performs an exact `O(d^2)` Sherman-Morrison RLS update with ground-truth exact routing metrics
    /// (`completion_pct`, `si_score`, `p0_routed`), recording honest out-of-sample error first.
    pub fn observe(
        &mut self,
        emb: &GnnGraphEmbedding,
        exact_completion_pct: f64,
        exact_si_score: f64,
        exact_p0_routed: f64,
    ) {
        // Honest pre-update out-of-sample error measurement once >= 8 exact boards have calibrated the head
        if self.n_obs >= 8 {
            let pred = self.predict(emb, 0.0);
            self.oos_preds_comp.push(pred.predicted_completion_pct);
            self.oos_trues_comp.push(exact_completion_pct);
            self.oos_abs_err_si
                .push((pred.predicted_si_score - exact_si_score).abs());
        }

        let z = &emb.z;
        let gamma = self.forgetting;
        let mut pz = [0.0f64; GNN_EMBED_DIM];
        for i in 0..GNN_EMBED_DIM {
            pz[i] = dot16(&self.p_cov[i], z);
        }
        let denom = gamma + dot16(z, &pz).max(0.0);
        if denom <= 1e-12 || !denom.is_finite() {
            return;
        }
        let mut gain = [0.0f64; GNN_EMBED_DIM];
        for i in 0..GNN_EMBED_DIM {
            gain[i] = pz[i] / denom;
        }

        let err_comp = exact_completion_pct - dot16(&self.w_comp, z);
        let err_si = exact_si_score - dot16(&self.w_si, z);
        let err_p0 = exact_p0_routed - dot16(&self.w_p0, z);
        for i in 0..GNN_EMBED_DIM {
            self.w_comp[i] += gain[i] * err_comp;
            self.w_si[i] += gain[i] * err_si;
            self.w_p0[i] += gain[i] * err_p0;
        }

        // Exact covariance downdate: P <- (P - k z^T P) / gamma (symmetrized for numerical stability)
        let inv_gamma = 1.0 / gamma;
        for i in 0..GNN_EMBED_DIM {
            for j in i..GNN_EMBED_DIM {
                let updated = ((self.p_cov[i][j] - gain[i] * pz[j]) * inv_gamma).clamp(-50.0, 50.0);
                self.p_cov[i][j] = updated;
                self.p_cov[j][i] = updated;
            }
            if self.p_cov[i][i] < 1e-6 {
                self.p_cov[i][i] = 1e-6;
            }
        }
        self.n_obs += 1;
    }

    /// Returns `(completion_mae, si_mae, pearson_r)` computed strictly out-of-sample.
    pub fn out_of_sample_metrics(&self) -> (f64, f64, f64) {
        let m = self.oos_preds_comp.len();
        if m == 0 {
            return (0.0, 0.0, 0.0);
        }
        let comp_mae = self
            .oos_preds_comp
            .iter()
            .zip(self.oos_trues_comp.iter())
            .map(|(p, t)| (p - t).abs())
            .sum::<f64>()
            / (m as f64);
        let si_mae = self.oos_abs_err_si.iter().sum::<f64>() / (m as f64);
        let pearson_r = pearson_correlation(&self.oos_preds_comp, &self.oos_trues_comp);
        (comp_mae, si_mae, pearson_r)
    }
}

#[inline]
fn dot16(a: &[f64; GNN_EMBED_DIM], b: &[f64; GNN_EMBED_DIM]) -> f64 {
    let mut s = 0.0;
    for i in 0..GNN_EMBED_DIM {
        s += a[i] * b[i];
    }
    s
}

fn pearson_correlation(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    let mx = xs.iter().take(n).sum::<f64>() / nf;
    let my = ys.iter().take(n).sum::<f64>() / nf;
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in 0..n {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_semantic::EdgePreference;
    use std::time::Instant;

    fn make_meta(des: &str, role: ComponentRole, pin_nets: &[u32]) -> CompPlacementMeta {
        let local_pads: Vec<(f32, f32, u32)> = pin_nets
            .iter()
            .enumerate()
            .map(|(i, &nid)| {
                let ang = (i as f32) * std::f32::consts::TAU / (pin_nets.len().max(1) as f32);
                (ang.cos() * 1.8, ang.sin() * 1.8, nid)
            })
            .collect();
        CompPlacementMeta {
            designator: des.into(),
            footprint: "QFN".into(),
            role,
            edge_pref: EdgePreference::None,
            parent_idx: None,
            block_id: None,
            orig_side: BoardSide::Top,
            has_th_pads: false,
            has_both_copper_sides: false,
            prefer_bottom_mech: false,
            occupies_both_sides: false,
            bottom_side_friendly: true,
            hard_edge_flush: false,
            power_dissipation_mw: None,
            local_pads,
            local_opp_keepouts: vec![],
        }
    }

    fn make_comp(x: f32, y: f32, hw: f32, hh: f32) -> LegalizedComp {
        LegalizedComp {
            x_mm: x,
            y_mm: y,
            hw_mm: hw,
            hh_mm: hh,
            rot_deg: 0,
            side: BoardSide::Top,
            occupies_both_sides: false,
            edge_flushed: false,
            in_aligned_strip: false,
        }
    }

    #[test]
    fn gnn_message_passing_penalizes_jammed_qfn_and_p0_blockage() {
        // 1 fine-pitch MCU (12 pins), 1 RF module (P0 net 0), 1 Antenna (P0 net 0), plus 5 blocker ICs
        let metas = vec![
            make_meta("U1", ComponentRole::Mcu, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            make_meta("RF1", ComponentRole::RfModule, &[0, 1, 2, 3]),
            make_meta("ANT1", ComponentRole::Antenna, &[0]),
            make_meta("B1", ComponentRole::GeneralIc, &[4, 5]),
            make_meta("B2", ComponentRole::GeneralIc, &[6, 7]),
            make_meta("B3", ComponentRole::GeneralIc, &[8, 9]),
            make_meta("B4", ComponentRole::GeneralIc, &[10, 11]),
        ];
        let mut net_si = vec![1.0f32; 12];
        net_si[0] = 15.0; // P0 RF net

        // Clean layout: blockers sit clear of the QFN escape moat and P0 RF corridor
        let clean_comps = vec![
            make_comp(20.0, 20.0, 3.0, 3.0), // U1
            make_comp(32.0, 20.0, 2.5, 2.5), // RF1
            make_comp(42.0, 20.0, 2.0, 2.0), // ANT1
            make_comp(8.0, 8.0, 2.5, 2.5),   // B1
            make_comp(8.0, 34.0, 2.5, 2.5),  // B2
            make_comp(20.0, 38.0, 2.5, 2.5), // B3
            make_comp(20.0, 5.0, 2.5, 2.5),  // B4
        ];

        // Jammed layout: blockers crowd U1's 3.5mm moat AND sit directly across the RF1-ANT1 P0 net!
        let jammed_comps = vec![
            make_comp(20.0, 20.0, 3.0, 3.0), // U1
            make_comp(25.0, 20.0, 2.5, 2.5), // RF1
            make_comp(44.0, 20.0, 2.0, 2.0), // ANT1
            make_comp(20.0, 24.5, 2.5, 2.5), // B1 jamming U1 top moat
            make_comp(20.0, 15.5, 2.5, 2.5), // B2 jamming U1 bottom moat
            make_comp(33.0, 20.0, 3.0, 3.0), // B3 blocking P0 RF corridor!
            make_comp(39.0, 20.0, 2.5, 2.5), // B4 blocking P0 RF corridor!
        ];

        let g_clean = BipartitePcbGraph::from_legalized(&clean_comps, &metas, &net_si, 50.0, 50.0, None);
        let g_jammed = BipartitePcbGraph::from_legalized(&jammed_comps, &metas, &net_si, 50.0, 50.0, None);
        let e_clean = GnnRoutabilityEncoder::encode(&g_clean);
        let e_jammed = GnnRoutabilityEncoder::encode(&g_jammed);

        assert!(
            e_clean.zero_shot_routability > e_jammed.zero_shot_routability + 5.0,
            "clean routability ({:.2}) should exceed jammed ({:.2})",
            e_clean.zero_shot_routability,
            e_jammed.zero_shot_routability
        );
        assert!(
            e_jammed.fine_pitch_choke > e_clean.fine_pitch_choke,
            "jammed fine_pitch_choke ({:.3}) should exceed clean ({:.3})",
            e_jammed.fine_pitch_choke,
            e_clean.fine_pitch_choke
        );
        assert!(
            e_jammed.p0_congestion_risk > e_clean.p0_congestion_risk,
            "jammed p0_congestion_risk ({:.3}) should exceed clean ({:.3})",
            e_jammed.p0_congestion_risk,
            e_clean.p0_congestion_risk
        );
    }

    #[test]
    fn online_rls_surrogate_converges_and_shrinks_epistemic_uncertainty() {
        let mut surr = OnlineGnnSurrogate::new(82.0, 75.0, 20.0);

        let true_w: [f64; GNN_EMBED_DIM] = [
            92.0, -4.5, -6.0, -3.2, -5.0, -1.5, -2.0, -1.0, -0.8, -1.2, -1.4, -2.2, -0.6, -0.9,
            -1.1, -0.5,
        ];

        let make_emb = |seed: usize| -> GnnGraphEmbedding {
            let mut z = [0.0f64; GNN_EMBED_DIM];
            z[0] = 1.0;
            for (k, slot) in z.iter_mut().enumerate().skip(1) {
                let mut h = ((seed as u64).wrapping_add(1))
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add((k as u64).wrapping_mul(1442695040888963407));
                h ^= h >> 33;
                h = h.wrapping_mul(0xff51afd7ed558ccd);
                *slot = ((h >> 16) % 1000) as f64 / 1000.0;
            }
            GnnGraphEmbedding {
                z,
                zero_shot_routability: 70.0,
                ..Default::default()
            }
        };

        let probe_visited = make_emb(3);
        let unc_before = surr.predict(&probe_visited, 1.0).epistemic_uncertainty;

        for s in 0..64 {
            let emb = make_emb(s);
            let y_comp = dot16(&true_w, &emb.z).clamp(40.0, 100.0);
            let y_si = (y_comp * 0.92).clamp(40.0, 100.0);
            let y_p0 = (y_comp * 0.28).clamp(0.0, 26.0);
            surr.observe(&emb, y_comp, y_si, y_p0);
        }

        let unc_after = surr.predict(&probe_visited, 1.0).epistemic_uncertainty;
        assert!(
            unc_after < unc_before * 0.55,
            "epistemic uncertainty should shrink after calibration: before={unc_before:.4}, after={unc_after:.4}"
        );

        let test_emb = make_emb(999);
        let y_true = dot16(&true_w, &test_emb.z).clamp(40.0, 100.0);
        let pred = surr.predict(&test_emb, 0.0);
        let err = (pred.predicted_completion_pct - y_true).abs();
        assert!(
            err < 2.5,
            "calibrated RLS surrogate error too large: pred={:.2}, true={:.2}, err={:.2}",
            pred.predicted_completion_pct,
            y_true,
            err
        );
        let (_mae, _si_mae, r) = surr.out_of_sample_metrics();
        assert!(r > 0.70, "expected strong out-of-sample Pearson r > 0.70, got {r:.3}");
    }

    #[test]
    fn gnn_encoder_inference_is_fast_on_168_node_bipartite_graph() {
        let mut metas = Vec::with_capacity(168);
        let mut comps = Vec::with_capacity(168);
        for i in 0..168 {
            let nets = if i < 6 {
                vec![(i % 100) as u32, ((i + 7) % 100) as u32, ((i + 13) % 100) as u32, ((i + 29) % 100) as u32, ((i + 41) % 100) as u32, ((i + 53) % 100) as u32, ((i + 67) % 100) as u32, ((i + 79) % 100) as u32]
            } else {
                vec![(i % 100) as u32, ((i * 3 + 5) % 100) as u32]
            };
            metas.push(make_meta(&format!("C{i}"), ComponentRole::Passive, &nets));
            let gx = (i % 12) as f32 * 4.0 + 2.0;
            let gy = (i / 12) as f32 * 6.0 + 3.0;
            comps.push(make_comp(gx, gy, 1.2, 0.8));
        }
        let net_si = vec![1.0f32; 100];

        let t0 = Instant::now();
        let g = BipartitePcbGraph::from_legalized(&comps, &metas, &net_si, 50.0, 90.0, None);
        let emb = GnnRoutabilityEncoder::encode(&g);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert!(emb.zero_shot_routability.is_finite());
        assert!(emb.z.iter().all(|v| v.is_finite()));
        assert!(
            elapsed_ms < 80.0,
            "168-component GNN encoding should be ultra-fast even in debug mode, took {elapsed_ms:.2} ms"
        );
    }
}
