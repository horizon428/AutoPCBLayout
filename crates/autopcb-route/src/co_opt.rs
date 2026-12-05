//! Closed-Loop Bidirectional SI-Guided Place↔Route Co-Optimization Engine (`co_opt.rs`).
//!
//! Executes multi-round closed-loop optimization:
//! 1. **Perturb (Layout + Trace Push-and-Shove)**:
//!    - Cascaded Component Push-and-Shove (depth ≤ 3) quantized to `0.20 mm` grid
//!    - Corridor-opening perpendicular shoves for unrouted / choked signal lanes
//!    - Optimal 90°/180°/270° component spin (with neighbor shove clearance)
//!    - PathFinder + Topological Trace Push-and-Shove + 45° Neatness Glossing
//! 2. **Measure Whole-Board SI Gradient Direction (`< 1 ms`)**:
//!    - Evaluates `BoardSiMetrics` (`si_energy`, `si_score`, bends, crosstalk, via inductance,
//!      priority-weighted completion & detour).
//! 3. **Bidirectional Forward / Reverse Update**:
//!    - `ΔE < 0` (SI improved): Commit board + **Forward+** momentum continuation along winning vectors.
//!    - `ΔE >= 0` (SI worsened): Roll back board + **Reverse/Ortho** direction inversion (`-v` / `±90°`)
//!      so subsequent rounds pivot cleanly instead of oscillating or stalling!

use crate::router::{route_board_in_place, RouteConfig, RouteReport};
use crate::si_model::{eval_subset_si_hpwl, evaluate_board_si, BoardSiMetrics};
use autopcb_geom::{MicroDeg, Nm, Point2};
use autopcb_ir::{BoardSide, CanonicalBoard, ComponentId, KeepoutKind, NetId};
use autopcb_place::geometry::BoardPolygon;
use autopcb_semantic::{component_body_bbox, ComponentRole, EdgePreference, SemanticAnalysis};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Configuration for closed-loop Bidirectional SI Place↔Route Co-Optimization.
#[derive(Copy, Clone, Debug)]
pub struct CoOptConfig {
    pub max_rounds: u32,
    /// Consecutive rejected rounds before early-stopping convergence (after exhausting escape hops).
    pub patience: u32,
    pub detour_threshold: f64,
    pub max_nudges_per_round: usize,
    pub edge_margin_mm: f32,
    pub gap_mm: f32,
}

impl Default for CoOptConfig {
    fn default() -> Self {
        Self {
            max_rounds: 1000,
            patience: 36,
            detour_threshold: 1.28,
            max_nudges_per_round: 28,
            edge_margin_mm: 0.55,
            gap_mm: 0.35,
        }
    }
}

/// Per-round closed-loop telemetry showing SI direction, Forward/Reverse actions, and shove/gloss counts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoOptRoundLog {
    pub round: u32,
    #[serde(default)]
    pub direction_action: String,
    pub components_spun: usize,
    pub components_nudged: usize,
    #[serde(default)]
    pub components_shoved: usize,
    #[serde(default)]
    pub traces_shoved: usize,
    #[serde(default)]
    pub traces_glossed: usize,
    #[serde(default)]
    pub bends_removed: usize,
    pub completion_pct: f64,
    pub conflict_cells: usize,
    pub total_wire_length_mm: f64,
    pub total_vias: usize,
    #[serde(default)]
    pub total_bends: usize,
    #[serde(default)]
    pub crosstalk_energy: f64,
    #[serde(default)]
    pub si_score: f64,
    #[serde(default)]
    pub si_energy: f64,
    #[serde(default)]
    pub delta_si_energy: f64,
    pub accepted: bool,
}

/// Combined Place↔Route Closed-Loop Co-Optimization summary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoOptReport {
    pub initial_completion_pct: f64,
    pub final_completion_pct: f64,
    pub initial_wire_length_mm: f64,
    pub final_wire_length_mm: f64,
    pub initial_vias: usize,
    pub final_vias: usize,
    #[serde(default)]
    pub initial_si_score: f64,
    #[serde(default)]
    pub final_si_score: f64,
    #[serde(default)]
    pub initial_si_energy: f64,
    #[serde(default)]
    pub final_si_energy: f64,
    pub total_components_spun: usize,
    pub total_components_nudged: usize,
    #[serde(default)]
    pub total_components_shoved: usize,
    #[serde(default)]
    pub total_traces_shoved: usize,
    #[serde(default)]
    pub total_traces_glossed: usize,
    #[serde(default)]
    pub total_bends_removed: usize,
    pub rounds: Vec<CoOptRoundLog>,
    #[serde(default)]
    pub final_si: BoardSiMetrics,
    pub final_route: RouteReport,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SearchMode {
    Forward,
    ReverseOrtho,
    CorridorShove,
    EscapeShake,
}

/// Runs closed-loop Bidirectional SI-Guided Place↔Route Co-Optimization on a placed `CanonicalBoard`.
pub fn co_optimize_place_and_route(
    input_board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    route_cfg: RouteConfig,
    co_cfg: CoOptConfig,
) -> Option<(CanonicalBoard, CoOptReport)> {
    let poly = BoardPolygon::from_board(input_board)?;
    let board_bbox = input_board.board_bbox()?;
    let board_origin = board_bbox.min;

    // Quality-first exploratory rounds: 14 PathFinder iterations + 28k A* expansions + full PNS & Glossing
    // so closed-loop SI gradients reflect true routability and converge to superior physical layouts!
    let inner_route_cfg = RouteConfig {
        max_pathfinder_iters: route_cfg.max_pathfinder_iters.min(14),
        max_astar_expansions: 28_000,
        add_gnd_pour_and_stitching: false,
        enable_shove_and_gloss: true,
        legalize_copper_drc: false,
        ..route_cfg
    };

    // Round 0: Baseline routing + SI evaluation
    let mut best_board = input_board.clone();
    let (mut best_report, mut best_metrics) =
        route_board_in_place(&mut best_board, semantics, inner_route_cfg)?;
    let mut best_si = evaluate_board_si(&best_board, semantics, &best_report, &best_metrics);

    let initial_completion_pct = best_report.completion_pct;
    let initial_wire_length_mm = best_report.total_wire_length_mm;
    let initial_vias = best_report.total_vias;
    let initial_si_score = best_si.si_score;
    let initial_si_energy = best_si.si_energy;

    let mut rounds = vec![CoOptRoundLog {
        round: 0,
        direction_action: "Baseline".into(),
        components_spun: 0,
        components_nudged: 0,
        components_shoved: 0,
        traces_shoved: best_report.traces_shoved,
        traces_glossed: best_report.traces_glossed,
        bends_removed: best_report.bends_removed,
        completion_pct: best_report.completion_pct,
        conflict_cells: best_report.conflict_cells,
        total_wire_length_mm: best_report.total_wire_length_mm,
        total_vias: best_report.total_vias,
        total_bends: best_si.total_bends,
        crosstalk_energy: best_si.crosstalk_energy,
        si_score: best_si.si_score,
        si_energy: best_si.si_energy,
        delta_si_energy: 0.0,
        accepted: true,
    }];

    let mut total_spun = 0usize;
    let mut total_nudged = 0usize;
    let mut total_shoved = 0usize;

    // Per-component momentum history: (last_dx_mm, last_dy_mm, last_drot_deg)
    let mut momentum: HashMap<ComponentId, (f32, f32, i32)> = HashMap::new();
    let mut last_round_moves: Vec<(ComponentId, f32, f32, i32)> = Vec::new();
    let mut mode = SearchMode::Forward;
    let mut consecutive_rejects = 0u32;
    // Multi-hop Basin-Hopping state: `working_board` can chain up to 3 lateral moves to escape
    // local minima (e.g., move blocker A -> shift B -> open corridor), while `best_board`
    // strictly preserves the global Pareto-optimal Hall-of-Fame layout!
    let mut working_board = best_board.clone();
    let mut working_metrics = best_metrics.clone();
    let mut chain_depth = 0u32;

    let co_start = std::time::Instant::now();
    for round in 1..=co_cfg.max_rounds {
        let trouble_names: HashSet<String> = working_metrics
            .iter()
            .filter(|m| {
                m.routed_connections < m.total_connections
                    || m.conflicted
                    || m.detour_ratio > co_cfg.detour_threshold
                    || m.via_count >= 2
            })
            .map(|m| m.net_name.clone())
            .collect();

        let unrouted_names: HashSet<String> = working_metrics
            .iter()
            .filter(|m| m.routed_connections < m.total_connections || m.conflicted)
            .map(|m| m.net_name.clone())
            .collect();

        if trouble_names.is_empty() && best_si.si_score >= 97.0 {
            break;
        }

        let mut cand_board = working_board.clone();
        cand_board.tracks.clear();
        cand_board.vias.clear();

        let action_label = match mode {
            SearchMode::Forward => "Forward+正向推进",
            SearchMode::ReverseOrtho => "Reverse/Ortho反向纠偏",
            SearchMode::CorridorShove => "CorridorShove通道推挤",
            SearchMode::EscapeShake => "BasinHop跳出局部极值",
        };

        let (spun, nudged, shoved, round_moves) = apply_bidirectional_shove_adjustments(
            &mut cand_board,
            semantics,
            &poly,
            board_origin,
            &trouble_names,
            &unrouted_names,
            &momentum,
            &last_round_moves,
            mode,
            co_cfg,
            round,
            consecutive_rejects,
        );

        if spun == 0 && nudged == 0 && shoved == 0 {
            // Switch mode once before giving up
            if mode != SearchMode::CorridorShove && !unrouted_names.is_empty() {
                mode = SearchMode::CorridorShove;
                continue;
            }
            break;
        }

        let Some((cand_report, cand_metrics)) =
            route_board_in_place(&mut cand_board, semantics, inner_route_cfg)
        else {
            break;
        };
        let cand_si = evaluate_board_si(&cand_board, semantics, &cand_report, &cand_metrics);

        let best_p0_routed = best_report
            .priority_tier_stats
            .first()
            .map(|t| t.routed_connections)
            .unwrap_or(0);
        let cand_p0_routed = cand_report
            .priority_tier_stats
            .first()
            .map(|t| t.routed_connections)
            .unwrap_or(0);
        let delta_e = cand_si.si_energy - best_si.si_energy;
        let delta_si = cand_si.si_score - best_si.si_score;
        let conflict_ok = cand_report.conflict_cells <= best_report.conflict_cells;
        let p0_ok = cand_p0_routed >= best_p0_routed;

        // Pareto-dominant global acceptance hierarchy:
        // 1. Strict conflict reduction (preserving P0)
        // 2. Strict P0 critical net routing breakthrough
        // 3. Strict whole-board routed-connection breakthrough without SI degradation
        // 4. Higher SI score or lower SI energy at equal-or-better completion & P0
        let conflict_improved = cand_report.conflict_cells < best_report.conflict_cells && p0_ok;
        let p0_breakthrough = conflict_ok
            && cand_p0_routed > best_p0_routed
            && cand_report.completion_pct + 0.4 >= best_report.completion_pct;
        let comp_breakthrough = conflict_ok
            && p0_ok
            && cand_report.routed_connections > best_report.routed_connections
            && delta_si >= -0.15;
        let quality_improved = conflict_ok
            && p0_ok
            && cand_report.routed_connections >= best_report.routed_connections
            && (delta_si > 0.08 || (delta_e < -1.0 && delta_si >= -0.05));
        let accepted = conflict_improved || p0_breakthrough || comp_breakthrough || quality_improved;

        rounds.push(CoOptRoundLog {
            round,
            direction_action: action_label.into(),
            components_spun: spun,
            components_nudged: nudged,
            components_shoved: shoved,
            traces_shoved: cand_report.traces_shoved,
            traces_glossed: cand_report.traces_glossed,
            bends_removed: cand_report.bends_removed,
            completion_pct: cand_report.completion_pct,
            conflict_cells: cand_report.conflict_cells,
            total_wire_length_mm: cand_report.total_wire_length_mm,
            total_vias: cand_report.total_vias,
            total_bends: cand_si.total_bends,
            crosstalk_energy: cand_si.crosstalk_energy,
            si_score: cand_si.si_score,
            si_energy: cand_si.si_energy,
            delta_si_energy: delta_e,
            accepted,
        });

        let mut status_tag = if accepted { "ACCEPT" } else { "reject" };

        last_round_moves = round_moves;

        if accepted {
            // Global improvement: commit Hall-of-Fame `best_board` + sync `working_board`!
            best_board = cand_board.clone();
            best_report = cand_report;
            best_metrics = cand_metrics.clone();
            best_si = cand_si;
            working_board = cand_board;
            working_metrics = cand_metrics;
            chain_depth = 0;
            total_spun += spun;
            total_nudged += nudged;
            total_shoved += shoved;
            consecutive_rejects = 0;

            for &(cid, dx, dy, drot) in &last_round_moves {
                momentum.insert(cid, (dx, dy, drot));
            }
            // Alternate Forward momentum with CorridorShove if unrouted connections remain
            mode = if !unrouted_names.is_empty() && round % 2 == 1 {
                SearchMode::CorridorShove
            } else {
                SearchMode::Forward
            };
        } else {
            consecutive_rejects += 1;
            // Multi-hop Basin-Hopping: when stuck on a local plateau, allow up to 3 lateral
            // zero-conflict exploratory hops on `working_board` so cooperative multi-step moves
            // can unlock blocked corridors, then snap back to `best_board`!
            let can_chain_hop = consecutive_rejects >= 3
                && chain_depth < 3
                && cand_report.conflict_cells == 0
                && cand_report.completion_pct + 1.8 >= best_report.completion_pct;
            if can_chain_hop {
                working_board = cand_board;
                working_metrics = cand_metrics;
                chain_depth += 1;
                status_tag = "hop->";
            } else {
                working_board = best_board.clone();
                working_metrics = best_metrics.clone();
                chain_depth = 0;
            }

            if consecutive_rejects >= 4 && consecutive_rejects.is_multiple_of(3) {
                mode = SearchMode::EscapeShake;
            } else {
                mode = match mode {
                    SearchMode::Forward => SearchMode::ReverseOrtho,
                    SearchMode::ReverseOrtho => {
                        if !unrouted_names.is_empty() {
                            SearchMode::CorridorShove
                        } else {
                            SearchMode::Forward
                        }
                    }
                    SearchMode::CorridorShove => SearchMode::ReverseOrtho,
                    SearchMode::EscapeShake => SearchMode::CorridorShove,
                };
            }
        }

        eprintln!(
            "  [co-opt R{:03}/{}] {:<16} comp={:5.1}%({:3}) conf={} wire={:6.1}mm vias={:3} SI={:5.2}({:+5.2}) E={:7.1} {:<6} | {:.1}s",
            round,
            co_cfg.max_rounds,
            action_label,
            rounds.last().unwrap().completion_pct,
            if accepted { best_report.routed_connections } else { (rounds.last().unwrap().completion_pct / 100.0 * best_report.total_connections as f64).round() as usize },
            rounds.last().unwrap().conflict_cells,
            rounds.last().unwrap().total_wire_length_mm,
            rounds.last().unwrap().total_vias,
            rounds.last().unwrap().si_score,
            delta_si,
            rounds.last().unwrap().si_energy,
            status_tag,
            co_start.elapsed().as_secs_f64(),
        );

        if consecutive_rejects >= co_cfg.patience.max(1) {
            break;
        }
    }

    // Final full-convergence routing pass with full PathFinder iterations + PNS + Glossing + GND Pour & Stitching!
    if let Some((final_rep, final_metrics)) = route_board_in_place(&mut best_board, semantics, route_cfg) {
        let final_si_eval = evaluate_board_si(&best_board, semantics, &final_rep, &final_metrics);
        best_report = final_rep;
        best_si = final_si_eval;
    }

    let report = CoOptReport {
        initial_completion_pct,
        final_completion_pct: best_report.completion_pct,
        initial_wire_length_mm,
        final_wire_length_mm: best_report.total_wire_length_mm,
        initial_vias,
        final_vias: best_report.total_vias,
        initial_si_score,
        final_si_score: best_si.si_score,
        initial_si_energy,
        final_si_energy: best_si.si_energy,
        total_components_spun: total_spun,
        total_components_nudged: total_nudged,
        total_components_shoved: total_shoved,
        total_traces_shoved: best_report.traces_shoved,
        total_traces_glossed: best_report.traces_glossed,
        total_bends_removed: best_report.bends_removed,
        rounds,
        final_si: best_si,
        final_route: best_report,
    };

    Some((best_board, report))
}

type CompMoveRecord = (ComponentId, f32, f32, i32);

#[allow(clippy::too_many_arguments)]
fn apply_bidirectional_shove_adjustments(
    board: &mut CanonicalBoard,
    semantics: &SemanticAnalysis,
    poly: &BoardPolygon,
    board_origin: Point2,
    trouble_names: &HashSet<String>,
    unrouted_names: &HashSet<String>,
    momentum: &HashMap<ComponentId, (f32, f32, i32)>,
    last_round_moves: &[CompMoveRecord],
    mode: SearchMode,
    cfg: CoOptConfig,
    round: u32,
    consecutive_rejects: u32,
) -> (usize, usize, usize, Vec<CompMoveRecord>) {
    let trouble_nids: HashSet<NetId> = board
        .nets
        .iter()
        .filter(|(_, n)| trouble_names.contains(&n.name))
        .map(|(nid, _)| nid)
        .collect();
    let unrouted_nids: HashSet<NetId> = board
        .nets
        .iter()
        .filter(|(_, n)| unrouted_names.contains(&n.name))
        .map(|(nid, _)| nid)
        .collect();

    let mut spun_cnt = 0usize;
    let mut nudged_cnt = 0usize;
    let mut shoved_neighbors_cnt = 0usize;
    let mut executed_moves: Vec<(ComponentId, f32, f32, i32)> = Vec::new();

    // Strategy 1: Corridor-Opening Perpendicular Component Push-and-Shove for unrouted nets!
    if matches!(mode, SearchMode::CorridorShove | SearchMode::EscapeShake) && !unrouted_nids.is_empty() {
        let mut corridor_targets: Vec<(ComponentId, f32, f32)> = Vec::new();
        let mut seen = HashSet::new();

        for &nid in &unrouted_nids {
            let pads: Vec<Point2> = board
                .pads
                .values()
                .filter(|p| p.net == Some(nid))
                .map(|p| p.position)
                .collect();
            if pads.len() < 2 {
                continue;
            }
            // Compute corridor bbox of this unrouted net
            let mut x0 = f64::MAX;
            let mut x1 = f64::MIN;
            let mut y0 = f64::MAX;
            let mut y1 = f64::MIN;
            for p in &pads {
                let [mx, my] = p.to_mm();
                x0 = x0.min(mx);
                x1 = x1.max(mx);
                y0 = y0.min(my);
                y1 = y1.max(my);
            }
            let cx_corr = (x0 + x1) * 0.5;
            let cy_corr = (y0 + y1) * 0.5;
            let horiz_corr = (x1 - x0) >= (y1 - y0);

            for &cid in &semantics.ordered_ids {
                if seen.contains(&cid) || !is_movable_component(semantics, cid, false) {
                    continue;
                }
                let cs = &semantics.components[&cid];
                if cs.area_mm2 > 14.0 {
                    continue; // Only shove small passives/discretes out of routing highways
                }
                let comp = &board.components[cid];
                let local_bb = component_body_bbox(board, comp);
                let wc = comp.origin + local_bb.center().rotate(comp.rotation);
                let [wx, wy] = wc.to_mm();
                // Component sits inside or on the border of the choked corridor
                if wx >= x0 - 1.2 && wx <= x1 + 1.2 && wy >= y0 - 1.2 && wy <= y1 + 1.2 {
                    // Push perpendicular to the corridor axis, away from corridor centerline!
                    let (px, py) = if horiz_corr {
                        let s = if wy >= cy_corr { 1.0f32 } else { -1.0f32 };
                        (0.0, s * 0.8)
                    } else {
                        let s = if wx >= cx_corr { 1.0f32 } else { -1.0f32 };
                        (s * 0.8, 0.0)
                    };
                    seen.insert(cid);
                    corridor_targets.push((cid, px, py));
                }
            }
        }

        // Rotate corridor targets by round so deep multi-round searches unblock ALL choked regions!
        if !corridor_targets.is_empty() {
            let rot = ((round as usize).wrapping_mul(5) + consecutive_rejects as usize * 3)
                % corridor_targets.len();
            corridor_targets.rotate_left(rot);
        }
        let hpwl_budget = if mode == SearchMode::EscapeShake { 1.45 } else { 0.85 };
        let scale_set: [f32; 3] = if mode == SearchMode::EscapeShake {
            [1.5, 2.25, -1.5]
        } else {
            [1.0, 1.5, -1.0]
        };

        for (cid, px, py) in corridor_targets.into_iter().take(12) {
            // Try pushing perpendicular by 0.8mm..1.8mm (with cascaded neighbor shove!)
            for scale in scale_set {
                let dx = quantize_02(px * scale);
                let dy = quantize_02(py * scale);
                if let Some((shoved_n, delta_hpwl)) = try_shove_transform_with_si_check(
                    board,
                    semantics,
                    poly,
                    board_origin,
                    cid,
                    dx,
                    dy,
                    0,
                    &trouble_nids,
                    cfg,
                    hpwl_budget, // allow small local HPWL trade-off to open a blocked routing highway!
                ) {
                    let _ = delta_hpwl;
                    nudged_cnt += 1;
                    shoved_neighbors_cnt += shoved_n;
                    executed_moves.push((cid, dx, dy, 0));
                    break;
                }
            }
        }
    }

    // Strategy 2: Reverse / Orthogonal Direction Flip on components whose last move worsened SI!
    if mode == SearchMode::ReverseOrtho && !last_round_moves.is_empty() {
        for &(cid, ldx, ldy, ldrot) in last_round_moves.iter().take(cfg.max_nudges_per_round) {
            if !is_movable_component(semantics, cid, false) {
                continue;
            }
            // Probe exact reverse (-dx, -dy) AND both orthogonal directions (-dy, dx) / (dy, -dx)
            let probe_dirs = [
                (quantize_02(-ldx * 0.8), quantize_02(-ldy * 0.8)),
                (quantize_02(-ldy * 0.9), quantize_02(ldx * 0.9)),
                (quantize_02(ldy * 0.9), quantize_02(-ldx * 0.9)),
            ];
            let mut moved = false;
            for (dx, dy) in probe_dirs {
                if dx.abs() < 0.1 && dy.abs() < 0.1 {
                    continue;
                }
                if let Some((shoved_n, _)) = try_shove_transform_with_si_check(
                    board,
                    semantics,
                    poly,
                    board_origin,
                    cid,
                    dx,
                    dy,
                    0,
                    &trouble_nids,
                    cfg,
                    -0.05, // require strict local SI HPWL improvement
                ) {
                    nudged_cnt += 1;
                    shoved_neighbors_cnt += shoved_n;
                    executed_moves.push((cid, dx, dy, 0));
                    moved = true;
                    break;
                }
            }
            if !moved && ldrot != 0 {
                // Reverse rotation or try opposite 90° spin
                let alt_rot = if ldrot == 180 { 90 } else { (360 - ldrot).rem_euclid(360) };
                if let Some((shoved_n, _)) = try_shove_transform_with_si_check(
                    board,
                    semantics,
                    poly,
                    board_origin,
                    cid,
                    0.0,
                    0.0,
                    alt_rot,
                    &trouble_nids,
                    cfg,
                    -0.10,
                ) {
                    spun_cnt += 1;
                    shoved_neighbors_cnt += shoved_n;
                    executed_moves.push((cid, 0.0, 0.0, alt_rot));
                }
            }
        }
    }

    // Strategy 3: SI-Weighted Trouble-Net Spin + Forward Momentum + Cascaded Push-and-Shove!
    let mut scored_comps: Vec<(f64, ComponentId)> = Vec::new();
    for &cid in &semantics.ordered_ids {
        if !is_movable_component(semantics, cid, true) {
            continue;
        }
        let mut weight_sum = 0.0f64;
        for &pid in &board.components[cid].pads {
            if let Some(nid) = board.pads[pid].net {
                if trouble_nids.contains(&nid) {
                    let si_w = semantics
                        .net_rules
                        .get(&nid)
                        .map(|r| r.si_weight as f64)
                        .unwrap_or(1.0);
                    let unrouted_boost = if unrouted_nids.contains(&nid) { 2.5 } else { 1.0 };
                    weight_sum += si_w * unrouted_boost;
                }
            }
        }
        if weight_sum > 0.0 {
            scored_comps.push((weight_sum, cid));
        }
    }
    scored_comps.sort_by(|a, b| {
        b.0.total_cmp(&a.0).then_with(|| {
            semantics.components[&a.1]
                .area_mm2
                .total_cmp(&semantics.components[&b.1].area_mm2)
        })
    });

    let already_moved: HashSet<ComponentId> = executed_moves.iter().map(|m| m.0).collect();

    // Diversify component selection across deep multi-round searches when exploring past initial plateau
    if consecutive_rejects >= 2 && scored_comps.len() > cfg.max_nudges_per_round {
        let shift = ((round as usize).wrapping_mul(7) + consecutive_rejects as usize * 5)
            % scored_comps.len();
        scored_comps.rotate_left(shift);
    }

    for (_, cid) in scored_comps.into_iter().take(cfg.max_nudges_per_round) {
        if already_moved.contains(&cid) {
            continue;
        }
        let cs = &semantics.components[&cid];
        let is_hub = semantics.hub_component == Some(cid);

        // Action A: Optimal Component Rotation (`180°` for small 2-pin SMD to preserve row/col craft;
        // `90°/180°/270°` for multi-pin ICs and even the central Hub IC!) — with neighbor push-and-shove!
        let delta_rots: &[i32] = if cs.area_mm2 <= 6.5 {
            &[180]
        } else {
            &[90, 180, 270]
        };
        let mut best_spin: Option<(f64, i32)> = None;
        for &drot in delta_rots {
            // Quick probe: test exact SI HPWL delta before committing shove
            let delta = preview_single_si_delta(board, semantics, cid, 0.0, 0.0, drot, &trouble_nids);
            if delta < -0.25 && best_spin.map(|b| delta < b.0).unwrap_or(true) {
                best_spin = Some((delta, drot));
            }
        }
        if let Some((_, drot)) = best_spin {
            if let Some((shoved_n, _)) = try_shove_transform_with_si_check(
                board,
                semantics,
                poly,
                board_origin,
                cid,
                0.0,
                0.0,
                drot,
                &trouble_nids,
                cfg,
                -0.15,
            ) {
                spun_cnt += 1;
                shoved_neighbors_cnt += shoved_n;
                executed_moves.push((cid, 0.0, 0.0, drot));
            }
        }

        if is_hub {
            continue; // Keep central Hub IC anchored at center spine (spin only, no drift!)
        }

        // Action B: Forward Momentum Continuation OR 8-Dir Gradient Search with Cascaded Push-and-Shove!
        let mut candidate_dirs: Vec<(f32, f32)> = Vec::with_capacity(20);
        if mode == SearchMode::Forward {
            if let Some(&(mdx, mdy, _)) = momentum.get(&cid) {
                let fdx = quantize_02(mdx * 0.8);
                let fdy = quantize_02(mdy * 0.8);
                if fdx.abs() >= 0.2 || fdy.abs() >= 0.2 {
                    candidate_dirs.push((fdx, fdy));
                }
            }
        }
        let step_scales: &[f32] = match (round + consecutive_rejects) % 6 {
            0 => &[0.2, 0.4, 0.8],
            1 => &[0.4, 0.8, 1.2],
            2 => &[0.6, 1.0, 1.6],
            3 => &[0.4, 0.8, 1.4],
            4 => &[0.8, 1.4, 2.0],
            _ => &[0.2, 0.6, 1.2],
        };
        const DIRS8: [(f32, f32); 8] = [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.707, 0.707),
            (0.707, -0.707),
            (-0.707, 0.707),
            (-0.707, -0.707),
        ];
        for &mag in step_scales {
            for &(ux, uy) in &DIRS8 {
                let dx = quantize_02(ux * mag);
                let dy = quantize_02(uy * mag);
                if dx.abs() >= 0.15 || dy.abs() >= 0.15 {
                    candidate_dirs.push((dx, dy));
                }
            }
        }

        // Rank candidate moves by instant single-component SI HPWL improvement (`< 0.01 ms`)
        // then test Top-4 with full cascaded Push-and-Shove legality & whole-chain SI verification!
        let mut ranked_moves: Vec<(f64, f32, f32)> = candidate_dirs
            .into_iter()
            .filter_map(|(dx, dy)| {
                let delta = preview_single_si_delta(board, semantics, cid, dx, dy, 0, &trouble_nids);
                (delta < -0.25).then_some((delta, dx, dy))
            })
            .collect();
        ranked_moves.sort_by(|a, b| a.0.total_cmp(&b.0));

        for (_, dx, dy) in ranked_moves.into_iter().take(4) {
            if let Some((shoved_n, _)) = try_shove_transform_with_si_check(
                board,
                semantics,
                poly,
                board_origin,
                cid,
                dx,
                dy,
                0,
                &trouble_nids,
                cfg,
                -0.18,
            ) {
                nudged_cnt += 1;
                shoved_neighbors_cnt += shoved_n;
                executed_moves.push((cid, dx, dy, 0));
                break;
            }
        }
    }

    (spun_cnt, nudged_cnt, shoved_neighbors_cnt, executed_moves)
}

#[inline]
fn quantize_02(v: f32) -> f32 {
    (v * 5.0).round() * 0.2
}

fn is_movable_component(semantics: &SemanticAnalysis, cid: ComponentId, allow_hub_spin: bool) -> bool {
    let cs = &semantics.components[&cid];
    if !allow_hub_spin && semantics.hub_component == Some(cid) {
        return false;
    }
    if matches!(
        cs.role,
        ComponentRole::MountingHole
            | ComponentRole::Antenna
            | ComponentRole::BatteryHolder
            | ComponentRole::SimCard
            | ComponentRole::EdgeConnector
    ) || matches!(
        cs.edge_pref,
        EdgePreference::CornerAnchor
            | EdgePreference::RequiredEdge
            | EdgePreference::RfEdgeWithKeepout
    ) || cs.prefer_bottom_mech
    {
        return false;
    }
    true
}

/// Instant pre-check of SI-weighted HPWL delta for a single component virtual transform (`< 0.02 ms`).
fn preview_single_si_delta(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    cid: ComponentId,
    dx_mm: f32,
    dy_mm: f32,
    drot_deg: i32,
    trouble_nids: &HashSet<NetId>,
) -> f64 {
    let base = eval_transformed_si_hpwl(board, semantics, cid, 0.0, 0.0, 0, trouble_nids);
    let cand = eval_transformed_si_hpwl(board, semantics, cid, dx_mm, dy_mm, drot_deg, trouble_nids);
    cand - base
}

fn eval_transformed_si_hpwl(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    cid: ComponentId,
    dx_mm: f32,
    dy_mm: f32,
    drot_deg: i32,
    trouble_nids: &HashSet<NetId>,
) -> f64 {
    let comp = &board.components[cid];
    let local_bb = component_body_bbox(board, comp);
    let pivot = comp.origin + local_bb.center().rotate(comp.rotation);
    let drot = MicroDeg::from_deg(drot_deg);
    let shift = Point2::new(Nm::from_mm_f64(dx_mm as f64), Nm::from_mm_f64(dy_mm as f64));

    let mut my_net_pads: HashMap<NetId, Vec<Point2>> = HashMap::new();
    for &pid in &comp.pads {
        let pad = &board.pads[pid];
        if let Some(nid) = pad.net {
            if !semantics.global_gnd_nets.contains(&nid) {
                let new_p = pivot + (pad.position - pivot).rotate(drot) + shift;
                my_net_pads.entry(nid).or_default().push(new_p);
            }
        }
    }
    if my_net_pads.is_empty() {
        return 0.0;
    }

    let mut total = 0.0f64;
    for (nid, my_pts) in my_net_pads {
        let mut x0 = f64::MAX;
        let mut x1 = f64::MIN;
        let mut y0 = f64::MAX;
        let mut y1 = f64::MIN;
        let mut count = 0usize;
        for pt in my_pts {
            let [mx, my] = pt.to_mm();
            x0 = x0.min(mx);
            x1 = x1.max(mx);
            y0 = y0.min(my);
            y1 = y1.max(my);
            count += 1;
        }
        for pad in board.pads.values() {
            if pad.component != cid && pad.net == Some(nid) {
                let [mx, my] = pad.position.to_mm();
                x0 = x0.min(mx);
                x1 = x1.max(mx);
                y0 = y0.min(my);
                y1 = y1.max(my);
                count += 1;
            }
        }
        if count >= 2 {
            let base_w = semantics
                .net_rules
                .get(&nid)
                .map(|r| r.si_weight as f64)
                .unwrap_or(1.0);
            let boost = if trouble_nids.contains(&nid) { 2.2 } else { 1.0 };
            total += ((x1 - x0) + (y1 - y0)) * base_w * boost;
        }
    }
    total
}

/// Snapshot of a single component + its pads for zero-cost atomic rollback during cascaded Push-and-Shove.
struct CompSnapshot {
    cid: ComponentId,
    origin: Point2,
    rotation: MicroDeg,
    pads: Vec<(autopcb_ir::PadId, Point2, MicroDeg)>,
}

fn snapshot_comp(board: &CanonicalBoard, cid: ComponentId) -> CompSnapshot {
    let comp = &board.components[cid];
    let pads = comp
        .pads
        .iter()
        .map(|&pid| (pid, board.pads[pid].position, board.pads[pid].rotation))
        .collect();
    CompSnapshot {
        cid,
        origin: comp.origin,
        rotation: comp.rotation,
        pads,
    }
}

fn restore_snapshots(board: &mut CanonicalBoard, snaps: Vec<CompSnapshot>) {
    for s in snaps.into_iter().rev() {
        if let Some(c) = board.components.get_mut(s.cid) {
            c.origin = s.origin;
            c.rotation = s.rotation;
        }
        for (pid, pos, rot) in s.pads {
            if let Some(p) = board.pads.get_mut(pid) {
                p.position = pos;
                p.rotation = rot;
            }
        }
    }
}

/// Atomically applies `(dx_mm, dy_mm, drot_deg)` to `root_cid`, cascading up to depth 3 (max 5 shoved
/// movable neighbors) to resolve same-side overlaps, verifying exact rounded outline, RF keepouts,
/// opposite-side TH pins, AND whole-chain SI-weighted HPWL delta `<= max_allowed_delta`!
/// On any failure, atomically rolls back the entire chain with zero side effects.
#[allow(clippy::too_many_arguments)]
fn try_shove_transform_with_si_check(
    board: &mut CanonicalBoard,
    semantics: &SemanticAnalysis,
    poly: &BoardPolygon,
    board_origin: Point2,
    root_cid: ComponentId,
    dx_mm: f32,
    dy_mm: f32,
    drot_deg: i32,
    trouble_nids: &HashSet<NetId>,
    cfg: CoOptConfig,
    max_allowed_delta: f64,
) -> Option<(usize, f64)> {
    // Fast path: if move is already legal without shoving any neighbor, commit directly if SI improves!
    if can_transform_component(board, semantics, poly, board_origin, root_cid, dx_mm, dy_mm, drot_deg, cfg) {
        let delta = preview_single_si_delta(board, semantics, root_cid, dx_mm, dy_mm, drot_deg, trouble_nids);
        if delta <= max_allowed_delta {
            transform_component_in_place(board, root_cid, dx_mm, dy_mm, drot_deg);
            return Some((0, delta));
        }
        return None;
    }

    // Cascaded Push-and-Shove path: BFS push queue (depth <= 3, total pushed components <= 6)
    let mut snaps: Vec<CompSnapshot> = Vec::new();
    let mut moved_set: HashSet<ComponentId> = HashSet::new();
    let mut affected_nets: HashSet<NetId> = HashSet::new();

    let collect_nets = |b: &CanonicalBoard, c: ComponentId, set: &mut HashSet<NetId>| {
        for &pid in &b.components[c].pads {
            if let Some(nid) = b.pads[pid].net {
                if !semantics.global_gnd_nets.contains(&nid) {
                    set.insert(nid);
                }
            }
        }
    };

    // First verify root's new pose against static board outline, RF keepouts, and opposite-side TH pins
    if !can_place_static_and_opp(board, semantics, poly, board_origin, root_cid, dx_mm, dy_mm, drot_deg, cfg) {
        return None;
    }

    // Record pre-shove snapshots & compute exact baseline SI HPWL dynamically after discovering chain
    let mut queue: std::collections::VecDeque<(ComponentId, f32, f32, i32, u8)> =
        std::collections::VecDeque::new();
    queue.push_back((root_cid, dx_mm, dy_mm, drot_deg, 0));

    // Pre-pass: execute cascade on `board` while snapshotting every touched component
    let mut ok = true;
    while let Some((cid, mx, my, mrot, depth)) = queue.pop_front() {
        if moved_set.contains(&cid) {
            continue;
        }
        if moved_set.len() >= 6 {
            ok = false;
            break;
        }
        if depth > 0 && !is_movable_component(semantics, cid, false) {
            ok = false;
            break;
        }
        if !can_place_static_and_opp(board, semantics, poly, board_origin, cid, mx, my, mrot, cfg) {
            ok = false;
            break;
        }

        snaps.push(snapshot_comp(board, cid));
        moved_set.insert(cid);
        collect_nets(board, cid, &mut affected_nets);
        transform_component_in_place(board, cid, mx, my, mrot);

        // Find any same-side overlapping components that must now be shoved out of the way!
        let (cx, cy, hw, hh) = comp_world_box_rel(board, cid, board_origin);
        let my_side = board.components[cid].side;
        let mut overlaps: Vec<(ComponentId, f32, f32)> = Vec::new();
        for (oid, other) in &board.components {
            if oid == cid || other.side != my_side {
                continue;
            }
            let (ox, oy, ohw, ohh) = comp_world_box_rel(board, oid, board_origin);
            let req_x = hw + ohw + cfg.gap_mm;
            let req_y = hh + ohh + cfg.gap_mm;
            let dx_c = ox - cx;
            let dy_c = oy - cy;
            if dx_c.abs() < req_x - 1e-4 && dy_c.abs() < req_y - 1e-4 {
                if moved_set.contains(&oid) || depth >= 3 || !is_movable_component(semantics, oid, false) {
                    ok = false;
                    break;
                }
                // Compute minimum legal shove vector quantized to 0.20mm grid
                let push_x = req_x - dx_c.abs();
                let push_y = req_y - dy_c.abs();
                let (sx, sy) = if push_x <= push_y {
                    let sign = if dx_c >= 0.0 { 1.0 } else { -1.0 };
                    ((push_x * 5.0).ceil() * 0.2 * sign, 0.0)
                } else {
                    let sign = if dy_c >= 0.0 { 1.0 } else { -1.0 };
                    (0.0, (push_y * 5.0).ceil() * 0.2 * sign)
                };
                overlaps.push((oid, sx, sy));
            }
        }
        if !ok {
            break;
        }
        for (oid, sx, sy) in overlaps {
            queue.push_back((oid, sx, sy, 0, depth + 1));
        }
    }

    // Final exact verification that NO pair of moved components overlaps any component on the board
    if ok {
        for &cid in &moved_set {
            if !can_transform_component(board, semantics, poly, board_origin, cid, 0.0, 0.0, 0, cfg) {
                ok = false;
                break;
            }
        }
    }

    if !ok {
        restore_snapshots(board, snaps);
        return None;
    }

    // Measure post-shove SI HPWL on the ENTIRE affected net set vs pre-shove baseline!
    let after_hpwl = eval_subset_si_hpwl(board, semantics, &affected_nets, trouble_nids);

    // Temporarily snapshot post-state to measure exact pre-state on identical `affected_nets`
    let post_snaps: Vec<CompSnapshot> = snaps.iter().map(|s| snapshot_comp(board, s.cid)).collect();
    restore_snapshots(board, snaps);
    let before_hpwl = eval_subset_si_hpwl(board, semantics, &affected_nets, trouble_nids);
    let delta = after_hpwl - before_hpwl;

    if delta <= max_allowed_delta {
        // Re-apply verified post-shove state!
        restore_snapshots(board, post_snaps);
        let shoved_neighbors = moved_set.len().saturating_sub(1);
        Some((shoved_neighbors, delta))
    } else {
        None
    }
}

fn comp_world_box_rel(board: &CanonicalBoard, cid: ComponentId, board_origin: Point2) -> (f32, f32, f32, f32) {
    let comp = &board.components[cid];
    let local_bb = component_body_bbox(board, comp);
    let wc = comp.origin + local_bb.center().rotate(comp.rotation);
    let cx = ((wc.x.0 - board_origin.x.0) as f64 / 1_000_000.0) as f32;
    let cy = ((wc.y.0 - board_origin.y.0) as f64 / 1_000_000.0) as f32;
    let rot_deg = ((comp.rotation.0 as f64 / 1_000_000.0).round() as i32).rem_euclid(360);
    let swapped = rot_deg == 90 || rot_deg == 270;
    let raw_hw = (local_bb.width().to_mm_f64() * 0.5) as f32;
    let raw_hh = (local_bb.height().to_mm_f64() * 0.5) as f32;
    let (hw, hh) = if swapped { (raw_hh, raw_hw) } else { (raw_hw, raw_hh) };
    (cx, cy, hw, hh)
}

/// Checks static board outline, RF keepouts, and opposite-side TH-pin exclusions ONLY (allowing same-side
/// neighbors to be resolved by cascaded Push-and-Shove!).
#[allow(clippy::too_many_arguments)]
fn can_place_static_and_opp(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    poly: &BoardPolygon,
    board_origin: Point2,
    cid: ComponentId,
    dx_mm: f32,
    dy_mm: f32,
    drot_deg: i32,
    cfg: CoOptConfig,
) -> bool {
    let comp = &board.components[cid];
    let local_bb = component_body_bbox(board, comp);
    let old_world_center = comp.origin + local_bb.center().rotate(comp.rotation);
    let cx = ((old_world_center.x.0 - board_origin.x.0) as f64 / 1_000_000.0) as f32 + dx_mm;
    let cy = ((old_world_center.y.0 - board_origin.y.0) as f64 / 1_000_000.0) as f32 + dy_mm;

    let new_rot_deg = ((comp.rotation.0 as f64 / 1_000_000.0).round() as i32 + drot_deg).rem_euclid(360);
    let swapped = new_rot_deg == 90 || new_rot_deg == 270;
    let raw_hw = (local_bb.width().to_mm_f64() * 0.5) as f32;
    let raw_hh = (local_bb.height().to_mm_f64() * 0.5) as f32;
    let (hw, hh) = if swapped { (raw_hh, raw_hw) } else { (raw_hw, raw_hh) };

    if !poly.box_strictly_inside(cx, cy, hw, hh, cfg.edge_margin_mm) {
        return false;
    }

    for ko in board.keepouts.values() {
        if !matches!(ko.kind, KeepoutKind::RfAntenna | KeepoutKind::Component) {
            continue;
        }
        if let Some(kbb) = ko.polygon.bbox() {
            let kx0 = ((kbb.min.x.0 - board_origin.x.0) as f64 / 1_000_000.0) as f32;
            let ky0 = ((kbb.min.y.0 - board_origin.y.0) as f64 / 1_000_000.0) as f32;
            let kx1 = ((kbb.max.x.0 - board_origin.x.0) as f64 / 1_000_000.0) as f32;
            let ky1 = ((kbb.max.y.0 - board_origin.y.0) as f64 / 1_000_000.0) as f32;
            if (cx + hw) > kx0 && (cx - hw) < kx1 && (cy + hh) > ky0 && (cy - hh) < ky1 {
                return false;
            }
        }
    }

    let drot = MicroDeg::from_deg(drot_deg);
    let shift = Point2::new(Nm::from_mm_f64(dx_mm as f64), Nm::from_mm_f64(dy_mm as f64));
    let my_side = comp.side;
    let my_has_th = semantics.components[&cid].has_th_pads;

    for (oid, other) in &board.components {
        if oid == cid || other.side == my_side {
            continue;
        }
        let (ox, oy, ohw, ohh) = comp_world_box_rel(board, oid, board_origin);
        let ocs = &semantics.components[&oid];
        if ocs.role == ComponentRole::MountingHole || ocs.has_both_copper_sides {
            if (cx - ox).abs() < hw + ohw + cfg.gap_mm - 1e-4
                && (cy - oy).abs() < hh + ohh + cfg.gap_mm - 1e-4
            {
                return false;
            }
        } else if ocs.has_th_pads {
            for &opid in &other.pads {
                let opad = &board.pads[opid];
                if opad.drill.is_some() {
                    let pbb = opad.world_bbox();
                    let px = ((opad.position.x.0 - board_origin.x.0) as f64 / 1_000_000.0) as f32;
                    let py = ((opad.position.y.0 - board_origin.y.0) as f64 / 1_000_000.0) as f32;
                    let phw = (pbb.width().to_mm_f64() * 0.5) as f32 + 0.25;
                    let phh = (pbb.height().to_mm_f64() * 0.5) as f32 + 0.25;
                    if (cx - px).abs() < hw + phw + cfg.gap_mm - 1e-4
                        && (cy - py).abs() < hh + phh + cfg.gap_mm - 1e-4
                    {
                        return false;
                    }
                }
            }
        }
        if my_has_th {
            for &mpid in &comp.pads {
                let mpad = &board.pads[mpid];
                if mpad.drill.is_some() {
                    let new_p = old_world_center + (mpad.position - old_world_center).rotate(drot) + shift;
                    let px = ((new_p.x.0 - board_origin.x.0) as f64 / 1_000_000.0) as f32;
                    let py = ((new_p.y.0 - board_origin.y.0) as f64 / 1_000_000.0) as f32;
                    let pbb = mpad.world_bbox();
                    let phw = (pbb.width().to_mm_f64() * 0.5) as f32 + 0.25;
                    let phh = (pbb.height().to_mm_f64() * 0.5) as f32 + 0.25;
                    if (px - ox).abs() < phw + ohw + cfg.gap_mm - 1e-4
                        && (py - oy).abs() < phh + ohh + cfg.gap_mm - 1e-4
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Strictly verifies that applying `(dx_mm, dy_mm, drot_deg)` to `cid` preserves outline, keepouts,
/// same-side courtyard spacing, and opposite-side TH-pin exclusions.
#[allow(clippy::too_many_arguments)]
fn can_transform_component(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    poly: &BoardPolygon,
    board_origin: Point2,
    cid: ComponentId,
    dx_mm: f32,
    dy_mm: f32,
    drot_deg: i32,
    cfg: CoOptConfig,
) -> bool {
    if !can_place_static_and_opp(board, semantics, poly, board_origin, cid, dx_mm, dy_mm, drot_deg, cfg) {
        return false;
    }
    let comp = &board.components[cid];
    let local_bb = component_body_bbox(board, comp);
    let old_world_center = comp.origin + local_bb.center().rotate(comp.rotation);
    let cx = ((old_world_center.x.0 - board_origin.x.0) as f64 / 1_000_000.0) as f32 + dx_mm;
    let cy = ((old_world_center.y.0 - board_origin.y.0) as f64 / 1_000_000.0) as f32 + dy_mm;

    let new_rot_deg = ((comp.rotation.0 as f64 / 1_000_000.0).round() as i32 + drot_deg).rem_euclid(360);
    let swapped = new_rot_deg == 90 || new_rot_deg == 270;
    let raw_hw = (local_bb.width().to_mm_f64() * 0.5) as f32;
    let raw_hh = (local_bb.height().to_mm_f64() * 0.5) as f32;
    let (hw, hh) = if swapped { (raw_hh, raw_hw) } else { (raw_hw, raw_hh) };
    let my_side = comp.side;

    for (oid, other) in &board.components {
        if oid == cid || other.side != my_side {
            continue;
        }
        let (ox, oy, ohw, ohh) = comp_world_box_rel(board, oid, board_origin);
        if (cx - ox).abs() < hw + ohw + cfg.gap_mm - 1e-4
            && (cy - oy).abs() < hh + ohh + cfg.gap_mm - 1e-4
        {
            return false;
        }
    }
    true
}

fn transform_component_in_place(
    board: &mut CanonicalBoard,
    cid: ComponentId,
    dx_mm: f32,
    dy_mm: f32,
    drot_deg: i32,
) {
    let comp = &board.components[cid];
    let local_bb = component_body_bbox(board, comp);
    let pivot = comp.origin + local_bb.center().rotate(comp.rotation);
    let drot = MicroDeg::from_deg(drot_deg);
    let shift = Point2::new(Nm::from_mm_f64(dx_mm as f64), Nm::from_mm_f64(dy_mm as f64));
    let pad_ids = comp.pads.clone();

    let new_origin = pivot + (comp.origin - pivot).rotate(drot) + shift;
    let new_rot = (comp.rotation + drot).normalized();
    if let Some(c_mut) = board.components.get_mut(cid) {
        c_mut.origin = new_origin;
        c_mut.rotation = new_rot;
    }
    for pid in pad_ids {
        if let Some(pad) = board.pads.get_mut(pid) {
            pad.position = pivot + (pad.position - pivot).rotate(drot) + shift;
            pad.rotation = (pad.rotation + drot).normalized();
        }
    }
}

#[allow(dead_code)]
fn _keep_side_import(_s: BoardSide) {}
