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

use crate::router::{
    route_board_in_place, route_board_in_place_with_snapshots, NetRouteMetric, RouteConfig,
    RouteReport,
};
use crate::si_model::{eval_subset_si_hpwl, evaluate_board_si, BoardSiMetrics};
use autopcb_geom::{MicroDeg, Nm, Point2};
use autopcb_ir::{BoardSide, CanonicalBoard, ComponentId, KeepoutKind, NetId};
use autopcb_place::geometry::BoardPolygon;
use autopcb_place::gnn_surrogate::{
    BipartitePcbGraph, CoOptGnnSummary, GnnGraphEmbedding, GnnRoutabilityEncoder,
    OnlineGnnSurrogate,
};
use autopcb_place::qd_archive::{nsga3_select, MapElitesArchive, MapElitesInsertOutcome};
use autopcb_semantic::{component_body_bbox, ComponentRole, EdgePreference, SemanticAnalysis};
use rayon::prelude::*;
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
    /// When true, captures intermediate `CanonicalBoard` snapshots at each key co-opt & polish stage.
    pub capture_stage_snapshots: bool,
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
            capture_stage_snapshots: false,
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

/// Single non-dominated routing/co-opt solution on the NSGA-III Pareto frontier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoOptParetoEntry {
    pub label: String,
    pub seed_origin: String,
    pub completion_pct: f64,
    pub routed_connections: usize,
    pub p0_routed: usize,
    pub conflict_cells: usize,
    pub si_score: f64,
    pub si_energy: f64,
    pub total_wire_length_mm: f64,
    pub total_vias: usize,
}

/// Telemetry summary of the Co-Opt MAP-Elites + NSGA-III Quality-Diversity Pareto Archive.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CoOptQdSummary {
    pub initial_seeds_evaluated: usize,
    pub winning_seed_label: String,
    pub map_elites_occupied: usize,
    pub map_elites_total: usize,
    pub map_elites_coverage_pct: f64,
    pub qd_score: f64,
    pub stepping_stone_evaluations: usize,
    pub stepping_stone_accepts: usize,
    pub pareto_front_size: usize,
    pub pareto_frontier: Vec<CoOptParetoEntry>,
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
    #[serde(default)]
    pub qd_archive: Option<CoOptQdSummary>,
    #[serde(default)]
    pub gnn_surrogate: Option<CoOptGnnSummary>,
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

#[derive(Clone)]
struct QdEliteState {
    label: String,
    seed_origin: String,
    board: CanonicalBoard,
    report: RouteReport,
    metrics: Vec<NetRouteMetric>,
    si: BoardSiMetrics,
}

impl QdEliteState {
    fn p0_routed(&self) -> usize {
        self.report
            .priority_tier_stats
            .first()
            .map(|t| t.routed_connections)
            .unwrap_or(0)
    }

    fn descriptor(&self) -> [f64; 3] {
        [
            self.report.completion_pct,
            self.si.si_score,
            self.report.total_wire_length_mm + (self.report.total_vias as f64) * 1.5,
        ]
    }

    fn map_elites_fitness(&self) -> f64 {
        let raw = self.report.completion_pct * 1.6
            + self.si.si_score * 0.9
            + (self.p0_routed() as f64) * 2.5
            - (self.report.conflict_cells as f64) * 35.0
            - (self.report.total_vias as f64) * 0.05;
        raw.max(1.0)
    }

    /// 4D minimization vector for NSGA-III Pareto sorting:
    /// `[-(routed + 1.5*P0) + 50*conflicts, -si_score, wire_length_mm, total_vias]`
    fn nsga3_objectives(&self) -> [f64; 4] {
        [
            -(self.report.routed_connections as f64)
                - (self.p0_routed() as f64) * 1.5
                + (self.report.conflict_cells as f64) * 50.0,
            -self.si.si_score,
            self.report.total_wire_length_mm,
            self.report.total_vias as f64,
        ]
    }

    fn signature(&self) -> (usize, usize, usize, i64, i64) {
        (
            self.report.conflict_cells,
            self.report.routed_connections,
            self.report.total_vias,
            (self.report.total_wire_length_mm * 10.0).round() as i64,
            (self.si.si_score * 100.0).round() as i64,
        )
    }

    fn to_pareto_entry(&self) -> CoOptParetoEntry {
        CoOptParetoEntry {
            label: self.label.clone(),
            seed_origin: self.seed_origin.clone(),
            completion_pct: self.report.completion_pct,
            routed_connections: self.report.routed_connections,
            p0_routed: self.p0_routed(),
            conflict_cells: self.report.conflict_cells,
            si_score: self.si.si_score,
            si_energy: self.si.si_energy,
            total_wire_length_mm: self.report.total_wire_length_mm,
            total_vias: self.report.total_vias,
        }
    }
}

fn update_nsga3_pareto_pool(pool: &mut Vec<QdEliteState>, cand: QdEliteState, max_size: usize) {
    let sig = cand.signature();
    if pool.iter().any(|e| e.signature() == sig) {
        return;
    }
    pool.push(cand);
    let objs: Vec<[f64; 4]> = pool.iter().map(QdEliteState::nsga3_objectives).collect();
    let sel = nsga3_select::<4>(&objs, max_size, 3);
    // Keep strictly F_0 up to `max_size` (using NSGA-III reference-point niching when |F_0| > max_size)
    let keep_indices: Vec<usize> = if sel.pareto_front.len() <= max_size {
        sel.pareto_front
    } else {
        sel.selected
    };
    let mut kept_flags = vec![false; pool.len()];
    for idx in keep_indices {
        if idx < kept_flags.len() {
            kept_flags[idx] = true;
        }
    }
    let mut next_pool = Vec::with_capacity(max_size);
    for (i, item) in pool.drain(..).enumerate() {
        if kept_flags[i] {
            next_pool.push(item);
        }
    }
    *pool = next_pool;
}

fn seed_quality_key(rep: &RouteReport, si: &BoardSiMetrics) -> (std::cmp::Reverse<usize>, usize, usize, i64, i64) {
    let p0 = rep
        .priority_tier_stats
        .first()
        .map(|t| t.routed_connections)
        .unwrap_or(0);
    (
        std::cmp::Reverse(rep.conflict_cells),
        p0,
        rep.routed_connections,
        (si.si_score * 100.0) as i64,
        -(si.si_energy * 10.0) as i64,
    )
}

/// Runs closed-loop Bidirectional SI-Guided Place↔Route Co-Optimization on a single placed `CanonicalBoard`.
pub fn co_optimize_place_and_route(
    input_board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    route_cfg: RouteConfig,
    co_cfg: CoOptConfig,
) -> Option<(CanonicalBoard, CoOptReport)> {
    let seeds = vec![("Primary".to_string(), input_board.clone())];
    co_optimize_place_and_route_multi(&seeds, semantics, route_cfg, co_cfg)
}

/// Runs closed-loop MAP-Elites + NSGA-III Multi-Seed Bidirectional SI-Guided Place↔Route Co-Optimization.
///
/// 1. Evaluates all NSGA-III Pareto placement seeds in parallel at Round 0, populating a 3D
///    MAP-Elites behavioral archive (`Completion × SI × Wire/Via Compactness`) and 4D NSGA-III Pareto front.
/// 2. Each 4-way Rayon batch combines global-best momentum moves with diverse MAP-Elites
///    stepping-stone parents so search never collapses prematurely into one local basin.
/// 3. Parallel Final Polish runs complementary PathFinder+MCF+CDT convergence passes on both the
///    global champion AND the top distinct NSGA-III Pareto-front sibling board.
pub fn co_optimize_place_and_route_multi(
    seed_boards: &[(String, CanonicalBoard)],
    semantics: &SemanticAnalysis,
    route_cfg: RouteConfig,
    co_cfg: CoOptConfig,
) -> Option<(CanonicalBoard, CoOptReport)> {
    let (board, report, _) =
        co_optimize_place_and_route_with_snapshots(seed_boards, semantics, route_cfg, co_cfg)?;
    Some((board, report))
}

/// Named intermediate board snapshot `(stage_label, board)` captured during Co-Opt & Final Polish.
pub type StageSnapshot = (String, CanonicalBoard);

/// Same as `co_optimize_place_and_route_multi`, additionally returning ordered `(stage_name, board)`
/// snapshots whenever `co_cfg.capture_stage_snapshots == true`.
pub fn co_optimize_place_and_route_with_snapshots(
    seed_boards: &[(String, CanonicalBoard)],
    semantics: &SemanticAnalysis,
    route_cfg: RouteConfig,
    co_cfg: CoOptConfig,
) -> Option<(CanonicalBoard, CoOptReport, Vec<StageSnapshot>)> {
    let first_board = &seed_boards.first()?.1;
    let poly = BoardPolygon::from_board(first_board)?;
    let board_bbox = first_board.board_bbox()?;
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

    // Round 0: Parallel multi-seed NSGA-III Pareto Placement evaluation across Rayon cores!
    let mut seed_evals: Vec<QdEliteState> = seed_boards
        .par_iter()
        .filter_map(|(seed_label, sb)| {
            let mut b = sb.clone();
            let (rep, mets) = route_board_in_place(&mut b, semantics, inner_route_cfg)?;
            let si = evaluate_board_si(&b, semantics, &rep, &mets);
            Some(QdEliteState {
                label: format!("Seed:{seed_label}"),
                seed_origin: seed_label.clone(),
                board: b,
                report: rep,
                metrics: mets,
                si,
            })
        })
        .collect();

    if seed_evals.is_empty() {
        return None;
    }

    let initial_seeds_evaluated = seed_evals.len();
    if initial_seeds_evaluated > 1 {
        for s in &seed_evals {
            eprintln!(
                "  [co-opt QD-SEED] {:<20} comp={:5.1}%({:3}) P0={:2} conf={} wire={:6.1}mm vias={:3} SI={:5.2} E={:7.1}",
                s.seed_origin,
                s.report.completion_pct,
                s.report.routed_connections,
                s.p0_routed(),
                s.report.conflict_cells,
                s.report.total_wire_length_mm,
                s.report.total_vias,
                s.si.si_score,
                s.si.si_energy,
            );
        }
    }

    let best_seed_idx = seed_evals
        .iter()
        .enumerate()
        .max_by_key(|(_, s)| seed_quality_key(&s.report, &s.si))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Initialize 5x5x3 (75-niche) MAP-Elites Behavioral Grid anchored around Round-0 Pareto span
    let base_comp = seed_evals[best_seed_idx].report.completion_pct;
    let base_si = seed_evals[best_seed_idx].si.si_score;
    let base_compact = seed_evals[best_seed_idx].descriptor()[2].max(50.0);
    let mut me_archive = MapElitesArchive::<QdEliteState, 3>::new(
        [5, 5, 3],
        [
            (base_comp - 8.0).max(0.0),
            (base_si - 8.0).max(0.0),
            base_compact * 0.72,
        ],
        [
            (base_comp + 12.0).min(100.0).max((base_comp - 8.0).max(0.0) + 10.0),
            (base_si + 12.0).min(100.0).max((base_si - 8.0).max(0.0) + 10.0),
            base_compact * 1.28,
        ],
    );
    let mut pareto_pool: Vec<QdEliteState> = Vec::new();
    let best_seed_p0 = seed_evals[best_seed_idx].p0_routed() as f64;
    let mut gnn_surrogate = OnlineGnnSurrogate::new(base_comp, base_si, best_seed_p0);
    let mut gnn_generated_total = seed_evals.len();
    let mut gnn_screened_out_total = 0usize;
    let mut gnn_exact_verifications = seed_evals.len();
    let mut gnn_total_infer_us = 0.0f64;
    let mut gnn_total_inferences = 0usize;

    for s in &seed_evals {
        me_archive.insert(s.descriptor(), s.map_elites_fitness(), s.clone());
        update_nsga3_pareto_pool(&mut pareto_pool, s.clone(), 12);
        let gt0 = std::time::Instant::now();
        if let Some(graph) = BipartitePcbGraph::from_board(&s.board, semantics) {
            let emb = GnnRoutabilityEncoder::encode(&graph);
            gnn_total_infer_us += gt0.elapsed().as_secs_f64() * 1_000_000.0;
            gnn_total_inferences += 1;
            gnn_surrogate.observe(
                &emb,
                s.report.completion_pct,
                s.si.si_score,
                s.p0_routed() as f64,
            );
        }
    }

    let champion_seed = seed_evals.swap_remove(best_seed_idx);
    let mut winning_seed_label = champion_seed.seed_origin.clone();
    let mut best_board = champion_seed.board;
    let mut best_report = champion_seed.report;
    let mut best_metrics = champion_seed.metrics;
    let mut best_si = champion_seed.si;

    let mut stage_snapshots: Vec<(String, CanonicalBoard)> = Vec::new();
    if co_cfg.capture_stage_snapshots {
        let mut unrouted_seed = best_board.clone();
        unrouted_seed.tracks.clear();
        unrouted_seed.vias.clear();
        stage_snapshots.push(("04_place_pareto_winner".into(), unrouted_seed));
        stage_snapshots.push(("05_route_round0_baseline".into(), best_board.clone()));
    }

    let initial_completion_pct = best_report.completion_pct;
    let initial_wire_length_mm = best_report.total_wire_length_mm;
    let initial_vias = best_report.total_vias;
    let initial_si_score = best_si.si_score;
    let initial_si_energy = best_si.si_energy;

    let mut rounds = vec![CoOptRoundLog {
        round: 0,
        direction_action: format!("Baseline({})", winning_seed_label),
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
    let mut stepping_stone_evaluations = 0usize;
    let mut stepping_stone_accepts = 0usize;

    // Per-component momentum history: (last_dx_mm, last_dy_mm, last_drot_deg)
    let mut momentum: HashMap<ComponentId, (f32, f32, i32)> = HashMap::new();
    let mut last_round_moves: Vec<(ComponentId, f32, f32, i32)> = Vec::new();
    let mut mode = SearchMode::Forward;
    let mut consecutive_rejects = 0u32;
    // Multi-hop Basin-Hopping + MAP-Elites Stepping-Stone state
    let mut working_board = best_board.clone();
    let mut working_metrics = best_metrics.clone();
    let mut working_seed_origin = winning_seed_label.clone();
    let mut chain_depth = 0u32;

    let co_start = std::time::Instant::now();
    // M4-4 + M6-1 Rayon Parallel Multi-Strategy + MAP-Elites Stepping-Stone Batch Co-Optimization
    let max_batch = if co_cfg.max_rounds >= 8 {
        rayon::current_num_threads().clamp(2, 4)
    } else {
        1
    };
    let mut round = 1u32;
    while round <= co_cfg.max_rounds {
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

        let rem_rounds = (co_cfg.max_rounds - round + 1) as usize;
        let batch_n = max_batch.min(rem_rounds);
        let strategy_ring = [
            mode,
            if !unrouted_names.is_empty() {
                SearchMode::CorridorShove
            } else {
                SearchMode::Forward
            },
            SearchMode::ReverseOrtho,
            SearchMode::EscapeShake,
        ];

        struct BatchCandidate {
            cand_round: u32,
            action_label: &'static str,
            seed_origin: String,
            from_stepping_stone: bool,
            board: CanonicalBoard,
            spun: usize,
            nudged: usize,
            shoved: usize,
            round_moves: Vec<CompMoveRecord>,
            gnn_embedding: Option<GnnGraphEmbedding>,
            gnn_ucb: f64,
            gnn_uncertainty: f64,
        }

        // M6-2: GNN Surrogate Oversampling + Online RLS UCB Pre-Screening!
        // Generate `3x` diverse candidate perturbations (`12` for a 4-way batch) in ~10 ms,
        // score all of them in `< 15 ms` with the 2-layer Bipartite GNN + Online RLS head,
        // and send only the Top `batch_n` highest-acquisition candidates to exact PathFinder physics!
        let oversample_mult = if batch_n >= 2 { 3usize } else { 1usize };
        let gen_target = batch_n * oversample_mult;
        let best_cell_id = me_archive.best_cell().map(|c| c.cell_id);
        let mut raw_candidates: Vec<BatchCandidate> = Vec::with_capacity(gen_target);

        for gi in 0..gen_target {
            let slot_idx = gi % batch_n;
            let wave_idx = gi / batch_n;
            let cand_mode = strategy_ring[slot_idx];
            let perturb_round = round + (gi as u32);
            let perturb_rej = consecutive_rejects + (gi as u32) + (wave_idx as u32) * 2;

            let use_stepping_stone = (slot_idx == 1 && me_archive.occupied_cells() >= 2)
                || (slot_idx == 3
                    && me_archive.occupied_cells() >= 3
                    && ((round / 4) as usize + wave_idx).is_multiple_of(2));

            let (mut cand_board, cand_seed_origin, cand_trouble, cand_unrouted, from_stepping_stone) =
                if use_stepping_stone {
                    if let Some((_cid, elite)) = me_archive.select_stepping_stone(
                        (perturb_round as u64)
                            .wrapping_mul(31)
                            .wrapping_add(gi as u64 * 17),
                        best_cell_id,
                    ) {
                        let t_names: HashSet<String> = elite
                            .metrics
                            .iter()
                            .filter(|m| {
                                m.routed_connections < m.total_connections
                                    || m.conflicted
                                    || m.detour_ratio > co_cfg.detour_threshold
                                    || m.via_count >= 2
                            })
                            .map(|m| m.net_name.clone())
                            .collect();
                        let u_names: HashSet<String> = elite
                            .metrics
                            .iter()
                            .filter(|m| m.routed_connections < m.total_connections || m.conflicted)
                            .map(|m| m.net_name.clone())
                            .collect();
                        (
                            elite.board.clone(),
                            elite.seed_origin.clone(),
                            t_names,
                            u_names,
                            true,
                        )
                    } else {
                        (
                            working_board.clone(),
                            working_seed_origin.clone(),
                            trouble_names.clone(),
                            unrouted_names.clone(),
                            false,
                        )
                    }
                } else {
                    (
                        working_board.clone(),
                        working_seed_origin.clone(),
                        trouble_names.clone(),
                        unrouted_names.clone(),
                        false,
                    )
                };

            cand_board.tracks.clear();
            cand_board.vias.clear();

            let action_label = if from_stepping_stone {
                if slot_idx == 1 {
                    "QD-SteppingStone"
                } else {
                    "QD-NicheEscape"
                }
            } else {
                match cand_mode {
                    SearchMode::Forward => "Forward+正向推进",
                    SearchMode::ReverseOrtho => "Reverse/Ortho反向纠偏",
                    SearchMode::CorridorShove => "CorridorShove通道推挤",
                    SearchMode::EscapeShake => "BasinHop跳出局部极值",
                }
            };

            let (spun, nudged, shoved, round_moves) = apply_bidirectional_shove_adjustments(
                &mut cand_board,
                semantics,
                &poly,
                board_origin,
                &cand_trouble,
                &cand_unrouted,
                &momentum,
                &last_round_moves,
                cand_mode,
                co_cfg,
                perturb_round,
                perturb_rej,
            );
            if spun > 0 || nudged > 0 || shoved > 0 {
                raw_candidates.push(BatchCandidate {
                    cand_round: round,
                    action_label,
                    seed_origin: cand_seed_origin,
                    from_stepping_stone,
                    board: cand_board,
                    spun,
                    nudged,
                    shoved,
                    round_moves,
                    gnn_embedding: None,
                    gnn_ucb: 0.0,
                    gnn_uncertainty: 0.0,
                });
            }
        }

        if raw_candidates.is_empty() {
            if mode != SearchMode::CorridorShove && !unrouted_names.is_empty() {
                mode = SearchMode::CorridorShove;
                continue;
            }
            break;
        }

        // Parallel 2-Layer GNN Inference + Online RLS UCB Pre-Screening (< 10 ms total!)
        gnn_generated_total += raw_candidates.len();
        let gnn_t0 = std::time::Instant::now();
        let surr_snapshot = gnn_surrogate.clone();
        let ucb_beta = 0.85;
        let scored_raw: Vec<BatchCandidate> = raw_candidates
            .into_par_iter()
            .map(|mut cand| {
                if let Some(graph) = BipartitePcbGraph::from_board(&cand.board, semantics) {
                    let emb = GnnRoutabilityEncoder::encode(&graph);
                    let pred = surr_snapshot.predict(&emb, ucb_beta);
                    cand.gnn_embedding = Some(emb);
                    cand.gnn_ucb = pred.ucb_acquisition;
                    cand.gnn_uncertainty = pred.epistemic_uncertainty;
                }
                cand
            })
            .collect();
        gnn_total_infer_us += gnn_t0.elapsed().as_secs_f64() * 1_000_000.0;
        gnn_total_inferences += scored_raw.len();

        let mut candidates: Vec<BatchCandidate> = if scored_raw.len() <= batch_n {
            scored_raw
        } else {
            let mut order: Vec<usize> = (0..scored_raw.len()).collect();
            order.sort_by(|&a, &b| {
                scored_raw[b]
                    .gnn_ucb
                    .total_cmp(&scored_raw[a].gnn_ucb)
                    .then_with(|| a.cmp(&b))
            });
            let mut picked_flags = vec![false; scored_raw.len()];
            let mut picked_indices: Vec<usize> = Vec::with_capacity(batch_n);
            let mut label_counts: HashMap<&'static str, usize> = HashMap::new();

            // Pick top (batch_n - 1) by UCB while enforcing strategy diversity (<= 2 per action_label)
            let exploit_slots = batch_n.saturating_sub(1).max(1);
            for &idx in &order {
                if picked_indices.len() >= exploit_slots {
                    break;
                }
                let lbl = scored_raw[idx].action_label;
                if *label_counts.get(lbl).unwrap_or(&0) >= 2 {
                    continue;
                }
                picked_flags[idx] = true;
                picked_indices.push(idx);
                *label_counts.entry(lbl).or_insert(0) += 1;
            }
            // Final exploration slot: pick highest epistemic uncertainty (active Bayesian probing!)
            if picked_indices.len() < batch_n {
                if let Some((exp_idx, _)) = scored_raw
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !picked_flags[*i])
                    .max_by(|(_, a), (_, b)| {
                        a.gnn_uncertainty
                            .total_cmp(&b.gnn_uncertainty)
                            .then_with(|| a.gnn_ucb.total_cmp(&b.gnn_ucb))
                    })
                {
                    picked_flags[exp_idx] = true;
                    picked_indices.push(exp_idx);
                }
            }
            // Backfill if needed
            for &idx in &order {
                if picked_indices.len() >= batch_n {
                    break;
                }
                if !picked_flags[idx] {
                    picked_flags[idx] = true;
                    picked_indices.push(idx);
                }
            }

            gnn_screened_out_total += scored_raw.len().saturating_sub(picked_indices.len());
            let mut pool_opt: Vec<Option<BatchCandidate>> =
                scored_raw.into_iter().map(Some).collect();
            picked_indices
                .into_iter()
                .filter_map(|i| pool_opt[i].take())
                .collect()
        };

        for (ci, cand) in candidates.iter_mut().enumerate() {
            cand.cand_round = round + ci as u32;
            if cand.from_stepping_stone {
                stepping_stone_evaluations += 1;
            }
        }
        gnn_exact_verifications += candidates.len();

        // Parallel Rayon PathFinder + PNS + Glossing + SI evaluation across GNN-selected candidates!
        let evaluated: Vec<_> = candidates
            .into_par_iter()
            .filter_map(|mut cand| {
                let (cand_report, cand_metrics) =
                    route_board_in_place(&mut cand.board, semantics, inner_route_cfg)?;
                let cand_si =
                    evaluate_board_si(&cand.board, semantics, &cand_report, &cand_metrics);
                Some((cand, cand_report, cand_metrics, cand_si))
            })
            .collect();

        // Online RLS Surrogate Calibration: feed every exact physics verification straight back into GNN!
        for (cand, cand_report, _cand_metrics, cand_si) in &evaluated {
            if let Some(emb) = cand.gnn_embedding.as_ref() {
                let p0_r = cand_report
                    .priority_tier_stats
                    .first()
                    .map(|t| t.routed_connections)
                    .unwrap_or(0) as f64;
                gnn_surrogate.observe(emb, cand_report.completion_pct, cand_si.si_score, p0_r);
            }
        }

        if evaluated.is_empty() {
            break;
        }

        let best_p0_routed = best_report
            .priority_tier_stats
            .first()
            .map(|t| t.routed_connections)
            .unwrap_or(0);

        // Deterministic Pareto evaluation across the parallel batch
        let mut winner_idx: Option<usize> = None;
        let mut hop_idx: Option<usize> = None;
        let mut batch_accepted_flags: Vec<(bool, f64, f64)> = Vec::with_capacity(evaluated.len());

        for (ei, (_cand, cand_report, _cand_metrics, cand_si)) in evaluated.iter().enumerate() {
            let cand_p0_routed = cand_report
                .priority_tier_stats
                .first()
                .map(|t| t.routed_connections)
                .unwrap_or(0);
            let delta_e = cand_si.si_energy - best_si.si_energy;
            let delta_si = cand_si.si_score - best_si.si_score;
            let conflict_ok = cand_report.conflict_cells <= best_report.conflict_cells;
            let p0_ok = cand_p0_routed >= best_p0_routed;

            let conflict_improved =
                cand_report.conflict_cells < best_report.conflict_cells && p0_ok;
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
            let accepted =
                conflict_improved || p0_breakthrough || comp_breakthrough || quality_improved;
            batch_accepted_flags.push((accepted, delta_e, delta_si));

            if accepted {
                let beats_prev_winner = match winner_idx {
                    None => true,
                    Some(wi) => {
                        let (_, ref wr, _, ref wsi) = evaluated[wi];
                        let w_p0 = wr
                            .priority_tier_stats
                            .first()
                            .map(|t| t.routed_connections)
                            .unwrap_or(0);
                        (
                            std::cmp::Reverse(cand_report.conflict_cells),
                            cand_p0_routed,
                            cand_report.routed_connections,
                            (cand_si.si_score * 100.0) as i64,
                            -(cand_si.si_energy * 10.0) as i64,
                        ) > (
                            std::cmp::Reverse(wr.conflict_cells),
                            w_p0,
                            wr.routed_connections,
                            (wsi.si_score * 100.0) as i64,
                            -(wsi.si_energy * 10.0) as i64,
                        )
                    }
                };
                if beats_prev_winner {
                    winner_idx = Some(ei);
                }
            } else if chain_depth < 3
                && cand_report.conflict_cells == 0
                && cand_report.completion_pct + 1.8 >= best_report.completion_pct
            {
                let better_hop = match hop_idx {
                    None => true,
                    Some(hi) => {
                        let (_, ref hr, _, ref hsi) = evaluated[hi];
                        (cand_report.routed_connections, (cand_si.si_score * 100.0) as i64)
                            > (hr.routed_connections, (hsi.si_score * 100.0) as i64)
                    }
                };
                if better_hop {
                    hop_idx = Some(ei);
                }
            }
        }

        // Log every evaluated candidate in deterministic order & update MAP-Elites + NSGA-III Pareto Archive!
        let elapsed_now = co_start.elapsed().as_secs_f64();
        let mut evaluated_opt: Vec<Option<_>> = evaluated.into_iter().map(Some).collect();
        let eval_len = evaluated_opt.len();
        for ei in 0..eval_len {
            let (accepted, delta_e, delta_si) = batch_accepted_flags[ei];
            let (cand, cand_report, cand_metrics, cand_si) =
                evaluated_opt[ei].as_ref().unwrap();
            let qd_state = QdEliteState {
                label: format!("R{:03}:{}", cand.cand_round, cand.action_label),
                seed_origin: cand.seed_origin.clone(),
                board: cand.board.clone(),
                report: cand_report.clone(),
                metrics: cand_metrics.clone(),
                si: cand_si.clone(),
            };
            let qd_outcome = me_archive.insert(
                qd_state.descriptor(),
                qd_state.map_elites_fitness(),
                qd_state.clone(),
            );
            if cand_report.conflict_cells <= best_report.conflict_cells {
                update_nsga3_pareto_pool(&mut pareto_pool, qd_state, 12);
            }

            let is_winner = winner_idx == Some(ei);
            let is_hop = winner_idx.is_none() && consecutive_rejects >= 2 && hop_idx == Some(ei);
            let status_tag = if is_winner {
                "ACCEPT"
            } else if accepted {
                "alt-ok"
            } else if matches!(qd_outcome, MapElitesInsertOutcome::NewNiche { .. }) {
                "QD-new"
            } else if matches!(qd_outcome, MapElitesInsertOutcome::ImprovedNiche { .. }) {
                "QD-up"
            } else if is_hop {
                "hop->"
            } else {
                "reject"
            };
            rounds.push(CoOptRoundLog {
                round: cand.cand_round,
                direction_action: cand.action_label.into(),
                components_spun: cand.spun,
                components_nudged: cand.nudged,
                components_shoved: cand.shoved,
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
                accepted: is_winner,
            });
            eprintln!(
                "  [co-opt R{:03}/{} x{}] {:<16} comp={:5.1}%({:3}) conf={} wire={:6.1}mm vias={:3} SI={:5.2}({:+5.2}) E={:7.1} {:<6} | {:.1}s",
                cand.cand_round,
                co_cfg.max_rounds,
                eval_len,
                cand.action_label,
                cand_report.completion_pct,
                cand_report.routed_connections,
                cand_report.conflict_cells,
                cand_report.total_wire_length_mm,
                cand_report.total_vias,
                cand_si.si_score,
                delta_si,
                cand_si.si_energy,
                status_tag,
                elapsed_now,
            );
        }

        if let Some(wi) = winner_idx {
            let (cand, cand_report, cand_metrics, cand_si) =
                evaluated_opt[wi].take().unwrap();
            if cand.from_stepping_stone {
                stepping_stone_accepts += 1;
            }
            winning_seed_label = cand.seed_origin.clone();
            last_round_moves = cand.round_moves;
            best_board = cand.board.clone();
            best_report = cand_report;
            best_metrics = cand_metrics.clone();
            best_si = cand_si;
            working_board = cand.board;
            working_metrics = cand_metrics;
            working_seed_origin = cand.seed_origin;
            chain_depth = 0;
            total_spun += cand.spun;
            total_nudged += cand.nudged;
            total_shoved += cand.shoved;
            consecutive_rejects = 0;

            for &(cid, dx, dy, drot) in &last_round_moves {
                momentum.insert(cid, (dx, dy, drot));
            }
            mode = if !unrouted_names.is_empty() && (round / eval_len.max(1) as u32) % 2 == 1 {
                SearchMode::CorridorShove
            } else {
                SearchMode::Forward
            };
        } else {
            consecutive_rejects += eval_len as u32;
            if consecutive_rejects >= 3 && chain_depth < 3 {
                if let Some(hi) = hop_idx {
                    let (cand, _hr, cand_metrics, _hsi) = evaluated_opt[hi].take().unwrap();
                    last_round_moves = cand.round_moves;
                    working_board = cand.board;
                    working_metrics = cand_metrics;
                    working_seed_origin = cand.seed_origin;
                    chain_depth += 1;
                } else if me_archive.occupied_cells() >= 2 {
                    // Pivot working trajectory onto a fresh MAP-Elites stepping-stone basin!
                    let best_cid = me_archive.best_cell().map(|c| c.cell_id);
                    if let Some((_cid, elite)) =
                        me_archive.select_stepping_stone((round as u64).wrapping_mul(97), best_cid)
                    {
                        working_board = elite.board.clone();
                        working_metrics = elite.metrics.clone();
                        working_seed_origin = elite.seed_origin.clone();
                        chain_depth += 1;
                    } else {
                        working_board = best_board.clone();
                        working_metrics = best_metrics.clone();
                        working_seed_origin = winning_seed_label.clone();
                        chain_depth = 0;
                    }
                } else {
                    working_board = best_board.clone();
                    working_metrics = best_metrics.clone();
                    working_seed_origin = winning_seed_label.clone();
                    chain_depth = 0;
                }
            } else {
                working_board = best_board.clone();
                working_metrics = best_metrics.clone();
                working_seed_origin = winning_seed_label.clone();
                chain_depth = 0;
            }

            mode = match mode {
                SearchMode::Forward => SearchMode::ReverseOrtho,
                SearchMode::ReverseOrtho => {
                    if !unrouted_names.is_empty() {
                        SearchMode::CorridorShove
                    } else {
                        SearchMode::Forward
                    }
                }
                SearchMode::CorridorShove => SearchMode::EscapeShake,
                SearchMode::EscapeShake => SearchMode::Forward,
            };
        }

        round += eval_len as u32;
        if consecutive_rejects >= co_cfg.patience.max(1) {
            break;
        }
    }

    // Final full-convergence routing pass: M4-4 + M6-1 Rayon Multi-Elite Parallel Pareto Final Polish!
    // Evaluates 3 complementary convergence profiles on `best_board` PLUS (when available) the top
    // distinct NSGA-III Pareto-front sibling board concurrently across CPU cores!
    let pre_polish_board = best_board.clone();
    if co_cfg.capture_stage_snapshots {
        stage_snapshots.push(("06_route_after_coopt".into(), pre_polish_board.clone()));
    }
    let best_sig = (
        best_report.conflict_cells,
        best_report.routed_connections,
        best_report.total_vias,
        (best_report.total_wire_length_mm * 10.0).round() as i64,
        (best_si.si_score * 100.0).round() as i64,
    );
    let distinct_pareto_sibling: Option<(String, CanonicalBoard)> = pareto_pool
        .iter()
        .filter(|e| e.report.conflict_cells == 0 && e.signature() != best_sig)
        .max_by_key(|e| {
            // Favor highest SI + high completion sibling from a different Pareto basin
            (
                e.p0_routed(),
                (e.si.si_score * 100.0) as i64,
                e.report.routed_connections,
            )
        })
        .map(|e| (e.seed_origin.clone(), e.board.clone()));

    let mut polish_jobs: Vec<(String, CanonicalBoard, RouteConfig)> = vec![
        (winning_seed_label.clone(), pre_polish_board.clone(), route_cfg),
        (
            winning_seed_label.clone(),
            pre_polish_board.clone(),
            RouteConfig {
                max_pathfinder_iters: route_cfg.max_pathfinder_iters.min(18),
                use_gpu_wavefront: false,
                use_mcf_escape: true,
                ..route_cfg
            },
        ),
        (
            winning_seed_label.clone(),
            pre_polish_board,
            RouteConfig {
                max_pathfinder_iters: route_cfg.max_pathfinder_iters.min(14),
                max_astar_expansions: route_cfg.max_astar_expansions.min(36_000),
                use_gpu_wavefront: false,
                use_mcf_escape: true,
                ..route_cfg
            },
        ),
    ];
    if let Some((sib_origin, sib_board)) = distinct_pareto_sibling {
        polish_jobs.push((
            sib_origin,
            sib_board,
            RouteConfig {
                max_pathfinder_iters: route_cfg.max_pathfinder_iters.min(18),
                use_gpu_wavefront: false,
                use_mcf_escape: true,
                ..route_cfg
            },
        ));
    }

    let capture_sub = co_cfg.capture_stage_snapshots;
    let polish_results: Vec<_> = polish_jobs
        .into_par_iter()
        .filter_map(|(origin, mut b, cfg)| {
            let mut job_snaps: Vec<(String, CanonicalBoard)> = Vec::new();
            let (rep, mets) = route_board_in_place_with_snapshots(
                &mut b,
                semantics,
                cfg,
                if capture_sub { Some(&mut job_snaps) } else { None },
            )?;
            let si = evaluate_board_si(&b, semantics, &rep, &mets);
            Some((origin, b, rep, mets, si, job_snaps))
        })
        .collect();
    let gpu_wf_info: Option<(String, usize)> = polish_results.iter().find_map(|(_, _, r, _, _, _)| {
        r.gpu_wavefront_backend
            .as_ref()
            .map(|b| (b.clone(), r.gpu_wavefront_queries))
    });
    if let Some((chosen_origin, chosen_board, mut chosen_rep, chosen_mets, chosen_si, chosen_snaps)) =
        polish_results.into_iter().max_by_key(|(_, _, rep, _, si, _)| {
            let p0 = rep
                .priority_tier_stats
                .first()
                .map(|t| t.routed_connections)
                .unwrap_or(0);
            (
                std::cmp::Reverse(rep.conflict_cells),
                std::cmp::Reverse(rep.same_layer_crossings),
                p0,
                rep.routed_connections,
                rep.diff_pairs_matched,
                (si.si_score * 100.0) as i64,
            )
        })
    {
        if chosen_rep.gpu_wavefront_backend.is_none() {
            if let Some((backend, q_cnt)) = gpu_wf_info {
                chosen_rep.gpu_wavefront_backend = Some(backend);
                chosen_rep.gpu_wavefront_queries = q_cnt;
            }
        }
        winning_seed_label = chosen_origin;
        best_board = chosen_board;
        best_report = chosen_rep;
        best_si = chosen_si;
        stage_snapshots.extend(chosen_snaps);
        let final_elite = QdEliteState {
            label: "FinalPolished".into(),
            seed_origin: winning_seed_label.clone(),
            board: best_board.clone(),
            report: best_report.clone(),
            metrics: chosen_mets,
            si: best_si.clone(),
        };
        me_archive.insert(
            final_elite.descriptor(),
            final_elite.map_elites_fitness(),
            final_elite.clone(),
        );
        update_nsga3_pareto_pool(&mut pareto_pool, final_elite, 12);
    }

    let mut pareto_frontier: Vec<CoOptParetoEntry> =
        pareto_pool.iter().map(QdEliteState::to_pareto_entry).collect();
    pareto_frontier.sort_by(|a, b| {
        a.conflict_cells
            .cmp(&b.conflict_cells)
            .then_with(|| b.routed_connections.cmp(&a.routed_connections))
            .then_with(|| b.si_score.total_cmp(&a.si_score))
    });

    let qd_summary = CoOptQdSummary {
        initial_seeds_evaluated,
        winning_seed_label,
        map_elites_occupied: me_archive.occupied_cells(),
        map_elites_total: me_archive.total_cells(),
        map_elites_coverage_pct: me_archive.coverage_pct(),
        qd_score: me_archive.qd_score(),
        stepping_stone_evaluations,
        stepping_stone_accepts,
        pareto_front_size: pareto_frontier.len(),
        pareto_frontier,
    };

    let (oos_comp_mae, oos_si_mae, oos_pearson_r) = gnn_surrogate.out_of_sample_metrics();
    let avg_gnn_infer_us = gnn_total_infer_us / (gnn_total_inferences.max(1) as f64);
    let gnn_summary = CoOptGnnSummary {
        candidates_generated: gnn_generated_total,
        candidates_screened_out: gnn_screened_out_total,
        exact_physics_verifications: gnn_exact_verifications,
        online_rls_updates: gnn_surrogate.num_observations(),
        out_of_sample_completion_mae: oos_comp_mae,
        out_of_sample_si_mae: oos_si_mae,
        out_of_sample_pearson_r: oos_pearson_r,
        avg_inference_us: avg_gnn_infer_us,
    };
    if gnn_summary.candidates_screened_out > 0 {
        eprintln!(
            "  [co-opt GNN-RLS] generated={} screened_out={} exact_verified={} rls_updates={} oos_comp_MAE={:.2}% oos_SI_MAE={:.2} r={:.3} avg_infer={:.0}us",
            gnn_summary.candidates_generated,
            gnn_summary.candidates_screened_out,
            gnn_summary.exact_physics_verifications,
            gnn_summary.online_rls_updates,
            gnn_summary.out_of_sample_completion_mae,
            gnn_summary.out_of_sample_si_mae,
            gnn_summary.out_of_sample_pearson_r,
            gnn_summary.avg_inference_us,
        );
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
        qd_archive: Some(qd_summary),
        gnn_surrogate: Some(gnn_summary),
        rounds,
        final_si: best_si,
        final_route: best_report,
    };

    Some((best_board, report, stage_snapshots))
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
            | ComponentRole::RfModule
            | ComponentRole::RfJack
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
