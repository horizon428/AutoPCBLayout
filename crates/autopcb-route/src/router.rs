//! PathFinder Negotiated Congestion 8-direction 45° A* Multi-Pin Router,
//! Collinear Segment Simplifier, Dual-Side GND Pour & Return-Path Stitching Vias.

use crate::diff_meander::{
    detect_differential_pairs, diff_companion_step_cost, match_differential_pairs_in_place,
};
use crate::em_fields::EmFieldGrid;
use crate::grid::{GridPt, RoutingGrid, OWNER_FREE, OWNER_HARD_BLOCK};
use crate::legalize_copper::legalize_routed_copper;
use crate::post_emc::harden_post_route_emc_and_silkscreen;
use crate::topology::{synthesize_net_topology, SignalTopologyKind};
use autopcb_geom::{Nm, Point2, PolygonWithHoles, Segment2};
use autopcb_ir::{
    CanonicalBoard, CopperZone, KeepoutKind, NetId, PadId, ThermalReliefSpec, Track,
    TrackGeometry, Via,
};
use autopcb_place::geometry::BoardPolygon;
use autopcb_semantic::{PriorityTier, SemanticAnalysis};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Routing engine configuration parameters.
#[derive(Copy, Clone, Debug)]
pub struct RouteConfig {
    pub grid_step_mm: f32,
    pub max_pathfinder_iters: u32,
    pub signal_width_um: i64,
    pub power_width_um: i64,
    pub rf_width_um: i64,
    pub via_od_um: i64,
    pub via_drill_um: i64,
    pub add_gnd_pour_and_stitching: bool,
    pub enable_shove_and_gloss: bool,
    pub legalize_copper_drc: bool,
    pub max_astar_expansions: usize,
}

impl Default for RouteConfig {
    fn default() -> Self {
        Self {
            grid_step_mm: 0.20,
            max_pathfinder_iters: 24,
            signal_width_um: 150, // P3 general signals & fine-pitch QFN escape stubs
            power_width_um: 350,  // P1 logic power rails (+3.3V / NB1.8V / +1.1V); high-current trunks use 500um
            rf_width_um: 500,     // P0 RF 50-Ohm feed & high-current power trunks
            via_od_um: 580,       // 0.58 mm OD / 0.30 mm drill -> 0.140mm annular ring (>= 0.130mm JLCPCB rule!)
            via_drill_um: 300,
            add_gnd_pour_and_stitching: true,
            enable_shove_and_gloss: true,
            legalize_copper_drc: true,
            max_astar_expansions: 56_000,
        }
    }
}

/// Trace count & copper length grouped by physical trace width tier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WidthTierStat {
    pub label: String,
    pub width_mm: f64,
    pub track_count: usize,
    pub total_len_mm: f64,
}

/// Routing completion breakdown per SI priority tier (`P0..P3`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PriorityTierStat {
    pub tier: String,
    pub net_count: usize,
    pub fully_routed_nets: usize,
    pub total_connections: usize,
    pub routed_connections: usize,
    pub total_vias: usize,
}

/// Per-net routing telemetry used by both reporting and Place+Route Co-Optimization.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NetRouteMetric {
    pub net_name: String,
    #[serde(default)]
    pub priority_tier: String,
    #[serde(default)]
    pub width_mm: f64,
    pub pin_count: usize,
    pub routed_connections: usize,
    pub total_connections: usize,
    pub routed_len_mm: f64,
    pub manhattan_len_mm: f64,
    pub detour_ratio: f64,
    pub via_count: usize,
    pub conflicted: bool,
}

/// Summary report of a completed routing pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteReport {
    pub total_signal_nets: usize,
    pub fully_routed_nets: usize,
    pub total_connections: usize,
    pub routed_connections: usize,
    pub completion_pct: f64,
    pub conflict_cells: usize,
    pub total_track_segments: usize,
    pub total_wire_length_mm: f64,
    pub total_vias: usize,
    pub gnd_stitching_vias: usize,
    #[serde(default)]
    pub companion_return_vias: usize,
    pub gnd_pour_zones: usize,
    pub avg_detour_ratio: f64,
    pub pathfinder_iters: u32,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub traces_shoved: usize,
    #[serde(default)]
    pub traces_glossed: usize,
    #[serde(default)]
    pub bends_removed: usize,
    #[serde(default)]
    pub copper_legalized_nudges: usize,
    #[serde(default)]
    pub copper_legalized_bows: usize,
    #[serde(default)]
    pub copper_legalized_trims: usize,
    #[serde(default)]
    pub same_layer_crossings: usize,
    #[serde(default)]
    pub fly_by_nets: usize,
    #[serde(default)]
    pub balanced_tree_nets: usize,
    #[serde(default)]
    pub diff_pairs_matched: usize,
    #[serde(default)]
    pub diff_meanders_inserted: usize,
    #[serde(default)]
    pub diff_max_skew_mm: f64,
    #[serde(default)]
    pub dead_copper_removed: usize,
    #[serde(default)]
    pub silkscreen_relocated: usize,
    #[serde(default)]
    pub silkscreen_clipped: usize,
    #[serde(default)]
    pub width_tier_stats: Vec<WidthTierStat>,
    #[serde(default)]
    pub priority_tier_stats: Vec<PriorityTierStat>,
    pub worst_nets: Vec<NetRouteMetric>,
}

/// Internal routed representation of one electrical net during PathFinder iterations.
#[derive(Clone, Debug)]
struct RoutedNet {
    net_id: NetId,
    dense_id: i32,
    net_name: String,
    priority_tier: PriorityTier,
    width_um: u16,
    /// Strict top-only (0-via) for RF 50-Ohm feed.
    is_rf_top_only: bool,
    /// Soft top-only preference (high via penalty) for Crystal/Clock nets.
    prefer_top_layer: bool,
    /// M3-T1 physics parameters from Pre-Layout Analytical Physics Compiler.
    protect_corridor: bool,
    aggressor_strength: f32,
    victim_sensitivity: f32,
    pad_ids: Vec<PadId>,
    entries: Vec<GridPt>,
    /// MST connection pairs `(i, j)` indexing `entries` / `pad_ids`.
    mst_pairs: Vec<(usize, usize)>,
    /// Routed grid paths per MST pair (`None` if unrouted).
    paths: Vec<Option<Vec<GridPt>>>,
    /// If true for pair `pi`, that tight branch automatically necked down to `200um`/`150um` to squeeze through pads.
    pair_necked: Vec<bool>,
    /// Exact `(cell_idx, half_width_um)` pairs marked in `grid.dyn_occ` by this net.
    claimed_cells: Vec<(usize, u16)>,
    /// Exact core cells currently stamped into `EmFieldGrid` (guarantees balanced unclaim).
    em_core_cells: Vec<usize>,
    /// Core cells belonging strictly to this net's routed paths (used for 0-cost Steiner sharing).
    core_cells: HashSet<usize>,
    /// Via locations `(gx, gy)` used by this net.
    vias: Vec<(u16, u16)>,
}

/// Compact per-net electromagnetic & priority parameters passed into A*.
#[derive(Copy, Clone, Debug)]
struct AstarEmParams {
    protect_corridor: bool,
    aggressor_strength: f32,
    victim_sensitivity: f32,
}

#[derive(Copy, Clone)]
struct HeapNode {
    f_cost: f32,
    g_cost: f32,
    idx: usize,
}
impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_cost == other.f_cost && self.idx == other.idx
    }
}
impl Eq for HeapNode {}
impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_cost
            .total_cmp(&self.f_cost)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}
impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Executes full multi-stage PathFinder 45° routing + dual-side GND pour & stitching on `board`.
/// Mutates `board.tracks`, `board.vias`, and `board.zones` cleanly (replacing prior routed copper).
pub fn route_board_in_place(
    board: &mut CanonicalBoard,
    semantics: &SemanticAnalysis,
    config: RouteConfig,
) -> Option<(RouteReport, Vec<NetRouteMetric>)> {
    let t0 = std::time::Instant::now();
    board.tracks.clear();
    board.vias.clear();
    board.zones.retain(|_, z| !z.vendor_uuid.as_deref().is_some_and(|u| u.starts_with("autopcb_gnd_")));

    let mut grid = RoutingGrid::build(board, config.grid_step_mm)?;
    let mut em_fields = EmFieldGrid::build(board, semantics, &grid);

    // 1. Collect all non-GND multi-pin nets (GND is handled via Dual-Side Copper Pour + Stitching Vias!)
    let mut net_pads: HashMap<NetId, Vec<PadId>> = HashMap::new();
    for (pid, pad) in &board.pads {
        if let Some(nid) = pad.net {
            if !semantics.global_gnd_nets.contains(&nid) {
                net_pads.entry(nid).or_default().push(pid);
            }
        }
    }

    // Detect RF 50-Ohm feed nets & differential pairs (intent + canonical naming!)
    let diff_pairs = detect_differential_pairs(board, semantics, config.grid_step_mm);
    let mut diff_net_names = HashSet::new();
    let mut diff_net_ids = HashSet::new();
    let mut diff_companion_map: HashMap<NetId, (NetId, f32)> = HashMap::new();
    for dp in &diff_pairs {
        diff_net_ids.insert(dp.pos_net);
        diff_net_ids.insert(dp.neg_net);
        diff_net_names.insert(board.net_name(Some(dp.pos_net)).to_ascii_uppercase());
        diff_net_names.insert(board.net_name(Some(dp.neg_net)).to_ascii_uppercase());
        diff_companion_map.insert(dp.neg_net, (dp.pos_net, dp.target_pitch_cells));
    }
    let mut rf_net_ids = HashSet::new();
    for (&cid, cs) in &semantics.components {
        if matches!(
            cs.role,
            autopcb_semantic::ComponentRole::Antenna | autopcb_semantic::ComponentRole::RfJack
        ) {
            for &pid in &board.components[cid].pads {
                if let Some(nid) = board.pads[pid].net {
                    if !semantics.global_gnd_nets.contains(&nid) {
                        rf_net_ids.insert(nid);
                    }
                }
            }
        }
    }

    let mut net_half_w_um: Vec<u16> = vec![75; grid.dense_to_net.len().max(1)];
    let mut routed_nets: Vec<RoutedNet> = Vec::new();
    let mut fly_by_nets = 0usize;
    let mut balanced_tree_nets = 0usize;
    for (nid, pids) in net_pads {
        if pids.len() < 2 {
            continue;
        }
        let Some(&dense_id) = grid.net_to_dense.get(&nid) else {
            continue;
        };
        let net_name = board.net_name(Some(nid)).to_string();
        let is_rf = rf_net_ids.contains(&nid);
        let is_pwr = semantics.power_nets.contains(&nid);

        let (priority_tier, width_um, is_rf_top_only, prefer_top_layer) =
            if let Some(rule) = semantics.net_rules.get(&nid) {
                let w = rule.width_um.clamp(140, 600) as u16;
                let hard_top = is_rf || (rule.top_only_preferred && w >= 450);
                let soft_top = rule.top_only_preferred && !hard_top;
                (rule.tier, w, hard_top, soft_top)
            } else if is_rf {
                (
                    PriorityTier::P0CriticalSiRf,
                    config.rf_width_um.clamp(140, 600) as u16,
                    true,
                    false,
                )
            } else if is_pwr {
                (
                    PriorityTier::P1PowerTrunk,
                    config.power_width_um.clamp(140, 600) as u16,
                    false,
                    false,
                )
            } else {
                (
                    PriorityTier::P3Standard,
                    config.signal_width_um.clamp(140, 600) as u16,
                    false,
                    false,
                )
            };

        if (dense_id as usize) < net_half_w_um.len() {
            net_half_w_um[dense_id as usize] = width_um / 2;
        }

        let mut valid_pids = Vec::with_capacity(pids.len());
        let mut entries = Vec::with_capacity(pids.len());
        for pid in pids {
            if let Some(ep) = grid.find_pad_entry(board, pid, dense_id) {
                valid_pids.push(pid);
                entries.push(ep);
            }
        }
        if entries.len() < 2 {
            continue;
        }

        let (topo_kind, mst_pairs) = synthesize_net_topology(
            board,
            semantics,
            nid,
            &net_name,
            priority_tier,
            &valid_pids,
            &entries,
        );
        if topo_kind == SignalTopologyKind::FlyByDaisyChain {
            fly_by_nets += 1;
        } else if topo_kind == SignalTopologyKind::BalancedTree {
            balanced_tree_nets += 1;
        }
        let pair_cnt = mst_pairs.len();
        let (protect_corridor, aggressor_strength, victim_sensitivity) =
            if let Some(prof) = semantics.physics.net_profiles.get(&nid) {
                (
                    prof.protect_return_corridor,
                    prof.aggressor_strength,
                    prof.victim_sensitivity,
                )
            } else {
                (
                    priority_tier == PriorityTier::P0CriticalSiRf,
                    1.0,
                    1.0,
                )
            };
        routed_nets.push(RoutedNet {
            net_id: nid,
            dense_id,
            net_name,
            priority_tier,
            width_um,
            is_rf_top_only,
            prefer_top_layer,
            protect_corridor,
            aggressor_strength,
            victim_sensitivity,
            pad_ids: valid_pids,
            entries,
            mst_pairs,
            paths: vec![None; pair_cnt],
            pair_necked: vec![false; pair_cnt],
            claimed_cells: Vec::new(),
            em_core_cells: Vec::new(),
            core_cells: HashSet::new(),
            vias: Vec::new(),
        });
    }

    // Strict SI Priority Ordering:
    // 0: P0 Critical SI/RF (RF 50Ω -> USB Diff -> Crystal -> QSPI)
    // 1: P1 Short High-Current Power Trunks (<= 7 pins: VBUS, CRBAT, Buck SW)
    // 2: P2 Bus Interface (GPIO / USIM / I2C / UART / SWD — escape MCU cleanly before wide multi-pin rails!)
    // 3: P1 High-Fanout Multi-Pin Logic Power Rails (+3.3V / +1.8V / VLIBAT >= 8 pins)
    // 4: P3 Standard Signals
    routed_nets.sort_by(|a, b| {
        let route_stage = |rn: &RoutedNet| -> u8 {
            match rn.priority_tier {
                PriorityTier::P0CriticalSiRf => 0,
                PriorityTier::P1PowerTrunk => {
                    if rn.entries.len() <= 7 {
                        1
                    } else {
                        3
                    }
                }
                PriorityTier::P2BusInterface => 2,
                PriorityTier::P3Standard => 4,
            }
        };
        let sub_prio = |rn: &RoutedNet| -> u8 {
            if rn.is_rf_top_only {
                0
            } else if diff_net_ids.contains(&rn.net_id)
                || diff_net_names.contains(&rn.net_name.to_ascii_uppercase())
            {
                // Route pos leg immediately before neg leg so neg receives live parallel co-routing guidance!
                if diff_companion_map.contains_key(&rn.net_id) {
                    2
                } else {
                    1
                }
            } else if rn.prefer_top_layer {
                3
            } else if rn.width_um >= 450 {
                4
            } else if rn.width_um >= 300 {
                5
            } else if rn.entries.len() <= 3 {
                6
            } else {
                7
            }
        };
        let span = |rn: &RoutedNet| -> i32 {
            let (mut x0, mut x1, mut y0, mut y1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
            for e in &rn.entries {
                x0 = x0.min(e.x as i32);
                x1 = x1.max(e.x as i32);
                y0 = y0.min(e.y as i32);
                y1 = y1.max(e.y as i32);
            }
            (x1 - x0) + (y1 - y0)
        };
        route_stage(a)
            .cmp(&route_stage(b))
            .then_with(|| sub_prio(a).cmp(&sub_prio(b)))
            .then_with(|| span(a).cmp(&span(b)))
            .then_with(|| a.net_name.cmp(&b.net_name))
    });

    // Reusable A* scratch buffers (zero heap allocation inside A*!)
    let total_cells = grid.layers * grid.ny * grid.nx;
    let mut g_score = vec![f32::MAX; total_cells];
    let mut came_from = vec![u32::MAX; total_cells];
    let mut came_dir = vec![255u8; total_cells];
    let mut visited_stamp = vec![0u32; total_cells];
    let mut cur_stamp = 1u32;
    let mut heap: BinaryHeap<HeapNode> = BinaryHeap::with_capacity(4096);

    // 2. PathFinder Negotiated Congestion Iterations
    let mut pres_cost = 1.6f32;
    let mut iters_run = 0u32;

    for iter in 0..config.max_pathfinder_iters {
        iters_run = iter + 1;
            // On the final pass, disallow soft-sharing to force strict DRC-clean routing;
            // allow 18 iterations so negotiated congestion cleanly resolves every single crossing!
            let allow_soft_sharing = iter + 2 < config.max_pathfinder_iters;
        let mut rerouted_any = false;

        let net_id_to_ridx: HashMap<NetId, usize> = routed_nets
            .iter()
            .enumerate()
            .map(|(i, r)| (r.net_id, i))
            .collect();
        let n_nets_len = routed_nets.len();

        for r_idx in 0..n_nets_len {
            let needs_route = if iter == 0 {
                true
            } else {
                let rn = &routed_nets[r_idx];
                let has_unrouted = rn.paths.iter().any(Option::is_none);
                has_unrouted || has_net_clearance_conflict(&grid, rn, &net_half_w_um)
            };
            if !needs_route {
                continue;
            }
            rerouted_any = true;

            // Gather live companion differential leg path (if routing the `neg` leg of a diff pair!)
            let diff_guide: Option<(Vec<GridPt>, f32)> = diff_companion_map
                .get(&routed_nets[r_idx].net_id)
                .and_then(|&(pos_nid, pitch)| {
                    let &pidx = net_id_to_ridx.get(&pos_nid)?;
                    let pts: Vec<GridPt> = routed_nets[pidx]
                        .paths
                        .iter()
                        .flatten()
                        .flat_map(|p| p.iter().copied())
                        .collect();
                    if pts.is_empty() {
                        None
                    } else {
                        Some((pts, pitch))
                    }
                });
            let diff_guide_ref = diff_guide.as_ref().map(|(v, p)| (v.as_slice(), *p));

            let rn = &mut routed_nets[r_idx];
            // Rip-up current occupancy of this net (both routing grid & EM potential fields)
            unclaim_net(&mut grid, &mut em_fields, rn);

            // Route every topology edge (treating already-routed core cells of THIS net as 0-cost Steiner targets!)
            let mut new_paths = vec![None; rn.mst_pairs.len()];
            let mut new_necked = vec![false; rn.mst_pairs.len()];
            rn.core_cells.clear();
            let my_hw_um = rn.width_um / 2;
            let em_params = AstarEmParams {
                protect_corridor: rn.protect_corridor,
                aggressor_strength: rn.aggressor_strength,
                victim_sensitivity: rn.victim_sensitivity,
            };
            // Howard Johnson §5.3.1.5: moderate bend cost during initial routing so return-corridor
            // continuity & crosstalk avoidance dominate cosmetic straightness (45° Glossing cleans up later).
            let init_bend_pen = 0.20f32;
            for (pi, &(ia, ib)) in rn.mst_pairs.iter().enumerate() {
                let start = rn.entries[ia];
                let goal = rn.entries[ib];
                cur_stamp = cur_stamp.wrapping_add(1);
                if cur_stamp == 0 {
                    visited_stamp.fill(0);
                    cur_stamp = 1;
                }
                let mut path = astar_route_pair(
                    &grid,
                    &em_fields,
                    em_params,
                    diff_guide_ref,
                    start,
                    goal,
                    rn.dense_id,
                    my_hw_um,
                    &net_half_w_um,
                    rn.is_rf_top_only,
                    rn.prefer_top_layer,
                    &rn.core_cells,
                    pres_cost,
                    allow_soft_sharing,
                    init_bend_pen,
                    0.0,
                    config.max_astar_expansions,
                    &mut g_score,
                    &mut came_from,
                    &mut came_dir,
                    &mut visited_stamp,
                    cur_stamp,
                    &mut heap,
                );
                // Automatic neck-down fallback: if a wide (>= 300um) power trunk cannot squeeze through
                // a tight QFN pin field at full width, retry that branch at 200um neck-down!
                if path.is_none() && rn.width_um >= 300 && !rn.is_rf_top_only {
                    cur_stamp = cur_stamp.wrapping_add(1);
                    if cur_stamp == 0 {
                        visited_stamp.fill(0);
                        cur_stamp = 1;
                    }
                    path = astar_route_pair(
                        &grid,
                        &em_fields,
                        em_params,
                        diff_guide_ref,
                        start,
                        goal,
                        rn.dense_id,
                        100, // 200um neck-down
                        &net_half_w_um,
                        false,
                        false,
                        &rn.core_cells,
                        pres_cost,
                        allow_soft_sharing,
                        init_bend_pen,
                        0.0,
                        config.max_astar_expansions,
                        &mut g_score,
                        &mut came_from,
                        &mut came_dir,
                        &mut visited_stamp,
                        cur_stamp,
                        &mut heap,
                    );
                    if path.is_some() {
                        new_necked[pi] = true;
                    }
                }
                if let Some(ref pts) = path {
                    for pt in pts {
                        rn.core_cells
                            .insert(grid.idx(pt.layer as usize, pt.y as usize, pt.x as usize));
                    }
                }
                new_paths[pi] = path;
            }
            rn.paths = new_paths;
            rn.pair_necked = new_necked;
            claim_net(&mut grid, &mut em_fields, rn);
        }

        // Count remaining conflict cells & update PathFinder history costs
        let mut conflicts = 0usize;
        let mut unrouted = 0usize;
        for rn in &routed_nets {
            unrouted += rn.paths.iter().filter(|p| p.is_none()).count();
            for (pi, path_opt) in rn.paths.iter().enumerate() {
                let Some(path) = path_opt else { continue };
                let eff_hw = if rn.pair_necked[pi] {
                    100
                } else {
                    rn.width_um / 2
                };
                for &pt in path {
                    let (ok, _) = check_cell_clearance(
                        &grid,
                        pt.layer as usize,
                        pt.y as usize,
                        pt.x as usize,
                        rn.dense_id,
                        eff_hw,
                        &net_half_w_um,
                    );
                    if !ok {
                        let c = grid.idx(pt.layer as usize, pt.y as usize, pt.x as usize);
                        grid.hist_cost[c] += 2.0;
                        conflicts += 1;
                    }
                }
            }
        }
        if conflicts == 0 && unrouted == 0 {
            break;
        }
        if !rerouted_any {
            break;
        }
        pres_cost = (pres_cost * 1.45).min(60.0);
    }

    // 2b & 2c. Quality-first 3-Pass Topological Trace Push-and-Shove + 2-Pass Whole-Board Trace Glossing!
    let mut traces_shoved = 0usize;
    let mut traces_glossed = 0usize;
    let mut bends_removed = 0usize;
    if config.enable_shove_and_gloss {
        for _ in 0..3 {
            let s = push_and_shove_unrouted_nets(
                &mut grid,
                &mut em_fields,
                &mut routed_nets,
                &net_half_w_um,
                config.max_astar_expansions,
                &mut g_score,
                &mut came_from,
                &mut came_dir,
                &mut visited_stamp,
                &mut cur_stamp,
                &mut heap,
            );
            traces_shoved += s;
            if s == 0 {
                break;
            }
        }
        for _ in 0..2 {
            let (glossed, bends) = gloss_and_straighten_all_nets(
                &mut grid,
                &mut em_fields,
                &mut routed_nets,
                &net_half_w_um,
                config.max_astar_expansions,
                &mut g_score,
                &mut came_from,
                &mut came_dir,
                &mut visited_stamp,
                &mut cur_stamp,
                &mut heap,
            );
            traces_glossed += glossed;
            bends_removed += bends;
            if glossed == 0 && bends == 0 {
                break;
            }
        }
    }

    // 2d. Strict Final Conflict Eviction Pass: guarantee ZERO overlapping/conflicted nets survive!
    for _ in 0..4 {
        let mut evicted_any = false;
        for rn in &mut routed_nets {
            if !has_net_clearance_conflict(&grid, rn, &net_half_w_um) {
                continue;
            }
            evicted_any = true;
            unclaim_net(&mut grid, &mut em_fields, rn);
            // 2d Strict Final Conflict Eviction: temporarily bypass soft EM bias so zero-DRC conflict clearance dominates 100%
            let saved_em = (rn.protect_corridor, rn.aggressor_strength, rn.victim_sensitivity);
            rn.protect_corridor = false;
            rn.aggressor_strength = 0.0;
            rn.victim_sensitivity = 0.0;
            let _ = reroute_net_strict(
                &grid,
                &em_fields,
                rn,
                &net_half_w_um,
                0.28,
                0.0,
                config.max_astar_expansions,
                &mut g_score,
                &mut came_from,
                &mut came_dir,
                &mut visited_stamp,
                &mut cur_stamp,
                &mut heap,
            );
            (rn.protect_corridor, rn.aggressor_strength, rn.victim_sensitivity) = saved_em;
            // Final absolute guarantee: if a branch still lands inside a foreign clearance halo at goal_idx,
            // drop ONLY that conflicting branch cleanly rather than leaving a DRC short!
            for (pi, path_opt) in rn.paths.iter_mut().enumerate() {
                if let Some(ref path) = path_opt {
                    let eff_hw = if rn.pair_necked[pi] {
                        100
                    } else {
                        rn.width_um / 2
                    };
                    let bad_track = path.iter().any(|pt| {
                        !check_cell_clearance(
                            &grid,
                            pt.layer as usize,
                            pt.y as usize,
                            pt.x as usize,
                            rn.dense_id,
                            eff_hw,
                            &net_half_w_um,
                        )
                        .0
                    });
                    let bad_via = path.windows(2).any(|w| {
                        w[0].layer != w[1].layer
                            && !check_via_clearance(
                                &grid,
                                w[1].y as usize,
                                w[1].x as usize,
                                rn.dense_id,
                            )
                            .0
                    });
                    if bad_track || bad_via {
                        *path_opt = None;
                    }
                }
            }
            rn.core_cells.clear();
            for path in rn.paths.iter().flatten() {
                for pt in path {
                    rn.core_cells
                        .insert(grid.idx(pt.layer as usize, pt.y as usize, pt.x as usize));
                }
            }
            claim_net(&mut grid, &mut em_fields, rn);
        }
        if !evicted_any {
            break;
        }
    }

    // 3. Emit simplified 45° Tracks & Vias into CanonicalBoard + compute exact per-net metrics
    let mut net_metrics = Vec::with_capacity(routed_nets.len());
    let mut total_conns = 0usize;
    let mut routed_conns = 0usize;
    let mut fully_routed_nets = 0usize;
    let mut total_wire_len_mm = 0.0f64;
    let mut total_vias = 0usize;
    let mut detour_sum = 0.0f64;
    let mut detour_cnt = 0usize;

    let is_fine_pitch_pad = |b: &CanonicalBoard, pid: PadId| -> bool {
        let pbb = b.pads[pid].world_bbox();
        pbb.width().to_mm_f64().min(pbb.height().to_mm_f64()) <= 0.35
    };

    // Buckets for width-stratified & SI priority-tier telemetry
    let mut width_buckets: std::collections::BTreeMap<u16, (usize, f64)> =
        std::collections::BTreeMap::new();
    let mut prio_buckets: [PriorityTierStat; 4] = [
        PriorityTierStat {
            tier: "P0_RF_Diff_Clk".into(),
            net_count: 0,
            fully_routed_nets: 0,
            total_connections: 0,
            routed_connections: 0,
            total_vias: 0,
        },
        PriorityTierStat {
            tier: "P1_Power_Trunk".into(),
            net_count: 0,
            fully_routed_nets: 0,
            total_connections: 0,
            routed_connections: 0,
            total_vias: 0,
        },
        PriorityTierStat {
            tier: "P2_Bus_Interface".into(),
            net_count: 0,
            fully_routed_nets: 0,
            total_connections: 0,
            routed_connections: 0,
            total_vias: 0,
        },
        PriorityTierStat {
            tier: "P3_Standard".into(),
            net_count: 0,
            fully_routed_nets: 0,
            total_connections: 0,
            routed_connections: 0,
            total_vias: 0,
        },
    ];

    for rn in &routed_nets {
        let mut net_routed_conns = 0usize;
        let mut net_len_mm = 0.0f64;
        let mut net_manh_mm = 0.0f64;
        let mut net_via_set: HashSet<(u16, u16)> = HashSet::new();

        for (pi, &(ia, ib)) in rn.mst_pairs.iter().enumerate() {
            total_conns += 1;
            let pa_world = board.pads[rn.pad_ids[ia]].position;
            let pb_world = board.pads[rn.pad_ids[ib]].position;
            let fine_a = is_fine_pitch_pad(board, rn.pad_ids[ia]);
            let fine_b = is_fine_pitch_pad(board, rn.pad_ids[ib]);
            let manh = ((pa_world.x.0 - pb_world.x.0).abs() + (pa_world.y.0 - pb_world.y.0).abs())
                as f64
                / 1_000_000.0;
            net_manh_mm += manh;

            let Some(ref path) = rn.paths[pi] else {
                continue;
            };
            routed_conns += 1;
            net_routed_conns += 1;

            let branch_w_um = if rn.pair_necked[pi] {
                rn.width_um.min(200)
            } else {
                rn.width_um
            };
            let branch_w_nm = Nm::from_um(branch_w_um as i64);
            let stub_a_um = if fine_a { branch_w_um.min(150) } else { branch_w_um };
            let stub_b_um = if fine_b { branch_w_um.min(150) } else { branch_w_um };

            // Connect exact physical pad A -> entry cell A (strictly guarded: must match entry A & <= 1.2mm!)
            let p_start = grid.cell_to_world_nm(path[0].x, path[0].y);
            let dist_a_mm = ((pa_world.x.0 - p_start.x.0) as f64 / 1_000_000.0)
                .hypot((pa_world.y.0 - p_start.y.0) as f64 / 1_000_000.0);
            if pa_world != p_start && path[0] == rn.entries[ia] && dist_a_mm <= 1.25 {
                let d_stub = emit_segment(
                    board,
                    rn.net_id,
                    path[0].layer,
                    Nm::from_um(stub_a_um as i64),
                    pa_world,
                    p_start,
                );
                net_len_mm += d_stub;
                let e = width_buckets.entry(stub_a_um).or_default();
                e.0 += 1;
                e.1 += d_stub;
            }
            // Simplify grid path into collinear 45° segments per layer + record vias
            let mut seg_start_idx = 0usize;
            for k in 1..path.len() {
                let prev = path[k - 1];
                let cur = path[k];
                if cur.layer != prev.layer {
                    // Flush segment on `prev.layer`
                    if k - 1 > seg_start_idx {
                        let a_nm = grid.cell_to_world_nm(path[seg_start_idx].x, path[seg_start_idx].y);
                        let b_nm = grid.cell_to_world_nm(prev.x, prev.y);
                        let d_seg = emit_segment(board, rn.net_id, prev.layer, branch_w_nm, a_nm, b_nm);
                        net_len_mm += d_seg;
                        let e = width_buckets.entry(branch_w_um).or_default();
                        e.0 += 1;
                        e.1 += d_seg;
                    }
                    net_via_set.insert((cur.x, cur.y));
                    seg_start_idx = k;
                } else if k - 1 > seg_start_idx {
                    let s0 = path[seg_start_idx];
                    let dx1 = (prev.x as i32 - s0.x as i32).signum();
                    let dy1 = (prev.y as i32 - s0.y as i32).signum();
                    let dx2 = (cur.x as i32 - prev.x as i32).signum();
                    let dy2 = (cur.y as i32 - prev.y as i32).signum();
                    if dx1 != dx2 || dy1 != dy2 {
                        let a_nm = grid.cell_to_world_nm(s0.x, s0.y);
                        let b_nm = grid.cell_to_world_nm(prev.x, prev.y);
                        let d_seg = emit_segment(board, rn.net_id, prev.layer, branch_w_nm, a_nm, b_nm);
                        net_len_mm += d_seg;
                        let e = width_buckets.entry(branch_w_um).or_default();
                        e.0 += 1;
                        e.1 += d_seg;
                        seg_start_idx = k - 1;
                    }
                }
            }
            let last = *path.last().unwrap();
            if path.len() - 1 > seg_start_idx {
                let a_nm = grid.cell_to_world_nm(path[seg_start_idx].x, path[seg_start_idx].y);
                let b_nm = grid.cell_to_world_nm(last.x, last.y);
                let d_seg = emit_segment(board, rn.net_id, last.layer, branch_w_nm, a_nm, b_nm);
                net_len_mm += d_seg;
                let e = width_buckets.entry(branch_w_um).or_default();
                e.0 += 1;
                e.1 += d_seg;
            }
            // Connect entry cell B -> exact physical pad B (strictly guarded: must match entry B & <= 1.2mm!)
            let p_end = grid.cell_to_world_nm(last.x, last.y);
            let dist_b_mm = ((pb_world.x.0 - p_end.x.0) as f64 / 1_000_000.0)
                .hypot((pb_world.y.0 - p_end.y.0) as f64 / 1_000_000.0);
            if pb_world != p_end && last == rn.entries[ib] && dist_b_mm <= 1.25 {
                let d_stub = emit_segment(
                    board,
                    rn.net_id,
                    last.layer,
                    Nm::from_um(stub_b_um as i64),
                    p_end,
                    pb_world,
                );
                net_len_mm += d_stub;
                let e = width_buckets.entry(stub_b_um).or_default();
                e.0 += 1;
                e.1 += d_stub;
            }
        }

        for &(vx, vy) in &net_via_set {
            let pos = grid.cell_to_world_nm(vx, vy);
            board.vias.insert(Via {
                net: Some(rn.net_id),
                position: pos,
                outer_diameter: Nm::from_um(config.via_od_um),
                drill_diameter: Nm::from_um(config.via_drill_um),
                start_layer: 0,
                end_layer: (grid.layers - 1) as u8,
                plating_thickness: Via::DEFAULT_PLATING_NM,
                vendor_uuid: None,
            });
        }

        let conflicted = has_net_clearance_conflict(&grid, rn, &net_half_w_um);
        let net_full = net_routed_conns == rn.mst_pairs.len() && !conflicted;
        if net_full {
            fully_routed_nets += 1;
        }
        let tier_idx = match rn.priority_tier {
            PriorityTier::P0CriticalSiRf => 0,
            PriorityTier::P1PowerTrunk => 1,
            PriorityTier::P2BusInterface => 2,
            PriorityTier::P3Standard => 3,
        };
        prio_buckets[tier_idx].net_count += 1;
        if net_full {
            prio_buckets[tier_idx].fully_routed_nets += 1;
        }
        prio_buckets[tier_idx].total_connections += rn.mst_pairs.len();
        prio_buckets[tier_idx].routed_connections += net_routed_conns;
        prio_buckets[tier_idx].total_vias += net_via_set.len();

        let detour = if net_manh_mm > 0.5 && net_routed_conns > 0 {
            let r = net_len_mm / net_manh_mm;
            detour_sum += r;
            detour_cnt += 1;
            r
        } else {
            1.0
        };
        total_wire_len_mm += net_len_mm;
        total_vias += net_via_set.len();

        net_metrics.push(NetRouteMetric {
            net_name: rn.net_name.clone(),
            priority_tier: prio_buckets[tier_idx].tier.clone(),
            width_mm: rn.width_um as f64 / 1000.0,
            pin_count: rn.entries.len(),
            routed_connections: net_routed_conns,
            total_connections: rn.mst_pairs.len(),
            routed_len_mm: net_len_mm,
            manhattan_len_mm: net_manh_mm,
            detour_ratio: detour,
            via_count: net_via_set.len(),
            conflicted,
        });
    }

    // Measure signal/power routing conflicts BEFORE adding GND stitching vias into `dyn_occ`!
    let conflict_cells: usize = routed_nets
        .iter()
        .filter(|rn| has_net_clearance_conflict(&grid, rn, &net_half_w_um))
        .count();

    // 3b. M3-T2 Differential Pair Flight-Time Skew Matching & Anti-Self-Coupling Meander (Johnson §6.10.2 & §12.8)
    let diff_match = if config.enable_shove_and_gloss && !diff_pairs.is_empty() {
        match_differential_pairs_in_place(board, semantics, &diff_pairs, 127)
    } else {
        crate::diff_meander::DiffMatchReport::default()
    };

    // 4. Dual-Side GND Copper Pour Zones (clipped clear of RF keepout!) + Companion Return Vias + Safe GND Stitching Vias
    let (gnd_pour_zones, gnd_stitching_vias, companion_return_vias) =
        if config.add_gnd_pour_and_stitching {
            add_gnd_pour_and_stitching_vias(
                board,
                semantics,
                &routed_nets,
                &mut grid,
                &mut em_fields,
                config,
            )
        } else {
            (0, 0, 0)
        };

    // 5. Continuous-Geometry Sub-Grid Elastic Copper DRC Legalizer + Exact 1nm Zero-Crossing Audit!
    let (
        copper_legalized_nudges,
        copper_legalized_bows,
        copper_legalized_trims,
        same_layer_crossings,
    ) = if config.legalize_copper_drc {
        let leg = legalize_routed_copper(board, 127, 129);
        (
            leg.vertices_nudged + leg.vias_nudged,
            leg.segments_bowed,
            leg.segments_trimmed,
            leg.same_layer_crossings,
        )
    } else {
        (0, 0, 0, 0)
    };

    // 6. M3-T3 Post-Route EMC Hardening: prune floating dead-copper islands + JLCPCB 0.15 mm silkscreen-to-pad legalizer!
    let post_emc = if config.legalize_copper_drc {
        harden_post_route_emc_and_silkscreen(board, 150)
    } else {
        crate::post_emc::PostEmcReport::default()
    };
    let completion_pct = if total_conns == 0 {
        100.0
    } else {
        100.0 * routed_conns as f64 / total_conns as f64
    };
    let avg_detour_ratio = if detour_cnt > 0 {
        detour_sum / detour_cnt as f64
    } else {
        1.0
    };

    let mut worst_nets = net_metrics.clone();
    worst_nets.sort_by(|a, b| {
        let miss_a = a.total_connections.saturating_sub(a.routed_connections);
        let miss_b = b.total_connections.saturating_sub(b.routed_connections);
        miss_b
            .cmp(&miss_a)
            .then_with(|| b.conflicted.cmp(&a.conflicted))
            .then_with(|| b.detour_ratio.total_cmp(&a.detour_ratio))
    });
    worst_nets.truncate(10);

    let width_tier_stats: Vec<WidthTierStat> = width_buckets
        .into_iter()
        .rev()
        .map(|(w_um, (cnt, len_mm))| WidthTierStat {
            label: format!("{:.2}mm", w_um as f64 / 1000.0),
            width_mm: w_um as f64 / 1000.0,
            track_count: cnt,
            total_len_mm: len_mm,
        })
        .collect();
    let priority_tier_stats: Vec<PriorityTierStat> = prio_buckets
        .into_iter()
        .filter(|s| s.net_count > 0)
        .collect();

    let report = RouteReport {
        total_signal_nets: routed_nets.len(),
        fully_routed_nets,
        total_connections: total_conns,
        routed_connections: routed_conns,
        completion_pct,
        conflict_cells,
        total_track_segments: board.tracks.len(),
        total_wire_length_mm: total_wire_len_mm,
        total_vias,
        gnd_stitching_vias,
        companion_return_vias,
        gnd_pour_zones,
        avg_detour_ratio,
        pathfinder_iters: iters_run,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        traces_shoved,
        traces_glossed,
        bends_removed,
        copper_legalized_nudges,
        copper_legalized_bows,
        copper_legalized_trims,
        same_layer_crossings,
        fly_by_nets,
        balanced_tree_nets,
        diff_pairs_matched: diff_match.pairs_matched,
        diff_meanders_inserted: diff_match.meanders_inserted,
        diff_max_skew_mm: diff_match.max_skew_after_mm,
        dead_copper_removed: post_emc.dead_copper_islands_removed,
        silkscreen_relocated: post_emc.silkscreen_items_relocated,
        silkscreen_clipped: post_emc.silkscreen_strokes_clipped,
        width_tier_stats,
        priority_tier_stats,
        worst_nets,
    };

    Some((report, net_metrics))
}

fn emit_segment(
    board: &mut CanonicalBoard,
    net_id: NetId,
    layer: u8,
    width: Nm,
    a: Point2,
    b: Point2,
) -> f64 {
    if a == b {
        return 0.0;
    }
    let dx = (b.x.0 - a.x.0) as f64 / 1_000_000.0;
    let dy = (b.y.0 - a.y.0) as f64 / 1_000_000.0;
    board.tracks.insert(Track {
        net: Some(net_id),
        layer,
        width,
        geometry: TrackGeometry::Line(Segment2::new(a, b)),
        vendor_uuid: None,
    });
    dx.hypot(dy)
}

#[allow(clippy::too_many_arguments)]
fn astar_route_pair(
    grid: &RoutingGrid,
    em_fields: &EmFieldGrid,
    em_params: AstarEmParams,
    diff_guide: Option<(&[GridPt], f32)>,
    start: GridPt,
    goal: GridPt,
    net_dense: i32,
    my_hw_um: u16,
    net_half_w_um: &[u16],
    top_only: bool,
    prefer_top_layer: bool,
    same_net_core: &HashSet<usize>,
    pres_cost: f32,
    allow_soft_sharing: bool,
    bend_penalty: f32,
    xtalk_spacing_bias: f32,
    max_expansions: usize,
    g_score: &mut [f32],
    came_from: &mut [u32],
    came_dir: &mut [u8],
    visited_stamp: &mut [u32],
    stamp: u32,
    heap: &mut BinaryHeap<HeapNode>,
) -> Option<Vec<GridPt>> {
    let start_idx = grid.idx(start.layer as usize, start.y as usize, start.x as usize);
    let goal_idx = grid.idx(goal.layer as usize, goal.y as usize, goal.x as usize);
    if start_idx == goal_idx {
        return Some(vec![start]);
    }

    heap.clear();
    let heur = |x: u16, y: u16, l: u8| -> f32 {
        let dx = (x as i32 - goal.x as i32).abs() as f32;
        let dy = (y as i32 - goal.y as i32).abs() as f32;
        let oct = dx.max(dy) + 0.414 * dx.min(dy);
        oct + if l != goal.layer { 4.5 } else { 0.0 }
    };

    g_score[start_idx] = 0.0;
    came_from[start_idx] = u32::MAX;
    came_dir[start_idx] = 255;
    visited_stamp[start_idx] = stamp;
    heap.push(HeapNode {
        f_cost: heur(start.x, start.y, start.layer),
        g_cost: 0.0,
        idx: start_idx,
    });

    // 8-direction octilinear neighbors (dx, dy, base_step_cost)
    const DIRS: [(i32, i32, f32); 8] = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.414),
        (1, -1, 1.414),
        (-1, 1, 1.414),
        (-1, -1, 1.414),
    ];

    let plane = grid.nx * grid.ny;
    let mut expansions = 0usize;
    let mut found_idx: Option<usize> = None;
    let need_wide_static = my_hw_um >= 140; // >= 280um power/RF trunks need 4-neighbor static pad clearance!
    let via_step_cost = if prefer_top_layer { 26.0f32 } else { 5.5f32 };
    let base_dist = heur(start.x, start.y, start.layer);
    let max_g_limit = (base_dist * 4.5 + 60.0).max(105.0);

    while let Some(top) = heap.pop() {
        let u = top.idx;
        if top.g_cost > g_score[u] + 1e-4 {
            continue;
        }
        if !allow_soft_sharing && top.g_cost > max_g_limit {
            break;
        }
        if u == goal_idx {
            found_idx = Some(u);
            break;
        }
        expansions += 1;
        if expansions > max_expansions {
            break;
        }

        let layer = u / plane;
        let rem = u % plane;
        let uy = rem / grid.nx;
        let ux = rem % grid.nx;
        let prev_dir = came_dir[u];

        // 1. Planar 8-direction moves
        for (dir_i, &(dx, dy, base_d)) in DIRS.iter().enumerate() {
            let nx_i = ux as i32 + dx;
            let ny_i = uy as i32 + dy;
            if nx_i < 0 || ny_i < 0 || nx_i >= grid.nx as i32 || ny_i >= grid.ny as i32 {
                continue;
            }
            let vx = nx_i as usize;
            let vy = ny_i as usize;
            let v = grid.idx(layer, vy, vx);

            if v != goal_idx && !grid.can_enter_static(layer, vy, vx, net_dense) {
                continue;
            }
            // Extra static pad clearance for wide (>= 0.30 mm) power & RF trunks outside the immediate pad entry!
            if need_wide_static && v != goal_idx {
                let d_s2 = (nx_i - start.x as i32).pow(2) + (ny_i - start.y as i32).pow(2);
                let d_g2 = (nx_i - goal.x as i32).pow(2) + (ny_i - goal.y as i32).pow(2);
                if d_s2 > 5 && d_g2 > 5 {
                    let mut wide_ok = true;
                    for &(ox, oy) in &[(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
                        let ex = nx_i + ox;
                        let ey = ny_i + oy;
                        if ex < 0
                            || ey < 0
                            || ex >= grid.nx as i32
                            || ey >= grid.ny as i32
                            || !grid.can_enter_static(layer, ey as usize, ex as usize, net_dense)
                        {
                            wide_ok = false;
                            break;
                        }
                    }
                    if !wide_ok {
                        continue;
                    }
                }
            }
            // Diagonal corner-cut & X-crossing guard:
            // 1. Never jump diagonally between two static obstacles
            // 2. When strict (`!allow_soft_sharing`), NEVER diagonally X-cross a foreign trace `(uy,vx)-(vy,ux)`
            //    and never let `>= 0.18 mm` traces parallel-hug another trace diagonally at 0.283mm!
            if dx != 0 && dy != 0 {
                let c1 = grid.can_enter_static(layer, uy, vx, net_dense);
                let c2 = grid.can_enter_static(layer, vy, ux, net_dense);
                if !c1 && !c2 {
                    continue;
                }
                if !allow_soft_sharing {
                    let s1 = grid.idx(layer, uy, vx);
                    let s2 = grid.idx(layer, vy, ux);
                    let bad_s1 = grid.dyn_occ[s1] > 0
                        && !(grid.dyn_occ[s1] == 1 && grid.dyn_single_net[s1] == net_dense);
                    let bad_s2 = grid.dyn_occ[s2] > 0
                        && !(grid.dyn_occ[s2] == 1 && grid.dyn_single_net[s2] == net_dense);
                    if (bad_s1 && bad_s2) || (my_hw_um >= 90 && v != goal_idx && (bad_s1 || bad_s2)) {
                        continue;
                    }
                }
            }

            // Symmetric width-aware Euclidean clearance check (`my_hw + other_hw + 145um`)
            let (own_cell, clash_occ) =
                check_cell_clearance(grid, layer, vy, vx, net_dense, my_hw_um, net_half_w_um);
            if !allow_soft_sharing {
                // Never step directly onto another net's occupied copper cell, even at `goal_idx`!
                let direct_foreign = grid.dyn_occ[v] > 0
                    && !(grid.dyn_occ[v] == 1 && grid.dyn_single_net[v] == net_dense);
                if direct_foreign || (!own_cell && v != goal_idx) {
                    continue;
                }
            }

            // Orthogonal layer preference: F.Cu prefers Horizontal, B.Cu prefers Vertical (+0.18 wrong-way bias)
            let ortho_bias = if (layer == 0 && dx == 0) || (layer == 1 && dy == 0) {
                0.18
            } else {
                0.0
            };
            // Direction-change bend penalty (eliminates jagged staircases -> clean straight 45°/90° trunks!)
            let dir_u8 = dir_i as u8;
            let bend_cost = if prev_dir != 255 && prev_dir != dir_u8 {
                bend_penalty
            } else {
                0.0
            };
            // Crosstalk spacing preference during glossing: gently spread parallel traces apart when open lanes exist
            let xtalk_cost = if xtalk_spacing_bias > 0.0 && own_cell {
                let mut near_other = false;
                for &(ox, oy) in &[(2i32, 0i32), (-2, 0), (0, 2), (0, -2)] {
                    let ex = nx_i + ox;
                    let ey = ny_i + oy;
                    if ex >= 0 && ey >= 0 && ex < grid.nx as i32 && ey < grid.ny as i32 {
                        let nc = grid.idx(layer, ey as usize, ex as usize);
                        if grid.dyn_occ[nc] > 0
                            && !(grid.dyn_occ[nc] == 1 && grid.dyn_single_net[nc] == net_dense)
                        {
                            near_other = true;
                            break;
                        }
                    }
                }
                if near_other { xtalk_spacing_bias } else { 0.0 }
            } else {
                0.0
            };
            let cong_penalty = if own_cell {
                0.0
            } else {
                (1.0 + grid.hist_cost[v]) * pres_cost * (clash_occ as f32)
            };
            // M3-T1 O(1) 2.5D EM potential lookup (±3H return corridor shadow + Lorentzian aggressor halo)
            let em_cost = if v == goal_idx {
                0.0
            } else {
                em_fields.planar_em_cost(
                    grid,
                    layer,
                    vy,
                    vx,
                    net_dense,
                    em_params.protect_corridor,
                    em_params.victim_sensitivity,
                )
            };
            let diff_cost = if v == goal_idx {
                0.0
            } else if let Some((pos_pts, pitch)) = diff_guide {
                diff_companion_step_cost(pos_pts, layer, vx, vy, pitch)
            } else {
                0.0
            };
            let step_cost = if same_net_core.contains(&v) {
                0.15 // Encourage clean Steiner T-junction sharing within the same net!
            } else {
                base_d + ortho_bias + bend_cost + xtalk_cost + em_cost + diff_cost + cong_penalty
            };

            let cand_g = top.g_cost + step_cost;
            let is_better = visited_stamp[v] != stamp || cand_g < g_score[v];
            if is_better {
                visited_stamp[v] = stamp;
                g_score[v] = cand_g;
                came_from[v] = u as u32;
                came_dir[v] = dir_u8;
                heap.push(HeapNode {
                    f_cost: cand_g + heur(vx as u16, vy as u16, layer as u8) * 1.05,
                    g_cost: cand_g,
                    idx: v,
                });
            }
        }

        // 2. Via layer transition (`F.Cu <-> B.Cu`)
        if !top_only && grid.layers >= 2 && grid.can_place_via_static(uy, ux, net_dense) {
            let other_l = if layer == 0 { grid.layers - 1 } else { 0 };
            let v = grid.idx(other_l, uy, ux);
            if v == goal_idx || grid.can_enter_static(other_l, uy, ux, net_dense) {
                let (own_via, via_clash) = check_via_clearance(grid, uy, ux, net_dense);
                if own_via || allow_soft_sharing {
                    let via_cong = if own_via {
                        0.0
                    } else {
                        (1.0 + grid.hist_cost[v]) * pres_cost * (via_clash as f32) * 1.8
                    };
                    // M3-T1 O(1) return-path anchor distance surcharge (Howard Johnson §5.5.5.1)
                    let via_ret_cost = em_fields.via_return_cost(
                        uy,
                        ux,
                        em_params.protect_corridor,
                        em_params.aggressor_strength,
                        em_params.victim_sensitivity,
                    );
                    let cand_g = top.g_cost + via_step_cost + via_ret_cost + via_cong;
                    let is_better = visited_stamp[v] != stamp || cand_g < g_score[v];
                    if is_better {
                        visited_stamp[v] = stamp;
                        g_score[v] = cand_g;
                        came_from[v] = u as u32;
                        came_dir[v] = 255;
                        heap.push(HeapNode {
                            f_cost: cand_g + heur(ux as u16, uy as u16, other_l as u8) * 1.05,
                            g_cost: cand_g,
                            idx: v,
                        });
                    }
                }
            }
        }
    }

    let mut cur = found_idx?;
    let mut rev_path = Vec::new();
    while cur != u32::MAX as usize {
        let layer = (cur / plane) as u8;
        let rem = cur % plane;
        let y = (rem / grid.nx) as u16;
        let x = (rem % grid.nx) as u16;
        rev_path.push(GridPt { x, y, layer });
        let prev = came_from[cur];
        if prev == u32::MAX {
            break;
        }
        cur = prev as usize;
    }
    rev_path.reverse();
    Some(rev_path)
}

fn has_net_clearance_conflict(grid: &RoutingGrid, rn: &RoutedNet, net_half_w_um: &[u16]) -> bool {
    for (pi, path_opt) in rn.paths.iter().enumerate() {
        let Some(path) = path_opt else { continue };
        let eff_hw = if rn.pair_necked[pi] {
            100
        } else {
            rn.width_um / 2
        };
        for &pt in path {
            let (ok, _) = check_cell_clearance(
                grid,
                pt.layer as usize,
                pt.y as usize,
                pt.x as usize,
                rn.dense_id,
                eff_hw,
                net_half_w_um,
            );
            if !ok {
                return true;
            }
        }
        for w in path.windows(2) {
            if w[0].layer != w[1].layer
                && !check_via_clearance(grid, w[1].y as usize, w[1].x as usize, rn.dense_id).0
            {
                return true;
            }
        }
    }
    false
}

/// Symmetric width-aware Euclidean clearance check on the `0.20 mm` routing grid.
/// Enforces `center_dist_um >= my_hw_um + other_hw_um + 145 um` (strictly exceeding JLCPCB 2L
/// `127 um` limit for all combinations of `0.15 / 0.20 / 0.25 / 0.35 / 0.50 mm` traces while
/// allowing adjacent `0.40 mm` QFN-56 pins at `dx = 2` cells to escape cleanly side-by-side!).
#[inline]
fn check_cell_clearance(
    grid: &RoutingGrid,
    layer: usize,
    y: usize,
    x: usize,
    net_dense: i32,
    my_hw_um: u16,
    net_half_w_um: &[u16],
) -> (bool, u16) {
    let mut clash = 0u16;
    let nx = grid.nx as i32;
    let ny = grid.ny as i32;
    let cx = x as i32;
    let cy = y as i32;
    let center_c = grid.idx(layer, y, x);

    // 3x-5x Fast-Path: for standard 0.15/0.20mm traces (`my_hw_um <= 105`), if no wide trace/via
    // (`hw >= 140`) exists within `±2` cells (`dyn_wide_occ == 0`), we ONLY need to inspect the 3x3 `±1` box!
    if my_hw_um <= 105 && grid.dyn_wide_occ[center_c] == 0 {
        for dy in -1..=1 {
            let yy = cy + dy;
            if yy < 0 || yy >= ny {
                continue;
            }
            for dx in -1..=1 {
                let xx = cx + dx;
                if xx < 0 || xx >= nx {
                    continue;
                }
                let c = grid.idx(layer, yy as usize, xx as usize);
                let occ = grid.dyn_occ[c];
                if occ > 0 && !(occ == 1 && grid.dyn_single_net[c] == net_dense) {
                    clash = clash.saturating_add(occ);
                }
            }
        }
        return (clash == 0, clash);
    }

    let search_r: i32 = if my_hw_um >= 160 { 3 } else { 2 };

    for dy in -search_r..=search_r {
        let yy = cy + dy;
        if yy < 0 || yy >= ny {
            continue;
        }
        for dx in -search_r..=search_r {
            let d2 = dx * dx + dy * dy;
            if d2 > 10 {
                continue;
            }
            let xx = cx + dx;
            if xx < 0 || xx >= nx {
                continue;
            }
            let c = grid.idx(layer, yy as usize, xx as usize);
            let occ = grid.dyn_occ[c];
            if occ == 0 {
                continue;
            }
            let owner = grid.dyn_single_net[c];
            if occ == 1 && owner == net_dense {
                continue;
            }
            if d2 <= 2 {
                clash = clash.saturating_add(occ);
                continue;
            }
            let other_hw: i32 = if occ == 1 {
                let cell_hw = grid.dyn_hw_um[c] as i32;
                if cell_hw > 0 {
                    cell_hw
                } else if owner >= 0 && (owner as usize) < net_half_w_um.len() {
                    net_half_w_um[owner as usize] as i32
                } else {
                    150
                }
            } else {
                200
            };
            let req_um = my_hw_um as i32 + other_hw + 145;
            // Grid step is 200 um -> dist_um^2 = d2 * 40_000
            if d2 * 40_000 < req_um * req_um {
                clash = clash.saturating_add(occ);
            }
        }
    }
    (clash == 0, clash)
}

/// Width-aware via clearance across all copper layers: enforces
/// `center_dist_um >= 275 (0.55mm via radius) + other_hw_um + 140um` so vias clear both standard
/// signals (`>= 0.20 mm` gap) and wide `0.35–0.50 mm` power/RF trunks (`>= 0.14 mm` gap)!
#[inline]
fn check_via_clearance(grid: &RoutingGrid, y: usize, x: usize, net_dense: i32) -> (bool, u16) {
    let mut clash = 0u16;
    let nx = grid.nx as i32;
    let ny = grid.ny as i32;
    let cx = x as i32;
    let cy = y as i32;

    for l in 0..grid.layers {
        for dy in -3..=3 {
            let yy = cy + dy;
            if yy < 0 || yy >= ny {
                continue;
            }
            for dx in -3..=3 {
                let d2 = dx * dx + dy * dy;
                if d2 > 10 {
                    continue;
                }
                let xx = cx + dx;
                if xx < 0 || xx >= nx {
                    continue;
                }
                let c = grid.idx(l, yy as usize, xx as usize);
                let occ = grid.dyn_occ[c];
                if occ == 0 {
                    continue;
                }
                if occ == 1 && grid.dyn_single_net[c] == net_dense {
                    continue;
                }
                if d2 <= 5 {
                    clash = clash.saturating_add(occ);
                    continue;
                }
                let other_hw = grid.dyn_hw_um[c] as i32;
                let req_um = 290 + other_hw + 140;
                if d2 * 40_000 < req_um * req_um {
                    clash = clash.saturating_add(occ);
                }
            }
        }
    }
    (clash == 0, clash)
}

/// Claims exact trace centerline cells (with exact branch half-width, accounting for neck-downs!)
/// and 1-cell via barrel footprint (`0.55 mm` OD) into `dyn_occ` & `dyn_hw_um`, and stamps the
/// net's `±3H` return-corridor shadow & Lorentzian aggressor field into `EmFieldGrid`.
fn claim_net(grid: &mut RoutingGrid, em_fields: &mut EmFieldGrid, rn: &mut RoutedNet) {
    let mut cell_hw_map: HashMap<usize, u16> = HashMap::new();
    let mut core_uniq: HashSet<usize> = HashSet::new();
    rn.vias.clear();
    let nx = grid.nx as i32;
    let ny = grid.ny as i32;

    for (pi, path_opt) in rn.paths.iter().enumerate() {
        let Some(path) = path_opt else { continue };
        let eff_hw: u16 = if rn.pair_necked[pi] {
            rn.width_um.min(200) / 2
        } else {
            rn.width_um / 2
        };
        for (k, &pt) in path.iter().enumerate() {
            let l = pt.layer as usize;
            let c = grid.idx(l, pt.y as usize, pt.x as usize);
            core_uniq.insert(c);
            cell_hw_map
                .entry(c)
                .and_modify(|h| *h = (*h).max(eff_hw))
                .or_insert(eff_hw);
            // Via copper barrel (`±1` cell on both layers = 0.55 mm OD -> half-width 135um on halo cells)
            if k > 0 && path[k - 1].layer != pt.layer {
                rn.vias.push((pt.x, pt.y));
                let cx = pt.x as i32;
                let cy = pt.y as i32;
                for vl in 0..grid.layers {
                    for dy in -1..=1 {
                        let yy = cy + dy;
                        if yy < 0 || yy >= ny {
                            continue;
                        }
                        for dx in -1..=1 {
                            let xx = cx + dx;
                            if xx < 0 || xx >= nx {
                                continue;
                            }
                            let vc = grid.idx(vl, yy as usize, xx as usize);
                            let v_hw = if dx == 0 && dy == 0 { 290 } else { 120 };
                            cell_hw_map
                                .entry(vc)
                                .and_modify(|h| *h = (*h).max(v_hw))
                                .or_insert(v_hw);
                        }
                    }
                }
            }
        }
    }

    rn.claimed_cells = cell_hw_map.into_iter().collect();
    let plane = grid.nx * grid.ny;
    for &(c, hw) in &rn.claimed_cells {
        grid.dyn_occ[c] = grid.dyn_occ[c].saturating_add(1);
        if grid.dyn_occ[c] == 1 {
            grid.dyn_single_net[c] = rn.dense_id;
            grid.dyn_hw_um[c] = hw;
        } else {
            grid.dyn_single_net[c] = OWNER_FREE;
            grid.dyn_hw_um[c] = grid.dyn_hw_um[c].max(hw);
        }
        if hw >= 140 {
            let l = c / plane;
            let rem = c % plane;
            let cy = (rem / grid.nx) as i32;
            let cx = (rem % grid.nx) as i32;
            for dy in -2..=2 {
                let yy = cy + dy;
                if yy < 0 || yy >= ny {
                    continue;
                }
                for dx in -2..=2 {
                    let xx = cx + dx;
                    if xx < 0 || xx >= nx {
                        continue;
                    }
                    let wc = grid.idx(l, yy as usize, xx as usize);
                    grid.dyn_wide_occ[wc] = grid.dyn_wide_occ[wc].saturating_add(1);
                }
            }
        }
    }
    rn.em_core_cells = core_uniq.into_iter().collect();
    em_fields.update_net_footprint(
        &rn.em_core_cells,
        rn.protect_corridor,
        rn.aggressor_strength,
        true,
    );
}

fn unclaim_net(grid: &mut RoutingGrid, em_fields: &mut EmFieldGrid, rn: &mut RoutedNet) {
    if !rn.em_core_cells.is_empty() {
        em_fields.update_net_footprint(
            &rn.em_core_cells,
            rn.protect_corridor,
            rn.aggressor_strength,
            false,
        );
        rn.em_core_cells.clear();
    }
    let plane = grid.nx * grid.ny;
    let nx = grid.nx as i32;
    let ny = grid.ny as i32;
    for &(c, hw) in &rn.claimed_cells {
        grid.dyn_occ[c] = grid.dyn_occ[c].saturating_sub(1);
        if grid.dyn_occ[c] == 0 {
            grid.dyn_single_net[c] = OWNER_FREE;
            grid.dyn_hw_um[c] = 0;
        }
        if hw >= 140 {
            let l = c / plane;
            let rem = c % plane;
            let cy = (rem / grid.nx) as i32;
            let cx = (rem % grid.nx) as i32;
            for dy in -2..=2 {
                let yy = cy + dy;
                if yy < 0 || yy >= ny {
                    continue;
                }
                for dx in -2..=2 {
                    let xx = cx + dx;
                    if xx < 0 || xx >= nx {
                        continue;
                    }
                    let wc = grid.idx(l, yy as usize, xx as usize);
                    grid.dyn_wide_occ[wc] = grid.dyn_wide_occ[wc].saturating_sub(1);
                }
            }
        }
    }
    rn.claimed_cells.clear();
}

/// Adds Dual-Side (`F.Cu` & `B.Cu`) GND Copper Zones clipped safely away from `RF_ANTENNA_KEEPOUT_*`,
/// **Stage A**: Companion GND Return Vias beside high-speed signal vias (Howard Johnson §5.5.5.1),
/// **Stage B**: Safe GND Stitching Vias beside SMD GND pads!
fn add_gnd_pour_and_stitching_vias(
    board: &mut CanonicalBoard,
    semantics: &SemanticAnalysis,
    routed_nets: &[RoutedNet],
    grid: &mut RoutingGrid,
    em_fields: &mut EmFieldGrid,
    config: RouteConfig,
) -> (usize, usize, usize) {
    let Some(&gnd_net) = semantics.global_gnd_nets.iter().next() else {
        return (0, 0, 0);
    };
    let Some(&gnd_dense) = grid.net_to_dense.get(&gnd_net) else {
        return (0, 0, 0);
    };
    let Some(bbox) = board.board_bbox() else {
        return (0, 0, 0);
    };
    let Some(poly) = BoardPolygon::from_board(board) else {
        return (0, 0, 0);
    };

    // Determine safe Y-range for GND pour clipped away from any RfAntenna keepout!
    let mut y_min_mm = 0.45f64;
    let mut y_max_mm = poly.height as f64 - 0.45;
    for ko in board.keepouts.values() {
        if ko.kind == KeepoutKind::RfAntenna {
            if let Some(kbb) = ko.polygon.bbox() {
                let ky0 = (kbb.min.y.0 - bbox.min.y.0) as f64 / 1_000_000.0;
                let ky1 = (kbb.max.y.0 - bbox.min.y.0) as f64 / 1_000_000.0;
                if ky1 > poly.height as f64 * 0.5 {
                    y_max_mm = y_max_mm.min((ky0 - 0.5).max(y_min_mm + 2.0));
                } else {
                    y_min_mm = y_min_mm.max((ky1 + 0.5).min(y_max_mm - 2.0));
                }
            }
        }
    }

    let x_min_mm = 0.45f64;
    let x_max_mm = poly.width as f64 - 0.45;
    let mut zones_added = 0usize;
    if x_max_mm > x_min_mm + 2.0 && y_max_mm > y_min_mm + 2.0 {
        let rect = PolygonWithHoles {
            outer: vec![
                Point2::new(
                    Nm(bbox.min.x.0 + Nm::from_mm_f64(x_min_mm).0),
                    Nm(bbox.min.y.0 + Nm::from_mm_f64(y_min_mm).0),
                ),
                Point2::new(
                    Nm(bbox.min.x.0 + Nm::from_mm_f64(x_max_mm).0),
                    Nm(bbox.min.y.0 + Nm::from_mm_f64(y_min_mm).0),
                ),
                Point2::new(
                    Nm(bbox.min.x.0 + Nm::from_mm_f64(x_max_mm).0),
                    Nm(bbox.min.y.0 + Nm::from_mm_f64(y_max_mm).0),
                ),
                Point2::new(
                    Nm(bbox.min.x.0 + Nm::from_mm_f64(x_min_mm).0),
                    Nm(bbox.min.y.0 + Nm::from_mm_f64(y_max_mm).0),
                ),
            ],
            holes: vec![],
        };
        let top_layer = 0u8;
        let bot_layer = (grid.layers - 1) as u8;
        for (l_idx, tag) in [(top_layer, "autopcb_gnd_top"), (bot_layer, "autopcb_gnd_bot")] {
            board.zones.insert(CopperZone {
                net: Some(gnd_net),
                layer: l_idx,
                priority: 0,
                clearance: Nm::from_um(200),
                min_thickness: Nm::from_um(200),
                outline: rect.clone(),
                filled_polygons: Vec::new(),
                thermal_relief: Some(ThermalReliefSpec {
                    gap: Nm::from_um(250),
                    bridge_width: Nm::from_um(300),
                }),
                vendor_uuid: Some(tag.to_string()),
            });
            zones_added += 1;
        }
    }

    // Drop safe GND stitching vias:
    // Stage A: Companion GND Return Vias adjacent to high-speed P0/P2 signal vias when nearest GND > 1.4 mm!
    // Stage B: General SMD GND pad stitching vias across the board!
    let mut stitch_pts: Vec<(u16, u16)> = Vec::new();
    let mut companion_pts: Vec<(u16, u16)> = Vec::new();
    let nx = grid.nx as i32;
    let ny = grid.ny as i32;

    let is_safe_stitch =
        |gx: i32, gy: i32, min_via_dist_cells2: i32, grid: &RoutingGrid, existing: &[(u16, u16)]| -> bool {
            if gx < 4 || gy < 4 || gx >= nx - 4 || gy >= ny - 4 {
                return false;
            }
            if !grid.can_place_via_static(gy as usize, gx as usize, gnd_dense) {
                return false;
            }
            // Check 3-cell radius (`0.63 mm`) on ALL layers so 0.58 mm GND stitching vias clear even 0.50 mm power trunks!
            for vl in 0..grid.layers {
                for dy in -3..=3 {
                    for dx in -3..=3 {
                        let d2 = dx * dx + dy * dy;
                        if d2 > 10 {
                            continue;
                        }
                        let c = grid.idx(vl, (gy + dy) as usize, (gx + dx) as usize);
                        if grid.dyn_occ[c] > 0 {
                            return false;
                        }
                        if d2 <= 5 {
                            let ow = grid.static_owner[c];
                            if ow != OWNER_FREE && ow != gnd_dense {
                                return false;
                            }
                        }
                    }
                }
            }
            existing
                .iter()
                .all(|&(ex, ey)| (ex as i32 - gx).pow(2) + (ey as i32 - gy).pow(2) >= min_via_dist_cells2)
        };

    let reserve_gnd_via = |gx: u16, gy: u16, grid: &mut RoutingGrid, em_fields: &mut EmFieldGrid| {
        for vl in 0..grid.layers {
            for sy in -2..=2 {
                for sx in -2..=2 {
                    if sx * sx + sy * sy <= 5 {
                        let c = grid.idx(
                            vl,
                            (gy as i32 + sy) as usize,
                            (gx as i32 + sx) as usize,
                        );
                        let c2 = grid.idx2d(
                            (gy as i32 + sy) as usize,
                            (gx as i32 + sx) as usize,
                        );
                        grid.dyn_occ[c] = grid.dyn_occ[c].saturating_add(1);
                        grid.via_blocked_owner[c2] = OWNER_HARD_BLOCK;
                    }
                }
            }
        }
        em_fields.register_gnd_via(gx as usize, gy as usize);
    };

    // Stage A: Companion GND return vias for high-speed signal layer transitions (Howard Johnson §5.5.5.1)
    for rn in routed_nets {
        if !(rn.protect_corridor || rn.aggressor_strength >= 2.0) {
            continue;
        }
        for &(vx, vy) in &rn.vias {
            let d_ret = em_fields.return_anchor_dist_mm[em_fields.idx2d(vy as usize, vx as usize)];
            if d_ret <= 1.4 {
                continue;
            }
            let cx = vx as i32;
            let cy = vy as i32;
            'comp_ring: for r in 4..=9i32 {
                for dy in -r..=r {
                    for dx in -r..=r {
                        if dx.abs().max(dy.abs()) != r {
                            continue;
                        }
                        if is_safe_stitch(cx + dx, cy + dy, 64, grid, &stitch_pts) {
                            let gx = (cx + dx) as u16;
                            let gy = (cy + dy) as u16;
                            stitch_pts.push((gx, gy));
                            companion_pts.push((gx, gy));
                            reserve_gnd_via(gx, gy, grid, em_fields);
                            break 'comp_ring;
                        }
                    }
                }
            }
            if companion_pts.len() >= 24 {
                break;
            }
        }
    }

    // Stage A-bis: M3-T3 Crystal Guard-Ring GND Vias (Freescale AN2321: stitch GND perimeter around crystals)
    for (&cid, cs) in &semantics.components {
        if cs.role != autopcb_semantic::ComponentRole::Crystal {
            continue;
        }
        let Some(comp) = board.components.get(cid) else {
            continue;
        };
        let (fx, fy) = grid.world_to_cell_f32(comp.origin);
        let cx = fx.round() as i32;
        let cy = fy.round() as i32;
        let mut placed_around = 0usize;
        for r in 6..=11i32 {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs().max(dy.abs()) != r {
                        continue;
                    }
                    if is_safe_stitch(cx + dx, cy + dy, 64, grid, &stitch_pts) {
                        let gx = (cx + dx) as u16;
                        let gy = (cy + dy) as u16;
                        stitch_pts.push((gx, gy));
                        companion_pts.push((gx, gy));
                        reserve_gnd_via(gx, gy, grid, em_fields);
                        placed_around += 1;
                        if placed_around >= 4 {
                            break;
                        }
                    }
                }
                if placed_around >= 4 {
                    break;
                }
            }
            if placed_around >= 4 {
                break;
            }
        }
    }

    // Stage B: General SMD GND pad stitching vias (keeping >= 2.2 mm spacing)
    let gnd_pad_positions: Vec<Point2> = board
        .pads
        .values()
        .filter(|p| p.net == Some(gnd_net) && p.drill.is_none())
        .map(|p| p.position)
        .collect();

    for pos in gnd_pad_positions {
        let (fx, fy) = grid.world_to_cell_f32(pos);
        let cx = fx.round() as i32;
        let cy = fy.round() as i32;
        'ring: for r in 3..=6i32 {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs().max(dy.abs()) != r {
                        continue;
                    }
                    if is_safe_stitch(cx + dx, cy + dy, 121, grid, &stitch_pts) {
                        let gx = (cx + dx) as u16;
                        let gy = (cy + dy) as u16;
                        stitch_pts.push((gx, gy));
                        reserve_gnd_via(gx, gy, grid, em_fields);
                        break 'ring;
                    }
                }
            }
        }
        if stitch_pts.len() >= 56 {
            break;
        }
    }

    let comp_set: HashSet<(u16, u16)> = companion_pts.iter().copied().collect();
    for &(gx, gy) in &stitch_pts {
        let tag = if comp_set.contains(&(gx, gy)) {
            "autopcb_gnd_return_companion"
        } else {
            "autopcb_gnd_stitch"
        };
        board.vias.insert(Via {
            net: Some(gnd_net),
            position: grid.cell_to_world_nm(gx, gy),
            outer_diameter: Nm::from_um(config.via_od_um),
            drill_diameter: Nm::from_um(config.via_drill_um),
            start_layer: 0,
            end_layer: (grid.layers - 1) as u8,
            plating_thickness: Via::DEFAULT_PLATING_NM,
            vendor_uuid: Some(tag.to_string()),
        });
    }

    (zones_added, stitch_pts.len(), companion_pts.len())
}

/// Phase 2b: Topological Trace Push-and-Shove (`PNS`) for remaining unrouted connections.
/// Finds a path crossing at most 2 equal/lower-priority blocking nets, temporarily unclaims them,
/// routes the blocked net cleanly, and shoves the blockers aside with strict 0-conflict guarantee
/// (atomically rolling back if any blocker loses completion or introduces a clearance conflict).
#[allow(clippy::too_many_arguments)]
fn push_and_shove_unrouted_nets(
    grid: &mut RoutingGrid,
    em_fields: &mut EmFieldGrid,
    routed_nets: &mut [RoutedNet],
    net_half_w_um: &[u16],
    max_expansions: usize,
    g_score: &mut [f32],
    came_from: &mut [u32],
    came_dir: &mut [u8],
    visited_stamp: &mut [u32],
    cur_stamp: &mut u32,
    heap: &mut BinaryHeap<HeapNode>,
) -> usize {
    let dense_to_idx: HashMap<i32, usize> = routed_nets
        .iter()
        .enumerate()
        .map(|(i, rn)| (rn.dense_id, i))
        .collect();

    let mut shoved_success = 0usize;
    let n_nets = routed_nets.len();

    for u_idx in 0..n_nets {
        let pair_cnt = routed_nets[u_idx].mst_pairs.len();
        for pi in 0..pair_cnt {
            if routed_nets[u_idx].paths[pi].is_some() {
                continue;
            }
            let (ia, ib) = routed_nets[u_idx].mst_pairs[pi];
            let start = routed_nets[u_idx].entries[ia];
            let goal = routed_nets[u_idx].entries[ib];
            let u_dense = routed_nets[u_idx].dense_id;
            let u_width_um = routed_nets[u_idx].width_um;
            let u_tier = routed_nets[u_idx].priority_tier;
            let u_rf_top = routed_nets[u_idx].is_rf_top_only;
            let u_pref_top = routed_nets[u_idx].prefer_top_layer;
            let u_em = AstarEmParams {
                protect_corridor: routed_nets[u_idx].protect_corridor,
                aggressor_strength: routed_nets[u_idx].aggressor_strength,
                victim_sensitivity: routed_nets[u_idx].victim_sensitivity,
            };

            // Step 1: Discover shove candidate path allowing soft crossings
            *cur_stamp = cur_stamp.wrapping_add(1);
            if *cur_stamp == 0 {
                visited_stamp.fill(0);
                *cur_stamp = 1;
            }
            let mut eff_hw = u_width_um / 2;
            let mut necked = false;
            let mut cand_path = astar_route_pair(
                grid,
                em_fields,
                u_em,
                None,
                start,
                goal,
                u_dense,
                eff_hw,
                net_half_w_um,
                u_rf_top,
                u_pref_top,
                &routed_nets[u_idx].core_cells,
                6.5,
                true,
                0.28,
                0.0,
                max_expansions,
                g_score,
                came_from,
                came_dir,
                visited_stamp,
                *cur_stamp,
                heap,
            );
            if cand_path.is_none() && u_width_um >= 300 && !u_rf_top {
                *cur_stamp = cur_stamp.wrapping_add(1);
                if *cur_stamp == 0 {
                    visited_stamp.fill(0);
                    *cur_stamp = 1;
                }
                eff_hw = 100;
                necked = true;
                cand_path = astar_route_pair(
                    grid,
                    em_fields,
                    u_em,
                    None,
                    start,
                    goal,
                    u_dense,
                    eff_hw,
                    net_half_w_um,
                    false,
                    false,
                    &routed_nets[u_idx].core_cells,
                    6.5,
                    true,
                    0.28,
                    0.0,
                    max_expansions,
                    g_score,
                    came_from,
                    came_dir,
                    visited_stamp,
                    *cur_stamp,
                    heap,
                );
            }
            let Some(cand) = cand_path else {
                continue;
            };

            // Step 2: Identify blocking nets along `cand` (at most 2 blockers, never shoving higher-priority nets!)
            let Some(blockers) = collect_blocking_nets(
                grid,
                &cand,
                u_dense,
                eff_hw,
                net_half_w_um,
                &dense_to_idx,
                routed_nets,
                u_tier,
                2,
            ) else {
                continue;
            };

            // If 0 blockers, it's already completely free — commit directly!
            if blockers.is_empty() {
                unclaim_net(grid, em_fields, &mut routed_nets[u_idx]);
                for pt in &cand {
                    routed_nets[u_idx].core_cells.insert(grid.idx(
                        pt.layer as usize,
                        pt.y as usize,
                        pt.x as usize,
                    ));
                }
                routed_nets[u_idx].paths[pi] = Some(cand);
                routed_nets[u_idx].pair_necked[pi] = necked;
                claim_net(grid, em_fields, &mut routed_nets[u_idx]);
                shoved_success += 1;
                continue;
            }

            // Step 3: Snapshot u and blockers before attempting atomic Push-and-Shove
            let u_snap = (
                routed_nets[u_idx].paths.clone(),
                routed_nets[u_idx].pair_necked.clone(),
                routed_nets[u_idx].core_cells.clone(),
            );
            struct NetPathSnap {
                idx: usize,
                paths: Vec<Option<Vec<GridPt>>>,
                pair_necked: Vec<bool>,
                core_cells: HashSet<usize>,
            }
            let blocker_snaps: Vec<NetPathSnap> = blockers
                .iter()
                .map(|&bi| NetPathSnap {
                    idx: bi,
                    paths: routed_nets[bi].paths.clone(),
                    pair_necked: routed_nets[bi].pair_necked.clone(),
                    core_cells: routed_nets[bi].core_cells.clone(),
                })
                .collect();

            // Unclaim blockers + u, commit u's new path cleanly
            for &bi in &blockers {
                unclaim_net(grid, em_fields, &mut routed_nets[bi]);
            }
            unclaim_net(grid, em_fields, &mut routed_nets[u_idx]);
            for pt in &cand {
                routed_nets[u_idx].core_cells.insert(grid.idx(
                    pt.layer as usize,
                    pt.y as usize,
                    pt.x as usize,
                ));
            }
            routed_nets[u_idx].paths[pi] = Some(cand);
            routed_nets[u_idx].pair_necked[pi] = necked;
            claim_net(grid, em_fields, &mut routed_nets[u_idx]);

            // Step 4: Re-route every shoved blocker strictly with 0 conflicts!
            let mut all_ok = !has_net_clearance_conflict(grid, &routed_nets[u_idx], net_half_w_um);
            if all_ok {
                for snap in &blocker_snaps {
                    let bi = snap.idx;
                    let prev_routed = snap.paths.iter().filter(|p| p.is_some()).count();
                    let ok = reroute_net_strict(
                        grid,
                        em_fields,
                        &mut routed_nets[bi],
                        net_half_w_um,
                        0.32,
                        0.12,
                        max_expansions,
                        g_score,
                        came_from,
                        came_dir,
                        visited_stamp,
                        cur_stamp,
                        heap,
                    );
                    let now_routed = routed_nets[bi].paths.iter().filter(|p| p.is_some()).count();
                    claim_net(grid, em_fields, &mut routed_nets[bi]);
                    if !ok
                        || now_routed < prev_routed
                        || has_net_clearance_conflict(grid, &routed_nets[bi], net_half_w_um)
                    {
                        all_ok = false;
                        break;
                    }
                }
            }

            if all_ok {
                shoved_success += 1;
            } else {
                // Atomic rollback: restore exact pre-shove paths & grid occupancy!
                for &bi in &blockers {
                    unclaim_net(grid, em_fields, &mut routed_nets[bi]);
                }
                unclaim_net(grid, em_fields, &mut routed_nets[u_idx]);
                routed_nets[u_idx].paths = u_snap.0;
                routed_nets[u_idx].pair_necked = u_snap.1;
                routed_nets[u_idx].core_cells = u_snap.2;
                claim_net(grid, em_fields, &mut routed_nets[u_idx]);
                for snap in blocker_snaps {
                    routed_nets[snap.idx].paths = snap.paths;
                    routed_nets[snap.idx].pair_necked = snap.pair_necked;
                    routed_nets[snap.idx].core_cells = snap.core_cells;
                    claim_net(grid, em_fields, &mut routed_nets[snap.idx]);
                }
            }
        }
    }

    shoved_success
}

#[allow(clippy::too_many_arguments)]
fn collect_blocking_nets(
    grid: &RoutingGrid,
    path: &[GridPt],
    my_dense: i32,
    my_hw_um: u16,
    net_half_w_um: &[u16],
    dense_to_idx: &HashMap<i32, usize>,
    routed_nets: &[RoutedNet],
    my_tier: PriorityTier,
    max_blockers: usize,
) -> Option<Vec<usize>> {
    let mut blockers: Vec<usize> = Vec::new();
    let nx = grid.nx as i32;
    let ny = grid.ny as i32;
    let search_r: i32 = if my_hw_um >= 160 { 3 } else { 2 };

    for &pt in path {
        let l = pt.layer as usize;
        let cx = pt.x as i32;
        let cy = pt.y as i32;
        for dy in -search_r..=search_r {
            let yy = cy + dy;
            if yy < 0 || yy >= ny {
                continue;
            }
            for dx in -search_r..=search_r {
                let d2 = dx * dx + dy * dy;
                if d2 > 10 {
                    continue;
                }
                let xx = cx + dx;
                if xx < 0 || xx >= nx {
                    continue;
                }
                let c = grid.idx(l, yy as usize, xx as usize);
                let occ = grid.dyn_occ[c];
                if occ == 0 {
                    continue;
                }
                let owner = grid.dyn_single_net[c];
                if occ == 1 && owner == my_dense {
                    continue;
                }
                let other_hw: i32 = if occ == 1 {
                    let chw = grid.dyn_hw_um[c] as i32;
                    if chw > 0 {
                        chw
                    } else if owner >= 0 && (owner as usize) < net_half_w_um.len() {
                        net_half_w_um[owner as usize] as i32
                    } else {
                        150
                    }
                } else {
                    return None; // Don't try shoving multi-net collision knots
                };
                let req_um = my_hw_um as i32 + other_hw + 145;
                if d2 <= 2 || d2 * 40_000 < req_um * req_um {
                    let &b_idx = dense_to_idx.get(&owner)?;
                    // Never rip up a strictly higher-priority net (e.g., never shove P0 RF for P3!)
                    if routed_nets[b_idx].priority_tier < my_tier {
                        return None;
                    }
                    if !blockers.contains(&b_idx) {
                        blockers.push(b_idx);
                        if blockers.len() > max_blockers {
                            return None;
                        }
                    }
                }
            }
        }
    }
    Some(blockers)
}

#[allow(clippy::too_many_arguments)]
fn reroute_net_strict(
    grid: &RoutingGrid,
    em_fields: &EmFieldGrid,
    rn: &mut RoutedNet,
    net_half_w_um: &[u16],
    bend_penalty: f32,
    xtalk_spacing_bias: f32,
    max_expansions: usize,
    g_score: &mut [f32],
    came_from: &mut [u32],
    came_dir: &mut [u8],
    visited_stamp: &mut [u32],
    cur_stamp: &mut u32,
    heap: &mut BinaryHeap<HeapNode>,
) -> bool {
    let mut new_paths = vec![None; rn.mst_pairs.len()];
    let mut new_necked = vec![false; rn.mst_pairs.len()];
    rn.core_cells.clear();
    let my_hw_um = rn.width_um / 2;
    let em_params = AstarEmParams {
        protect_corridor: rn.protect_corridor,
        aggressor_strength: rn.aggressor_strength,
        victim_sensitivity: rn.victim_sensitivity,
    };
    let mut all_prev_ok = true;

    for (pi, &(ia, ib)) in rn.mst_pairs.iter().enumerate() {
        let was_routed = rn.paths[pi].is_some();
        let start = rn.entries[ia];
        let goal = rn.entries[ib];
        *cur_stamp = cur_stamp.wrapping_add(1);
        if *cur_stamp == 0 {
            visited_stamp.fill(0);
            *cur_stamp = 1;
        }
        let mut path = astar_route_pair(
            grid,
            em_fields,
            em_params,
            None,
            start,
            goal,
            rn.dense_id,
            my_hw_um,
            net_half_w_um,
            rn.is_rf_top_only,
            rn.prefer_top_layer,
            &rn.core_cells,
            40.0,
            false,
            bend_penalty,
            xtalk_spacing_bias,
            max_expansions,
            g_score,
            came_from,
            came_dir,
            visited_stamp,
            *cur_stamp,
            heap,
        );
        if path.is_none() && rn.width_um >= 300 && !rn.is_rf_top_only {
            *cur_stamp = cur_stamp.wrapping_add(1);
            if *cur_stamp == 0 {
                visited_stamp.fill(0);
                *cur_stamp = 1;
            }
            path = astar_route_pair(
                grid,
                em_fields,
                em_params,
                None,
                start,
                goal,
                rn.dense_id,
                100,
                net_half_w_um,
                false,
                false,
                &rn.core_cells,
                40.0,
                false,
                bend_penalty,
                xtalk_spacing_bias,
                max_expansions,
                g_score,
                came_from,
                came_dir,
                visited_stamp,
                *cur_stamp,
                heap,
            );
            if path.is_some() {
                new_necked[pi] = true;
            }
        }
        if was_routed && path.is_none() {
            all_prev_ok = false;
        }
        if let Some(ref pts) = path {
            for pt in pts {
                rn.core_cells
                    .insert(grid.idx(pt.layer as usize, pt.y as usize, pt.x as usize));
            }
        }
        new_paths[pi] = path;
    }
    rn.paths = new_paths;
    rn.pair_necked = new_necked;
    all_prev_ok
}

fn count_path_bends_and_vias(path: &[GridPt]) -> (f32, usize, usize) {
    if path.len() < 2 {
        return (0.0, 0, 0);
    }
    let mut len = 0.0f32;
    let mut bends = 0usize;
    let mut vias = 0usize;
    let mut prev_dir = (0i32, 0i32);
    for k in 1..path.len() {
        let a = path[k - 1];
        let b = path[k];
        if a.layer != b.layer {
            vias += 1;
            prev_dir = (0, 0);
        } else {
            let dx = b.x as i32 - a.x as i32;
            let dy = b.y as i32 - a.y as i32;
            len += if dx != 0 && dy != 0 { 1.414 } else { 1.0 };
            let dir = (dx.signum(), dy.signum());
            if prev_dir != (0, 0) && dir != prev_dir {
                bends += 1;
            }
            prev_dir = dir;
        }
    }
    (len, bends, vias)
}

fn net_gloss_cost(rn: &RoutedNet) -> (f32, usize, usize) {
    let mut total_len = 0.0f32;
    let mut total_bends = 0usize;
    let mut total_vias = 0usize;
    for path in rn.paths.iter().flatten() {
        let (l, b, v) = count_path_bends_and_vias(path);
        total_len += l;
        total_bends += b;
        total_vias += v;
    }
    let cost = total_len + total_vias as f32 * 6.5 + total_bends as f32 * 0.65;
    (cost, total_bends, total_vias)
}

/// Phase 2c: Whole-Board Trace Glossing, Crosstalk Spreading & 45° Ray Shortcut Collapse.
/// Makes routed traces visibly straighter, cleaner, fewer bends, and fewer unnecessary vias.
#[allow(clippy::too_many_arguments)]
fn gloss_and_straighten_all_nets(
    grid: &mut RoutingGrid,
    em_fields: &mut EmFieldGrid,
    routed_nets: &mut [RoutedNet],
    net_half_w_um: &[u16],
    max_expansions: usize,
    g_score: &mut [f32],
    came_from: &mut [u32],
    came_dir: &mut [u8],
    visited_stamp: &mut [u32],
    cur_stamp: &mut u32,
    heap: &mut BinaryHeap<HeapNode>,
) -> (usize, usize) {
    let mut glossed_nets = 0usize;
    let mut bends_removed = 0usize;

    // Pass 1: Strict re-route glossing with EM-aware spacing + 45° neatness
    for rn in routed_nets.iter_mut() {
        let routed_cnt = rn.paths.iter().filter(|p| p.is_some()).count();
        if routed_cnt == 0 {
            continue;
        }
        let (old_cost, old_bends, old_vias) = net_gloss_cost(rn);
        if old_vias == 0 && old_bends <= routed_cnt * 2 {
            continue;
        }

        let snap = (rn.paths.clone(), rn.pair_necked.clone(), rn.core_cells.clone());
        unclaim_net(grid, em_fields, rn);
        let ok = reroute_net_strict(
            grid,
            em_fields,
            rn,
            net_half_w_um,
            0.55, // clean 45° straightness without overriding ±3H return corridors
            0.22, // gently spread parallel traces apart to lower crosstalk
            max_expansions,
            g_score,
            came_from,
            came_dir,
            visited_stamp,
            cur_stamp,
            heap,
        );
        let new_routed = rn.paths.iter().filter(|p| p.is_some()).count();
        let (new_cost, new_bends, _) = net_gloss_cost(rn);
        let clean = ok
            && new_routed >= routed_cnt
            && !has_net_clearance_conflict(grid, rn, net_half_w_um);

        if clean && new_cost + 0.40 < old_cost {
            claim_net(grid, em_fields, rn);
            glossed_nets += 1;
            bends_removed += old_bends.saturating_sub(new_bends);
        } else {
            rn.paths = snap.0;
            rn.pair_necked = snap.1;
            rn.core_cells = snap.2;
            claim_net(grid, em_fields, rn);
        }
    }

    // Pass 2: Exact 0°/90°/45° polyline shortcut collapse (eliminates local stair-stepping!)
    for rn in routed_nets.iter_mut() {
        if rn.paths.iter().all(Option::is_none) {
            continue;
        }
        unclaim_net(grid, em_fields, rn);
        let mut net_changed = false;
        let dense = rn.dense_id;
        for (pi, path_opt) in rn.paths.iter_mut().enumerate() {
            let Some(path) = path_opt else { continue };
            let eff_hw = if rn.pair_necked[pi] {
                rn.width_um.min(200) / 2
            } else {
                rn.width_um / 2
            };
            let (_, b_before, _) = count_path_bends_and_vias(path);
            let collapsed = collapse_45deg_shortcuts(grid, path, dense, eff_hw, net_half_w_um);
            let (_, b_after, _) = count_path_bends_and_vias(&collapsed);
            if collapsed.len() < path.len() || b_after < b_before {
                bends_removed += b_before.saturating_sub(b_after);
                *path = collapsed;
                net_changed = true;
            }
        }
        if net_changed {
            rn.core_cells.clear();
            for path in rn.paths.iter().flatten() {
                for pt in path {
                    rn.core_cells
                        .insert(grid.idx(pt.layer as usize, pt.y as usize, pt.x as usize));
                }
            }
        }
        claim_net(grid, em_fields, rn);
    }

    (glossed_nets, bends_removed)
}

/// Collapses local jagged staircases `path[i..=j]` on the same copper layer into a crisp straight
/// 0°/90°/45° ray whenever every intermediate cell satisfies exact static & dynamic clearance.
fn collapse_45deg_shortcuts(
    grid: &RoutingGrid,
    path: &[GridPt],
    net_dense: i32,
    my_hw_um: u16,
    net_half_w_um: &[u16],
) -> Vec<GridPt> {
    if path.len() < 4 {
        return path.to_vec();
    }
    let need_wide_static = my_hw_um >= 140;
    let mut out = Vec::with_capacity(path.len());
    let mut i = 0usize;
    out.push(path[0]);

    while i + 1 < path.len() {
        let a = path[i];
        let mut jumped = false;
        let max_j = (i + 10).min(path.len() - 1);
        for j in (i + 2..=max_j).rev() {
            let b = path[j];
            if b.layer != a.layer {
                continue;
            }
            // Ensure no via occurs strictly between i and j
            if path[i + 1..j].iter().any(|p| p.layer != a.layer) {
                continue;
            }
            let dx = b.x as i32 - a.x as i32;
            let dy = b.y as i32 - a.y as i32;
            let is_oct = dx == 0 || dy == 0 || dx.abs() == dy.abs();
            if !is_oct {
                continue;
            }
            let steps = dx.abs().max(dy.abs());
            if steps <= 1 || (steps as usize) >= (j - i) {
                continue;
            }
            let sx = dx.signum();
            let sy = dy.signum();
            let mut ray_ok = true;
            for s in 1..steps {
                let cx = a.x as i32 + sx * s;
                let cy = a.y as i32 + sy * s;
                if cx < 0 || cy < 0 || cx >= grid.nx as i32 || cy >= grid.ny as i32 {
                    ray_ok = false;
                    break;
                }
                let ux = cx as usize;
                let uy = cy as usize;
                let l = a.layer as usize;
                if !grid.can_enter_static(l, uy, ux, net_dense) {
                    ray_ok = false;
                    break;
                }
                if need_wide_static {
                    for &(ox, oy) in &[(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
                        let ex = cx + ox;
                        let ey = cy + oy;
                        if ex < 0
                            || ey < 0
                            || ex >= grid.nx as i32
                            || ey >= grid.ny as i32
                            || !grid.can_enter_static(l, ey as usize, ex as usize, net_dense)
                        {
                            ray_ok = false;
                            break;
                        }
                    }
                    if !ray_ok {
                        break;
                    }
                }
                if sx != 0 && sy != 0 && my_hw_um >= 90 {
                    let px = (cx - sx) as usize;
                    let py = (cy - sy) as usize;
                    let c1 = grid.idx(l, py, ux);
                    let c2 = grid.idx(l, uy, px);
                    if !grid.can_enter_static(l, py, ux, net_dense)
                        && !grid.can_enter_static(l, uy, px, net_dense)
                    {
                        ray_ok = false;
                        break;
                    }
                    let b1 = grid.dyn_occ[c1] > 0
                        && !(grid.dyn_occ[c1] == 1 && grid.dyn_single_net[c1] == net_dense);
                    let b2 = grid.dyn_occ[c2] > 0
                        && !(grid.dyn_occ[c2] == 1 && grid.dyn_single_net[c2] == net_dense);
                    if b1 || b2 {
                        ray_ok = false;
                        break;
                    }
                }
                let (ok, _) = check_cell_clearance(grid, l, uy, ux, net_dense, my_hw_um, net_half_w_um);
                if !ok {
                    ray_ok = false;
                    break;
                }
            }
            if ray_ok {
                for s in 1..=steps {
                    out.push(GridPt {
                        x: (a.x as i32 + sx * s) as u16,
                        y: (a.y as i32 + sy * s) as u16,
                        layer: a.layer,
                    });
                }
                i = j;
                jumped = true;
                break;
            }
        }
        if !jumped {
            i += 1;
            out.push(path[i]);
        }
    }
    out
}
