//! GPU-accelerated 64-population hierarchical functional-block PCB placement engine (`autopcb-place`).

pub mod blocks;
pub mod geometry;
pub mod gpu_evo;
pub mod legalize;

use autopcb_ir::{CanonicalBoard, ComponentId, NetId};
use autopcb_semantic::{
    analyze_board, component_body_bbox, ComponentRole, EdgePreference, FunctionalDomain,
    SemanticAnalysis,
};
use geometry::BoardPolygon;
use gpu_evo::{evolve_populations, GpuCompState, GpuPlaceEdge};
use legalize::{
    apply_placement_to_board, legalize_population, CompPlacementMeta, DenseFunctionalBlock,
    LegalizedCandidate,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlaceError {
    #[error("board has no valid outline bounding box")]
    MissingOutline,
    #[error("board contains no components to place")]
    NoComponents,
}

/// Configuration knobs for M1.8 GPU 64-population hierarchical functional-block placement.
#[derive(Copy, Clone, Debug)]
pub struct PlaceConfig {
    pub population_count: u32,
    pub iterations: u32,
    pub edge_margin_mm: f32,
    pub component_gap_mm: f32,
    /// If `None`, automatically enables dual-side placement when single-side area utilization > 55%.
    pub allow_dual_side: Option<bool>,
    pub prefer_gpu: bool,
}

impl Default for PlaceConfig {
    fn default() -> Self {
        Self {
            population_count: 96,
            iterations: 26_000,
            edge_margin_mm: 0.6,
            component_gap_mm: 0.35,
            allow_dual_side: None,
            prefer_gpu: true,
        }
    }
}

/// Summary telemetry of a completed placement run (serializable for CLI / MCP / Review Studio).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlacementReport {
    pub backend_used: String,
    pub population_count: u32,
    pub component_count: usize,
    pub functional_block_count: usize,
    pub top_component_count: usize,
    pub bottom_component_count: usize,
    pub dual_side_enabled: bool,
    pub board_size_mm: [f64; 2],
    pub total_hpwl_mm: f64,
    pub pin_hpwl_mm: f64,
    pub weighted_hpwl_mm: f64,
    pub overlap_count: usize,
    pub out_of_bounds_count: usize,
    pub polygon_oob_count: usize,
    pub edge_connectors_flushed: usize,
    pub edge_connectors_total: usize,
    pub passive_alignment_pct: f64,
    pub rf_keepout_count: usize,
    pub avg_decap_to_parent_mm: f64,
    pub max_decap_to_parent_mm: f64,
    pub crystal_to_mcu_mm: Option<f64>,
    pub rf_to_antenna_mm: Option<f64>,
    pub top_utilization_pct: f64,
    pub bottom_utilization_pct: f64,
    pub elapsed_ms: f64,
    pub top_candidates: Vec<CandidateSummary>,
    pub domain_counts: Vec<DomainCountSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateSummary {
    pub rank: usize,
    pub pop_index: usize,
    pub total_hpwl_mm: f64,
    pub pin_hpwl_mm: f64,
    pub weighted_hpwl_mm: f64,
    pub overlap_count: usize,
    pub out_of_bounds_count: usize,
    pub polygon_oob_count: usize,
    pub edge_connectors_flushed: usize,
    pub passive_alignment_pct: f64,
    pub avg_decap_to_parent_mm: f64,
    pub top_utilization_pct: f64,
    pub bottom_utilization_pct: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DomainCountSummary {
    pub domain: FunctionalDomain,
    pub label_zh: String,
    pub color_hex: String,
    pub count: usize,
}

/// Output of `auto_place_board`: the best placed `CanonicalBoard`, semantic profile, and telemetry report.
#[derive(Clone, Debug)]
pub struct PlacementResult {
    pub board: CanonicalBoard,
    pub semantics: SemanticAnalysis,
    pub report: PlacementReport,
}

/// Runs full M1.8 pipeline: schematic + netlist functional-block recognition -> exact polygon outline ->
/// 64-population GPU physics evolution -> parallel hierarchical functional-block floorplanning &
/// collinear row/column micro-array packing (with exact TH-pin opposite-side exclusion & single-side SMT economy)
/// -> Pareto selection -> atomic world pad & RF keepout sync.
pub fn auto_place_board(
    input_board: &CanonicalBoard,
    config: PlaceConfig,
) -> Result<PlacementResult, PlaceError> {
    let t0 = Instant::now();
    let poly = BoardPolygon::from_board(input_board).ok_or(PlaceError::MissingOutline)?;
    if input_board.components.is_empty() {
        return Err(PlaceError::NoComponents);
    }

    let board_w = poly.width;
    let board_h = poly.height;
    let semantics = analyze_board(input_board);
    let n = semantics.ordered_ids.len();
    let pop_count = config.population_count.max(1);

    let dual_side = config
        .allow_dual_side
        .unwrap_or(semantics.recommend_dual_side);

    let id_to_idx: HashMap<ComponentId, usize> = semantics
        .ordered_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();

    let (metas, net_si_weights) = build_placement_metas(input_board, &semantics, &id_to_idx);
    let hub_idx = semantics
        .hub_component
        .and_then(|cid| id_to_idx.get(&cid).copied());
    let dense_blocks: Vec<DenseFunctionalBlock> = semantics
        .blocks
        .iter()
        .filter_map(|b| {
            let anchor_idx = *id_to_idx.get(&b.anchor)?;
            let member_indices: Vec<usize> = b
                .members
                .iter()
                .filter_map(|m| id_to_idx.get(m).copied())
                .collect();
            Some(DenseFunctionalBlock {
                id: b.id,
                anchor_idx,
                member_indices,
                total_area_mm2: b.total_area_mm2,
                priority_tier: b.priority_tier,
            })
        })
        .collect();

    let (edge_offsets, edges) = build_csr_graph(input_board, &semantics, &id_to_idx);

    let initial_states = seed_populations(
        &semantics,
        &poly,
        pop_count as usize,
        config.edge_margin_mm,
        dual_side,
    );

    let (evolved, backend_used) = evolve_populations(
        &initial_states,
        &edge_offsets,
        &edges,
        pop_count,
        n as u32,
        board_w,
        board_h,
        config.edge_margin_mm,
        config.component_gap_mm,
        config.iterations,
        config.prefer_gpu,
    );

    // Pre-rank all 64 evolved populations, then run hierarchical block floorplanner on Top 16 in parallel!
    let mut pre_scores: Vec<(usize, f64)> = (0..(pop_count as usize))
        .into_par_iter()
        .map(|p| {
            let slice = &evolved[p * n..(p + 1) * n];
            let s = quick_raw_score(slice, &edge_offsets, &edges, config.component_gap_mm);
            (p, s)
        })
        .collect();
    pre_scores.sort_by(|a, b| a.1.total_cmp(&b.1));
    let top_k = pre_scores.len().min(24);

    let mut legalized: Vec<LegalizedCandidate> = pre_scores[..top_k]
        .par_iter()
        .map(|&(p_idx, _)| {
            let slice = &evolved[p_idx * n..(p_idx + 1) * n];
            legalize_population(
                p_idx,
                slice,
                &metas,
                &dense_blocks,
                hub_idx,
                &net_si_weights,
                &poly,
                &edge_offsets,
                &edges,
                config.edge_margin_mm,
                config.component_gap_mm,
                dual_side,
            )
        })
        .collect();

    // Pareto selection:
    // 1. 0 overlaps + 0 polygon OOB first
    // 2. Maximum edge-flushed connectors
    // 3. Lowest combined craft objective (Pin HPWL + Weighted HPWL - Row/Col Alignment craft bonus)
    legalized.sort_by(|a, b| {
        let viol_a = a.overlap_count + a.out_of_bounds_count + a.polygon_oob_count;
        let viol_b = b.overlap_count + b.out_of_bounds_count + b.polygon_oob_count;
        let miss_edge_a = a.edge_connectors_total.saturating_sub(a.edge_connectors_flushed);
        let miss_edge_b = b.edge_connectors_total.saturating_sub(b.edge_connectors_flushed);
        viol_a
            .cmp(&viol_b)
            .then_with(|| miss_edge_a.cmp(&miss_edge_b))
            .then_with(|| {
                let score_a = a.pin_hpwl_mm - a.passive_alignment_pct * 4.0;
                let score_b = b.pin_hpwl_mm - b.passive_alignment_pct * 4.0;
                score_a.total_cmp(&score_b)
            })
    });

    let best = &legalized[0];
    let mut placed_board = input_board.clone();
    apply_placement_to_board(&mut placed_board, &semantics.ordered_ids, best);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let top_candidates: Vec<CandidateSummary> = legalized
        .iter()
        .take(5)
        .enumerate()
        .map(|(rank, c)| CandidateSummary {
            rank: rank + 1,
            pop_index: c.pop_index,
            total_hpwl_mm: c.total_hpwl_mm,
            pin_hpwl_mm: c.pin_hpwl_mm,
            weighted_hpwl_mm: c.weighted_hpwl_mm,
            overlap_count: c.overlap_count,
            out_of_bounds_count: c.out_of_bounds_count,
            polygon_oob_count: c.polygon_oob_count,
            edge_connectors_flushed: c.edge_connectors_flushed,
            passive_alignment_pct: c.passive_alignment_pct,
            avg_decap_to_parent_mm: c.avg_decap_to_parent_mm,
            top_utilization_pct: c.top_utilization * 100.0,
            bottom_utilization_pct: c.bottom_utilization * 100.0,
        })
        .collect();

    let all_domains = [
        FunctionalDomain::McuCore,
        FunctionalDomain::RfAndCellular,
        FunctionalDomain::PowerAndBattery,
        FunctionalDomain::UsbAndInterface,
        FunctionalDomain::SensorsAndUi,
        FunctionalDomain::Mechanical,
    ];
    let domain_counts: Vec<DomainCountSummary> = all_domains
        .into_iter()
        .map(|d| {
            let cnt = semantics
                .components
                .values()
                .filter(|c| c.domain == d)
                .count();
            DomainCountSummary {
                domain: d,
                label_zh: d.label_zh().to_string(),
                color_hex: d.color_hex().to_string(),
                count: cnt,
            }
        })
        .filter(|s| s.count > 0)
        .collect();

    let report = PlacementReport {
        backend_used,
        population_count: pop_count,
        component_count: n,
        functional_block_count: dense_blocks.len(),
        top_component_count: best.top_component_count,
        bottom_component_count: best.bottom_component_count,
        dual_side_enabled: dual_side,
        board_size_mm: [board_w as f64, board_h as f64],
        total_hpwl_mm: best.total_hpwl_mm,
        pin_hpwl_mm: best.pin_hpwl_mm,
        weighted_hpwl_mm: best.weighted_hpwl_mm,
        overlap_count: best.overlap_count,
        out_of_bounds_count: best.out_of_bounds_count,
        polygon_oob_count: best.polygon_oob_count,
        edge_connectors_flushed: best.edge_connectors_flushed,
        edge_connectors_total: best.edge_connectors_total,
        passive_alignment_pct: best.passive_alignment_pct,
        rf_keepout_count: best.keepouts.len(),
        avg_decap_to_parent_mm: best.avg_decap_to_parent_mm,
        max_decap_to_parent_mm: best.max_decap_to_parent_mm,
        crystal_to_mcu_mm: best.crystal_to_mcu_mm,
        rf_to_antenna_mm: best.rf_to_antenna_mm,
        top_utilization_pct: best.top_utilization * 100.0,
        bottom_utilization_pct: best.bottom_utilization * 100.0,
        elapsed_ms,
        top_candidates,
        domain_counts,
    };

    Ok(PlacementResult {
        board: placed_board,
        semantics,
        report,
    })
}

fn build_placement_metas(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    id_to_idx: &HashMap<ComponentId, usize>,
) -> (Vec<CompPlacementMeta>, Vec<f32>) {
    let mut net_dense: HashMap<NetId, u32> = HashMap::new();
    let mut net_si_weights: Vec<f32> = Vec::new();
    let mut next_net_id = 0u32;
    let num_layers = board.stackup.copper_layer_count().max(2);
    let top_bit = 1u32;
    let bot_bit = 1u32 << (num_layers - 1);

    let metas = semantics
        .ordered_ids
        .iter()
        .map(|&cid| {
            let comp = &board.components[cid];
            let cs = &semantics.components[&cid];
            let local_bb = component_body_bbox(board, comp);
            let cc = local_bb.center();
            let fp_u = comp.footprint_name.to_ascii_uppercase();

            let hard_edge_flush = matches!(cs.role, ComponentRole::Antenna | ComponentRole::SimCard)
                || (cs.role == ComponentRole::EdgeConnector && !fp_u.contains("HDR-TH"));

            let mut local_pads = Vec::with_capacity(comp.pads.len());
            let mut local_opp_keepouts: Vec<[f32; 4]> = Vec::new();

            if cs.role == ComponentRole::MountingHole
                || cs.role == ComponentRole::Antenna
                || cs.has_both_copper_sides
            {
                // Full courtyard exclusion on opposite side for mounting holes, antenna, and double-sided connectors (P1)
                local_opp_keepouts.push([
                    0.0,
                    0.0,
                    (cs.body_width_mm * 0.5) as f32,
                    (cs.body_height_mm * 0.5) as f32,
                ]);
            }

            let opp_copper_bit = match comp.side {
                autopcb_ir::BoardSide::Top => bot_bit,
                autopcb_ir::BoardSide::Bottom => top_bit,
            };

            for &pid in &comp.pads {
                if let Some(pad) = board.pads.get(pid) {
                    let lp = (pad.position - comp.origin).rotate(-comp.rotation) - cc;
                    let lx = lp.x.to_mm_f64() as f32;
                    let ly = lp.y.to_mm_f64() as f32;

                    if let Some(nid) = pad.net {
                        if !semantics.global_gnd_nets.contains(&nid) {
                            let dense_nid = *net_dense.entry(nid).or_insert_with(|| {
                                let v = next_net_id;
                                next_net_id += 1;
                                let w = semantics
                                    .net_rules
                                    .get(&nid)
                                    .map(|r| r.si_weight)
                                    .unwrap_or(1.0);
                                net_si_weights.push(w);
                                v
                            });
                            local_pads.push((lx, ly, dense_nid));
                        }
                    }

                    // For through-hole components (BT1, S2/S3/S4, P2, CN1, LS1), ONLY the actual drill pads
                    // (not the empty plastic body!) protrude onto the opposite side!
                    let allow_per_pad_opp = !cs.has_both_copper_sides
                        && cs.role != ComponentRole::MountingHole
                        && cs.role != ComponentRole::Antenna;
                    if allow_per_pad_opp
                        && (pad.drill.is_some() || (pad.copper_layers.0 & opp_copper_bit) != 0)
                    {
                        let local_rot = pad.rotation - comp.rotation;
                        let pbb = pad.shape.world_bbox(lp, local_rot);
                        let phw = (pbb.width().to_mm_f64() * 0.5) as f32 + 0.25;
                        let phh = (pbb.height().to_mm_f64() * 0.5) as f32 + 0.25;
                        local_opp_keepouts.push([lx, ly, phw, phh]);
                    }
                }
            }

            CompPlacementMeta {
                designator: comp.designator.clone(),
                footprint: comp.footprint_name.clone(),
                role: cs.role,
                edge_pref: cs.edge_pref,
                parent_idx: cs.parent_ic.and_then(|pid| id_to_idx.get(&pid).copied()),
                block_id: cs.block_id,
                orig_side: comp.side,
                has_th_pads: cs.has_th_pads,
                has_both_copper_sides: cs.has_both_copper_sides,
                prefer_bottom_mech: cs.prefer_bottom_mech,
                occupies_both_sides: cs.occupies_both_sides,
                bottom_side_friendly: cs.bottom_side_friendly,
                hard_edge_flush,
                local_pads,
                local_opp_keepouts,
            }
        })
        .collect();
    (metas, net_si_weights)
}

fn build_csr_graph(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    id_to_idx: &HashMap<ComponentId, usize>,
) -> (Vec<u32>, Vec<GpuPlaceEdge>) {
    let n = semantics.ordered_ids.len();
    let mut adj: Vec<HashMap<(usize, u32), (f32, f32)>> = vec![HashMap::new(); n];

    let mut net_to_comps: HashMap<_, Vec<usize>> = HashMap::new();
    for (ci, &cid) in semantics.ordered_ids.iter().enumerate() {
        let mut seen = std::collections::HashSet::new();
        for &pid in &board.components[cid].pads {
            if let Some(pad) = board.pads.get(pid) {
                if let Some(nid) = pad.net {
                    if !semantics.global_gnd_nets.contains(&nid) && seen.insert(nid) {
                        net_to_comps.entry(nid).or_default().push(ci);
                    }
                }
            }
        }
    }

    let mut diff_net_names = std::collections::HashSet::new();
    for dp in &board.intent.diff_pairs {
        diff_net_names.insert(dp.pos_net.to_ascii_uppercase());
        diff_net_names.insert(dp.neg_net.to_ascii_uppercase());
    }

    for (nid, comps) in net_to_comps {
        let deg = comps.len();
        if !(2..=24).contains(&deg) {
            continue;
        }
        let nname = board.net_name(Some(nid)).to_ascii_uppercase();
        let base_w = if diff_net_names.contains(&nname) {
            5.0f32
        } else if let Some(rule) = semantics.net_rules.get(&nid) {
            rule.si_weight
        } else if semantics.power_nets.contains(&nid) {
            1.6f32
        } else {
            1.0f32
        };
        let clique_w = base_w * (2.0 / (deg as f32 - 1.0));
        for i in 0..deg {
            for j in (i + 1)..deg {
                let a = comps[i];
                let b = comps[j];
                adj[a]
                    .entry((b, 0))
                    .and_modify(|e| e.0 += clique_w)
                    .or_insert((clique_w, 0.0));
                adj[b]
                    .entry((a, 0))
                    .and_modify(|e| e.0 += clique_w)
                    .or_insert((clique_w, 0.0));
            }
        }
    }

    for aff in &semantics.affinities {
        if let (Some(&a), Some(&b)) = (id_to_idx.get(&aff.comp_a), id_to_idx.get(&aff.comp_b)) {
            adj[a]
                .entry((b, 0))
                .and_modify(|e| e.0 += aff.weight)
                .or_insert((aff.weight, 0.0));
            adj[b]
                .entry((a, 0))
                .and_modify(|e| e.0 += aff.weight)
                .or_insert((aff.weight, 0.0));
        }
    }

    // Extra intra-block spring cohesion so all members of a FunctionalBlock move together during GPU evolution!
    for blk in &semantics.blocks {
        if let Some(&anc) = id_to_idx.get(&blk.anchor) {
            for &m in &blk.members {
                if let Some(&mi) = id_to_idx.get(&m) {
                    if mi != anc {
                        adj[anc]
                            .entry((mi, 0))
                            .and_modify(|e| e.0 += 8.0)
                            .or_insert((8.0, 0.0));
                        adj[mi]
                            .entry((anc, 0))
                            .and_modify(|e| e.0 += 8.0)
                            .or_insert((8.0, 0.0));
                    }
                }
            }
        }
    }

    for rep in &semantics.repulsions {
        if let (Some(&a), Some(&b)) = (id_to_idx.get(&rep.comp_a), id_to_idx.get(&rep.comp_b)) {
            adj[a].insert((b, 1), (rep.weight, rep.min_dist_mm));
            adj[b].insert((a, 1), (rep.weight, rep.min_dist_mm));
        }
    }

    let mut offsets = Vec::with_capacity(n + 1);
    let mut edges = Vec::new();
    offsets.push(0u32);
    for row in adj {
        let mut items: Vec<_> = row.into_iter().collect();
        items.sort_unstable_by_key(|((other, is_repel), _)| (*other, *is_repel));
        for ((other, is_repel), (weight, min_dist)) in items {
            edges.push(GpuPlaceEdge {
                other_comp: other as u32,
                weight,
                min_dist,
                is_repel,
            });
        }
        offsets.push(edges.len() as u32);
    }
    (offsets, edges)
}

struct Rng64(u64);
impl Rng64 {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn seed_populations(
    semantics: &SemanticAnalysis,
    poly: &BoardPolygon,
    pop_count: usize,
    edge_margin: f32,
    dual_side: bool,
) -> Vec<GpuCompState> {
    let n = semantics.ordered_ids.len();
    let board_w = poly.width;
    let board_h = poly.height;
    let mut states = Vec::with_capacity(pop_count * n);

    let hole_indices: Vec<usize> = semantics
        .ordered_ids
        .iter()
        .enumerate()
        .filter(|(_, id)| semantics.components[*id].role == ComponentRole::MountingHole)
        .map(|(i, _)| i)
        .collect();
    let (max_hole_hw, max_hole_hh) = hole_indices
        .iter()
        .map(|&i| {
            let cs = &semantics.components[&semantics.ordered_ids[i]];
            ((cs.body_width_mm * 0.5) as f32, (cs.body_height_mm * 0.5) as f32)
        })
        .fold((2.0f32, 2.0f32), |(aw, ah), (w, h)| (aw.max(w), ah.max(h)));
    let corners = poly.safe_corner_anchors(max_hole_hw, max_hole_hh, edge_margin);

    // Single-Side SMT Reflow Economy: place bulky mechanical/TH parts (`prefer_bottom_mech`, like BT1/S2/S3/S4/P3)
    // on Bottom, keeping ~95% of SMD ICs & passives cleanly on Top!
    let mut base_bottom = vec![false; n];
    if dual_side {
        let mut top_area = semantics.total_component_area_mm2;
        for (i, cid) in semantics.ordered_ids.iter().enumerate() {
            let cs = &semantics.components[cid];
            if cs.prefer_bottom_mech {
                base_bottom[i] = true;
                top_area -= cs.area_mm2;
            }
        }
        // Only spill extra SMDs to Bottom if Top SMD utilization still exceeds 58%
        let target_top = semantics.board_area_mm2 * 0.58;
        if top_area > target_top {
            for (i, cid) in semantics.ordered_ids.iter().enumerate() {
                if top_area <= target_top {
                    break;
                }
                let cs = &semantics.components[cid];
                if !base_bottom[i] && cs.bottom_side_friendly {
                    base_bottom[i] = true;
                    top_area -= cs.area_mm2;
                }
            }
        }
    }

    for pop in 0..pop_count {
        let mut rng = Rng64(
            0x9E37_79B9_7F4A_7C15u64 ^ (pop as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9),
        );
        let flip_y_layout = (pop % 2) == 1;

        for (i, cid) in semantics.ordered_ids.iter().enumerate() {
            let cs = &semantics.components[cid];
            let hw = (cs.body_width_mm * 0.5) as f32;
            let hh = (cs.body_height_mm * 0.5) as f32;
            let min_x = edge_margin + hw;
            let max_x = (board_w - edge_margin - hw).max(min_x);
            let min_y = edge_margin + hh;
            let max_y = (board_h - edge_margin - hh).max(min_y);

            let side_bit = u32::from(base_bottom[i]);
            // During GPU evolution, ONLY MountingHole, Antenna, and double-sided connectors (P1) block full area
            // on both sides — TH body parts (BT1, S2/S3/S4) let Top SMDs flow freely over their plastic underside!
            let both_bit = if cs.role == ComponentRole::MountingHole
                || cs.role == ComponentRole::Antenna
                || cs.has_both_copper_sides
            {
                32u32
            } else {
                0u32
            };

            let mut fixed_bit = 0u32;
            let mut edge_code = 0u32;

            let (mut x, mut y) = match cs.domain {
                FunctionalDomain::RfAndCellular => {
                    let y_zone = if flip_y_layout { 0.18 } else { 0.82 };
                    (
                        board_w * (0.25 + 0.50 * rng.next_f32()),
                        board_h * (y_zone + 0.12 * (rng.next_f32() - 0.5)),
                    )
                }
                FunctionalDomain::UsbAndInterface => {
                    let y_zone = if flip_y_layout { 0.88 } else { 0.12 };
                    (
                        board_w * (0.20 + 0.60 * rng.next_f32()),
                        board_h * (y_zone + 0.10 * (rng.next_f32() - 0.5)),
                    )
                }
                FunctionalDomain::PowerAndBattery => (
                    board_w * (0.25 + 0.50 * rng.next_f32()),
                    board_h * (0.25 + 0.25 * rng.next_f32()),
                ),
                FunctionalDomain::McuCore => (
                    board_w * (0.30 + 0.40 * rng.next_f32()),
                    board_h * (0.38 + 0.22 * rng.next_f32()),
                ),
                FunctionalDomain::SensorsAndUi => (
                    board_w * (0.15 + 0.70 * rng.next_f32()),
                    board_h * (0.25 + 0.50 * rng.next_f32()),
                ),
                FunctionalDomain::Mechanical => (board_w * 0.5, board_h * 0.5),
            };

            match cs.edge_pref {
                EdgePreference::CornerAnchor => {
                    if let Some(pos) = hole_indices.iter().position(|&hi| hi == i) {
                        if pos < 4 {
                            x = corners[pos].0;
                            y = corners[pos].1;
                            fixed_bit = 2;
                        }
                    }
                }
                EdgePreference::RfEdgeWithKeepout => {
                    edge_code = if flip_y_layout { 2 } else { 1 };
                    y = if flip_y_layout { min_y } else { max_y };
                }
                EdgePreference::RequiredEdge => {
                    edge_code = if cs.designator.to_ascii_uppercase().starts_with("USB")
                        || cs.designator.eq_ignore_ascii_case("P1")
                    {
                        if flip_y_layout { 1 } else { 2 }
                    } else {
                        3
                    };
                }
                _ => {}
            }

            states.push(GpuCompState {
                x: x.clamp(min_x, max_x),
                y: y.clamp(min_y, max_y),
                hw,
                hh,
                vx: 0.0,
                vy: 0.0,
                flags: side_bit | fixed_bit | (edge_code << 2) | both_bit,
                _pad: 0,
            });
        }
    }

    states
}

fn quick_raw_score(
    slice: &[GpuCompState],
    edge_offsets: &[u32],
    edges: &[GpuPlaceEdge],
    gap_mm: f32,
) -> f64 {
    let n = slice.len();
    let mut score = 0.0f64;
    for ci in 0..n {
        let a = slice[ci];
        for &edge in &edges[(edge_offsets[ci] as usize)..(edge_offsets[ci + 1] as usize)] {
            if edge.is_repel == 0 && (edge.other_comp as usize) > ci {
                let b = slice[edge.other_comp as usize];
                score += ((a.x - b.x).abs() + (a.y - b.y).abs()) as f64 * edge.weight as f64;
            }
        }
        let my_side = a.flags & 1;
        let my_both = (a.flags & 32) != 0;
        for b in slice.iter().skip(ci + 1) {
            if my_both || (b.flags & 32) != 0 || (b.flags & 1) == my_side {
                let ox = a.hw + b.hw + gap_mm - (a.x - b.x).abs();
                let oy = a.hh + b.hh + gap_mm - (a.y - b.y).abs();
                if ox > 0.0 && oy > 0.0 {
                    score += (ox * oy) as f64 * 25.0;
                }
            }
        }
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_geom::{MicroDeg, Nm, PadShape, Point2, PolygonWithHoles};
    use autopcb_ir::{BoardSide, Component, CopperLayerMask, Net, Pad, Stackup};

    #[test]
    fn auto_place_64pop_achieves_zero_overlaps_and_in_bounds() {
        let mut board = CanonicalBoard::new("Place-Test", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(50.0, 0.0),
                Point2::from_mm(50.0, 40.0),
                Point2::from_mm(0.0, 40.0),
            ],
            holes: vec![],
        };
        let n_usb_p = board.nets.insert(Net { name: "USB_P".into(), class_name: None });
        let n_pwr = board.nets.insert(Net { name: "+3.3V".into(), class_name: None });
        let n_gnd = board.nets.insert(Net { name: "GND".into(), class_name: None });

        let specs = [
            ("U1", "STM32F407", "LQFP-64", 10.0, 10.0, vec![n_usb_p, n_pwr, n_gnd]),
            ("USB1", "TYPE-C", "USB-C", 9.0, 7.0, vec![n_usb_p, n_gnd]),
            ("Y1", "12MHZ", "SMD-3225", 3.5, 2.8, vec![n_pwr, n_gnd]),
            ("C1", "100nF", "0402", 1.2, 0.7, vec![n_pwr, n_gnd]),
            ("C2", "10uF", "0603", 1.8, 1.0, vec![n_pwr, n_gnd]),
            ("LS1", "Hole", "2.3mmLuosikong", 4.0, 4.0, vec![n_gnd]),
            ("LS2", "Hole", "2.3mmLuosikong", 4.0, 4.0, vec![n_gnd]),
            ("LS3", "Hole", "2.3mmLuosikong", 4.0, 4.0, vec![n_gnd]),
            ("LS4", "Hole", "2.3mmLuosikong", 4.0, 4.0, vec![n_gnd]),
        ];

        for (idx, (des, val, fp, w, h, nets)) in specs.into_iter().enumerate() {
            let origin = Point2::from_mm(80.0 + idx as f64 * 12.0, 20.0);
            let cid = board.components.insert(Component {
                designator: des.into(),
                value: val.into(),
                footprint_name: fp.into(),
                lcsc_part: None,
                side: BoardSide::Top,
                origin,
                rotation: MicroDeg::ZERO,
                pads: vec![],
                courtyard: Some(autopcb_geom::BBox2::from_points(
                    Point2::from_mm(-w * 0.5, -h * 0.5),
                    Point2::from_mm(w * 0.5, h * 0.5),
                )),
                power_dissipation_mw: None,
                vendor_uuid: None,
            });
            for (pi, nid) in nets.into_iter().enumerate() {
                let pid = board.pads.insert(Pad {
                    component: cid,
                    number: format!("{}", pi + 1),
                    net: Some(nid),
                    position: origin + Point2::from_mm(pi as f64 * 0.5, 0.0),
                    rotation: MicroDeg::ZERO,
                    shape: PadShape::Rect {
                        width: Nm::from_um(400),
                        height: Nm::from_um(400),
                    },
                    drill: None,
                    copper_layers: CopperLayerMask::TOP,
                    solder_mask_margin: Nm::ZERO,
                });
                board.components[cid].pads.push(pid);
            }
        }

        let res = auto_place_board(
            &board,
            PlaceConfig {
                iterations: 260,
                ..PlaceConfig::default()
            },
        )
        .expect("placement succeeds");
        assert_eq!(res.report.overlap_count, 0);
        assert_eq!(res.report.out_of_bounds_count, 0);
        assert_eq!(res.report.polygon_oob_count, 0);
        assert_eq!(res.report.edge_connectors_flushed, res.report.edge_connectors_total);
        for comp in res.board.components.values() {
            let [x, y] = comp.origin.to_mm();
            assert!((0.0..=50.0).contains(&x), "{} x={x} out of bounds", comp.designator);
            assert!((0.0..=40.0).contains(&y), "{} y={y} out of bounds", comp.designator);
        }
    }
}
