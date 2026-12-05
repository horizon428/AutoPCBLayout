//! Two-Level Hierarchical Block Aggregation Engine (`block_aggregate.rs`).
//!
//! Architecture (applied symmetrically at two levels on top of `02_place_legacy_gpu`):
//! 1. **Level-1 Board Core Recognition**: identifies the highest-connectivity board hub (typically MCU `U10`).
//! 2. **Functional Block Identification & Level-2 Block Core Recognition**: discovers functional
//!    blocks and identifies each block's own physical core (intra-block links + active authority).
//! 3. **Phase A — Local Super-Block Synthesis (in clean local coordinates)**:
//!    - Centers each Level-2 Block Core at `(0, 0)` (respecting inward half-space for board-edge cores).
//!    - Places every block member along its exact pin-connection direction with pin-optimal rotation.
//!    - Resolves intra-block conflicts with cascaded **Intra-Block Push-and-Shove** (symmetric tangent
//!      split -> `+t`/`-t` cascade -> radial Ring-2 shove), producing a compact, zero-overlap **Super-Block**!
//! 4. **Phase B — Macro Arrangement Around Level-1 Core `★U10` + Inter-Block Push-and-Shove**:
//!    - Locks mechanical anchors & edge-flushed Super-Blocks on their board perimeters.
//!    - Places the Level-1 Board Core Super-Block (`BLK_U10`, with `U9` QSPI Flash & `Y1` Crystal
//!      already glued to `U10`'s exact pins!) cleanly inside the board.
//!    - Places every remaining Level-2 Super-Block around `★U10` along its exact block-to-`U10`
//!      pin-connection direction (choosing the best rigid `0°/90°/180°/270°` Super-Block orientation!),
//!      resolving inter-block collisions with cascaded **Rigid Inter-Block Push-and-Shove**!

use crate::geometry::{BoardPolygon, KeepoutBox};
use crate::legalize::{
    apply_placement_to_board, boxes_overlap, has_full_collision, rotate_offset, snap_grid,
    transform_opp_keepouts, CompPlacementMeta, DenseFunctionalBlock, LegalizedCandidate,
    LegalizedComp, WorldKeepoutBoxes,
};
use autopcb_ir::{BoardSide, CanonicalBoard};
use autopcb_semantic::{ComponentRole, EdgePreference, FunctionalDomain, PriorityTier, SemanticAnalysis};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Telemetry for a single functional block after Local Super-Block Synthesis & Macro Placement.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlockCoreSummary {
    pub block_id: usize,
    pub block_name: String,
    pub domain: FunctionalDomain,
    pub is_board_core_block: bool,
    pub core_designator: String,
    pub core_role: ComponentRole,
    pub core_intra_block_links: usize,
    pub core_total_signal_nets: usize,
    pub member_count: usize,
    pub member_designators: Vec<String>,
    pub pin_aligned_members: usize,
    pub intra_shoved_members: usize,
    pub placed_rigidly: bool,
    pub inter_block_shoved: bool,
    /// Block core center `(x_mm, y_mm)` in local board coordinates.
    pub core_pos_mm: [f64; 2],
    /// Aggregated block bounding box `[x0, y0, x1, y1]` in local board mm.
    pub block_bbox_mm: [f64; 4],
}

/// Complete report for the Two-Level Local-Cluster + Macro-Shove Block Aggregation stage.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlockAggregationReport {
    pub board_core_designator: String,
    pub board_core_role: ComponentRole,
    pub board_core_signal_nets: usize,
    pub total_components: usize,
    pub functional_block_count: usize,
    pub rigid_superblocks_placed: usize,
    pub total_members_aggregated: usize,
    pub total_pin_aligned: usize,
    pub total_intra_shove_displacements: usize,
    pub total_inter_block_shoves: usize,
    pub before_pin_hpwl_mm: f64,
    pub after_pin_hpwl_mm: f64,
    pub before_intra_block_hpwl_mm: f64,
    pub after_intra_block_hpwl_mm: f64,
    pub overlap_count: usize,
    pub out_of_bounds_count: usize,
    pub blocks: Vec<BlockCoreSummary>,
}

/// Output of `aggregate_blocks_two_level`: placed board right after two-level block aggregation + report.
#[derive(Clone, Debug)]
pub struct BlockAggregationResult {
    pub board: CanonicalBoard,
    pub report: BlockAggregationReport,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CardinalSide {
    East,
    West,
    North,
    South,
}

impl CardinalSide {
    #[inline]
    fn radial_dir(self) -> (f32, f32) {
        match self {
            Self::East => (1.0, 0.0),
            Self::West => (-1.0, 0.0),
            Self::North => (0.0, 1.0),
            Self::South => (0.0, -1.0),
        }
    }

    #[inline]
    fn tangent_dir(self) -> (f32, f32) {
        match self {
            Self::East | Self::West => (0.0, 1.0),
            Self::North | Self::South => (1.0, 0.0),
        }
    }
}

/// A single component's pose inside its functional block's local coordinate frame (core at `(0, 0)`).
#[derive(Copy, Clone, Debug)]
struct LocalMemberPose {
    comp_idx: usize,
    lx_mm: f32,
    ly_mm: f32,
    hw_mm: f32,
    hh_mm: f32,
    rot_deg: i32,
    side: BoardSide,
}

/// Assembled Level-2 Super-Block ready for rigid placement & inter-block push-and-shove around `★U10`.
#[derive(Clone, Debug)]
struct LocalSuperBlock {
    id: usize,
    priority_tier: PriorityTier,
    core_idx: usize,
    core_intra_links: usize,
    is_board_core_block: bool,
    is_edge_locked: bool,
    all_members: Vec<usize>,
    /// Rigid local poses (core at `(0, 0)` plus all non-fixed local members!).
    poses: Vec<LocalMemberPose>,
    /// Tight local envelope `[min_x, min_y, max_x, max_y]` relative to core `(0, 0)`.
    env: [f32; 4],
    pin_aligned_count: usize,
    intra_shoved_count: usize,
}

impl LocalSuperBlock {
    fn rotated_poses(&self, block_rot_deg: i32, shift_x: f32, shift_y: f32) -> Vec<(usize, LegalizedComp)> {
        let mut out = Vec::with_capacity(self.poses.len());
        let swap = block_rot_deg.rem_euclid(180) == 90;
        for p in &self.poses {
            let (rx, ry) = rotate_offset(p.lx_mm, p.ly_mm, block_rot_deg, false);
            let (hw, hh) = if swap { (p.hh_mm, p.hw_mm) } else { (p.hw_mm, p.hh_mm) };
            let rot = (p.rot_deg + block_rot_deg).rem_euclid(360);
            out.push((
                p.comp_idx,
                LegalizedComp {
                    x_mm: snap_grid(shift_x + rx),
                    y_mm: snap_grid(shift_y + ry),
                    hw_mm: hw,
                    hh_mm: hh,
                    rot_deg: rot,
                    side: p.side,
                    occupies_both_sides: false, // filled from meta on commit
                    edge_flushed: false,
                    in_aligned_strip: true,
                },
            ));
        }
        out
    }

    fn rotated_env(&self, block_rot_deg: i32) -> [f32; 4] {
        let corners = [
            (self.env[0], self.env[1]),
            (self.env[2], self.env[1]),
            (self.env[2], self.env[3]),
            (self.env[0], self.env[3]),
        ];
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for (cx, cy) in corners {
            let (rx, ry) = rotate_offset(cx, cy, block_rot_deg, false);
            x0 = x0.min(rx);
            y0 = y0.min(ry);
            x1 = x1.max(rx);
            y1 = y1.max(ry);
        }
        [x0, y0, x1, y1]
    }
}

/// Placed Super-Block record used during Phase B Rigid Inter-Block Push-and-Shove.
struct PlacedMacro {
    sb_idx: usize,
    movable: bool,
    block_rot_deg: i32,
    shift_x: f32,
    shift_y: f32,
}

/// Runs **Phase A (Local Super-Block Synthesis around each Level-2 Core with Intra-Block Shove)**
/// followed by **Phase B (Macro Arrangement around Level-1 Board Core `★U10` along Block-to-Core
/// Pin Directions with Rigid Inter-Block Push-and-Shove)**, stopping immediately afterward.
#[allow(clippy::too_many_arguments)]
pub fn aggregate_blocks_two_level(
    input_board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    base_candidate: &LegalizedCandidate,
    metas: &[CompPlacementMeta],
    dense_blocks: &[DenseFunctionalBlock],
    net_si_weights: &[f32],
    poly: &BoardPolygon,
    edge_margin: f32,
    gap_mm: f32,
) -> BlockAggregationResult {
    let n = metas.len();

    // 1. Exact signal-net incidence map
    let mut net_to_comps: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut comp_nets: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    for (ci, meta) in metas.iter().enumerate() {
        for &(_, _, nid) in &meta.local_pads {
            if comp_nets[ci].insert(nid) {
                net_to_comps.entry(nid).or_default().push(ci);
            }
        }
    }
    let is_local_signal_net = |nid: u32| -> bool {
        net_to_comps
            .get(&nid)
            .map(|v| v.len() >= 2 && v.len() <= 10)
            .unwrap_or(false)
    };

    // 2. Level-1 Board-Level Core Recognition (highest signal-net connectivity, typically MCU)
    let board_core_idx = (0..n)
        .max_by(|&a, &b| {
            let score = |i: usize| -> f64 {
                let local_nets = comp_nets[i]
                    .iter()
                    .filter(|&&nid| is_local_signal_net(nid))
                    .count() as f64;
                let total_nets = comp_nets[i].len() as f64;
                let pin_cnt = metas[i].local_pads.len() as f64;
                let role_bonus = match metas[i].role {
                    ComponentRole::Mcu => 120.0,
                    ComponentRole::RfModule => 45.0,
                    ComponentRole::PowerIc => 20.0,
                    ComponentRole::GeneralIc => 10.0,
                    _ => 0.0,
                };
                local_nets * 6.0 + total_nets * 2.0 + pin_cnt * 1.2 + role_bonus
            };
            score(a).total_cmp(&score(b)).then_with(|| b.cmp(&a))
        })
        .unwrap_or(0);

    // 3. Build functional block membership & absorb unassigned tightly-coupled passives
    let mut block_members_list: Vec<(usize, PriorityTier, Vec<usize>)> = dense_blocks
        .iter()
        .map(|b| (b.id, b.priority_tier, b.member_indices.clone()))
        .collect();
    let mut comp_to_block: Vec<Option<usize>> = vec![None; n];
    for (bi, (_, _, members)) in block_members_list.iter().enumerate() {
        for &m in members {
            if m < n {
                comp_to_block[m] = Some(bi);
            }
        }
    }

    for ci in 0..n {
        if comp_to_block[ci].is_some()
            || matches!(
                metas[ci].role,
                ComponentRole::MountingHole | ComponentRole::BatteryHolder | ComponentRole::Antenna
            )
            || metas[ci].prefer_bottom_mech
        {
            continue;
        }
        let mut block_votes: HashMap<usize, f64> = HashMap::new();
        for &nid in &comp_nets[ci] {
            if let Some(peers) = net_to_comps.get(&nid) {
                if peers.len() < 2 || peers.len() > 8 {
                    continue;
                }
                let w = net_si_weights.get(nid as usize).copied().unwrap_or(1.0) as f64
                    / ((peers.len() - 1) as f64);
                for &p in peers {
                    if p != ci {
                        if let Some(bi) = comp_to_block[p] {
                            *block_votes.entry(bi).or_insert(0.0) += w;
                        }
                    }
                }
            }
        }
        if let Some((&best_bi, &best_w)) = block_votes
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
        {
            if best_w >= 0.5 {
                block_members_list[best_bi].2.push(ci);
                comp_to_block[ci] = Some(best_bi);
            }
        }
    }

    // 4. Phase A: Level-2 Core Recognition + Clean Local Super-Block Synthesis!
    let mut superblocks: Vec<LocalSuperBlock> = Vec::with_capacity(block_members_list.len());
    let mut total_members_aggregated = 0usize;
    let mut total_pin_aligned = 0usize;
    let mut total_intra_shoves = 0usize;

    for (bid, prio, members) in block_members_list {
        if members.len() < 2 {
            continue;
        }
        let member_set: HashSet<usize> = members.iter().copied().collect();
        let is_board_core_block = member_set.contains(&board_core_idx);

        // Level-2 Block Core Recognition inside this functional block
        let (core_idx, core_intra_links) = recognize_block_core(
            &members,
            &member_set,
            board_core_idx,
            metas,
            &comp_nets,
            &net_to_comps,
            net_si_weights,
        );

        let core_base = base_candidate.comps[core_idx];
        let is_edge_locked = metas[core_idx].hard_edge_flush
            || matches!(
                metas[core_idx].edge_pref,
                EdgePreference::RequiredEdge | EdgePreference::RfEdgeWithKeepout
            );
        let edge_side = if is_edge_locked {
            Some(nearest_board_edge(core_base, poly))
        } else {
            None
        };

        let sb = synthesize_local_superblock(
            bid,
            prio,
            core_idx,
            core_intra_links,
            is_board_core_block,
            is_edge_locked,
            edge_side,
            &members,
            base_candidate,
            metas,
            &comp_nets,
            &is_local_signal_net,
            gap_mm,
        );
        total_members_aggregated += sb.poses.len().saturating_sub(1);
        total_pin_aligned += sb.pin_aligned_count;
        total_intra_shoves += sb.intra_shoved_count;
        superblocks.push(sb);
    }

    let before_pin_hpwl = eval_exact_pin_hpwl(&base_candidate.comps, metas, &net_to_comps);
    let before_intra_hpwl =
        eval_intra_block_pin_hpwl(&base_candidate.comps, metas, &superblocks);

    // 5. Phase B: Macro Placement Around Level-1 Core `★U10` + Rigid Inter-Block Push-and-Shove!
    let mut placed: Vec<Option<LegalizedComp>> = vec![None; n];
    let mut placed_opp: Vec<WorldKeepoutBoxes> = vec![Vec::new(); n];
    let keepouts: Vec<KeepoutBox> = base_candidate.keepouts.clone();

    let in_any_superblock: HashSet<usize> = superblocks
        .iter()
        .flat_map(|sb| sb.poses.iter().map(|p| p.comp_idx))
        .collect();

    // 5a. Anchor non-superblock fixed mechanicals & large standalone bulk parts (`C41`, `S3`, `S4`,
    //     MountingHoles, Antenna E1, BatteryHolder BT1) FIRST so large parts never get squeezed out!
    for ci in 0..n {
        if in_any_superblock.contains(&ci) {
            continue;
        }
        let area_mm2 = base_candidate.comps[ci].hw_mm * base_candidate.comps[ci].hh_mm * 4.0;
        let is_fixed_or_bulky = metas[ci].hard_edge_flush
            || matches!(
                metas[ci].role,
                ComponentRole::MountingHole
                    | ComponentRole::Antenna
                    | ComponentRole::BatteryHolder
                    | ComponentRole::BulkCap
            )
            || metas[ci].prefer_bottom_mech
            || area_mm2 >= 35.0;
        if is_fixed_or_bulky {
            let lc = base_candidate.comps[ci];
            placed[ci] = Some(lc);
            placed_opp[ci] = transform_opp_keepouts(lc.x_mm, lc.y_mm, lc.rot_deg, lc.side, &metas[ci]);
        }
    }

    // Track placed Super-Blocks so interior Super-Blocks can be rigidly pushed during Inter-Block Shove!
    let mut placed_macros: Vec<PlacedMacro> = Vec::new();
    let mut sb_placed_rigid = vec![false; superblocks.len()];
    let mut sb_inter_shoved = vec![false; superblocks.len()];
    let mut total_inter_block_shoves = 0usize;

    // 5b. Place Edge-Locked Super-Blocks first (flush on their exact board perimeter edges!)
    let edge_sb_indices: Vec<usize> = superblocks
        .iter()
        .enumerate()
        .filter(|(_, sb)| sb.is_edge_locked && !sb.is_board_core_block)
        .map(|(i, _)| i)
        .collect();
    for sbi in edge_sb_indices {
        let sb = &superblocks[sbi];
        let core_base = base_candidate.comps[sb.core_idx];
        if try_commit_rigid_superblock(
            sb,
            0,
            core_base.x_mm,
            core_base.y_mm,
            true,
            metas,
            poly,
            &mut placed,
            &mut placed_opp,
            &keepouts,
            edge_margin,
            gap_mm,
        ) {
            sb_placed_rigid[sbi] = true;
            placed_macros.push(PlacedMacro {
                sb_idx: sbi,
                movable: false,
                block_rot_deg: 0,
                shift_x: core_base.x_mm,
                shift_y: core_base.y_mm,
            });
        } else {
            // Elastic fallback anchored on edge core so edge connector stays flush on its board edge!
            commit_elastic_superblock(
                sb,
                core_base.x_mm,
                core_base.y_mm,
                true,
                base_candidate,
                metas,
                poly,
                &mut placed,
                &mut placed_opp,
                &keepouts,
                edge_margin,
                gap_mm,
            );
        }
    }

    // 5c. Place Level-1 Board Core Super-Block (`★U10`, containing `U9` Flash & `Y1` Crystal glued to pins!)
    let board_core_sb_idx = superblocks.iter().position(|sb| sb.is_board_core_block);
    let mut board_core_world_env = [20.0f32, 35.0, 30.0, 45.0];
    let mut board_core_pins_by_net: HashMap<u32, Vec<(f32, f32)>> = HashMap::new();

    if let Some(sbi) = board_core_sb_idx {
        let sb = &superblocks[sbi];
        let base_c = base_candidate.comps[sb.core_idx];
        // Try base position first, then spiral outward near board interior center to land rigidly intact!
        let preferred_x = base_c.x_mm.clamp(poly.width * 0.25, poly.width * 0.75);
        let preferred_y = base_c.y_mm.clamp(poly.height * 0.25, poly.height * 0.72);
        let landed = place_rigid_superblock_near(
            sb,
            preferred_x,
            preferred_y,
            &[0, 90, 180, 270],
            metas,
            poly,
            &mut placed,
            &mut placed_opp,
            &keepouts,
            edge_margin,
            gap_mm,
        );
        if let Some((rot, sx, sy)) = landed {
            sb_placed_rigid[sbi] = true;
            placed_macros.push(PlacedMacro {
                sb_idx: sbi,
                movable: false, // Level-1 Board Core stays anchored as the global center!
                block_rot_deg: rot,
                shift_x: sx,
                shift_y: sy,
            });
        } else {
            commit_elastic_superblock(
                sb,
                preferred_x,
                preferred_y,
                false,
                base_candidate,
                metas,
                poly,
                &mut placed,
                &mut placed_opp,
                &keepouts,
                edge_margin,
                gap_mm,
            );
        }

        // Compute world envelope and world pin coordinates of the entire Level-1 Board Core Super-Block!
        let mut bx0 = f32::INFINITY;
        let mut by0 = f32::INFINITY;
        let mut bx1 = f32::NEG_INFINITY;
        let mut by1 = f32::NEG_INFINITY;
        for &mi in &sb.all_members {
            if let Some(lc) = placed[mi] {
                bx0 = bx0.min(lc.x_mm - lc.hw_mm);
                by0 = by0.min(lc.y_mm - lc.hh_mm);
                bx1 = bx1.max(lc.x_mm + lc.hw_mm);
                by1 = by1.max(lc.y_mm + lc.hh_mm);
                let flip = lc.side == BoardSide::Bottom;
                for &(lx, ly, nid) in &metas[mi].local_pads {
                    let (rx, ry) = rotate_offset(lx, ly, lc.rot_deg, flip);
                    board_core_pins_by_net
                        .entry(nid)
                        .or_default()
                        .push((lc.x_mm + rx, lc.y_mm + ry));
                }
            }
        }
        if bx0.is_finite() {
            board_core_world_env = [bx0, by0, bx1, by1];
        }
    }

    let core_macro_lc = LegalizedComp {
        x_mm: 0.5 * (board_core_world_env[0] + board_core_world_env[2]),
        y_mm: 0.5 * (board_core_world_env[1] + board_core_world_env[3]),
        hw_mm: (0.5 * (board_core_world_env[2] - board_core_world_env[0])).max(2.0),
        hh_mm: (0.5 * (board_core_world_env[3] - board_core_world_env[1])).max(2.0),
        rot_deg: 0,
        side: BoardSide::Top,
        occupies_both_sides: false,
        edge_flushed: false,
        in_aligned_strip: true,
    };

    // Locate Antenna E1 world center if present (for RF Super-Block orientation & attraction!)
    let antenna_pos: Option<(f32, f32)> = (0..n)
        .find(|&i| metas[i].role == ComponentRole::Antenna)
        .and_then(|i| placed[i].map(|lc| (lc.x_mm, lc.y_mm)));

    // 5d. Place all remaining interior Level-2 Super-Blocks around `★U10` along exact pin-connection
    //     directions with Rigid Inter-Block Push-and-Shove!
    let mut interior_sbs: Vec<(usize, usize, f32)> = superblocks
        .iter()
        .enumerate()
        .filter(|(_, sb)| !sb.is_board_core_block && !sb.is_edge_locked)
        .map(|(sbi, sb)| {
            // Count direct local-signal nets connecting this Super-Block to `BLK_U10`
            let links_to_mcu = sb
                .all_members
                .iter()
                .flat_map(|&m| comp_nets[m].iter())
                .filter(|&&nid| board_core_pins_by_net.contains_key(&nid) && is_local_signal_net(nid))
                .collect::<HashSet<_>>()
                .len();
            let area = (sb.env[2] - sb.env[0]) * (sb.env[3] - sb.env[1]);
            (sbi, links_to_mcu, area)
        })
        .collect();

    // Order: P0 RF (`BLK_U11`) first, then strongest direct signal links to `★U10`, then larger Super-Blocks
    interior_sbs.sort_by(|a, b| {
        let sa = &superblocks[a.0];
        let sb = &superblocks[b.0];
        sa.priority_tier
            .cmp(&sb.priority_tier)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.total_cmp(&a.2))
    });

    for (sbi, _links_to_mcu, _area) in interior_sbs {
        let sb = &superblocks[sbi];
        let base_c = base_candidate.comps[sb.core_idx];
        let is_rf_blk = metas[sb.core_idx].role == ComponentRole::RfModule;

        // Gather ALL shared signal-net pins on `BLK_U10` (and already-placed blocks!) connected to `sb`
        let mut target_pins_on_mcu: Vec<(f32, f32)> = Vec::new();
        let mut target_pins_any: Vec<(f32, f32)> = Vec::new();
        for &m in &sb.all_members {
            for &nid in &comp_nets[m] {
                if let Some(pts) = board_core_pins_by_net.get(&nid) {
                    if is_local_signal_net(nid) {
                        target_pins_on_mcu.extend_from_slice(pts);
                    } else {
                        target_pins_any.extend_from_slice(pts);
                    }
                }
            }
        }
        // Also collect pins on already-placed other blocks (e.g., `BLK_U11` <-> `E1` Antenna & `CARD1` SIM!)
        let mut peer_pins: Vec<(f32, f32)> = Vec::new();
        let sb_set: HashSet<usize> = sb.all_members.iter().copied().collect();
        for &m in &sb.all_members {
            for &nid in &comp_nets[m] {
                if !is_local_signal_net(nid) {
                    continue;
                }
                if let Some(peers) = net_to_comps.get(&nid) {
                    for &p in peers {
                        if sb_set.contains(&p) {
                            continue;
                        }
                        if let Some(plc) = placed[p] {
                            let pflip = plc.side == BoardSide::Bottom;
                            for &(lx, ly, pnid) in &metas[p].local_pads {
                                if pnid == nid {
                                    let (rx, ry) = rotate_offset(lx, ly, plc.rot_deg, pflip);
                                    peer_pins.push((plc.x_mm + rx, plc.y_mm + ry));
                                }
                            }
                        }
                    }
                }
            }
        }

        let (anchor_macro, pin_x, pin_y, side_dir) = if let (true, Some((ax, ay))) = (is_rf_blk, antenna_pos) {
            // RF Super-Block hugs the RF Antenna `E1` directly while pulling toward `★U10`!
            let dir = if ay > poly.height * 0.5 {
                CardinalSide::South
            } else {
                CardinalSide::North
            };
            let ant_idx = (0..n).find(|&i| metas[i].role == ComponentRole::Antenna).unwrap();
            let ant_lc = placed[ant_idx].unwrap();
            (ant_lc, ax, ay, dir)
        } else if !target_pins_on_mcu.is_empty() {
            let inv = 1.0 / (target_pins_on_mcu.len() as f32);
            let px = target_pins_on_mcu.iter().map(|p| p.0).sum::<f32>() * inv;
            let py = target_pins_on_mcu.iter().map(|p| p.1).sum::<f32>() * inv;
            (core_macro_lc, px, py, classify_cardinal_side(px, py, core_macro_lc))
        } else if !peer_pins.is_empty() {
            // Pull directly toward the already-placed peer block (e.g. U1 -> U7/Q1) instead of jumping far!
            let inv = 1.0 / (peer_pins.len() as f32);
            let px = peer_pins.iter().map(|p| p.0).sum::<f32>() * inv;
            let py = peer_pins.iter().map(|p| p.1).sum::<f32>() * inv;
            let peer_anchor = LegalizedComp {
                x_mm: px,
                y_mm: py,
                hw_mm: 2.0,
                hh_mm: 2.0,
                rot_deg: 0,
                side: BoardSide::Top,
                occupies_both_sides: false,
                edge_flushed: false,
                in_aligned_strip: false,
            };
            (peer_anchor, px, py, classify_cardinal_side(base_c.x_mm, base_c.y_mm, peer_anchor))
        } else if !target_pins_any.is_empty() {
            let inv = 1.0 / (target_pins_any.len() as f32);
            let px = target_pins_any.iter().map(|p| p.0).sum::<f32>() * inv;
            let py = target_pins_any.iter().map(|p| p.1).sum::<f32>() * inv;
            (core_macro_lc, px, py, classify_cardinal_side(px, py, core_macro_lc))
        } else {
            let px = base_c.x_mm;
            let py = base_c.y_mm;
            (core_macro_lc, px, py, classify_cardinal_side(px, py, core_macro_lc))
        };

        // Pick best rigid block rotation (`0/90/180/270`, or `0` for RF module facing E1) minimizing
        // exact pin-to-pin distance to `BLK_U10` + already-placed peers!
        let cand_rots: &[i32] = if is_rf_blk { &[0, 180] } else { &[0, 90, 180, 270] };
        let (best_rot, ideal_sx, ideal_sy) = choose_superblock_optimal_pose(
            sb,
            cand_rots,
            anchor_macro,
            side_dir,
            pin_x,
            pin_y,
            &board_core_pins_by_net,
            &peer_pins,
            metas,
            gap_mm,
        );

        // Step B1: Direct rigid placement at ideal pin-direction macro position!
        if try_commit_rigid_superblock(
            sb,
            best_rot,
            ideal_sx,
            ideal_sy,
            false,
            metas,
            poly,
            &mut placed,
            &mut placed_opp,
            &keepouts,
            edge_margin,
            gap_mm,
        ) {
            sb_placed_rigid[sbi] = true;
            placed_macros.push(PlacedMacro {
                sb_idx: sbi,
                movable: true,
                block_rot_deg: best_rot,
                shift_x: ideal_sx,
                shift_y: ideal_sy,
            });
            continue;
        }

        // Step B2: Rigid Inter-Block Push-and-Shove!
        // Push conflicting movable interior Super-Blocks tangentially along `★U10`'s side or radially outward!
        if let Some(shoved_macros) = try_inter_block_shove(
            sbi,
            best_rot,
            ideal_sx,
            ideal_sy,
            side_dir,
            &superblocks,
            &mut placed_macros,
            metas,
            poly,
            &mut placed,
            &mut placed_opp,
            &keepouts,
            edge_margin,
            gap_mm,
        ) {
            sb_placed_rigid[sbi] = true;
            for sm in shoved_macros {
                sb_inter_shoved[sm] = true;
                total_inter_block_shoves += 1;
            }
            continue;
        }

        // Step B3: Macro Pin-Sector Ring Search (keeps Super-Block 100% rigidly intact!)
        if let Some((rot, sx, sy)) = search_rigid_superblock_pin_sector(
            sb,
            best_rot,
            cand_rots,
            anchor_macro,
            side_dir,
            pin_x,
            pin_y,
            metas,
            poly,
            &mut placed,
            &mut placed_opp,
            &keepouts,
            edge_margin,
            gap_mm,
        ) {
            sb_placed_rigid[sbi] = true;
            placed_macros.push(PlacedMacro {
                sb_idx: sbi,
                movable: true,
                block_rot_deg: rot,
                shift_x: sx,
                shift_y: sy,
            });
            continue;
        }

        // Step B4: Elastic Super-Block De-cluster Fallback (only if rigid envelope couldn't fit!)
        commit_elastic_superblock(
            sb,
            ideal_sx.clamp(edge_margin + 3.0, poly.width - edge_margin - 3.0),
            ideal_sy.clamp(edge_margin + 3.0, poly.height - edge_margin - 3.0),
            false,
            base_candidate,
            metas,
            poly,
            &mut placed,
            &mut placed_opp,
            &keepouts,
            edge_margin,
            gap_mm,
        );
    }

    // 5e. Place any remaining standalone ungrouped passives right at the centroid of their connected pins!
    for ci in 0..n {
        if placed[ci].is_some() {
            continue;
        }
        let orig = base_candidate.comps[ci];
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut cnt = 0.0f32;
        for &nid in &comp_nets[ci] {
            if !is_local_signal_net(nid) {
                continue;
            }
            if let Some(peers) = net_to_comps.get(&nid) {
                for &p in peers {
                    if p != ci {
                        if let Some(plc) = placed[p] {
                            sx += plc.x_mm;
                            sy += plc.y_mm;
                            cnt += 1.0;
                        }
                    }
                }
            }
        }
        let (tx, ty) = if cnt > 0.0 {
            (sx / cnt, sy / cnt)
        } else {
            (orig.x_mm, orig.y_mm)
        };
        let lc = find_nearest_legal_fallback(
            ci,
            orig,
            tx,
            ty,
            &metas[ci],
            poly,
            &placed,
            &placed_opp,
            &keepouts,
            edge_margin,
            gap_mm,
        );
        placed[ci] = Some(lc);
        placed_opp[ci] = transform_opp_keepouts(lc.x_mm, lc.y_mm, lc.rot_deg, lc.side, &metas[ci]);
    }

    // 6. Finalize Board, Per-Block Summaries & Overlap/HPWL Audit
    let final_comps: Vec<LegalizedComp> = (0..n)
        .map(|i| placed[i].unwrap_or(base_candidate.comps[i]))
        .collect();
    let after_pin_hpwl = eval_exact_pin_hpwl(&final_comps, metas, &net_to_comps);
    let after_intra_hpwl = eval_intra_block_pin_hpwl(&final_comps, metas, &superblocks);

    let mut overlap_count = 0usize;
    let mut oob_count = 0usize;
    for i in 0..n {
        let a = final_comps[i];
        if !poly.box_strictly_inside(a.x_mm, a.y_mm, a.hw_mm, a.hh_mm, edge_margin - 0.05)
            && !metas[i].hard_edge_flush
            && !matches!(
                metas[i].role,
                ComponentRole::MountingHole | ComponentRole::BatteryHolder
            )
        {
            oob_count += 1;
        }
        for &b in final_comps.iter().skip(i + 1) {
            let same_side = a.side == b.side || a.occupies_both_sides || b.occupies_both_sides;
            if same_side
                && boxes_overlap(
                    a.x_mm, a.y_mm, a.hw_mm, a.hh_mm, b.x_mm, b.y_mm, b.hw_mm, b.hh_mm, 0.0,
                )
            {
                overlap_count += 1;
            }
        }
    }

    let mut block_summaries: Vec<BlockCoreSummary> = Vec::with_capacity(superblocks.len());
    for (sbi, sb) in superblocks.iter().enumerate() {
        let core_lc = final_comps[sb.core_idx];
        let mut bx0 = f64::INFINITY;
        let mut by0 = f64::INFINITY;
        let mut bx1 = f64::NEG_INFINITY;
        let mut by1 = f64::NEG_INFINITY;
        let mut member_designators = Vec::with_capacity(sb.all_members.len());
        for &mi in &sb.all_members {
            member_designators.push(metas[mi].designator.clone());
            let lc = final_comps[mi];
            bx0 = bx0.min((lc.x_mm - lc.hw_mm) as f64);
            by0 = by0.min((lc.y_mm - lc.hh_mm) as f64);
            bx1 = bx1.max((lc.x_mm + lc.hw_mm) as f64);
            by1 = by1.max((lc.y_mm + lc.hh_mm) as f64);
        }
        let domain = semantics
            .ordered_ids
            .get(sb.core_idx)
            .and_then(|cid| semantics.components.get(cid))
            .map(|cs| cs.domain)
            .unwrap_or(FunctionalDomain::McuCore);
        block_summaries.push(BlockCoreSummary {
            block_id: sb.id,
            block_name: format!("BLK_{}", metas[sb.core_idx].designator),
            domain,
            is_board_core_block: sb.is_board_core_block,
            core_designator: metas[sb.core_idx].designator.clone(),
            core_role: metas[sb.core_idx].role,
            core_intra_block_links: sb.core_intra_links,
            core_total_signal_nets: comp_nets[sb.core_idx].len(),
            member_count: sb.all_members.len(),
            member_designators,
            pin_aligned_members: sb.pin_aligned_count,
            intra_shoved_members: sb.intra_shoved_count,
            placed_rigidly: sb_placed_rigid[sbi],
            inter_block_shoved: sb_inter_shoved[sbi],
            core_pos_mm: [core_lc.x_mm as f64, core_lc.y_mm as f64],
            block_bbox_mm: [bx0, by0, bx1, by1],
        });
    }
    block_summaries.sort_by(|a, b| {
        b.is_board_core_block
            .cmp(&a.is_board_core_block)
            .then_with(|| b.member_count.cmp(&a.member_count))
    });

    let rigid_superblocks_placed = sb_placed_rigid.iter().filter(|&&v| v).count();

    let mut agg_candidate = base_candidate.clone();
    agg_candidate.comps = final_comps;
    agg_candidate.pin_hpwl_mm = after_pin_hpwl;
    agg_candidate.overlap_count = overlap_count;
    agg_candidate.out_of_bounds_count = oob_count;

    let mut out_board = input_board.clone();
    apply_placement_to_board(&mut out_board, &semantics.ordered_ids, &agg_candidate);

    let report = BlockAggregationReport {
        board_core_designator: metas[board_core_idx].designator.clone(),
        board_core_role: metas[board_core_idx].role,
        board_core_signal_nets: comp_nets[board_core_idx].len(),
        total_components: n,
        functional_block_count: block_summaries.len(),
        rigid_superblocks_placed,
        total_members_aggregated,
        total_pin_aligned,
        total_intra_shove_displacements: total_intra_shoves,
        total_inter_block_shoves,
        before_pin_hpwl_mm: before_pin_hpwl,
        after_pin_hpwl_mm: after_pin_hpwl,
        before_intra_block_hpwl_mm: before_intra_hpwl,
        after_intra_block_hpwl_mm: after_intra_hpwl,
        overlap_count,
        out_of_bounds_count: oob_count,
        blocks: block_summaries,
    };

    BlockAggregationResult {
        board: out_board,
        report,
    }
}

/// Level-2 Block Core Recognition inside a single functional block.
fn recognize_block_core(
    members: &[usize],
    member_set: &HashSet<usize>,
    board_core_idx: usize,
    metas: &[CompPlacementMeta],
    comp_nets: &[HashSet<u32>],
    net_to_comps: &HashMap<u32, Vec<usize>>,
    net_si_weights: &[f32],
) -> (usize, usize) {
    let mut best_core = members[0];
    let mut best_score = f64::NEG_INFINITY;
    let mut best_intra_links = 0usize;

    for &ci in members {
        let mut intra_links = 0usize;
        let mut intra_weight = 0.0f64;
        for &nid in &comp_nets[ci] {
            if let Some(peers) = net_to_comps.get(&nid) {
                let in_blk_peers = peers
                    .iter()
                    .filter(|&&p| p != ci && member_set.contains(&p))
                    .count();
                if in_blk_peers > 0 {
                    intra_links += 1;
                    let fan_damp = 1.0 / (peers.len().max(2) as f64 - 1.0).sqrt();
                    let si_w = net_si_weights.get(nid as usize).copied().unwrap_or(1.0) as f64;
                    intra_weight += (in_blk_peers as f64) * fan_damp * (1.0 + 0.15 * si_w);
                }
            }
        }
        let role_auth = match metas[ci].role {
            ComponentRole::Mcu => 80.0,
            ComponentRole::RfModule => 70.0,
            ComponentRole::PowerIc => 55.0,
            ComponentRole::SimCard | ComponentRole::EdgeConnector => 40.0,
            ComponentRole::GeneralIc | ComponentRole::Memory => 35.0,
            ComponentRole::Inductor => 15.0,
            ComponentRole::SensorOrSwitch => 12.0,
            _ => 0.0,
        };
        let pin_bonus = (metas[ci].local_pads.len() as f64) * 1.4;
        let board_core_bonus = if ci == board_core_idx { 500.0 } else { 0.0 };
        let total_score = intra_weight * 8.0 + role_auth + pin_bonus + board_core_bonus;
        if total_score > best_score {
            best_score = total_score;
            best_core = ci;
            best_intra_links = intra_links;
        }
    }
    (best_core, best_intra_links)
}

#[inline]
fn nearest_board_edge(lc: LegalizedComp, poly: &BoardPolygon) -> CardinalSide {
    let d_w = lc.x_mm;
    let d_e = poly.width - lc.x_mm;
    let d_s = lc.y_mm;
    let d_n = poly.height - lc.y_mm;
    let min_d = d_w.min(d_e).min(d_s).min(d_n);
    if (d_w - min_d).abs() < 1e-4 {
        CardinalSide::West
    } else if (d_e - min_d).abs() < 1e-4 {
        CardinalSide::East
    } else if (d_s - min_d).abs() < 1e-4 {
        CardinalSide::South
    } else {
        CardinalSide::North
    }
}

/// Phase A: Synthesizes a compact, zero-overlap Local Super-Block around `core_idx` centered at `(0, 0)`
/// using exact pin-connection directions and cascaded Intra-Block Push-and-Shove!
#[allow(clippy::too_many_arguments)]
fn synthesize_local_superblock<F: Fn(u32) -> bool>(
    bid: usize,
    priority_tier: PriorityTier,
    core_idx: usize,
    core_intra_links: usize,
    is_board_core_block: bool,
    is_edge_locked: bool,
    edge_side: Option<CardinalSide>,
    members: &[usize],
    base_candidate: &LegalizedCandidate,
    metas: &[CompPlacementMeta],
    comp_nets: &[HashSet<u32>],
    is_local_signal_net: &F,
    gap_mm: f32,
) -> LocalSuperBlock {
    let core_base = base_candidate.comps[core_idx];
    let core_pose = LocalMemberPose {
        comp_idx: core_idx,
        lx_mm: 0.0,
        ly_mm: 0.0,
        hw_mm: core_base.hw_mm,
        hh_mm: core_base.hh_mm,
        rot_deg: core_base.rot_deg,
        side: core_base.side,
    };

    // Exact local-frame pin coordinates on the Level-2 Core (core at `(0, 0)`)
    let mut core_pins_by_net: HashMap<u32, Vec<(f32, f32)>> = HashMap::new();
    let core_flip = core_base.side == BoardSide::Bottom;
    for &(lx, ly, nid) in &metas[core_idx].local_pads {
        let (rx, ry) = rotate_offset(lx, ly, core_base.rot_deg, core_flip);
        core_pins_by_net.entry(nid).or_default().push((rx, ry));
    }

    // Filter movable local members (exclude fixed mechanical/antenna/other hard-edge connectors)
    let mut movable: Vec<(usize, u8, f32)> = Vec::new();
    for &m in members {
        if m == core_idx
            || metas[m].hard_edge_flush
            || matches!(
                metas[m].role,
                ComponentRole::MountingHole | ComponentRole::Antenna | ComponentRole::BatteryHolder
            )
        {
            continue;
        }
        let direct_local = comp_nets[m]
            .iter()
            .filter(|&&nid| core_pins_by_net.contains_key(&nid) && is_local_signal_net(nid))
            .count();
        let direct_any = comp_nets[m]
            .iter()
            .filter(|&&nid| core_pins_by_net.contains_key(&nid))
            .count();
        let hop = if direct_local > 0 {
            0u8
        } else if direct_any > 0 {
            1u8
        } else {
            2u8
        };
        let is_crit = matches!(
            metas[m].role,
            ComponentRole::Crystal
                | ComponentRole::Memory
                | ComponentRole::Inductor
                | ComponentRole::RfJack
        );
        let area = base_candidate.comps[m].hw_mm * base_candidate.comps[m].hh_mm * 4.0;
        let prio_w = (if is_crit { 65.0 } else { 0.0 })
            + (direct_local as f32) * 26.0
            + (direct_any as f32) * 4.0
            + area * 3.5;
        movable.push((m, hop, prio_w));
    }
    // Larger / higher-pin-share 1-hop members (`U9` QSPI Flash, `Y1` Crystal, `U12` ESD) claim exact pin edge FIRST!
    movable.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    // Edge-locked cores must keep members strictly inside the inward board half-space!
    let in_edge_halfspace = |lx: f32, ly: f32, hw: f32, hh: f32| -> bool {
        match edge_side {
            Some(CardinalSide::West) => lx - hw >= -core_pose.hw_mm - 0.1,
            Some(CardinalSide::East) => lx + hw <= core_pose.hw_mm + 0.1,
            Some(CardinalSide::South) => ly - hh >= -core_pose.hh_mm - 0.1,
            Some(CardinalSide::North) => ly + hh <= core_pose.hh_mm + 0.1,
            None => true,
        }
    };

    let mut poses: Vec<LocalMemberPose> = vec![core_pose];
    let mut pin_aligned_count = 0usize;
    let mut intra_shoved_count = 0usize;

    for (m, _hop, _pw) in movable {
        let orig = base_candidate.comps[m];
        let side = if orig.side == BoardSide::Bottom && metas[m].bottom_side_friendly {
            BoardSide::Bottom
        } else {
            core_pose.side
        };

        // 1. Find exact local pin anchor on Core (or 1-hop placed local parent!)
        let (anchor_pose, pin_pts) = local_pin_anchor(
            m,
            &poses,
            &core_pins_by_net,
            metas,
            &comp_nets[m],
            is_local_signal_net,
            orig.x_mm - core_base.x_mm,
            orig.y_mm - core_base.y_mm,
        );
        let (pin_x, pin_y) = if !pin_pts.is_empty() {
            let inv = 1.0 / (pin_pts.len() as f32);
            (
                pin_pts.iter().map(|p| p.0).sum::<f32>() * inv,
                pin_pts.iter().map(|p| p.1).sum::<f32>() * inv,
            )
        } else {
            let dx = (orig.x_mm - core_base.x_mm).clamp(-core_pose.hw_mm, core_pose.hw_mm);
            let dy = (orig.y_mm - core_base.y_mm).clamp(-core_pose.hh_mm, core_pose.hh_mm);
            (dx, dy)
        };

        let anchor_lc = LegalizedComp {
            x_mm: anchor_pose.lx_mm,
            y_mm: anchor_pose.ly_mm,
            hw_mm: anchor_pose.hw_mm,
            hh_mm: anchor_pose.hh_mm,
            rot_deg: anchor_pose.rot_deg,
            side: anchor_pose.side,
            occupies_both_sides: false,
            edge_flushed: false,
            in_aligned_strip: true,
        };
        let mut side_dir = classify_cardinal_side(pin_x, pin_y, anchor_lc);
        // Never project directly outward past a board edge!
        if edge_side == Some(side_dir) {
            side_dir = match side_dir {
                CardinalSide::West => CardinalSide::East,
                CardinalSide::East => CardinalSide::West,
                CardinalSide::South => CardinalSide::North,
                CardinalSide::North => CardinalSide::South,
            };
        }

        let (best_rot, m_hw, m_hh, ideal_x, ideal_y) = choose_pin_optimal_pose(
            m,
            orig,
            side,
            anchor_lc,
            side_dir,
            pin_x,
            pin_y,
            &pin_pts,
            &core_pins_by_net,
            metas,
            gap_mm,
        );

        let candidate_pose = LocalMemberPose {
            comp_idx: m,
            lx_mm: ideal_x,
            ly_mm: ideal_y,
            hw_mm: m_hw,
            hh_mm: m_hh,
            rot_deg: best_rot,
            side,
        };

        // Step A1: Direct zero-overlap local placement right on exact pin edge!
        if in_edge_halfspace(ideal_x, ideal_y, m_hw, m_hh)
            && !local_collides(&candidate_pose, None, &poses, metas, gap_mm)
        {
            poses.push(candidate_pose);
            pin_aligned_count += 1;
            continue;
        }

        // Step A2: Local Intra-Block Push-and-Shove (symmetric split -> +t -> -t -> radial +r)!
        if let Some(shoved) = local_intra_block_shove(
            candidate_pose,
            side_dir,
            &mut poses,
            metas,
            gap_mm,
            &in_edge_halfspace,
        ) {
            pin_aligned_count += 1;
            intra_shoved_count += shoved;
            continue;
        }

        // Step A3: Compact Local Pin-Sector Search (Ring 0..1 primary -> adjacent corners -> Ring 2..4)
        let placed_pose = local_pin_sector_search(
            m,
            m_hw,
            m_hh,
            best_rot,
            side,
            anchor_pose,
            side_dir,
            pin_x,
            pin_y,
            &poses,
            metas,
            gap_mm,
            &in_edge_halfspace,
        );
        poses.push(placed_pose);
        pin_aligned_count += 1;
    }

    // Compute exact local bounding envelope
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for p in &poses {
        x0 = x0.min(p.lx_mm - p.hw_mm);
        y0 = y0.min(p.ly_mm - p.hh_mm);
        x1 = x1.max(p.lx_mm + p.hw_mm);
        y1 = y1.max(p.ly_mm + p.hh_mm);
    }

    LocalSuperBlock {
        id: bid,
        priority_tier,
        core_idx,
        core_intra_links,
        is_board_core_block,
        is_edge_locked,
        all_members: members.to_vec(),
        poses,
        env: [x0, y0, x1, y1],
        pin_aligned_count,
        intra_shoved_count,
    }
}

#[allow(clippy::too_many_arguments)]
fn local_pin_anchor<F: Fn(u32) -> bool>(
    _m: usize,
    poses: &[LocalMemberPose],
    core_pins_by_net: &HashMap<u32, Vec<(f32, f32)>>,
    metas: &[CompPlacementMeta],
    m_nets: &HashSet<u32>,
    is_local_signal_net: &F,
    hint_dx: f32,
    hint_dy: f32,
) -> (LocalMemberPose, Vec<(f32, f32)>) {
    let core_pose = poses[0];
    let mut local_pts = Vec::new();
    let mut any_pts = Vec::new();
    for &nid in m_nets {
        if let Some(pts) = core_pins_by_net.get(&nid) {
            if is_local_signal_net(nid) {
                local_pts.extend_from_slice(pts);
            } else {
                any_pts.extend_from_slice(pts);
            }
        }
    }
    if !local_pts.is_empty() {
        return (core_pose, local_pts);
    }
    // 2-hop chain to an already-placed local member
    let mut best_peer: Option<(LocalMemberPose, Vec<(f32, f32)>)> = None;
    for &pp in poses.iter().skip(1) {
        let pflip = pp.side == BoardSide::Bottom;
        let mut pts = Vec::new();
        for &(lx, ly, nid) in &metas[pp.comp_idx].local_pads {
            if m_nets.contains(&nid) && is_local_signal_net(nid) {
                let (rx, ry) = rotate_offset(lx, ly, pp.rot_deg, pflip);
                pts.push((pp.lx_mm + rx, pp.ly_mm + ry));
            }
        }
        if !pts.is_empty()
            && best_peer
                .as_ref()
                .map(|b| pts.len() > b.1.len())
                .unwrap_or(true)
        {
            best_peer = Some((pp, pts));
        }
    }
    if let Some((pp, pts)) = best_peer {
        return (pp, pts);
    }
    if !any_pts.is_empty() {
        if any_pts.len() > 2 {
            if let Some(&nearest) = any_pts.iter().min_by(|a, b| {
                (a.0 - hint_dx)
                    .hypot(a.1 - hint_dy)
                    .total_cmp(&(b.0 - hint_dx).hypot(b.1 - hint_dy))
            }) {
                return (core_pose, vec![nearest]);
            }
        }
        return (core_pose, any_pts);
    }
    (core_pose, Vec::new())
}

fn local_collides(
    cand: &LocalMemberPose,
    ignore_pos: Option<usize>,
    poses: &[LocalMemberPose],
    metas: &[CompPlacementMeta],
    gap_mm: f32,
) -> bool {
    let c_both = metas[cand.comp_idx].occupies_both_sides;
    for (pi, p) in poses.iter().enumerate() {
        if Some(pi) == ignore_pos {
            continue;
        }
        let same_side = cand.side == p.side || c_both || metas[p.comp_idx].occupies_both_sides;
        if same_side
            && boxes_overlap(
                cand.lx_mm, cand.ly_mm, cand.hw_mm, cand.hh_mm, p.lx_mm, p.ly_mm, p.hw_mm, p.hh_mm,
                gap_mm,
            )
        {
            return true;
        }
    }
    false
}

/// Cascaded Intra-Block Push-and-Shove inside the clean local Super-Block coordinate frame!
fn local_intra_block_shove<F: Fn(f32, f32, f32, f32) -> bool>(
    new_pose: LocalMemberPose,
    side_dir: CardinalSide,
    poses: &mut Vec<LocalMemberPose>,
    metas: &[CompPlacementMeta],
    gap_mm: f32,
    in_edge_halfspace: &F,
) -> Option<usize> {
    let (tx_u, ty_u) = side_dir.tangent_dir();
    let (rx_u, ry_u) = side_dir.radial_dir();
    let strategies: [(f32, f32, bool); 4] = [
        (tx_u, ty_u, true),
        (tx_u, ty_u, false),
        (-tx_u, -ty_u, false),
        (rx_u, ry_u, false),
    ];

    for (dir_x, dir_y, sym_split) in strategies {
        let mut trial = poses.clone();
        let mut start = new_pose;
        if sym_split {
            if let Some(blocker) = trial.iter().skip(1).find(|p| {
                let same_side = start.side == p.side
                    || metas[start.comp_idx].occupies_both_sides
                    || metas[p.comp_idx].occupies_both_sides;
                same_side
                    && boxes_overlap(
                        start.lx_mm, start.ly_mm, start.hw_mm, start.hh_mm, p.lx_mm, p.ly_mm,
                        p.hw_mm, p.hh_mm, gap_mm,
                    )
            }) {
                if dir_x.abs() > 0.5 {
                    let pen = (start.hw_mm + blocker.hw_mm + gap_mm + 0.05)
                        - (start.lx_mm - blocker.lx_mm).abs();
                    if pen > 0.0 {
                        start.lx_mm = snap_grid(start.lx_mm - dir_x * pen * 0.5);
                    }
                } else {
                    let pen = (start.hh_mm + blocker.hh_mm + gap_mm + 0.05)
                        - (start.ly_mm - blocker.ly_mm).abs();
                    if pen > 0.0 {
                        start.ly_mm = snap_grid(start.ly_mm - dir_y * pen * 0.5);
                    }
                }
            }
        }
        if !in_edge_halfspace(start.lx_mm, start.ly_mm, start.hw_mm, start.hh_mm) {
            continue;
        }
        let new_idx = trial.len();
        trial.push(start);

        let mut moved: HashSet<usize> = HashSet::new();
        let mut queue: Vec<(usize, u8)> = vec![(new_idx, 0)];
        let mut ok = true;

        while let Some((pusher_i, depth)) = queue.pop() {
            let p = trial[pusher_i];
            if !in_edge_halfspace(p.lx_mm, p.ly_mm, p.hw_mm, p.hh_mm) {
                ok = false;
                break;
            }
            let p_both = metas[p.comp_idx].occupies_both_sides;
            let mut blockers = Vec::new();
            for (oi, o) in trial.iter().enumerate() {
                if oi == pusher_i {
                    continue;
                }
                let same_side = p.side == o.side || p_both || metas[o.comp_idx].occupies_both_sides;
                if same_side
                    && boxes_overlap(
                        p.lx_mm, p.ly_mm, p.hw_mm, p.hh_mm, o.lx_mm, o.ly_mm, o.hw_mm, o.hh_mm,
                        gap_mm,
                    )
                {
                    blockers.push(oi);
                }
            }
            for oi in blockers {
                // Index 0 is the Level-2 Block Core (immovable anchor at `(0, 0)`)!
                if oi == 0 || depth >= 4 {
                    ok = false;
                    break;
                }
                let mut o = trial[oi];
                let req_x = p.hw_mm + o.hw_mm + gap_mm + 0.05;
                let req_y = p.hh_mm + o.hh_mm + gap_mm + 0.05;
                if dir_x.abs() > 0.5 {
                    o.lx_mm = if dir_x > 0.0 {
                        snap_grid((p.lx_mm + req_x).max(o.lx_mm + 0.2))
                    } else {
                        snap_grid((p.lx_mm - req_x).min(o.lx_mm - 0.2))
                    };
                } else {
                    o.ly_mm = if dir_y > 0.0 {
                        snap_grid((p.ly_mm + req_y).max(o.ly_mm + 0.2))
                    } else {
                        snap_grid((p.ly_mm - req_y).min(o.ly_mm - 0.2))
                    };
                }
                trial[oi] = o;
                moved.insert(oi);
                queue.push((oi, depth + 1));
            }
            if !ok {
                break;
            }
        }

        if ok {
            let mut clean = true;
            for chk in std::iter::once(new_idx).chain(moved.iter().copied()) {
                if !in_edge_halfspace(
                    trial[chk].lx_mm,
                    trial[chk].ly_mm,
                    trial[chk].hw_mm,
                    trial[chk].hh_mm,
                ) || local_collides(&trial[chk], Some(chk), &trial, metas, gap_mm)
                {
                    clean = false;
                    break;
                }
            }
            if clean {
                *poses = trial;
                return Some(moved.len());
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn local_pin_sector_search<F: Fn(f32, f32, f32, f32) -> bool>(
    comp_idx: usize,
    hw: f32,
    hh: f32,
    rot: i32,
    side: BoardSide,
    anchor: LocalMemberPose,
    side_dir: CardinalSide,
    pin_x: f32,
    pin_y: f32,
    poses: &[LocalMemberPose],
    metas: &[CompPlacementMeta],
    gap_mm: f32,
    in_edge_halfspace: &F,
) -> LocalMemberPose {
    let adj = match side_dir {
        CardinalSide::East | CardinalSide::West => {
            if pin_y >= anchor.ly_mm {
                [CardinalSide::North, CardinalSide::South]
            } else {
                [CardinalSide::South, CardinalSide::North]
            }
        }
        CardinalSide::North | CardinalSide::South => {
            if pin_x >= anchor.lx_mm {
                [CardinalSide::East, CardinalSide::West]
            } else {
                [CardinalSide::West, CardinalSide::East]
            }
        }
    };
    let opp = match side_dir {
        CardinalSide::East => CardinalSide::West,
        CardinalSide::West => CardinalSide::East,
        CardinalSide::North => CardinalSide::South,
        CardinalSide::South => CardinalSide::North,
    };
    let phases: [(CardinalSide, usize, f32); 5] = [
        (side_dir, 1, 0.0),
        (adj[0], 1, 1.4),
        (adj[1], 1, 2.0),
        (side_dir, 4, 2.5),
        (opp, 2, 4.0),
    ];

    let mut best: Option<(f32, LocalMemberPose)> = None;
    for &(cs, max_ring, pen) in &phases {
        let (rx, ry) = cs.radial_dir();
        let (tx, ty) = cs.tangent_dir();
        let base_r = match cs {
            CardinalSide::East | CardinalSide::West => anchor.hw_mm + gap_mm + hw,
            CardinalSide::North | CardinalSide::South => anchor.hh_mm + gap_mm + hh,
        };
        let step_r = match cs {
            CardinalSide::East | CardinalSide::West => (2.0 * hw + gap_mm).max(0.7),
            CardinalSide::North | CardinalSide::South => (2.0 * hh + gap_mm).max(0.7),
        };
        let step_t = match cs {
            CardinalSide::East | CardinalSide::West => (2.0 * hh + gap_mm).max(0.6),
            CardinalSide::North | CardinalSide::South => (2.0 * hw + gap_mm).max(0.6),
        };
        let ref_t = match cs {
            CardinalSide::East | CardinalSide::West => (pin_y - anchor.ly_mm).clamp(-anchor.hh_mm, anchor.hh_mm),
            CardinalSide::North | CardinalSide::South => (pin_x - anchor.lx_mm).clamp(-anchor.hw_mm, anchor.hw_mm),
        };

        for ring in 0..=max_ring {
            let rad = base_r + (ring as f32) * step_r;
            let max_s = 5 + ring as i32 * 2;
            for slot in -max_s..=max_s {
                let tang = (slot as f32) * step_t * 0.5;
                let lx = snap_grid(anchor.lx_mm + rx * rad + tx * (ref_t + tang));
                let ly = snap_grid(anchor.ly_mm + ry * rad + ty * (ref_t + tang));
                if !in_edge_halfspace(lx, ly, hw, hh) {
                    continue;
                }
                let cand = LocalMemberPose {
                    comp_idx,
                    lx_mm: lx,
                    ly_mm: ly,
                    hw_mm: hw,
                    hh_mm: hh,
                    rot_deg: rot,
                    side,
                };
                if local_collides(&cand, None, poses, metas, gap_mm) {
                    continue;
                }
                let cost = (lx - pin_x).hypot(ly - pin_y) + pen + (ring as f32) * 0.9;
                if best.as_ref().map(|b| cost < b.0).unwrap_or(true) {
                    best = Some((cost, cand));
                }
            }
        }
        if pen == 0.0 && best.as_ref().is_some_and(|b| b.0 < 6.5) {
            break;
        }
    }

    best.map(|(_, p)| p).unwrap_or(LocalMemberPose {
        comp_idx,
        lx_mm: snap_grid(anchor.lx_mm + anchor.hw_mm + gap_mm + hw + 4.0),
        ly_mm: anchor.ly_mm,
        hw_mm: hw,
        hh_mm: hh,
        rot_deg: rot,
        side,
    })
}

/// Checks if a rigidly positioned Super-Block is strictly inside `poly` and collision-free against all
/// already-placed components (ignoring `ignore_comps`), then commits it atomically if `commit == true`.
#[allow(clippy::too_many_arguments)]
fn check_or_commit_rigid_superblock(
    sb: &LocalSuperBlock,
    block_rot_deg: i32,
    shift_x: f32,
    shift_y: f32,
    allow_core_edge_flush: bool,
    ignore_comps: &HashSet<usize>,
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    placed: &mut [Option<LegalizedComp>],
    placed_opp: &mut [WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
    commit: bool,
) -> bool {
    let world_poses = sb.rotated_poses(block_rot_deg, shift_x, shift_y);
    for &(ci, mut lc) in &world_poses {
        lc.occupies_both_sides = metas[ci].occupies_both_sides;
        lc.edge_flushed = allow_core_edge_flush && ci == sb.core_idx;
        let margin = if lc.edge_flushed { 0.0 } else { edge_margin };
        if !poly.box_strictly_inside(lc.x_mm, lc.y_mm, lc.hw_mm, lc.hh_mm, margin) {
            return false;
        }
        // Check against RF keepouts
        for ko in keepouts {
            if ko.owner_comp_idx == Some(ci) {
                continue;
            }
            let kcx = 0.5 * (ko.min_x + ko.max_x);
            let kcy = 0.5 * (ko.min_y + ko.max_y);
            let khw = 0.5 * (ko.max_x - ko.min_x);
            let khh = 0.5 * (ko.max_y - ko.min_y);
            if boxes_overlap(lc.x_mm, lc.y_mm, lc.hw_mm, lc.hh_mm, kcx, kcy, khw, khh, 0.1) {
                return false;
            }
        }
        // Check against already-placed components (excluding `ignore_comps`)
        let cand_opp = transform_opp_keepouts(lc.x_mm, lc.y_mm, lc.rot_deg, lc.side, &metas[ci]);
        for (oi, opt_o) in placed.iter().enumerate() {
            if oi == ci || ignore_comps.contains(&oi) {
                continue;
            }
            let Some(o) = *opt_o else {
                continue;
            };
            let same_side = lc.side == o.side || lc.occupies_both_sides || o.occupies_both_sides;
            if same_side {
                if boxes_overlap(
                    lc.x_mm, lc.y_mm, lc.hw_mm, lc.hh_mm, o.x_mm, o.y_mm, o.hw_mm, o.hh_mm, gap_mm,
                ) {
                    return false;
                }
            } else {
                for &[ox, oy, ohw, ohh] in &placed_opp[oi] {
                    if boxes_overlap(lc.x_mm, lc.y_mm, lc.hw_mm, lc.hh_mm, ox, oy, ohw, ohh, gap_mm)
                    {
                        return false;
                    }
                }
                for &[cx, cy, chw, chh] in &cand_opp {
                    if boxes_overlap(o.x_mm, o.y_mm, o.hw_mm, o.hh_mm, cx, cy, chw, chh, gap_mm) {
                        return false;
                    }
                }
            }
        }
    }

    if commit {
        for (ci, mut lc) in world_poses {
            lc.occupies_both_sides = metas[ci].occupies_both_sides;
            lc.edge_flushed = allow_core_edge_flush && ci == sb.core_idx;
            placed[ci] = Some(lc);
            placed_opp[ci] = transform_opp_keepouts(lc.x_mm, lc.y_mm, lc.rot_deg, lc.side, &metas[ci]);
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn try_commit_rigid_superblock(
    sb: &LocalSuperBlock,
    block_rot_deg: i32,
    shift_x: f32,
    shift_y: f32,
    allow_core_edge_flush: bool,
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    placed: &mut [Option<LegalizedComp>],
    placed_opp: &mut [WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) -> bool {
    let empty = HashSet::new();
    check_or_commit_rigid_superblock(
        sb,
        block_rot_deg,
        shift_x,
        shift_y,
        allow_core_edge_flush,
        &empty,
        metas,
        poly,
        placed,
        placed_opp,
        keepouts,
        edge_margin,
        gap_mm,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn place_rigid_superblock_near(
    sb: &LocalSuperBlock,
    pref_x: f32,
    pref_y: f32,
    cand_rots: &[i32],
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    placed: &mut [Option<LegalizedComp>],
    placed_opp: &mut [WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) -> Option<(i32, f32, f32)> {
    let empty = HashSet::new();
    for &rot in cand_rots {
        if check_or_commit_rigid_superblock(
            sb, rot, pref_x, pref_y, false, &empty, metas, poly, placed, placed_opp, keepouts,
            edge_margin, gap_mm, true,
        ) {
            return Some((rot, pref_x, pref_y));
        }
    }
    for step in 1..25 {
        let r = (step as f32) * 1.0;
        for k in 0..16 {
            let ang = (k as f32) * std::f32::consts::TAU / 16.0;
            let sx = snap_grid(pref_x + r * ang.cos());
            let sy = snap_grid(pref_y + r * ang.sin());
            for &rot in cand_rots {
                if check_or_commit_rigid_superblock(
                    sb, rot, sx, sy, false, &empty, metas, poly, placed, placed_opp, keepouts,
                    edge_margin, gap_mm, true,
                ) {
                    return Some((rot, sx, sy));
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn choose_superblock_optimal_pose(
    sb: &LocalSuperBlock,
    cand_rots: &[i32],
    anchor: LegalizedComp,
    side_dir: CardinalSide,
    pin_x: f32,
    pin_y: f32,
    mcu_pins_by_net: &HashMap<u32, Vec<(f32, f32)>>,
    peer_pins: &[(f32, f32)],
    metas: &[CompPlacementMeta],
    gap_mm: f32,
) -> (i32, f32, f32) {
    let mut best: Option<(f32, i32, f32, f32)> = None;
    for &rot in cand_rots {
        let env = sb.rotated_env(rot);
        let env_cx = 0.5 * (env[0] + env[2]);
        let env_cy = 0.5 * (env[1] + env[3]);
        // Position Super-Block envelope cleanly outside `anchor`'s chosen pin side (ceil outward so
        // `snap_grid` never clips 0.05 mm into immovable `BLK_U10` and blocks Inter-Block Shove!)
        let pad = gap_mm + 0.15;
        let (sx, sy) = match side_dir {
            CardinalSide::East => (
                snap_grid(anchor.x_mm + anchor.hw_mm + pad - env[0] + 0.05),
                snap_grid(pin_y - env_cy),
            ),
            CardinalSide::West => (
                snap_grid(anchor.x_mm - anchor.hw_mm - pad - env[2] - 0.05),
                snap_grid(pin_y - env_cy),
            ),
            CardinalSide::North => (
                snap_grid(pin_x - env_cx),
                snap_grid(anchor.y_mm + anchor.hh_mm + pad - env[1] + 0.05),
            ),
            CardinalSide::South => (
                snap_grid(pin_x - env_cx),
                snap_grid(anchor.y_mm - anchor.hh_mm - pad - env[3] - 0.05),
            ),
        };

        let world_poses = sb.rotated_poses(rot, sx, sy);
        let mut cost = 0.0f32;
        for (ci, lc) in &world_poses {
            let flip = lc.side == BoardSide::Bottom;
            for &(lx, ly, nid) in &metas[*ci].local_pads {
                let (rx, ry) = rotate_offset(lx, ly, lc.rot_deg, flip);
                let px = lc.x_mm + rx;
                let py = lc.y_mm + ry;
                if let Some(mpts) = mcu_pins_by_net.get(&nid) {
                    let d = mpts
                        .iter()
                        .map(|&(mx, my)| (px - mx).hypot(py - my))
                        .fold(f32::INFINITY, f32::min);
                    if d.is_finite() {
                        cost += d;
                    }
                }
            }
        }
        if !peer_pins.is_empty() {
            for &(px, py) in peer_pins.iter().take(6) {
                cost += (sx - px).hypot(sy - py) * 0.4;
            }
        }
        if best.as_ref().map(|b| cost < b.0).unwrap_or(true) {
            best = Some((cost, rot, sx, sy));
        }
    }
    let (_, rot, sx, sy) = best.unwrap();
    (rot, sx, sy)
}

/// Phase B Rigid Inter-Block Push-and-Shove:
/// When placing Super-Block `sbi` at `(ideal_sx, ideal_sy)` collides with already-placed movable
/// Super-Blocks, translates conflicting Super-Blocks atomically along tangent (`+t`/`-t`) or
/// radial outward (`+r`) in a cascaded wave (depth <= 3), committing ONLY if 100% collision-free!
#[allow(clippy::too_many_arguments)]
fn try_inter_block_shove(
    sbi: usize,
    rot: i32,
    ideal_sx: f32,
    ideal_sy: f32,
    side_dir: CardinalSide,
    superblocks: &[LocalSuperBlock],
    placed_macros: &mut Vec<PlacedMacro>,
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    placed: &mut [Option<LegalizedComp>],
    placed_opp: &mut [WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) -> Option<Vec<usize>> {
    let sb = &superblocks[sbi];
    let (tx_u, ty_u) = side_dir.tangent_dir();
    let (rx_u, ry_u) = side_dir.radial_dir();
    let strategies: [(f32, f32); 3] = [(tx_u, ty_u), (-tx_u, -ty_u), (rx_u, ry_u)];

    // Map component index -> index inside `placed_macros`
    let mut comp_to_pm: HashMap<usize, usize> = HashMap::new();
    for (pm_i, pm) in placed_macros.iter().enumerate() {
        for p in &superblocks[pm.sb_idx].poses {
            comp_to_pm.insert(p.comp_idx, pm_i);
        }
    }

    for (dir_x, dir_y) in strategies {
        let mut trial_placed: Vec<Option<LegalizedComp>> = placed.to_vec();
        let mut trial_opp: Vec<WorldKeepoutBoxes> = placed_opp.to_vec();
        let mut trial_shifts: HashMap<usize, (f32, f32)> = HashMap::new();
        for (pm_i, pm) in placed_macros.iter().enumerate() {
            trial_shifts.insert(pm_i, (pm.shift_x, pm.shift_y));
        }

        // Remove all components of `sbi` (none placed yet) and place `sbi` tentatively
        let new_poses = sb.rotated_poses(rot, ideal_sx, ideal_sy);
        let mut ok = true;
        type ShoveQueueItem = (Vec<(usize, LegalizedComp)>, Option<usize>, u8);
        let mut queue: Vec<ShoveQueueItem> = vec![(new_poses.clone(), None, 0)];
        let mut moved_pms: HashSet<usize> = HashSet::new();

        while let Some((pusher_poses, pusher_pm, depth)) = queue.pop() {
            let mut blocking_pms: HashSet<usize> = HashSet::new();
            for &(ci, mut lc) in &pusher_poses {
                lc.occupies_both_sides = metas[ci].occupies_both_sides;
                if !poly.box_strictly_inside(lc.x_mm, lc.y_mm, lc.hw_mm, lc.hh_mm, edge_margin) {
                    ok = false;
                    break;
                }
                for ko in keepouts {
                    if ko.owner_comp_idx == Some(ci) {
                        continue;
                    }
                    let kcx = 0.5 * (ko.min_x + ko.max_x);
                    let kcy = 0.5 * (ko.min_y + ko.max_y);
                    let khw = 0.5 * (ko.max_x - ko.min_x);
                    let khh = 0.5 * (ko.max_y - ko.min_y);
                    if boxes_overlap(lc.x_mm, lc.y_mm, lc.hw_mm, lc.hh_mm, kcx, kcy, khw, khh, 0.1)
                    {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                for (oi, opt_o) in trial_placed.iter().enumerate() {
                    if oi == ci {
                        continue;
                    }
                    let Some(o) = *opt_o else {
                        continue;
                    };
                    if pusher_pm.is_some() && comp_to_pm.get(&oi).copied() == pusher_pm {
                        continue;
                    }
                    let same_side =
                        lc.side == o.side || lc.occupies_both_sides || o.occupies_both_sides;
                    if same_side
                        && boxes_overlap(
                            lc.x_mm, lc.y_mm, lc.hw_mm, lc.hh_mm, o.x_mm, o.y_mm, o.hw_mm, o.hh_mm,
                            gap_mm,
                        )
                    {
                        if let Some(&pm_i) = comp_to_pm.get(&oi) {
                            if placed_macros[pm_i].movable && depth < 3 {
                                blocking_pms.insert(pm_i);
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                break;
            }

            // Commit pusher's poses into `trial_placed`
            for &(ci, mut lc) in &pusher_poses {
                lc.occupies_both_sides = metas[ci].occupies_both_sides;
                trial_placed[ci] = Some(lc);
                trial_opp[ci] =
                    transform_opp_keepouts(lc.x_mm, lc.y_mm, lc.rot_deg, lc.side, &metas[ci]);
            }

            // Compute pusher envelope to shove each blocking Super-Block clear along `(dir_x, dir_y)`!
            let mut px0 = f32::INFINITY;
            let mut py0 = f32::INFINITY;
            let mut px1 = f32::NEG_INFINITY;
            let mut py1 = f32::NEG_INFINITY;
            for &(_, lc) in &pusher_poses {
                px0 = px0.min(lc.x_mm - lc.hw_mm);
                py0 = py0.min(lc.y_mm - lc.hh_mm);
                px1 = px1.max(lc.x_mm + lc.hw_mm);
                py1 = py1.max(lc.y_mm + lc.hh_mm);
            }

            for pm_i in blocking_pms {
                let pm = &placed_macros[pm_i];
                let bsb = &superblocks[pm.sb_idx];
                // Clear old poses of `bsb` from `trial_placed`
                for p in &bsb.poses {
                    trial_placed[p.comp_idx] = None;
                    trial_opp[p.comp_idx].clear();
                }
                let env = bsb.rotated_env(pm.block_rot_deg);
                let (mut sx, mut sy) = trial_shifts[&pm_i];
                if dir_x.abs() > 0.5 {
                    sx = if dir_x > 0.0 {
                        snap_grid((px1 + gap_mm + 0.1 - env[0]).max(sx + 0.6))
                    } else {
                        snap_grid((px0 - gap_mm - 0.1 - env[2]).min(sx - 0.6))
                    };
                } else {
                    sy = if dir_y > 0.0 {
                        snap_grid((py1 + gap_mm + 0.1 - env[1]).max(sy + 0.6))
                    } else {
                        snap_grid((py0 - gap_mm - 0.1 - env[3]).min(sy - 0.6))
                    };
                }
                trial_shifts.insert(pm_i, (sx, sy));
                moved_pms.insert(pm_i);
                let shifted_poses = bsb.rotated_poses(pm.block_rot_deg, sx, sy);
                queue.push((shifted_poses, Some(pm_i), depth + 1));
            }
        }

        if ok {
            // Strict full-collision audit on `sbi` and every moved Super-Block!
            let mut all_clean = true;
            let mut check_comps: Vec<usize> = new_poses.iter().map(|&(ci, _)| ci).collect();
            for &pm_i in &moved_pms {
                for p in &superblocks[placed_macros[pm_i].sb_idx].poses {
                    check_comps.push(p.comp_idx);
                }
            }
            for ci in check_comps {
                let Some(lc) = trial_placed[ci] else {
                    all_clean = false;
                    break;
                };
                if !poly.box_strictly_inside(lc.x_mm, lc.y_mm, lc.hw_mm, lc.hh_mm, edge_margin)
                    || has_full_collision(
                        ci,
                        lc.x_mm,
                        lc.y_mm,
                        lc.hw_mm,
                        lc.hh_mm,
                        lc.rot_deg,
                        lc.side,
                        &metas[ci],
                        &trial_placed,
                        &trial_opp,
                        keepouts,
                        gap_mm,
                    )
                {
                    all_clean = false;
                    break;
                }
            }

            if all_clean {
                placed.copy_from_slice(&trial_placed);
                for (dst, src) in placed_opp.iter_mut().zip(trial_opp) {
                    *dst = src;
                }
                let mut shoved_sbs = Vec::new();
                for &pm_i in &moved_pms {
                    let (sx, sy) = trial_shifts[&pm_i];
                    placed_macros[pm_i].shift_x = sx;
                    placed_macros[pm_i].shift_y = sy;
                    shoved_sbs.push(placed_macros[pm_i].sb_idx);
                }
                placed_macros.push(PlacedMacro {
                    sb_idx: sbi,
                    movable: true,
                    block_rot_deg: rot,
                    shift_x: ideal_sx,
                    shift_y: ideal_sy,
                });
                return Some(shoved_sbs);
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn search_rigid_superblock_pin_sector(
    sb: &LocalSuperBlock,
    best_rot: i32,
    cand_rots: &[i32],
    anchor: LegalizedComp,
    side_dir: CardinalSide,
    pin_x: f32,
    pin_y: f32,
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    placed: &mut [Option<LegalizedComp>],
    placed_opp: &mut [WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) -> Option<(i32, f32, f32)> {
    let empty = HashSet::new();
    let mut rots = vec![best_rot];
    for &r in cand_rots {
        if !rots.contains(&r) {
            rots.push(r);
        }
    }

    let (rx, ry) = side_dir.radial_dir();
    let mut best: Option<(f32, i32, f32, f32)> = None;

    // Coarse-to-fine grid scan over board preferring pin-direction hemisphere & closest distance to `(pin_x, pin_y)`
    for &rot in &rots {
        let env = sb.rotated_env(rot);
        let rot_pen = if rot == best_rot { 0.0 } else { 1.5 };
        let step = 1.5f32;
        let mut sy = edge_margin - env[1];
        while sy <= poly.height - edge_margin - env[3] {
            let mut sx = edge_margin - env[0];
            while sx <= poly.width - edge_margin - env[2] {
                let cx = snap_grid(sx);
                let cy = snap_grid(sy);
                let bx = cx + 0.5 * (env[0] + env[2]);
                let by = cy + 0.5 * (env[1] + env[3]);
                let dist = (bx - pin_x).hypot(by - pin_y);
                // Soft directional bonus for staying in the correct pin hemisphere relative to `anchor`!
                let dot = (bx - anchor.x_mm) * rx + (by - anchor.y_mm) * ry;
                let dir_pen = if dot >= -1.0 { 0.0 } else { 6.0 };
                let score = dist + dir_pen + rot_pen;
                if best.as_ref().map(|b| score < b.0).unwrap_or(true)
                    && check_or_commit_rigid_superblock(
                        sb, rot, cx, cy, false, &empty, metas, poly, placed, placed_opp, keepouts,
                        edge_margin, gap_mm, false,
                    )
                {
                    best = Some((score, rot, cx, cy));
                }
                sx += step;
            }
            sy += step;
        }
    }

    if let Some((_, rot, sx, sy)) = best {
        if check_or_commit_rigid_superblock(
            sb, rot, sx, sy, false, &empty, metas, poly, placed, placed_opp, keepouts, edge_margin,
            gap_mm, true,
        ) {
            return Some((rot, sx, sy));
        }
    }
    None
}

/// Elastic fallback if a large Super-Block cannot fit rigidly intact: places its Level-2 Core first,
/// then places each member as close as possible to its local pin-direction offset around the core!
#[allow(clippy::too_many_arguments)]
fn commit_elastic_superblock(
    sb: &LocalSuperBlock,
    core_target_x: f32,
    core_target_y: f32,
    core_edge_flushed: bool,
    base_candidate: &LegalizedCandidate,
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    placed: &mut [Option<LegalizedComp>],
    placed_opp: &mut [WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) {
    let core_orig = base_candidate.comps[sb.core_idx];
    let core_lc = if core_edge_flushed
        && !has_full_collision(
            sb.core_idx,
            core_orig.x_mm,
            core_orig.y_mm,
            core_orig.hw_mm,
            core_orig.hh_mm,
            core_orig.rot_deg,
            core_orig.side,
            &metas[sb.core_idx],
            placed,
            placed_opp,
            keepouts,
            0.0,
        )
    {
        core_orig
    } else {
        find_nearest_legal_fallback(
            sb.core_idx,
            core_orig,
            core_target_x,
            core_target_y,
            &metas[sb.core_idx],
            poly,
            placed,
            placed_opp,
            keepouts,
            edge_margin,
            gap_mm,
        )
    };
    placed[sb.core_idx] = Some(core_lc);
    placed_opp[sb.core_idx] = transform_opp_keepouts(
        core_lc.x_mm,
        core_lc.y_mm,
        core_lc.rot_deg,
        core_lc.side,
        &metas[sb.core_idx],
    );

    for p in sb.poses.iter().skip(1) {
        let tx = snap_grid(core_lc.x_mm + p.lx_mm);
        let ty = snap_grid(core_lc.y_mm + p.ly_mm);
        let desired = LegalizedComp {
            x_mm: tx,
            y_mm: ty,
            hw_mm: p.hw_mm,
            hh_mm: p.hh_mm,
            rot_deg: p.rot_deg,
            side: p.side,
            occupies_both_sides: metas[p.comp_idx].occupies_both_sides,
            edge_flushed: false,
            in_aligned_strip: true,
        };
        let lc = find_nearest_legal_fallback(
            p.comp_idx,
            desired,
            tx,
            ty,
            &metas[p.comp_idx],
            poly,
            placed,
            placed_opp,
            keepouts,
            edge_margin,
            gap_mm,
        );
        placed[p.comp_idx] = Some(lc);
        placed_opp[p.comp_idx] = transform_opp_keepouts(
            lc.x_mm,
            lc.y_mm,
            lc.rot_deg,
            lc.side,
            &metas[p.comp_idx],
        );
    }
}

#[inline]
fn classify_cardinal_side(pin_x: f32, pin_y: f32, anchor: LegalizedComp) -> CardinalSide {
    let nx = (pin_x - anchor.x_mm) / anchor.hw_mm.max(0.25);
    let ny = (pin_y - anchor.y_mm) / anchor.hh_mm.max(0.25);
    if nx.abs() >= ny.abs() {
        if nx >= 0.0 {
            CardinalSide::East
        } else {
            CardinalSide::West
        }
    } else if ny >= 0.0 {
        CardinalSide::North
    } else {
        CardinalSide::South
    }
}

#[allow(clippy::too_many_arguments)]
fn choose_pin_optimal_pose(
    m: usize,
    orig_lc: LegalizedComp,
    side: BoardSide,
    anchor: LegalizedComp,
    cardinal: CardinalSide,
    pin_x: f32,
    pin_y: f32,
    target_pin_pts: &[(f32, f32)],
    core_pins_by_net: &HashMap<u32, Vec<(f32, f32)>>,
    metas: &[CompPlacementMeta],
    gap_mm: f32,
) -> (i32, f32, f32, f32, f32) {
    let (base_hw, base_hh) = if orig_lc.rot_deg.rem_euclid(180) == 90 {
        (orig_lc.hh_mm, orig_lc.hw_mm)
    } else {
        (orig_lc.hw_mm, orig_lc.hh_mm)
    };
    let flip = side == BoardSide::Bottom;

    let mut best: Option<(f32, i32, f32, f32, f32, f32)> = None;
    for rot in [0i32, 90, 180, 270] {
        let (hw, hh) = if rot == 90 || rot == 270 {
            (base_hh, base_hw)
        } else {
            (base_hw, base_hh)
        };
        let (tx, ty) = match cardinal {
            CardinalSide::East => (snap_grid(anchor.x_mm + anchor.hw_mm + gap_mm + hw), snap_grid(pin_y)),
            CardinalSide::West => (snap_grid(anchor.x_mm - anchor.hw_mm - gap_mm - hw), snap_grid(pin_y)),
            CardinalSide::North => (snap_grid(pin_x), snap_grid(anchor.y_mm + anchor.hh_mm + gap_mm + hh)),
            CardinalSide::South => (snap_grid(pin_x), snap_grid(anchor.y_mm - anchor.hh_mm - gap_mm - hh)),
        };

        let mut pin_cost = 0.0f32;
        let mut matched = 0usize;
        for &(lx, ly, nid) in &metas[m].local_pads {
            let (rx, ry) = rotate_offset(lx, ly, rot, flip);
            let px = tx + rx;
            let py = ty + ry;
            if let Some(cpts) = core_pins_by_net.get(&nid) {
                let d = cpts
                    .iter()
                    .map(|&(cx, cy)| (px - cx).hypot(py - cy))
                    .fold(f32::INFINITY, f32::min);
                if d.is_finite() {
                    pin_cost += d;
                    matched += 1;
                }
            }
        }
        if matched == 0 && !target_pin_pts.is_empty() {
            for &(lx, ly, _) in &metas[m].local_pads {
                let (rx, ry) = rotate_offset(lx, ly, rot, flip);
                let px = tx + rx;
                let py = ty + ry;
                let d = target_pin_pts
                    .iter()
                    .map(|&(cx, cy)| (px - cx).hypot(py - cy))
                    .fold(f32::INFINITY, f32::min);
                if d.is_finite() {
                    pin_cost += d * 0.25;
                }
            }
        }
        let is_small = (hw * hh * 4.0) <= 6.5;
        if is_small {
            let oriented_perp = match cardinal {
                CardinalSide::North | CardinalSide::South => hh >= hw,
                CardinalSide::East | CardinalSide::West => hw >= hh,
            };
            if oriented_perp {
                pin_cost -= 0.08;
            }
        }
        if best.as_ref().map(|b| pin_cost < b.0).unwrap_or(true) {
            best = Some((pin_cost, rot, hw, hh, tx, ty));
        }
    }
    let (_, rot, hw, hh, tx, ty) = best.unwrap();
    (rot, hw, hh, tx, ty)
}

#[allow(clippy::too_many_arguments)]
fn find_nearest_legal_fallback(
    ci: usize,
    orig: LegalizedComp,
    target_x: f32,
    target_y: f32,
    meta: &CompPlacementMeta,
    poly: &BoardPolygon,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) -> LegalizedComp {
    if poly.box_strictly_inside(orig.x_mm, orig.y_mm, orig.hw_mm, orig.hh_mm, edge_margin)
        && !has_full_collision(
            ci, orig.x_mm, orig.y_mm, orig.hw_mm, orig.hh_mm, orig.rot_deg, orig.side, meta,
            placed, placed_opp, keepouts, gap_mm,
        )
    {
        return orig;
    }

    let (base_hw, base_hh) = if orig.rot_deg.rem_euclid(180) == 90 {
        (orig.hh_mm, orig.hw_mm)
    } else {
        (orig.hw_mm, orig.hh_mm)
    };
    let sides: Vec<BoardSide> = if meta.bottom_side_friendly {
        let other = if orig.side == BoardSide::Top {
            BoardSide::Bottom
        } else {
            BoardSide::Top
        };
        vec![orig.side, other]
    } else {
        vec![orig.side]
    };

    let mut best: Option<(f32, LegalizedComp)> = None;
    for (s_idx, &try_side) in sides.iter().enumerate() {
        let side_pen = if s_idx == 0 { 0.0 } else { 15.0 };
        for rot in [orig.rot_deg, (orig.rot_deg + 90) % 360] {
            let (hw, hh) = if rot.rem_euclid(180) == 90 {
                (base_hh, base_hw)
            } else {
                (base_hw, base_hh)
            };
            let step = 1.0f32;
            let mut y = edge_margin + hh;
            while y <= poly.height - edge_margin - hh {
                let mut x = edge_margin + hw;
                while x <= poly.width - edge_margin - hw {
                    let cx = snap_grid(x);
                    let cy = snap_grid(y);
                    let dist = (cx - target_x).hypot(cy - target_y) + side_pen;
                    if best.as_ref().map(|b| dist < b.0).unwrap_or(true)
                        && poly.box_strictly_inside(cx, cy, hw, hh, edge_margin)
                        && !has_full_collision(
                            ci, cx, cy, hw, hh, rot, try_side, meta, placed, placed_opp, keepouts,
                            gap_mm,
                        )
                    {
                        best = Some((
                            dist,
                            LegalizedComp {
                                x_mm: cx,
                                y_mm: cy,
                                hw_mm: hw,
                                hh_mm: hh,
                                rot_deg: rot,
                                side: try_side,
                                occupies_both_sides: meta.occupies_both_sides,
                                edge_flushed: false,
                                in_aligned_strip: false,
                            },
                        ));
                    }
                    x += step;
                }
                y += step;
            }
        }
        if best.is_some() {
            break;
        }
    }
    best.map(|(_, lc)| lc).unwrap_or(orig)
}

fn eval_exact_pin_hpwl(
    comps: &[LegalizedComp],
    metas: &[CompPlacementMeta],
    net_to_comps: &HashMap<u32, Vec<usize>>,
) -> f64 {
    let mut net_boxes: HashMap<u32, (f64, f64, f64, f64)> = HashMap::new();
    for (ci, lc) in comps.iter().enumerate() {
        let flip = lc.side == BoardSide::Bottom;
        for &(lx, ly, nid) in &metas[ci].local_pads {
            if net_to_comps.get(&nid).map(|v| v.len()).unwrap_or(0) < 2 {
                continue;
            }
            let (rx, ry) = rotate_offset(lx, ly, lc.rot_deg, flip);
            let px = (lc.x_mm + rx) as f64;
            let py = (lc.y_mm + ry) as f64;
            net_boxes
                .entry(nid)
                .and_modify(|b| {
                    b.0 = b.0.min(px);
                    b.1 = b.1.min(py);
                    b.2 = b.2.max(px);
                    b.3 = b.3.max(py);
                })
                .or_insert((px, py, px, py));
        }
    }
    net_boxes
        .values()
        .map(|&(x0, y0, x1, y1)| (x1 - x0) + (y1 - y0))
        .sum()
}

fn eval_intra_block_pin_hpwl(
    comps: &[LegalizedComp],
    metas: &[CompPlacementMeta],
    blocks: &[LocalSuperBlock],
) -> f64 {
    let mut sum = 0.0;
    for blk in blocks {
        let mut net_boxes: HashMap<u32, (f64, f64, f64, f64, usize)> = HashMap::new();
        for &ci in &blk.all_members {
            let lc = comps[ci];
            let flip = lc.side == BoardSide::Bottom;
            for &(lx, ly, nid) in &metas[ci].local_pads {
                let (rx, ry) = rotate_offset(lx, ly, lc.rot_deg, flip);
                let px = (lc.x_mm + rx) as f64;
                let py = (lc.y_mm + ry) as f64;
                net_boxes
                    .entry(nid)
                    .and_modify(|b| {
                        b.0 = b.0.min(px);
                        b.1 = b.1.min(py);
                        b.2 = b.2.max(px);
                        b.3 = b.3.max(py);
                        b.4 += 1;
                    })
                    .or_insert((px, py, px, py, 1));
            }
        }
        for &(x0, y0, x1, y1, cnt) in net_boxes.values() {
            if cnt >= 2 {
                sum += (x1 - x0) + (y1 - y0);
            }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_geom::{MicroDeg, Nm, PadShape, Point2, PolygonWithHoles};
    use autopcb_ir::{Component, CopperLayerMask, Net, Pad, Stackup};
    use autopcb_semantic::analyze_board;

    #[test]
    fn two_level_superblock_synthesis_and_macro_shove_place_blocks_on_exact_pin_sides() {
        // Board with Level-1 Core `U1` (MCU) + 2 secondary functional blocks (`U2` on East pin of U1,
        // `U3` on West pin of U1), each with its own local satellite resistor!
        let mut board = CanonicalBoard::new("TwoLevelSuperBlockTest", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(60.0, 0.0),
                Point2::from_mm(60.0, 50.0),
                Point2::from_mm(0.0, 50.0),
            ],
            holes: vec![],
        };
        let n_u1_u2 = board.nets.insert(Net { name: "MCU_EAST_BUS".into(), class_name: None });
        let n_u1_u3 = board.nets.insert(Net { name: "MCU_WEST_BUS".into(), class_name: None });
        let n_u1_r1 = board.nets.insert(Net { name: "MCU_NORTH_CLK".into(), class_name: None });
        let n_u2_r2 = board.nets.insert(Net { name: "U2_LOCAL".into(), class_name: None });
        let n_u3_r3 = board.nets.insert(Net { name: "U3_LOCAL".into(), class_name: None });

        let add_comp = |b: &mut CanonicalBoard,
                        des: &str,
                        val: &str,
                        fp: &str,
                        x: f64,
                        y: f64,
                        pads: &[(f64, f64, autopcb_ir::NetId)]| {
            let origin = Point2::from_mm(x, y);
            let cid = b.components.insert(Component {
                designator: des.into(),
                value: val.into(),
                footprint_name: fp.into(),
                lcsc_part: None,
                side: BoardSide::Top,
                origin,
                rotation: MicroDeg::ZERO,
                pads: vec![],
                courtyard: None,
                power_dissipation_mw: None,
                vendor_uuid: None,
            });
            for (idx, &(dx, dy, nid)) in pads.iter().enumerate() {
                let pid = b.pads.insert(Pad {
                    component: cid,
                    number: format!("{}", idx + 1),
                    net: Some(nid),
                    position: origin + Point2::from_mm(dx, dy),
                    rotation: MicroDeg::ZERO,
                    shape: PadShape::Rect {
                        width: Nm::from_um(500),
                        height: Nm::from_um(500),
                    },
                    drill: None,
                    copper_layers: CopperLayerMask::TOP,
                    solder_mask_margin: Nm::ZERO,
                });
                b.components[cid].pads.push(pid);
            }
            cid
        };

        // U1 (Board Core MCU at 30, 25): East -> U2, West -> U3, North -> R1
        add_comp(
            &mut board,
            "U1",
            "STM32F4",
            "LQFP-32",
            30.0,
            25.0,
            &[(3.5, 0.0, n_u1_u2), (-3.5, 0.0, n_u1_u3), (0.0, 3.5, n_u1_r1)],
        );
        // R1 belongs to BLK_U1, initially placed WRONG at bottom-left
        add_comp(&mut board, "R1", "10K", "0603", 6.0, 6.0, &[(0.0, -0.7, n_u1_r1)]);
        // BLK_U2 (Power IC + R2), initially placed WRONG on West side!
        add_comp(
            &mut board,
            "U2",
            "TPS5430",
            "SOIC-8",
            10.0,
            25.0,
            &[(-2.0, 0.0, n_u1_u2), (2.0, 0.0, n_u2_r2)],
        );
        add_comp(&mut board, "R2", "4K7", "0603", 50.0, 42.0, &[(-0.7, 0.0, n_u2_r2)]);
        // BLK_U3 (General IC + R3), initially placed WRONG on East side!
        add_comp(
            &mut board,
            "U3",
            "AT24C02",
            "SOIC-8",
            50.0,
            25.0,
            &[(2.0, 0.0, n_u1_u3), (-2.0, 0.0, n_u3_r3)],
        );
        add_comp(&mut board, "R3", "4K7", "0603", 10.0, 42.0, &[(0.7, 0.0, n_u3_r3)]);

        let sem = analyze_board(&board);
        let poly = BoardPolygon::from_board(&board).unwrap();
        let id_to_idx: HashMap<_, usize> =
            sem.ordered_ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let (metas, net_si) = crate::build_placement_metas(&board, &sem, &id_to_idx);

        let idx_of = |des: &str| -> usize {
            metas.iter().position(|m| m.designator == des).unwrap()
        };

        let comps: Vec<LegalizedComp> = sem
            .ordered_ids
            .iter()
            .map(|&cid| {
                let c = &board.components[cid];
                let (hw, hh) = match c.designator.as_str() {
                    "U1" => (3.8, 3.8),
                    "U2" | "U3" => (2.4, 2.2),
                    _ => (1.0, 0.8),
                };
                LegalizedComp {
                    x_mm: c.origin.x.to_mm_f64() as f32,
                    y_mm: c.origin.y.to_mm_f64() as f32,
                    hw_mm: hw,
                    hh_mm: hh,
                    rot_deg: 0,
                    side: BoardSide::Top,
                    occupies_both_sides: false,
                    edge_flushed: false,
                    in_aligned_strip: false,
                }
            })
            .collect();

        let base = LegalizedCandidate {
            pop_index: 0,
            comps,
            keepouts: vec![],
            total_hpwl_mm: 0.0,
            pin_hpwl_mm: 0.0,
            weighted_hpwl_mm: 0.0,
            overlap_count: 0,
            out_of_bounds_count: 0,
            polygon_oob_count: 0,
            edge_connectors_flushed: 0,
            edge_connectors_total: 0,
            passive_alignment_pct: 0.0,
            top_component_count: 6,
            bottom_component_count: 0,
            avg_decap_to_parent_mm: 0.0,
            max_decap_to_parent_mm: 0.0,
            crystal_to_mcu_mm: None,
            rf_to_antenna_mm: None,
            top_utilization: 0.1,
            bottom_utilization: 0.0,
            rudy_overflow_mm2: 0.0,
            rudy_peak_ratio: 0.0,
            peak_temp_c: 25.0,
            crystal_temp_c: 25.0,
        };

        let dense_blocks = vec![
            DenseFunctionalBlock {
                id: 0,
                priority_tier: PriorityTier::P0CriticalSiRf,
                anchor_idx: idx_of("U1"),
                member_indices: vec![idx_of("U1"), idx_of("R1")],
                total_area_mm2: 60.0,
            },
            DenseFunctionalBlock {
                id: 1,
                priority_tier: PriorityTier::P1PowerTrunk,
                anchor_idx: idx_of("U2"),
                member_indices: vec![idx_of("U2"), idx_of("R2")],
                total_area_mm2: 24.0,
            },
            DenseFunctionalBlock {
                id: 2,
                priority_tier: PriorityTier::P2BusInterface,
                anchor_idx: idx_of("U3"),
                member_indices: vec![idx_of("U3"), idx_of("R3")],
                total_area_mm2: 24.0,
            },
        ];

        let res = aggregate_blocks_two_level(
            &board,
            &sem,
            &base,
            &metas,
            &dense_blocks,
            &net_si,
            &poly,
            0.6,
            0.35,
        );

        assert_eq!(res.report.board_core_designator, "U1");
        assert_eq!(res.report.overlap_count, 0);
        assert_eq!(res.report.rigid_superblocks_placed, 3);
        assert!(
            res.report.after_pin_hpwl_mm < res.report.before_pin_hpwl_mm * 0.45,
            "two-level superblock aggregation should drastically slash HPWL: {:.1} -> {:.1}",
            res.report.before_pin_hpwl_mm,
            res.report.after_pin_hpwl_mm
        );

        let pos = |des: &str| -> (f64, f64) {
            let c = res.board.components.values().find(|c| c.designator == des).unwrap();
            (c.origin.x.to_mm_f64(), c.origin.y.to_mm_f64())
        };
        let (u1x, u1y) = pos("U1");
        let (_, r1y) = pos("R1");
        let (u2x, u2y) = pos("U2");
        let (r2x, r2y) = pos("R2");
        let (u3x, u3y) = pos("U3");
        let (r3x, r3y) = pos("R3");

        assert!(r1y > u1y + 3.0, "R1 should sit North of U1");
        assert!(u2x > u1x + 4.0, "BLK_U2 should sit East of U1");
        assert!(u3x < u1x - 4.0, "BLK_U3 should sit West of U1");
        assert!((r2x - u2x).hypot(r2y - u2y) < 5.5, "R2 should stay rigidly glued to U2");
        assert!((r3x - u3x).hypot(r3y - u3y) < 5.5, "R3 should stay rigidly glued to U3");
    }
}
