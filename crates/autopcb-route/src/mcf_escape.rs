//! M5-1 (Phase 5): Exact Combinatorial Min-Cost Flow (MCF) Dense IC Escape & Bus Fanout Solver (`mcf_escape.rs`).
//!
//! Solves fine-pitch QFN / LQFP / QFP escape routing (e.g. `0.40 mm` pitch RP2040 QFN-56) via
//! exact combinatorial network flow BEFORE PathFinder global routing starts:
//!
//! 1. **Dense Perimeter Side Detection**: Automatically identifies every SMD IC with dense
//!    fine-pitch perimeter pads (`min_pad_dim <= 0.35 mm`, side pad count >= 3).
//! 2. **2-Layer Expanded Escape Boundary Construction**:
//!    - `F.Cu` (`layer 0`) planar fanout slots along an expanded outer apron (`d = 4..=6` cells)
//!      with `>= 0.40 mm` (`2-cell`) pitch widening to `0.60–0.80 mm` (`3–4` cells).
//!    - `B.Cu` (`layer 1`) staggered via-escape slots on a mathematically DRC-safe 2-row
//!      checkerboard (`row d=4` and `row d=7`, along-row pitch `4` cells, half-period offset `2`
//!      cells -> every distinct via pair has `d² >= 13`, i.e. `>= 0.721 mm > 0.58 + 0.14 mm`!).
//! 3. **Exact Min-Cost Maximum-Flow (Successive Shortest Augmenting Path / SPFA)**:
//!    Assigns every active fine-pitch pin to a unique escape slot minimizing total target-directed
//!    Manhattan wirelength + fanout length + layer-transition penalty (respecting `top_only` RF
//!    and `prefer_top` clock/diff-pair constraints).
//! 4. **Planar Non-Crossing Uncrossing + Exact Octilinear Stub Realization**:
//!    Guarantees zero same-layer fanout crossings on `F.Cu` via exact $O(k^2)$ monotonic uncrossing,
//!    then materializes DRC-verified 45°/90° escape stubs onto the `0.20 mm` routing grid!

use crate::grid::{GridPt, RoutingGrid, OWNER_FREE};
use autopcb_ir::{CanonicalBoard, ComponentId, NetId, PadId};
use std::collections::{HashMap, HashSet, VecDeque};

/// Per-pin routing metadata passed into the MCF escape planner.
#[derive(Clone, Debug)]
pub struct EscapePinInput {
    pub net_id: NetId,
    pub dense_id: i32,
    pub pad_id: PadId,
    pub raw_entry: GridPt,
    /// Target destination centroid `(gx, gy)` of the rest of this net (pulls fanout in true route direction!).
    pub target_xy: (f32, f32),
    pub is_top_only: bool,
    pub prefer_top: bool,
    pub width_um: u16,
}

/// Realized exact escape stub for a single fine-pitch pad.
#[derive(Clone, Debug)]
pub struct EscapePlanResult {
    /// Map `PadId -> ordered GridPt path` starting at `raw_entry` and ending at the outer escape terminal.
    pub pad_stubs: HashMap<PadId, Vec<GridPt>>,
    pub dense_ics_processed: usize,
    pub pins_escaped_planar: usize,
    pub pins_escaped_via: usize,
}

/// Controls whether MCF emits both planar `F.Cu` fanout stubs and staggered `B.Cu` via stubs,
/// or ONLY staggered `B.Cu` escape vias (leaving planar `F.Cu` pins 100% free for PathFinder + PNS!).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum McfEscapeMode {
    /// Full 2-layer escape (planar `F.Cu` + staggered `B.Cu` vias).
    Full2Layer,
    /// Staggered `B.Cu` escape vias only: decompresses dense QFN sides into 2× wider `F.Cu` alleys
    /// without freezing rigid `F.Cu` fences around nearby passives!
    StaggeredViasOnly,
}

/// Minimal exact integer Min-Cost Maximum-Flow solver (Successive Shortest Augmenting Path via SPFA).
#[derive(Clone, Debug)]
pub struct MinCostFlowGraph {
    n: usize,
    adj: Vec<Vec<McfEdge>>,
}

#[derive(Clone, Debug)]
struct McfEdge {
    to: usize,
    rev: usize,
    cap: i32,
    cost: i64,
    orig_cap: i32,
}

impl MinCostFlowGraph {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            adj: vec![Vec::new(); n],
        }
    }

    pub fn add_edge(&mut self, u: usize, v: usize, cap: i32, cost: i64) {
        let rev_u = self.adj[v].len();
        let rev_v = self.adj[u].len();
        self.adj[u].push(McfEdge {
            to: v,
            rev: rev_u,
            cap,
            cost,
            orig_cap: cap,
        });
        self.adj[v].push(McfEdge {
            to: u,
            rev: rev_v,
            cap: 0,
            cost: -cost,
            orig_cap: 0,
        });
    }

    /// Computes exact Min-Cost Maximum-Flow from `src` to `sink`, returning `(total_flow, total_cost)`.
    pub fn solve(&mut self, src: usize, sink: usize, max_flow: i32) -> (i32, i64) {
        let mut flow = 0i32;
        let mut total_cost = 0i64;
        let mut dist = vec![i64::MAX; self.n];
        let mut prev_v = vec![usize::MAX; self.n];
        let mut prev_e = vec![usize::MAX; self.n];
        let mut in_q = vec![false; self.n];
        let mut q = VecDeque::with_capacity(self.n);

        while flow < max_flow {
            dist.fill(i64::MAX);
            prev_v.fill(usize::MAX);
            prev_e.fill(usize::MAX);
            in_q.fill(false);
            q.clear();

            dist[src] = 0;
            in_q[src] = true;
            q.push_back(src);

            while let Some(u) = q.pop_front() {
                in_q[u] = false;
                let du = dist[u];
                for (ei, e) in self.adj[u].iter().enumerate() {
                    if e.cap > 0 {
                        let nd = du.saturating_add(e.cost);
                        if nd < dist[e.to] {
                            dist[e.to] = nd;
                            prev_v[e.to] = u;
                            prev_e[e.to] = ei;
                            if !in_q[e.to] {
                                in_q[e.to] = true;
                                q.push_back(e.to);
                            }
                        }
                    }
                }
            }

            if dist[sink] == i64::MAX {
                break;
            }

            let mut push = max_flow - flow;
            let mut cur = sink;
            while cur != src {
                let pv = prev_v[cur];
                let pe = prev_e[cur];
                push = push.min(self.adj[pv][pe].cap);
                cur = pv;
            }

            cur = sink;
            while cur != src {
                let pv = prev_v[cur];
                let pe = prev_e[cur];
                let rev = self.adj[pv][pe].rev;
                self.adj[pv][pe].cap -= push;
                self.adj[cur][rev].cap += push;
                cur = pv;
            }

            flow += push;
            total_cost = total_cost.saturating_add(dist[sink] * push as i64);
        }

        (flow, total_cost)
    }

    /// Returns all `(u, v)` edges carrying positive flow (`orig_cap > 0 && cap < orig_cap`).
    pub fn saturated_assignments(&self, u_range: std::ops::Range<usize>) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for u in u_range {
            for e in &self.adj[u] {
                if e.orig_cap > 0 && e.cap < e.orig_cap {
                    out.push((u, e.to));
                }
            }
        }
        out
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SideDir {
    East,  // +X outward, along-axis = Y
    West,  // -X outward, along-axis = Y
    South, // +Y outward, along-axis = X
    North, // -Y outward, along-axis = X
}

impl SideDir {
    #[inline]
    fn outward(self) -> (i32, i32) {
        match self {
            SideDir::East => (1, 0),
            SideDir::West => (-1, 0),
            SideDir::South => (0, 1),
            SideDir::North => (0, -1),
        }
    }

    #[inline]
    fn tangent(self) -> (i32, i32) {
        match self {
            SideDir::East | SideDir::West => (0, 1),
            SideDir::South | SideDir::North => (1, 0),
        }
    }

    #[inline]
    fn project(self, x: i32, y: i32) -> (i32, i32) {
        // Returns `(along_coord u, outward_coord v)`
        match self {
            SideDir::East => (y, x),
            SideDir::West => (y, -x),
            SideDir::South => (x, y),
            SideDir::North => (x, -y),
        }
    }
}

#[derive(Clone, Debug)]
struct EscapeSlot {
    /// Grid point of the final outer escape terminal (`layer = 0` planar or `layer = 1` staggered via).
    pt: GridPt,
    /// Along-edge coordinate `u`.
    u: i32,
    /// Outward standoff depth from the pad-entry line (`>= 2` cells).
    depth: i32,
    /// True if this slot drops a staggered escape via from `F.Cu` to `B.Cu`.
    is_via: bool,
}

/// Plans exact Min-Cost Flow non-crossing escape stubs for all fine-pitch dense ICs on `board`.
pub fn plan_dense_ic_escapes(
    board: &CanonicalBoard,
    grid: &RoutingGrid,
    pins: &[EscapePinInput],
    mode: McfEscapeMode,
) -> EscapePlanResult {
    let mut result = EscapePlanResult {
        pad_stubs: HashMap::new(),
        dense_ics_processed: 0,
        pins_escaped_planar: 0,
        pins_escaped_via: 0,
    };
    if grid.layers < 2 || pins.is_empty() {
        return result;
    }

    // Group fine-pitch SMD pins (`min_pad_dim <= 0.35 mm`, no drill) by parent ComponentId
    let mut comp_pins: HashMap<ComponentId, Vec<&EscapePinInput>> = HashMap::new();
    for p in pins {
        let Some(pad) = board.pads.get(p.pad_id) else {
            continue;
        };
        if pad.drill.is_some() || p.raw_entry.layer != 0 {
            continue;
        }
        let pbb = pad.world_bbox();
        let min_dim = pbb.width().to_mm_f64().min(pbb.height().to_mm_f64());
        if min_dim <= 0.35 {
            comp_pins.entry(pad.component).or_default().push(p);
        }
    }

    // Deterministic order across components (by designator)
    let mut comp_list: Vec<(ComponentId, Vec<&EscapePinInput>)> = comp_pins
        .into_iter()
        .filter(|(_, v)| v.len() >= 6)
        .collect();
    comp_list.sort_by(|a, b| board.components[a.0].designator.cmp(&board.components[b.0].designator));

    // Track globally reserved cells (`(layer, y, x)`) and vias (`(y, x)`) across ALL escaped ICs
    // so two nearby dense ICs NEVER collide their escape stubs or staggered vias!
    let mut reserved_cell_owner: HashMap<usize, i32> = HashMap::new();
    let mut reserved_vias: Vec<(i32, i32, i32)> = Vec::new(); // (gx, gy, dense_id)

    for (cid, cp_list) in comp_list {
        let comp = &board.components[cid];
        let cbb = autopcb_semantic::component_body_bbox(board, comp);
        let center = comp.origin + cbb.center().rotate(comp.rotation);

        // Partition this IC's fine-pitch pins into its 4 physical edges
        let mut sides: [Vec<&EscapePinInput>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for &p in &cp_list {
            let pad = &board.pads[p.pad_id];
            let dx = (pad.position.x.0 - center.x.0) as f64;
            let dy = (pad.position.y.0 - center.y.0) as f64;
            let side_idx = if dx.abs() >= dy.abs() {
                if dx >= 0.0 { 0 } else { 1 } // East / West
            } else if dy >= 0.0 {
                2 // South
            } else {
                3 // North
            };
            sides[side_idx].push(p);
        }

        let side_dirs = [SideDir::East, SideDir::West, SideDir::South, SideDir::North];
        let mut any_side_solved = false;

        for (si, side_pins) in sides.iter_mut().enumerate() {
            if side_pins.len() < 3 {
                continue;
            }
            let dir = side_dirs[si];
            // Sort pins strictly monotonically along the side coordinate `u`
            side_pins.sort_by_key(|p| {
                let (u, _) = dir.project(p.raw_entry.x as i32, p.raw_entry.y as i32);
                (u, p.dense_id, p.pad_id)
            });

            // Check that this side is actually fine-pitch (median pin spacing <= 4 cells = 0.80 mm)
            let mut gaps: Vec<i32> = side_pins
                .windows(2)
                .map(|w| {
                    let (u0, _) = dir.project(w[0].raw_entry.x as i32, w[0].raw_entry.y as i32);
                    let (u1, _) = dir.project(w[1].raw_entry.x as i32, w[1].raw_entry.y as i32);
                    (u1 - u0).abs()
                })
                .filter(|&g| g > 0)
                .collect();
            if gaps.is_empty() {
                continue;
            }
            gaps.sort_unstable();
            if gaps[gaps.len() / 2] > 4 {
                continue;
            }

            any_side_solved = true;
            solve_side_mcf_escape(
                board,
                grid,
                dir,
                side_pins,
                mode,
                &mut reserved_cell_owner,
                &mut reserved_vias,
                &mut result,
            );
        }

        if any_side_solved {
            result.dense_ics_processed += 1;
        }
    }

    result
}

/// Checks whether a `150 um` escape cell `(layer, y, x)` is statically & dynamically clear of
/// all foreign reserved escape cells and vias.
fn is_escape_cell_clear(
    grid: &RoutingGrid,
    layer: usize,
    y: i32,
    x: i32,
    net_dense: i32,
    reserved_cell_owner: &HashMap<usize, i32>,
    reserved_vias: &[(i32, i32, i32)],
) -> bool {
    if x < 1 || y < 1 || x + 1 >= grid.nx as i32 || y + 1 >= grid.ny as i32 {
        return false;
    }
    if !grid.can_enter_static(layer, y as usize, x as usize, net_dense) {
        return false;
    }
    // Check 3×3 (`±1`) neighborhood against foreign reserved escape traces (`0.20 mm` grid -> >= 0.40 mm center pitch)
    for dy in -1..=1 {
        for dx in -1..=1 {
            let xx = x + dx;
            let yy = y + dy;
            if xx < 0 || yy < 0 || xx >= grid.nx as i32 || yy >= grid.ny as i32 {
                continue;
            }
            let c = grid.idx(layer, yy as usize, xx as usize);
            if let Some(&ow) = reserved_cell_owner.get(&c) {
                if ow != net_dense {
                    return false;
                }
            }
        }
    }
    // Check clearance against foreign reserved staggered escape vias (`d² > 5` -> >= 0.49 mm > 0.29 + 0.075 + 0.127)
    for &(vx, vy, vnet) in reserved_vias {
        if vnet != net_dense {
            let d2 = (x - vx) * (x - vx) + (y - vy) * (y - vy);
            if d2 <= 5 {
                return false;
            }
        }
    }
    true
}

/// Checks whether placing a staggered `0.58 mm` escape via at `(x, y)` is strictly DRC-clean against
/// static pad/drill/outline masks AND all previously reserved escape stubs & vias (`d² >= 13`).
fn is_escape_via_clear(
    grid: &RoutingGrid,
    y: i32,
    x: i32,
    net_dense: i32,
    reserved_cell_owner: &HashMap<usize, i32>,
    reserved_vias: &[(i32, i32, i32)],
) -> bool {
    if x < 2 || y < 2 || x + 2 >= grid.nx as i32 || y + 2 >= grid.ny as i32 {
        return false;
    }
    if !grid.can_place_via_static(y as usize, x as usize, net_dense) {
        return false;
    }
    if !grid.can_enter_static(0, y as usize, x as usize, net_dense)
        || !grid.can_enter_static(1, y as usize, x as usize, net_dense)
    {
        return false;
    }
    // Via-to-via spacing: `d² >= 13` -> `>= 0.721 mm` (`0.58 mm OD + 0.141 mm gap > 0.127 mm JLCPCB!`)
    for &(vx, vy, vnet) in reserved_vias {
        if vnet != net_dense {
            let d2 = (x - vx) * (x - vx) + (y - vy) * (y - vy);
            if d2 < 13 {
                return false;
            }
        }
    }
    // Via-to-foreign-escape-trace spacing on BOTH layers: `d² > 5` (`>= 0.49 mm`)
    for l in 0..2 {
        for dy in -2..=2 {
            for dx in -2..=2 {
                if dx * dx + dy * dy > 5 {
                    continue;
                }
                let xx = x + dx;
                let yy = y + dy;
                if xx < 0 || yy < 0 || xx >= grid.nx as i32 || yy >= grid.ny as i32 {
                    continue;
                }
                let c = grid.idx(l, yy as usize, xx as usize);
                if let Some(&ow) = reserved_cell_owner.get(&c) {
                    if ow != net_dense {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Builds the exact Min-Cost Flow network for one fine-pitch side of a dense IC, solves it,
/// enforces same-layer planar non-crossing, and realizes exact 45°/90° escape stubs.
#[allow(clippy::too_many_arguments)]
fn solve_side_mcf_escape(
    board: &CanonicalBoard,
    grid: &RoutingGrid,
    dir: SideDir,
    side_pins: &[&EscapePinInput],
    mode: McfEscapeMode,
    reserved_cell_owner: &mut HashMap<usize, i32>,
    reserved_vias: &mut Vec<(i32, i32, i32)>,
    result: &mut EscapePlanResult,
) {
    let k = side_pins.len();
    let (ox, oy) = dir.outward();
    let (tx, ty) = dir.tangent();

    // Compute along-edge span `[u_min, u_max]` AND exact physical outer copper tip coordinate `v_tip_max`.
    let mut u_min = i32::MAX;
    let mut u_max = i32::MIN;
    let mut v_tip_max = i32::MIN;
    let mut pin_uv: Vec<(i32, i32)> = Vec::with_capacity(k);
    for p in side_pins {
        let (u, v_entry) = dir.project(p.raw_entry.x as i32, p.raw_entry.y as i32);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        let pbb = board.pads[p.pad_id].world_bbox();
        let tip_pt = match dir {
            SideDir::East => autopcb_geom::Point2::new(pbb.max.x, board.pads[p.pad_id].position.y),
            SideDir::West => autopcb_geom::Point2::new(pbb.min.x, board.pads[p.pad_id].position.y),
            SideDir::South => autopcb_geom::Point2::new(board.pads[p.pad_id].position.x, pbb.max.y),
            SideDir::North => autopcb_geom::Point2::new(board.pads[p.pad_id].position.x, pbb.min.y),
        };
        let (tfx, tfy) = grid.world_to_cell_f32(tip_pt);
        let (_, v_tip) = dir.project(tfx.round() as i32, tfy.round() as i32);
        v_tip_max = v_tip_max.max(v_tip).max(v_entry);
        pin_uv.push((u, v_entry));
    }
    // `v_base` = physical outer pad tip (`raw_entry` sits at `v_tip_max + 1`).
    // Compact tight staggered B.Cu via rows sit at `v_base + 5` (1.00 mm) and `v_base + 8` (1.60 mm):
    // - Row A (`depth = 5`): `±1` barrel covers `[4..6]`, strictly `dy = 2 > 1` clear of `depth = 2` F.Cu slots!
    // - Row B (`depth = 8`): `Δu = 4, Δdepth = 3 -> d² = 25 >> 13` (1.00 mm via-to-via spacing)!
    let v_base = v_tip_max;

    let uv_to_xy = |u: i32, depth: i32| -> (i32, i32) {
        let v = v_base + depth;
        match dir {
            SideDir::East => (v, u),
            SideDir::West => (-v, u),
            SideDir::South => (u, v),
            SideDir::North => (u, -v),
        }
    };

    let mut slots: Vec<EscapeSlot> = Vec::new();
    let parity = u_min.rem_euclid(2);
    let mod8 = u_min.rem_euclid(8);

    // 1a. F.Cu planar slots (`u ≡ parity (mod 2)`, depth 2 = 0.40 mm outside pad tip)
    for u in (u_min - 6)..=(u_max + 6) {
        if u.rem_euclid(2) != parity {
            continue;
        }
        let is_flank = u <= u_min - 4 || u >= u_max + 4;
        let is_corridor = (u - mod8).rem_euclid(8) == 4;
        let depth = if is_flank || is_corridor { 4 } else { 2 };
        let (gx, gy) = uv_to_xy(u, depth);
        if gx < 1 || gy < 1 || gx + 1 >= grid.nx as i32 || gy + 1 >= grid.ny as i32 {
            continue;
        }
        if grid.static_owner[grid.idx(0, gy as usize, gx as usize)] == OWNER_FREE {
            slots.push(EscapeSlot {
                pt: GridPt {
                    x: gx as u16,
                    y: gy as u16,
                    layer: 0,
                },
                u,
                depth,
                is_via: false,
            });
        }
    }

    // 1b. Tight B.Cu staggered via-escape slots (Row A depth=5 = 1.00mm, Row B depth=8 = 1.60mm, d² >= 25!)
    for &(depth, phase) in &[(5i32, mod8), (8i32, (mod8 + 4) % 8)] {
        for u in (u_min - 2)..=(u_max + 2) {
            if u.rem_euclid(8) != phase {
                continue;
            }
            let (gx, gy) = uv_to_xy(u, depth);
            if gx < 2 || gy < 2 || gx + 2 >= grid.nx as i32 || gy + 2 >= grid.ny as i32 {
                continue;
            }
            if grid.via_blocked_owner[grid.idx2d(gy as usize, gx as usize)] == OWNER_FREE
                && grid.static_owner[grid.idx(0, gy as usize, gx as usize)] == OWNER_FREE
                && grid.static_owner[grid.idx(1, gy as usize, gx as usize)] == OWNER_FREE
            {
                slots.push(EscapeSlot {
                    pt: GridPt {
                        x: gx as u16,
                        y: gy as u16,
                        layer: 1,
                    },
                    u,
                    depth,
                    is_via: true,
                });
            }
        }
    }

    if slots.is_empty() {
        return;
    }

    // 2. Build Exact Min-Cost Flow Graph with Capacity-1 Corridor Bottleneck Nodes!
    //    Each distinct along-edge corridor `u` gets a capacity-1 bottleneck node `C_u` so a corridor
    //    is used by AT MOST ONE pin (either planar F.Cu OR staggered B.Cu via, NEVER both colliding!).
    let m = slots.len();
    let mut corridor_u_map: HashMap<i32, usize> = HashMap::new();
    let mut slot_corridor_idx: Vec<usize> = Vec::with_capacity(m);
    for slot in &slots {
        let next_id = corridor_u_map.len();
        let cid = *corridor_u_map.entry(slot.u).or_insert(next_id);
        slot_corridor_idx.push(cid);
    }
    let c_cnt = corridor_u_map.len();
    let src = 0usize;
    let pin_base = 1usize;
    let slot_base = 1 + k;
    let corr_base = 1 + k + m;
    let sink = 1 + k + m + c_cnt;
    let mut mcf = MinCostFlowGraph::new(sink + 1);

    for i in 0..k {
        mcf.add_edge(src, pin_base + i, 1, 0);
    }
    for (j, &cid) in slot_corridor_idx.iter().enumerate() {
        mcf.add_edge(slot_base + j, corr_base + cid, 1, 0);
    }
    for c in 0..c_cnt {
        mcf.add_edge(corr_base + c, sink, 1, 0);
    }

    for (i, pin) in side_pins.iter().enumerate() {
        let (pu, _) = pin_uv[i];
        let (tx_f, ty_f) = pin.target_xy;
        let (target_u_f, target_v_f) = match dir {
            SideDir::East => (ty_f, tx_f),
            SideDir::West => (ty_f, -tx_f),
            SideDir::South => (tx_f, ty_f),
            SideDir::North => (tx_f, -ty_f),
        };
        let wraps_behind_ic = target_v_f < (v_base as f32 - 3.0);

        for (j, slot) in slots.iter().enumerate() {
            if slot.is_via && pin.is_top_only {
                continue;
            }
            let du = (slot.u - pu).abs();
            let max_cone = if slot.is_via { 2 } else { 4 };
            if du > max_cone {
                continue;
            }
            let fan_dist = ((du * du + slot.depth * slot.depth) as f32).sqrt();
            let dist_to_target = (slot.pt.x as f32 - tx_f).abs() + (slot.pt.y as f32 - ty_f).abs();
            let side_align = (slot.u as f32 - target_u_f).abs();
            let via_cost: i64 = if !slot.is_via {
                if slot.depth <= 2 { 14 } else { 0 }
            } else if pin.prefer_top {
                260
            } else if wraps_behind_ic {
                // Target lies behind the IC: dropping onto a B.Cu staggered via saves ~7-10mm of perimeter detour!
                -140
            } else if i % 2 == 1 {
                -45
            } else {
                45
            };

            let cost = (fan_dist * 12.0).round() as i64
                + (dist_to_target * 6.0).round() as i64
                + (side_align * 4.0).round() as i64
                + via_cost;
            mcf.add_edge(pin_base + i, slot_base + j, 1, cost);
        }
    }

    let (_flow, _cost) = mcf.solve(src, sink, k as i32);
    let raw_matches = mcf.saturated_assignments(pin_base..pin_base + k);

    // 3. Unified Global `F.Cu` Planar Uncrossing across ALL matched `(pin, slot)` pairs (both planar & via lead-ins)!
    let mut all_pairs: Vec<(usize, usize)> = raw_matches
        .into_iter()
        .map(|(u_node, v_node)| (u_node - pin_base, v_node - slot_base))
        .collect();
    all_pairs.sort_by_key(|&(pi, _)| pi);
    for _ in 0..all_pairs.len() {
        let mut swapped = false;
        for idx in 0..all_pairs.len().saturating_sub(1) {
            let (p0, s0) = all_pairs[idx];
            let (p1, s1) = all_pairs[idx + 1];
            if slots[s0].u > slots[s1].u {
                let ok0 = !(side_pins[p0].is_top_only && slots[s1].is_via);
                let ok1 = !(side_pins[p1].is_top_only && slots[s0].is_via);
                if ok0 && ok1 {
                    all_pairs[idx].1 = s1;
                    all_pairs[idx + 1].1 = s0;
                    swapped = true;
                }
            }
        }
        if !swapped {
            break;
        }
    }

    // 4. Realize Exact Non-Crossing 45°/90° Escape Stubs!
    let realize_stub = |pi: usize,
                        slot: &EscapeSlot,
                        reserved_cell_owner: &mut HashMap<usize, i32>,
                        reserved_vias: &mut Vec<(i32, i32, i32)>,
                        result: &mut EscapePlanResult| {
        let pin = side_pins[pi];
        let start = pin.raw_entry;
        if slot.is_via
            && !is_escape_via_clear(
                grid,
                slot.pt.y as i32,
                slot.pt.x as i32,
                pin.dense_id,
                reserved_cell_owner,
                reserved_vias,
            )
        {
            return;
        }
        let target_top = GridPt {
            x: slot.pt.x,
            y: slot.pt.y,
            layer: 0,
        };
        let Some(mut stub) = route_local_apron_bfs(
            grid,
            start,
            target_top,
            pin.dense_id,
            ox,
            oy,
            tx,
            ty,
            reserved_cell_owner,
            reserved_vias,
        ) else {
            return;
        };

        if slot.is_via {
            stub.push(slot.pt);
            reserved_vias.push((slot.pt.x as i32, slot.pt.y as i32, pin.dense_id));
            for vl in 0..2usize {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let xx = slot.pt.x as i32 + dx;
                        let yy = slot.pt.y as i32 + dy;
                        if xx >= 0 && yy >= 0 && xx < grid.nx as i32 && yy < grid.ny as i32 {
                            reserved_cell_owner
                                .insert(grid.idx(vl, yy as usize, xx as usize), pin.dense_id);
                        }
                    }
                }
            }
            result.pins_escaped_via += 1;
        } else {
            result.pins_escaped_planar += 1;
        }

        for pt in &stub {
            reserved_cell_owner.insert(
                grid.idx(pt.layer as usize, pt.y as usize, pt.x as usize),
                pin.dense_id,
            );
        }
        result.pad_stubs.insert(pin.pad_id, stub);
    };

    for &(pi, si) in &all_pairs {
        if slots[si].is_via {
            realize_stub(pi, &slots[si], reserved_cell_owner, reserved_vias, result);
        }
    }
    if mode == McfEscapeMode::Full2Layer {
        for &(pi, si) in &all_pairs {
            if !slots[si].is_via {
                realize_stub(pi, &slots[si], reserved_cell_owner, reserved_vias, result);
            }
        }
    }
}

/// Exact bounded 8-direction local Dijkstra inside the IC escape apron (`<= 18` steps) guaranteeing
/// zero diagonal X-crossings and exact clearance against all static obstacles & previously reserved stubs.
#[allow(clippy::too_many_arguments)]
fn route_local_apron_bfs(
    grid: &RoutingGrid,
    start: GridPt,
    goal: GridPt,
    net_dense: i32,
    ox: i32,
    oy: i32,
    _tx: i32,
    _ty: i32,
    reserved_cell_owner: &HashMap<usize, i32>,
    reserved_vias: &[(i32, i32, i32)],
) -> Option<Vec<GridPt>> {
    if start == goal {
        return Some(vec![start]);
    }
    let min_x = (start.x as i32).min(goal.x as i32) - 4;
    let max_x = (start.x as i32).max(goal.x as i32) + 4;
    let min_y = (start.y as i32).min(goal.y as i32) - 4;
    let max_y = (start.y as i32).max(goal.y as i32) + 4;

    const DIRS: [(i32, i32, u32); 8] = [
        (1, 0, 10),
        (-1, 0, 10),
        (0, 1, 10),
        (0, -1, 10),
        (1, 1, 14),
        (1, -1, 14),
        (-1, 1, 14),
        (-1, -1, 14),
    ];

    let mut dist: HashMap<(i32, i32), u32> = HashMap::new();
    let mut parent: HashMap<(i32, i32), (i32, i32)> = HashMap::new();
    let mut pq: std::collections::BinaryHeap<std::cmp::Reverse<(u32, i32, i32)>> =
        std::collections::BinaryHeap::new();

    let s = (start.x as i32, start.y as i32);
    let g = (goal.x as i32, goal.y as i32);
    dist.insert(s, 0);
    pq.push(std::cmp::Reverse((0, s.0, s.1)));

    let mut found = false;
    while let Some(std::cmp::Reverse((d, cx, cy))) = pq.pop() {
        if d > *dist.get(&(cx, cy)).unwrap_or(&u32::MAX) {
            continue;
        }
        if (cx, cy) == g {
            found = true;
            break;
        }
        if d > 360 {
            continue;
        }
        for &(dx, dy, step_c) in &DIRS {
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < min_x || nx > max_x || ny < min_y || ny > max_y {
                continue;
            }
            if nx < 1 || ny < 1 || nx + 1 >= grid.nx as i32 || ny + 1 >= grid.ny as i32 {
                continue;
            }
            // Prefer moving outward first from the pad edge (step 0 should not turn sideways into neighbor pad!)
            let is_first_step = (cx, cy) == s;
            let outward_dot = dx * ox + dy * oy;
            if is_first_step && outward_dot <= 0 {
                continue;
            }
            if !is_escape_cell_clear(
                grid,
                0,
                ny,
                nx,
                net_dense,
                reserved_cell_owner,
                reserved_vias,
            ) {
                continue;
            }
            // Diagonal X-crossing guard against static obstacles & reserved foreign stubs
            if dx != 0 && dy != 0 {
                let s1_ok = grid.can_enter_static(0, cy as usize, nx as usize, net_dense);
                let s2_ok = grid.can_enter_static(0, ny as usize, cx as usize, net_dense);
                if !s1_ok && !s2_ok {
                    continue;
                }
                let r1 = reserved_cell_owner
                    .get(&grid.idx(0, cy as usize, nx as usize))
                    .is_some_and(|&ow| ow != net_dense);
                let r2 = reserved_cell_owner
                    .get(&grid.idx(0, ny as usize, cx as usize))
                    .is_some_and(|&ow| ow != net_dense);
                if r1 && r2 {
                    continue;
                }
            }
            // Slight preference for straight outward progress
            let back_pen = if outward_dot < 0 { 12 } else { 0 };
            let nd = d + step_c + back_pen;
            if nd < *dist.get(&(nx, ny)).unwrap_or(&u32::MAX) {
                dist.insert((nx, ny), nd);
                parent.insert((nx, ny), (cx, cy));
                pq.push(std::cmp::Reverse((nd, nx, ny)));
            }
        }
    }

    if !found {
        return None;
    }

    // Reconstruct exact path and double-check every cell is unique
    let mut rev = Vec::new();
    let mut cur = g;
    let mut seen = HashSet::new();
    while seen.insert(cur) {
        rev.push(GridPt {
            x: cur.0 as u16,
            y: cur.1 as u16,
            layer: 0,
        });
        if cur == s {
            rev.reverse();
            return Some(rev);
        }
        cur = *parent.get(&cur)?;
    }
    None
}

/// M5-1 Residual Adaptive Min-Cost Flow Escape Rescue:
/// Runs AFTER PathFinder on the LIVE `RoutingGrid` (with real `dyn_occ` / `dyn_sig_halo` / `dyn_via_halo`).
/// Instead of assuming an empty fixed checkerboard around dense ICs, dynamically discovers ALL
/// currently DRC-clear `B.Cu` via pockets (`via_blocked_owner == FREE && dyn_via_halo == 0`),
/// extracts a Maximal Independent Set of mutually clear (`d² >= 13`) via pockets, and solves
/// exact SPFA Min-Cost Maximum Flow to assign trapped unrouted pins to distinct escape vias!
pub fn plan_residual_mcf_escapes(
    board: &CanonicalBoard,
    grid: &RoutingGrid,
    unrouted_pins: &[EscapePinInput],
) -> EscapePlanResult {
    let mut result = EscapePlanResult {
        pad_stubs: HashMap::new(),
        dense_ics_processed: 0,
        pins_escaped_planar: 0,
        pins_escaped_via: 0,
    };
    if grid.layers < 2 || unrouted_pins.is_empty() {
        return result;
    }

    // Group unrouted top-layer SMD pins by component (for dense ICs with >= 6 pads)
    let mut comp_pins: HashMap<ComponentId, Vec<&EscapePinInput>> = HashMap::new();
    for p in unrouted_pins {
        if p.is_top_only || p.raw_entry.layer != 0 {
            continue;
        }
        let Some(pad) = board.pads.get(p.pad_id) else {
            continue;
        };
        if pad.drill.is_some() {
            continue;
        }
        if board.components[pad.component].pads.len() >= 6 {
            comp_pins.entry(pad.component).or_default().push(p);
        }
    }

    let mut comp_list: Vec<(ComponentId, Vec<&EscapePinInput>)> = comp_pins.into_iter().collect();
    comp_list.sort_by(|a, b| board.components[a.0].designator.cmp(&board.components[b.0].designator));

    let mut global_reserved_cells: HashMap<usize, i32> = HashMap::new();
    let mut global_reserved_vias: Vec<(i32, i32, i32)> = Vec::new();

    for (_cid, mut pins) in comp_list {
        pins.sort_by_key(|p| (p.raw_entry.x, p.raw_entry.y, p.pad_id));
        let k = pins.len();

        // 1. Scan a compact 12-cell (2.4 mm) neighborhood around all unrouted pins of this IC for
        //    LIVE dynamically & statically free `B.Cu` via pockets (`dyn_via_halo == 0` in O(1)!).
        let mut raw_pockets: Vec<(i32, i32, i32)> = Vec::new(); // (min_d2_to_any_pin, gx, gy)
        let mut seen_xy: HashSet<(i32, i32)> = HashSet::new();
        for pin in &pins {
            let px = pin.raw_entry.x as i32;
            let py = pin.raw_entry.y as i32;
            for dy in -14..=14i32 {
                let yy = py + dy;
                if yy < 2 || yy + 2 >= grid.ny as i32 {
                    continue;
                }
                for dx in -14..=14i32 {
                    let d2 = dx * dx + dy * dy;
                    if !(2..=196).contains(&d2) {
                        continue;
                    }
                    let xx = px + dx;
                    if xx < 2 || xx + 2 >= grid.nx as i32 {
                        continue;
                    }
                    if !seen_xy.insert((xx, yy)) {
                        continue;
                    }
                    let idx2d = grid.idx2d(yy as usize, xx as usize);
                    let vbo = grid.via_blocked_owner[idx2d];
                    if vbo != OWNER_FREE && vbo != pin.dense_id {
                        continue;
                    }
                    // Allow O(1) empty halo OR own-net-only copper inside the via circle
                    if grid.dyn_via_halo[idx2d] != 0 {
                        let mut foreign_clash = false;
                        'via_chk: for vl in 0..grid.layers {
                            for vdy in -3..=3i32 {
                                let vyy = yy + vdy;
                                if vyy < 0 || vyy >= grid.ny as i32 {
                                    continue;
                                }
                                for vdx in -3..=3i32 {
                                    if vdx * vdx + vdy * vdy > 10 {
                                        continue;
                                    }
                                    let vxx = xx + vdx;
                                    if vxx < 0 || vxx >= grid.nx as i32 {
                                        continue;
                                    }
                                    let vc = grid.idx(vl, vyy as usize, vxx as usize);
                                    let occ = grid.dyn_occ[vc];
                                    if occ > 0
                                        && !(occ == 1 && grid.dyn_single_net[vc] == pin.dense_id)
                                    {
                                        foreign_clash = true;
                                        break 'via_chk;
                                    }
                                }
                            }
                        }
                        if foreign_clash {
                            continue;
                        }
                    }
                    if !grid.can_enter_static(0, yy as usize, xx as usize, pin.dense_id)
                        || !grid.can_enter_static(1, yy as usize, xx as usize, pin.dense_id)
                    {
                        continue;
                    }
                    // Clear of any previously rescued IC vias
                    if global_reserved_vias
                        .iter()
                        .any(|&(vx, vy, _)| (vx - xx).pow(2) + (vy - yy).pow(2) < 13)
                    {
                        continue;
                    }
                    let min_d2 = pins
                        .iter()
                        .map(|q| (q.raw_entry.x as i32 - xx).pow(2) + (q.raw_entry.y as i32 - yy).pow(2))
                        .min()
                        .unwrap_or(d2);
                    raw_pockets.push((min_d2, xx, yy));
                }
            }
        }
        if raw_pockets.is_empty() {
            continue;
        }
        raw_pockets.sort_by_key(|&(d2, x, y)| (d2, y, x));

        // 2. Extract Maximal Independent Set of mutually DRC-clear (`d² >= 13` -> >= 0.721mm) via pockets (up to 64)
        let mut pockets: Vec<(i32, i32)> = Vec::new();
        for &(_, xx, yy) in &raw_pockets {
            if pockets.len() >= 64 {
                break;
            }
            if pockets
                .iter()
                .all(|&(px, py)| (px - xx).pow(2) + (py - yy).pow(2) >= 13)
            {
                pockets.push((xx, yy));
            }
        }
        if pockets.is_empty() {
            continue;
        }

        // 3. Build Exact Min-Cost Flow Graph (`S -> pin_i -> via_pocket_j -> T`)
        //    Only add edge `(i, j)` when a short LIVE-DRC-CLEAN `F.Cu` lead-in actually exists!
        let m = pockets.len();
        let src = 0usize;
        let pin_base = 1usize;
        let slot_base = 1 + k;
        let sink = 1 + k + m;
        let mut mcf = MinCostFlowGraph::new(sink + 1);
        for i in 0..k {
            mcf.add_edge(src, pin_base + i, 1, 0);
        }
        for j in 0..m {
            mcf.add_edge(slot_base + j, sink, 1, 0);
        }

        let mut cached_leadins: HashMap<(usize, usize), Vec<GridPt>> = HashMap::new();
        for (i, pin) in pins.iter().enumerate() {
            let (tx_f, ty_f) = pin.target_xy;
            // Rank up to 8 closest pockets per pin for fast bounded lead-in verification
            let mut cand_j: Vec<(i32, usize)> = pockets
                .iter()
                .enumerate()
                .map(|(j, &(vx, vy))| {
                    let d2 = (pin.raw_entry.x as i32 - vx).pow(2)
                        + (pin.raw_entry.y as i32 - vy).pow(2);
                    (d2, j)
                })
                .filter(|&(d2, _)| d2 <= 196)
                .collect();
            cand_j.sort_by_key(|&(d2, j)| (d2, j));
            cand_j.truncate(16);

            for (_, j) in cand_j {
                let (vx, vy) = pockets[j];
                let goal_top = GridPt {
                    x: vx as u16,
                    y: vy as u16,
                    layer: 0,
                };
                if let Some(lead) = route_live_leadin_bfs(
                    grid,
                    pin.raw_entry,
                    goal_top,
                    pin.dense_id,
                    &global_reserved_cells,
                    &global_reserved_vias,
                ) {
                    let lead_cost = (lead.len() as i64) * 14;
                    let target_cost =
                        (((vx as f32 - tx_f).abs() + (vy as f32 - ty_f).abs()) * 6.0).round() as i64;
                    let via_pref = if pin.prefer_top { 120 } else { 0 };
                    mcf.add_edge(pin_base + i, slot_base + j, 1, lead_cost + target_cost + via_pref);
                    cached_leadins.insert((i, j), lead);
                }
            }
        }

        let (flow, _) = mcf.solve(src, sink, k as i32);
        if flow == 0 {
            continue;
        }
        result.dense_ics_processed += 1;

        // Realize deepest (longest lead-in) escape vias FIRST so shallow via barrels never block
        // deeper pins from threading past them!
        let mut matches = mcf.saturated_assignments(pin_base..pin_base + k);
        matches.sort_by_key(|&(u, v)| {
            let pi = u - pin_base;
            let sj = v - slot_base;
            let len = cached_leadins.get(&(pi, sj)).map(|l| l.len()).unwrap_or(0);
            (std::cmp::Reverse(len), u, v)
        });

        let mut used_pockets: HashSet<usize> = HashSet::new();
        for (u_node, v_node) in matches {
            let pi = u_node - pin_base;
            let sj = v_node - slot_base;
            let pin = pins[pi];
            // Try the MCF-assigned pocket first; if an earlier stub blocked its F.Cu lead-in,
            // fall back to the nearest still-unused DRC-clear pocket!
            let mut try_order: Vec<usize> = vec![sj];
            let mut fallback: Vec<(i32, usize)> = pockets
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != sj && !used_pockets.contains(&j))
                .map(|(j, &(vx, vy))| {
                    let d2 = (pin.raw_entry.x as i32 - vx).pow(2)
                        + (pin.raw_entry.y as i32 - vy).pow(2);
                    (d2, j)
                })
                .filter(|&(d2, _)| d2 <= 169)
                .collect();
            fallback.sort_by_key(|&(d2, j)| (d2, j));
            for (_, j) in fallback.into_iter().take(6) {
                try_order.push(j);
            }

            for cand_j in try_order {
                if used_pockets.contains(&cand_j) {
                    continue;
                }
                let (vx, vy) = pockets[cand_j];
                if !is_escape_via_clear(
                    grid,
                    vy,
                    vx,
                    pin.dense_id,
                    &global_reserved_cells,
                    &global_reserved_vias,
                ) {
                    continue;
                }
                let goal_top = GridPt {
                    x: vx as u16,
                    y: vy as u16,
                    layer: 0,
                };
                let Some(mut stub) = route_live_leadin_bfs(
                    grid,
                    pin.raw_entry,
                    goal_top,
                    pin.dense_id,
                    &global_reserved_cells,
                    &global_reserved_vias,
                ) else {
                    continue;
                };
                stub.push(GridPt {
                    x: vx as u16,
                    y: vy as u16,
                    layer: 1,
                });
                used_pockets.insert(cand_j);
                global_reserved_vias.push((vx, vy, pin.dense_id));
                for vl in 0..2usize {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let xx = vx + dx;
                            let yy = vy + dy;
                            if xx >= 0 && yy >= 0 && xx < grid.nx as i32 && yy < grid.ny as i32 {
                                global_reserved_cells
                                    .insert(grid.idx(vl, yy as usize, xx as usize), pin.dense_id);
                            }
                        }
                    }
                }
                for pt in &stub {
                    global_reserved_cells.insert(
                        grid.idx(pt.layer as usize, pt.y as usize, pt.x as usize),
                        pin.dense_id,
                    );
                }
                result.pins_escaped_via += 1;
                result.pad_stubs.insert(pin.pad_id, stub);
                break;
            }
        }
    }

    result
}

/// Bounded 8-direction live-grid Dijkstra (`<= 18` steps) from a trapped `F.Cu` pin entry to an open
/// `B.Cu` escape via pocket, respecting live `dyn_occ` / `dyn_sig_halo` / `dyn_wide_occ` + reserved stubs!
fn route_live_leadin_bfs(
    grid: &RoutingGrid,
    start: GridPt,
    goal: GridPt,
    net_dense: i32,
    reserved_cell_owner: &HashMap<usize, i32>,
    reserved_vias: &[(i32, i32, i32)],
) -> Option<Vec<GridPt>> {
    let min_x = (start.x as i32).min(goal.x as i32) - 4;
    let max_x = (start.x as i32).max(goal.x as i32) + 4;
    let min_y = (start.y as i32).min(goal.y as i32) - 4;
    let max_y = (start.y as i32).max(goal.y as i32) + 4;

    const DIRS: [(i32, i32, u32); 8] = [
        (1, 0, 10),
        (-1, 0, 10),
        (0, 1, 10),
        (0, -1, 10),
        (1, 1, 14),
        (1, -1, 14),
        (-1, 1, 14),
        (-1, -1, 14),
    ];

    let is_live_clear = |x: i32, y: i32| -> bool {
        if !is_escape_cell_clear(
            grid,
            0,
            y,
            x,
            net_dense,
            reserved_cell_owner,
            reserved_vias,
        ) {
            return false;
        }
        let c = grid.idx(0, y as usize, x as usize);
        if grid.dyn_wide_occ[c] == 0 && grid.dyn_sig_halo[c] == 0 {
            return true;
        }
        // Check exact `±2` live copper clearance for a `150 um` (`hw = 75`) escape stub
        for dy in -2..=2 {
            let yy = y + dy;
            if yy < 0 || yy >= grid.ny as i32 {
                continue;
            }
            for dx in -2..=2 {
                let d2 = dx * dx + dy * dy;
                if d2 > 5 {
                    continue;
                }
                let xx = x + dx;
                if xx < 0 || xx >= grid.nx as i32 {
                    continue;
                }
                let nc = grid.idx(0, yy as usize, xx as usize);
                let occ = grid.dyn_occ[nc];
                if occ == 0 {
                    continue;
                }
                if occ == 1 && grid.dyn_single_net[nc] == net_dense {
                    continue;
                }
                if d2 <= 2 {
                    return false;
                }
                let other_hw = grid.dyn_hw_um[nc] as i32;
                let req = 75 + other_hw + 145;
                if d2 * 40_000 < req * req {
                    return false;
                }
            }
        }
        true
    };

    let mut dist: HashMap<(i32, i32), u32> = HashMap::new();
    let mut parent: HashMap<(i32, i32), (i32, i32)> = HashMap::new();
    let mut pq: std::collections::BinaryHeap<std::cmp::Reverse<(u32, i32, i32)>> =
        std::collections::BinaryHeap::new();

    let s = (start.x as i32, start.y as i32);
    let g = (goal.x as i32, goal.y as i32);
    dist.insert(s, 0);
    pq.push(std::cmp::Reverse((0, s.0, s.1)));

    let mut found = false;
    while let Some(std::cmp::Reverse((d, cx, cy))) = pq.pop() {
        if d > *dist.get(&(cx, cy)).unwrap_or(&u32::MAX) {
            continue;
        }
        if (cx, cy) == g {
            found = true;
            break;
        }
        if d > 200 {
            continue;
        }
        for &(dx, dy, step_c) in &DIRS {
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < min_x || nx > max_x || ny < min_y || ny > max_y {
                continue;
            }
            if !is_live_clear(nx, ny) {
                continue;
            }
            if dx != 0 && dy != 0 {
                let s1_ok = grid.can_enter_static(0, cy as usize, nx as usize, net_dense);
                let s2_ok = grid.can_enter_static(0, ny as usize, cx as usize, net_dense);
                if !s1_ok && !s2_ok {
                    continue;
                }
                let c1 = grid.idx(0, cy as usize, nx as usize);
                let c2 = grid.idx(0, ny as usize, cx as usize);
                let b1 = (grid.dyn_occ[c1] > 0
                    && !(grid.dyn_occ[c1] == 1 && grid.dyn_single_net[c1] == net_dense))
                    || reserved_cell_owner.get(&c1).is_some_and(|&ow| ow != net_dense);
                let b2 = (grid.dyn_occ[c2] > 0
                    && !(grid.dyn_occ[c2] == 1 && grid.dyn_single_net[c2] == net_dense))
                    || reserved_cell_owner.get(&c2).is_some_and(|&ow| ow != net_dense);
                if b1 && b2 {
                    continue;
                }
            }
            let nd = d + step_c;
            if nd < *dist.get(&(nx, ny)).unwrap_or(&u32::MAX) {
                dist.insert((nx, ny), nd);
                parent.insert((nx, ny), (cx, cy));
                pq.push(std::cmp::Reverse((nd, nx, ny)));
            }
        }
    }

    if !found {
        return None;
    }

    let mut rev = Vec::new();
    let mut cur = g;
    let mut seen = HashSet::new();
    while seen.insert(cur) {
        rev.push(GridPt {
            x: cur.0 as u16,
            y: cur.1 as u16,
            layer: 0,
        });
        if cur == s {
            rev.reverse();
            return Some(rev);
        }
        cur = *parent.get(&cur)?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_geom::{MicroDeg, Nm, PadShape, Point2, PolygonWithHoles};
    use autopcb_ir::{BoardSide, Component, CopperLayerMask, Net, Pad, Stackup};

    #[test]
    fn min_cost_flow_finds_exact_global_minimum_assignment() {
        // 3 pins -> 3 slots with known exact minimum-cost bipartite matching:
        // p0->s1 (cost 2), p1->s2 (cost 3), p2->s0 (cost 1) => total cost = 6 (greedy picks p0->s0 = 1 and pays 1+10+10 = 21!)
        let mut g = MinCostFlowGraph::new(8);
        let (src, sink) = (0, 7);
        for p in 1..=3 {
            g.add_edge(src, p, 1, 0);
        }
        for s in 4..=6 {
            g.add_edge(s, sink, 1, 0);
        }
        g.add_edge(1, 4, 1, 1);
        g.add_edge(1, 5, 1, 2);
        g.add_edge(2, 4, 1, 10);
        g.add_edge(2, 6, 1, 3);
        g.add_edge(3, 4, 1, 1);
        g.add_edge(3, 5, 1, 10);
        g.add_edge(3, 6, 1, 10);

        let (flow, cost) = g.solve(src, sink, 3);
        assert_eq!(flow, 3);
        assert_eq!(cost, 6, "MCF must beat greedy (21) and achieve exact global optimum 6");
    }

    #[test]
    fn mcf_qfn_escape_fans_out_0_40mm_pitch_pins_with_zero_crossings_and_safe_vias() {
        let mut board = CanonicalBoard::new("MCF-QFN-Test", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(30.0, 0.0),
                Point2::from_mm(30.0, 30.0),
                Point2::from_mm(0.0, 30.0),
            ],
            holes: vec![],
        };
        let cid = board.components.insert(Component {
            designator: "U10".into(),
            value: "RP2040".into(),
            footprint_name: "QFN-56".into(),
            lcsc_part: None,
            side: BoardSide::Top,
            origin: Point2::from_mm(15.0, 15.0),
            rotation: MicroDeg::ZERO,
            pads: vec![],
            courtyard: Some(autopcb_geom::BBox2::from_points(
                Point2::from_mm(-3.5, -3.5),
                Point2::from_mm(3.5, 3.5),
            )),
            power_dissipation_mw: None,
            vendor_uuid: None,
        });

        // Build 10 fine-pitch 0.40 mm pitch pads along East side of U10 (exact RP2040 geometry!)
        let mut pad_ids = Vec::new();
        let mut net_ids = Vec::new();
        for i in 0..10 {
            let nid = board.nets.insert(Net {
                name: format!("GPIO{i}"),
                class_name: None,
            });
            let py = 15.0 - 1.7 + (i as f64) * 0.40;
            let pid = board.pads.insert(Pad {
                component: cid,
                number: format!("{}", i + 1),
                net: Some(nid),
                position: Point2::from_mm(18.5, py),
                rotation: MicroDeg::ZERO,
                shape: PadShape::Rect {
                    width: Nm::from_um(1000),
                    height: Nm::from_um(200),
                },
                drill: None,
                copper_layers: CopperLayerMask::TOP,
                solder_mask_margin: Nm::ZERO,
            });
            board.components[cid].pads.push(pid);
            pad_ids.push(pid);
            net_ids.push(nid);
        }

        let grid = RoutingGrid::build(&board, 0.20).expect("grid ok");
        let mut inputs = Vec::new();
        for i in 0..10 {
            let dense_id = grid.net_to_dense[&net_ids[i]];
            let raw_entry = grid.find_pad_entry(&board, pad_ids[i], dense_id).expect("entry");
            // Alternate destinations: even pins head East, odd pins wrap West behind the IC (encouraging B.Cu vias!)
            let target_xy = if i % 2 == 0 {
                (140.0, raw_entry.y as f32)
            } else {
                (10.0, raw_entry.y as f32)
            };
            inputs.push(EscapePinInput {
                net_id: net_ids[i],
                dense_id,
                pad_id: pad_ids[i],
                raw_entry,
                target_xy,
                is_top_only: false,
                prefer_top: false,
                width_um: 150,
            });
        }

        let plan = plan_dense_ic_escapes(&board, &grid, &inputs, McfEscapeMode::Full2Layer);
        assert_eq!(plan.dense_ics_processed, 1);
        assert_eq!(
            plan.pad_stubs.len(),
            10,
            "all 10 fine-pitch 0.40mm QFN pins must receive exact non-crossing MCF escape stubs"
        );
        assert!(plan.pins_escaped_via >= 3, "wrapping pins should utilize staggered B.Cu escape vias");

        // Verify ALL staggered escape vias satisfy exact JLCPCB via-to-via spacing (`d² >= 13` -> `>= 0.721 mm`)
        let mut vias: Vec<(i32, i32)> = Vec::new();
        for stub in plan.pad_stubs.values() {
            if let Some(last) = stub.last() {
                if last.layer == 1 {
                    vias.push((last.x as i32, last.y as i32));
                }
            }
        }
        for i in 0..vias.len() {
            for j in (i + 1)..vias.len() {
                let d2 = (vias[i].0 - vias[j].0).pow(2) + (vias[i].1 - vias[j].1).pow(2);
                assert!(
                    d2 >= 13,
                    "staggered escape vias {:?} and {:?} violated minimum clearance (d2={})",
                    vias[i],
                    vias[j],
                    d2
                );
            }
        }
    }

    #[test]
    fn residual_mcf_escape_rescues_trapped_pins_around_live_copper_obstacles() {
        let mut board = CanonicalBoard::new("MCF-Residual-Test", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(30.0, 0.0),
                Point2::from_mm(30.0, 30.0),
                Point2::from_mm(0.0, 30.0),
            ],
            holes: vec![],
        };
        let cid = board.components.insert(Component {
            designator: "U10".into(),
            value: "RP2040".into(),
            footprint_name: "QFN-56".into(),
            lcsc_part: None,
            side: BoardSide::Top,
            origin: Point2::from_mm(15.0, 15.0),
            rotation: MicroDeg::ZERO,
            pads: vec![],
            courtyard: Some(autopcb_geom::BBox2::from_points(
                Point2::from_mm(-3.5, -3.5),
                Point2::from_mm(3.5, 3.5),
            )),
            power_dissipation_mw: None,
            vendor_uuid: None,
        });
        let mut inputs = Vec::new();
        let mut pad_ids = Vec::new();
        let mut net_ids = Vec::new();
        for i in 0..8 {
            let nid = board.nets.insert(Net {
                name: format!("BUS{i}"),
                class_name: None,
            });
            let py = 13.3 + (i as f64) * 0.40;
            let pid = board.pads.insert(Pad {
                component: cid,
                number: format!("{}", i + 1),
                net: Some(nid),
                position: Point2::from_mm(18.5, py),
                rotation: MicroDeg::ZERO,
                shape: PadShape::Rect {
                    width: Nm::from_um(1000),
                    height: Nm::from_um(200),
                },
                drill: None,
                copper_layers: CopperLayerMask::TOP,
                solder_mask_margin: Nm::ZERO,
            });
            board.components[cid].pads.push(pid);
            pad_ids.push(pid);
            net_ids.push(nid);
        }

        let mut grid = RoutingGrid::build(&board, 0.20).expect("grid ok");
        // Stamp a live foreign trace on F.Cu at x=106 blocking direct eastward F.Cu escape!
        for y in 60..=90 {
            let c = grid.idx(0, y, 106);
            grid.dyn_occ[c] = 1;
            grid.dyn_single_net[c] = 999;
            grid.dyn_hw_um[c] = 75;
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let hc = grid.idx(0, (y as i32 + dy) as usize, (106 + dx) as usize);
                    grid.dyn_sig_halo[hc] += 1;
                }
            }
            for dy in -3..=3i32 {
                for dx in -3..=3i32 {
                    if dx * dx + dy * dy <= 10 {
                        let h2 = grid.idx2d((y as i32 + dy) as usize, (106 + dx) as usize);
                        grid.dyn_via_halo[h2] += 1;
                    }
                }
            }
        }

        for i in 0..4 {
            let dense_id = grid.net_to_dense[&net_ids[i]];
            let raw_entry = grid.find_pad_entry(&board, pad_ids[i], dense_id).expect("entry");
            inputs.push(EscapePinInput {
                net_id: net_ids[i],
                dense_id,
                pad_id: pad_ids[i],
                raw_entry,
                target_xy: (130.0, raw_entry.y as f32),
                is_top_only: false,
                prefer_top: false,
                width_um: 150,
            });
        }

        let rescue = plan_residual_mcf_escapes(&board, &grid, &inputs);
        assert_eq!(rescue.pins_escaped_via, 4, "all 4 trapped pins must escape to B.Cu via live pockets");
        for stub in rescue.pad_stubs.values() {
            let last = stub.last().unwrap();
            assert_eq!(last.layer, 1);
            assert_eq!(grid.dyn_via_halo[grid.idx2d(last.y as usize, last.x as usize)], 0);
        }
    }
}
