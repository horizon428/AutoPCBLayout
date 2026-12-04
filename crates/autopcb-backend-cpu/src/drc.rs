use autopcb_compute::{
    GpuDrcParams, GpuDrcViolation, GpuOutlineSeg, GpuPrimitive, PackedBoardData, PRIM_CIRCLE_PAD,
    PRIM_DRILL_HOLE, PRIM_RECT_PAD, PRIM_RF_KEEPOUT, PRIM_SEGMENT, PRIM_VIA, RULE_COPPER_CLEARANCE,
    RULE_EDGE_CLEARANCE, RULE_HOLE_TO_COPPER, RULE_MIN_TRACE_WIDTH, RULE_MIN_VIA_ANNULAR_RING,
    RULE_MIN_VIA_DRILL, RULE_RF_KEEPOUT,
};
use autopcb_ir::FabProfile;
use rayon::prelude::*;

/// Builds canonical DRC grid & rule parameters shared identically by CPU and GPU backends.
pub fn build_drc_params(data: &PackedBoardData, profile: &FabProfile) -> GpuDrcParams {
    let min_clearance_du = profile.min_clearance.to_tenth_um_i32().unwrap_or(1_270);
    let min_trace_width_du = profile.min_trace_width.to_tenth_um_i32().unwrap_or(1_270);
    let min_via_drill_du = profile.min_via_drill.to_tenth_um_i32().unwrap_or(3_000);
    let min_via_annular_du = profile.min_via_annular_ring.to_tenth_um_i32().unwrap_or(1_300);
    let min_hole_to_copper_du = profile.min_hole_to_copper.to_tenth_um_i32().unwrap_or(2_540);
    let min_edge_clearance_du = profile.min_edge_clearance.to_tenth_um_i32().unwrap_or(3_000);

    // 2.0 mm grid cell (20_000 du) gives crisp spatial hash granularity with low cell count.
    let grid_cell_du: i32 = 20_000;
    let margin_du = min_clearance_du.max(min_hole_to_copper_du) + 5_000;

    let mut min_x = 0i32;
    let mut min_y = 0i32;
    let mut max_x = data.board_bbox.width().to_tenth_um_i32().unwrap_or(100_000).max(grid_cell_du);
    let mut max_y = data.board_bbox.height().to_tenth_um_i32().unwrap_or(100_000).max(grid_cell_du);

    for p in &data.primitives {
        let (bx0, by0, bx1, by1) = p.local_bbox_du();
        min_x = min_x.min(bx0);
        min_y = min_y.min(by0);
        max_x = max_x.max(bx1);
        max_y = max_y.max(by1);
    }

    let grid_origin_x_du = min_x - margin_du;
    let grid_origin_y_du = min_y - margin_du;
    let span_x = (max_x + margin_du - grid_origin_x_du).max(grid_cell_du);
    let span_y = (max_y + margin_du - grid_origin_y_du).max(grid_cell_du);

    // Keep total cells <= 65_536 so 2-level WGSL Blelloch scan (256 * 256) covers any board size.
    let mut cell_du = grid_cell_du;
    let (grid_nx, grid_ny) = loop {
        let nx = ((span_x + cell_du - 1) / cell_du).max(1) as u32;
        let ny = ((span_y + cell_du - 1) / cell_du).max(1) as u32;
        if (nx as u64) * (ny as u64) <= 65_536 {
            break (nx, ny);
        }
        cell_du *= 2;
    };

    GpuDrcParams {
        min_clearance_du,
        min_trace_width_du,
        min_via_drill_du,
        min_via_annular_du,
        min_hole_to_copper_du,
        min_edge_clearance_du,
        grid_cell_du: cell_du,
        prim_count: data.primitives.len() as u32,
        grid_nx,
        grid_ny,
        outline_seg_count: data.outline_segments.len() as u32,
        max_violations: 65_536,
        grid_origin_x_du,
        grid_origin_y_du,
        _pad0: 0,
        _pad1: 0,
    }
}

#[inline]
fn is_copper(kind: u32) -> bool {
    matches!(kind, PRIM_SEGMENT | PRIM_CIRCLE_PAD | PRIM_RECT_PAD | PRIM_VIA)
}

#[inline]
fn cell_bounds(p: &GpuPrimitive, inflate_du: i32, params: &GpuDrcParams) -> (u32, u32, u32, u32) {
    let (x0, y0, x1, y1) = p.local_bbox_du();
    let gx0 = ((x0 - inflate_du - params.grid_origin_x_du).div_euclid(params.grid_cell_du))
        .clamp(0, params.grid_nx as i32 - 1) as u32;
    let gy0 = ((y0 - inflate_du - params.grid_origin_y_du).div_euclid(params.grid_cell_du))
        .clamp(0, params.grid_ny as i32 - 1) as u32;
    let gx1 = ((x1 + inflate_du - params.grid_origin_x_du).div_euclid(params.grid_cell_du))
        .clamp(0, params.grid_nx as i32 - 1) as u32;
    let gy1 = ((y1 + inflate_du - params.grid_origin_y_du).div_euclid(params.grid_cell_du))
        .clamp(0, params.grid_ny as i32 - 1) as u32;
    (gx0, gy0, gx1, gy1)
}

#[inline]
fn round_to_i32(v: f32) -> i32 {
    (v + 0.5).floor() as i32
}

/// Exact narrow-phase geometry matching WGSL `drc.wgsl` arithmetic expression-for-expression.
#[inline]
fn dist_point_seg(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let apx = px - ax;
    let apy = py - ay;
    let ab_len2 = abx * abx + aby * aby;
    let t = if ab_len2 > 1e-6 {
        ((apx * abx + apy * aby) / ab_len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = apx - t * abx;
    let dy = apy - t * aby;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn orient_f32(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

#[inline]
fn on_seg_f32(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
    px >= ax.min(bx) - 1e-3
        && px <= ax.max(bx) + 1e-3
        && py >= ay.min(by) - 1e-3
        && py <= ay.max(by) + 1e-3
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn segs_intersect(
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    cx: f32,
    cy: f32,
    dx: f32,
    dy: f32,
) -> bool {
    let o1 = orient_f32(ax, ay, bx, by, cx, cy);
    let o2 = orient_f32(ax, ay, bx, by, dx, dy);
    let o3 = orient_f32(cx, cy, dx, dy, ax, ay);
    let o4 = orient_f32(cx, cy, dx, dy, bx, by);

    if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
        && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
    {
        return true;
    }
    if o1.abs() < 1e-3 && on_seg_f32(cx, cy, ax, ay, bx, by) {
        return true;
    }
    if o2.abs() < 1e-3 && on_seg_f32(dx, dy, ax, ay, bx, by) {
        return true;
    }
    if o3.abs() < 1e-3 && on_seg_f32(ax, ay, cx, cy, dx, dy) {
        return true;
    }
    if o4.abs() < 1e-3 && on_seg_f32(bx, by, cx, cy, dx, dy) {
        return true;
    }
    false
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dist_seg_seg(
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    cx: f32,
    cy: f32,
    dx: f32,
    dy: f32,
) -> f32 {
    if segs_intersect(ax, ay, bx, by, cx, cy, dx, dy) {
        return 0.0;
    }
    let d1 = dist_point_seg(ax, ay, cx, cy, dx, dy);
    let d2 = dist_point_seg(bx, by, cx, cy, dx, dy);
    let d3 = dist_point_seg(cx, cy, ax, ay, bx, by);
    let d4 = dist_point_seg(dx, dy, ax, ay, bx, by);
    d1.min(d2).min(d3).min(d4)
}

#[inline]
fn point_to_obb_dist(px: f32, py: f32, obb: &GpuPrimitive) -> f32 {
    let dx = px - obb.p0_x as f32;
    let dy = py - obb.p0_y as f32;
    let c = obb.rot_cos_q15 as f32 / 32_767.0;
    let s = obb.rot_sin_q15 as f32 / 32_767.0;
    let lx = dx * c + dy * s;
    let ly = -dx * s + dy * c;
    let qx = (lx.abs() - obb.half_width as f32).max(0.0);
    let qy = (ly.abs() - obb.extra_param as f32).max(0.0);
    (qx * qx + qy * qy).sqrt()
}

#[inline]
fn obb_corners(obb: &GpuPrimitive) -> [(f32, f32); 4] {
    let cx = obb.p0_x as f32;
    let cy = obb.p0_y as f32;
    let hw = obb.half_width as f32;
    let hh = obb.extra_param as f32;
    let c = obb.rot_cos_q15 as f32 / 32_767.0;
    let s = obb.rot_sin_q15 as f32 / 32_767.0;
    let locals = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)];
    let mut out = [(0.0f32, 0.0f32); 4];
    for i in 0..4 {
        let (lx, ly) = locals[i];
        out[i] = (cx + lx * c - ly * s, cy + lx * s + ly * c);
    }
    out
}

#[inline]
fn seg_to_obb_dist(ax: f32, ay: f32, bx: f32, by: f32, obb: &GpuPrimitive) -> f32 {
    if point_to_obb_dist(ax, ay, obb) == 0.0 || point_to_obb_dist(bx, by, obb) == 0.0 {
        return 0.0;
    }
    let corners = obb_corners(obb);
    let mut best = f32::MAX;
    for i in 0..4 {
        let (c0x, c0y) = corners[i];
        let (c1x, c1y) = corners[(i + 1) & 3];
        best = best.min(dist_seg_seg(ax, ay, bx, by, c0x, c0y, c1x, c1y));
    }
    best
}

#[inline]
fn obb_to_obb_dist(a: &GpuPrimitive, b: &GpuPrimitive) -> f32 {
    let ca = obb_corners(a);
    let cb = obb_corners(b);
    for &(px, py) in &ca {
        if point_to_obb_dist(px, py, b) == 0.0 {
            return 0.0;
        }
    }
    for &(px, py) in &cb {
        if point_to_obb_dist(px, py, a) == 0.0 {
            return 0.0;
        }
    }
    let mut best = f32::MAX;
    for i in 0..4 {
        let (a0x, a0y) = ca[i];
        let (a1x, a1y) = ca[(i + 1) & 3];
        for j in 0..4 {
            let (b0x, b0y) = cb[j];
            let (b1x, b1y) = cb[(j + 1) & 3];
            best = best.min(dist_seg_seg(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y));
        }
    }
    best
}

/// Computes signed edge-to-edge clearance between two primitives in `0.1 um` (`du`).
pub fn primitive_pair_clearance_du(a: &GpuPrimitive, b: &GpuPrimitive) -> f32 {
    let ka = a.kind();
    let kb = b.kind();
    let a_is_box = matches!(ka, PRIM_RECT_PAD | PRIM_RF_KEEPOUT);
    let b_is_box = matches!(kb, PRIM_RECT_PAD | PRIM_RF_KEEPOUT);

    if a_is_box && b_is_box {
        obb_to_obb_dist(a, b)
    } else if a_is_box {
        if kb == PRIM_SEGMENT {
            seg_to_obb_dist(b.p0_x as f32, b.p0_y as f32, b.p1_x as f32, b.p1_y as f32, a)
                - b.half_width as f32
        } else {
            point_to_obb_dist(b.p0_x as f32, b.p0_y as f32, a) - b.half_width as f32
        }
    } else if b_is_box {
        if ka == PRIM_SEGMENT {
            seg_to_obb_dist(a.p0_x as f32, a.p0_y as f32, a.p1_x as f32, a.p1_y as f32, b)
                - a.half_width as f32
        } else {
            point_to_obb_dist(a.p0_x as f32, a.p0_y as f32, b) - a.half_width as f32
        }
    } else {
        // Segment/Circle vs Segment/Circle (circles have p0 == p1).
        let center_d = if ka == PRIM_SEGMENT && kb == PRIM_SEGMENT {
            dist_seg_seg(
                a.p0_x as f32,
                a.p0_y as f32,
                a.p1_x as f32,
                a.p1_y as f32,
                b.p0_x as f32,
                b.p0_y as f32,
                b.p1_x as f32,
                b.p1_y as f32,
            )
        } else if ka == PRIM_SEGMENT {
            dist_point_seg(
                b.p0_x as f32,
                b.p0_y as f32,
                a.p0_x as f32,
                a.p0_y as f32,
                a.p1_x as f32,
                a.p1_y as f32,
            )
        } else if kb == PRIM_SEGMENT {
            dist_point_seg(
                a.p0_x as f32,
                a.p0_y as f32,
                b.p0_x as f32,
                b.p0_y as f32,
                b.p1_x as f32,
                b.p1_y as f32,
            )
        } else {
            let dx = a.p0_x as f32 - b.p0_x as f32;
            let dy = a.p0_y as f32 - b.p0_y as f32;
            (dx * dx + dy * dy).sqrt()
        };
        center_d - a.half_width as f32 - b.half_width as f32
    }
}

fn prim_to_outline_dist_du(p: &GpuPrimitive, seg: &GpuOutlineSeg) -> f32 {
    let sx0 = seg.p0_x as f32;
    let sy0 = seg.p0_y as f32;
    let sx1 = seg.p1_x as f32;
    let sy1 = seg.p1_y as f32;
    match p.kind() {
        PRIM_SEGMENT => {
            dist_seg_seg(p.p0_x as f32, p.p0_y as f32, p.p1_x as f32, p.p1_y as f32, sx0, sy0, sx1, sy1)
                - p.half_width as f32
        }
        PRIM_CIRCLE_PAD | PRIM_VIA => {
            dist_point_seg(p.p0_x as f32, p.p0_y as f32, sx0, sy0, sx1, sy1) - p.half_width as f32
        }
        PRIM_RECT_PAD => seg_to_obb_dist(sx0, sy0, sx1, sy1, p),
        _ => f32::MAX,
    }
}

#[inline]
fn prim_center_du(p: &GpuPrimitive) -> (i32, i32) {
    if p.kind() == PRIM_SEGMENT {
        ((p.p0_x + p.p1_x) / 2, (p.p0_y + p.p1_y) / 2)
    } else {
        (p.p0_x, p.p0_y)
    }
}

/// Runs full parallel CPU-SIMD spatial-hash DRC, matching WGSL `drc.wgsl` 100% identically.
pub fn run_cpu_drc(data: &PackedBoardData, profile: &FabProfile) -> Vec<GpuDrcViolation> {
    let params = build_drc_params(data, profile);
    let prims = &data.primitives;
    if prims.is_empty() {
        return Vec::new();
    }

    let inflate = params.min_clearance_du.max(params.min_hole_to_copper_du);
    let num_cells = (params.grid_nx as usize) * (params.grid_ny as usize);

    // Pass 1 & 2: Build compact uniform grid cell index (identical to GPU Pass 1-3).
    let mut cell_counts = vec![0u32; num_cells];
    let prim_cells: Vec<(u32, u32, u32, u32)> = prims
        .iter()
        .map(|p| cell_bounds(p, inflate, &params))
        .collect();

    for &(gx0, gy0, gx1, gy1) in &prim_cells {
        for gy in gy0..=gy1 {
            let row = (gy * params.grid_nx) as usize;
            for gx in gx0..=gx1 {
                cell_counts[row + gx as usize] += 1;
            }
        }
    }

    let mut cell_offsets = vec![0u32; num_cells + 1];
    let mut acc = 0u32;
    for i in 0..num_cells {
        cell_offsets[i] = acc;
        acc += cell_counts[i];
    }
    cell_offsets[num_cells] = acc;

    let mut cursors = cell_offsets[..num_cells].to_vec();
    let mut grid_entries = vec![0u32; acc as usize];
    for (pidx, &(gx0, gy0, gx1, gy1)) in prim_cells.iter().enumerate() {
        for gy in gy0..=gy1 {
            let row = (gy * params.grid_nx) as usize;
            for gx in gx0..=gx1 {
                let c = row + gx as usize;
                let pos = cursors[c] as usize;
                grid_entries[pos] = pidx as u32;
                cursors[c] += 1;
            }
        }
    }

    // Pass 4a: Unary rules (trace width, via drill/annular, board edge clearance).
    let unary_violations: Vec<GpuDrcViolation> = (0..prims.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let p = &prims[i];
            let mut local = Vec::new();
            let (cx, cy) = prim_center_du(p);

            match p.kind() {
                PRIM_SEGMENT => {
                    if p.extra_param < params.min_trace_width_du {
                        local.push(GpuDrcViolation {
                            rule_kind: RULE_MIN_TRACE_WIDTH,
                            prim_a: i as u32,
                            prim_b: u32::MAX,
                            layer_mask: p.layer_mask,
                            actual_du: p.extra_param,
                            required_du: params.min_trace_width_du,
                            loc_x_du: cx,
                            loc_y_du: cy,
                        });
                    }
                }
                PRIM_VIA => {
                    let drill_diam = p.extra_param * 2;
                    if drill_diam < params.min_via_drill_du {
                        local.push(GpuDrcViolation {
                            rule_kind: RULE_MIN_VIA_DRILL,
                            prim_a: i as u32,
                            prim_b: u32::MAX,
                            layer_mask: p.layer_mask,
                            actual_du: drill_diam,
                            required_du: params.min_via_drill_du,
                            loc_x_du: cx,
                            loc_y_du: cy,
                        });
                    }
                    let annular = p.half_width - p.extra_param;
                    if annular < params.min_via_annular_du {
                        local.push(GpuDrcViolation {
                            rule_kind: RULE_MIN_VIA_ANNULAR_RING,
                            prim_a: i as u32,
                            prim_b: u32::MAX,
                            layer_mask: p.layer_mask,
                            actual_du: annular,
                            required_du: params.min_via_annular_du,
                            loc_x_du: cx,
                            loc_y_du: cy,
                        });
                    }
                }
                _ => {}
            }

            if is_copper(p.kind()) && !data.outline_segments.is_empty() {
                let mut best = f32::MAX;
                for seg in &data.outline_segments {
                    best = best.min(prim_to_outline_dist_du(p, seg));
                }
                let actual = round_to_i32(best);
                if actual < params.min_edge_clearance_du {
                    local.push(GpuDrcViolation {
                        rule_kind: RULE_EDGE_CLEARANCE,
                        prim_a: i as u32,
                        prim_b: u32::MAX,
                        layer_mask: p.layer_mask,
                        actual_du: actual,
                        required_du: params.min_edge_clearance_du,
                        loc_x_du: cx,
                        loc_y_du: cy,
                    });
                }
            }
            local
        })
        .collect();

    // Pass 4b: Pairwise rules via spatial hash + exact min_overlap_cell deduplication.
    let pair_violations: Vec<GpuDrcViolation> = (0..prims.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let a = &prims[i];
            let (ax0, ay0, ax1, ay1) = prim_cells[i];
            let mut local = Vec::new();

            for gy in ay0..=ay1 {
                let row = (gy * params.grid_nx) as usize;
                for gx in ax0..=ax1 {
                    let cell = row + gx as usize;
                    let start = cell_offsets[cell] as usize;
                    let end = cell_offsets[cell + 1] as usize;
                    for &jb in &grid_entries[start..end] {
                        let j = jb as usize;
                        if j <= i {
                            continue;
                        }
                        let (bx0, by0, _, _) = prim_cells[j];
                        let min_ox = ax0.max(bx0);
                        let min_oy = ay0.max(by0);
                        if gx != min_ox || gy != min_oy {
                            continue;
                        }
                        let b = &prims[j];
                        let shared_layers = a.layer_mask & b.layer_mask;
                        if shared_layers == 0 {
                            continue;
                        }

                        if let Some(v) = check_primitive_pair(i as u32, a, j as u32, b, shared_layers, &params) {
                            local.push(v);
                        }
                    }
                }
            }
            local
        })
        .collect();

    let mut all = unary_violations;
    all.extend(pair_violations);
    all
}

fn check_primitive_pair(
    ia: u32,
    a: &GpuPrimitive,
    ib: u32,
    b: &GpuPrimitive,
    shared_layers: u32,
    params: &GpuDrcParams,
) -> Option<GpuDrcViolation> {
    let ka = a.kind();
    let kb = b.kind();
    let a_cu = is_copper(ka);
    let b_cu = is_copper(kb);

    // Rule 6: RF Antenna keepout violation
    if (ka == PRIM_RF_KEEPOUT && b_cu) || (kb == PRIM_RF_KEEPOUT && a_cu) {
        let d = primitive_pair_clearance_du(a, b);
        let actual = round_to_i32(d);
        if actual <= 0 {
            let (ax, ay) = prim_center_du(a);
            let (bx, by) = prim_center_du(b);
            return Some(GpuDrcViolation {
                rule_kind: RULE_RF_KEEPOUT,
                prim_a: ia,
                prim_b: ib,
                layer_mask: shared_layers,
                actual_du: actual,
                required_du: 0,
                loc_x_du: (ax + bx) / 2,
                loc_y_du: (ay + by) / 2,
            });
        }
        return None;
    }

    // Same non-zero net never triggers electrical clearance violations.
    let same_net = a.net_id != 0 && a.net_id == b.net_id;
    if same_net {
        return None;
    }

    // Rule 4: Hole-to-Copper clearance (skip a pad's own drill hole when unconnected!)
    if (ka == PRIM_DRILL_HOLE && b_cu) || (kb == PRIM_DRILL_HOLE && a_cu) {
        let other_is_pad = matches!(if ka == PRIM_DRILL_HOLE { kb } else { ka }, PRIM_CIRCLE_PAD | PRIM_RECT_PAD);
        if other_is_pad && a.entity_index == b.entity_index {
            return None;
        }
        let d = primitive_pair_clearance_du(a, b);
        let actual = round_to_i32(d);
        if actual < params.min_hole_to_copper_du {
            let (ax, ay) = prim_center_du(a);
            let (bx, by) = prim_center_du(b);
            return Some(GpuDrcViolation {
                rule_kind: RULE_HOLE_TO_COPPER,
                prim_a: ia,
                prim_b: ib,
                layer_mask: shared_layers,
                actual_du: actual,
                required_du: params.min_hole_to_copper_du,
                loc_x_du: (ax + bx) / 2,
                loc_y_du: (ay + by) / 2,
            });
        }
        return None;
    }

    // Rule 0: Copper-to-Copper clearance
    if a_cu && b_cu {
        let d = primitive_pair_clearance_du(a, b);
        let actual = round_to_i32(d);
        if actual < params.min_clearance_du {
            let (ax, ay) = prim_center_du(a);
            let (bx, by) = prim_center_du(b);
            return Some(GpuDrcViolation {
                rule_kind: RULE_COPPER_CLEARANCE,
                prim_a: ia,
                prim_b: ib,
                layer_mask: shared_layers,
                actual_du: actual,
                required_du: params.min_clearance_du,
                loc_x_du: (ax + bx) / 2,
                loc_y_du: (ay + by) / 2,
            });
        }
    }

    None
}
