// Pass 4a & 4b: Unary DRC Rules + Broad/Narrow-Phase Spatial Hash Pairwise DRC
// Arithmetic matches `autopcb-backend-cpu/src/drc.rs` expression-for-expression for 100% parity.

const PRIM_SEGMENT: u32 = 0u;
const PRIM_CIRCLE_PAD: u32 = 1u;
const PRIM_RECT_PAD: u32 = 2u;
const PRIM_VIA: u32 = 3u;
const PRIM_DRILL_HOLE: u32 = 4u;
const PRIM_RF_KEEPOUT: u32 = 5u;

const RULE_COPPER_CLEARANCE: u32 = 0u;
const RULE_MIN_TRACE_WIDTH: u32 = 1u;
const RULE_MIN_VIA_DRILL: u32 = 2u;
const RULE_MIN_VIA_ANNULAR_RING: u32 = 3u;
const RULE_HOLE_TO_COPPER: u32 = 4u;
const RULE_EDGE_CLEARANCE: u32 = 5u;
const RULE_RF_KEEPOUT: u32 = 6u;

struct DrcParams {
    min_clearance_du: i32,
    min_trace_width_du: i32,
    min_via_drill_du: i32,
    min_via_annular_du: i32,

    min_hole_to_copper_du: i32,
    min_edge_clearance_du: i32,
    grid_cell_du: i32,
    prim_count: u32,

    grid_nx: u32,
    grid_ny: u32,
    outline_seg_count: u32,
    max_violations: u32,

    grid_origin_x_du: i32,
    grid_origin_y_du: i32,
    _pad0: u32,
    _pad1: u32,
}

struct GpuPrimitive {
    p0_x: i32,
    p0_y: i32,
    p1_x: i32,
    p1_y: i32,

    half_width: i32,
    extra_param: i32,
    layer_mask: u32,
    net_id: u32,

    kind_flags: u32,
    entity_index: u32,
    rot_cos_q15: i32,
    rot_sin_q15: i32,
}

struct GpuOutlineSeg {
    p0_x: i32,
    p0_y: i32,
    p1_x: i32,
    p1_y: i32,
}

struct GpuDrcViolation {
    rule_kind: u32,
    prim_a: u32,
    prim_b: u32,
    layer_mask: u32,

    actual_du: i32,
    required_du: i32,
    loc_x_du: i32,
    loc_y_du: i32,
}

@group(0) @binding(0) var<uniform> params: DrcParams;
@group(0) @binding(1) var<storage, read> prims: array<GpuPrimitive>;
@group(0) @binding(2) var<storage, read> outline_segs: array<GpuOutlineSeg>;
@group(0) @binding(3) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> grid_entries: array<u32>;
@group(0) @binding(5) var<storage, read_write> violation_count: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> violations: array<GpuDrcViolation>;

fn is_copper(kind: u32) -> bool {
    return kind == PRIM_SEGMENT || kind == PRIM_CIRCLE_PAD || kind == PRIM_RECT_PAD || kind == PRIM_VIA;
}

fn floor_div(a: i32, b: i32) -> i32 {
    var q = a / b;
    let r = a - q * b;
    if (r < 0) {
        q = q - 1;
    }
    return q;
}

fn round_to_i32(v: f32) -> i32 {
    return i32(floor(v + 0.5));
}

fn prim_bbox_du(p: GpuPrimitive) -> vec4<i32> {
    let kind = p.kind_flags & 255u;
    if (kind == PRIM_SEGMENT) {
        let r = p.half_width;
        return vec4<i32>(
            min(p.p0_x, p.p1_x) - r,
            min(p.p0_y, p.p1_y) - r,
            max(p.p0_x, p.p1_x) + r,
            max(p.p0_y, p.p1_y) + r
        );
    }
    if (kind == PRIM_RECT_PAD || kind == PRIM_RF_KEEPOUT) {
        let c = f32(abs(p.rot_cos_q15));
        let s = f32(abs(p.rot_sin_q15));
        let hw = f32(p.half_width);
        let hh = f32(p.extra_param);
        let ex = i32(ceil((hw * c + hh * s) / 32767.0));
        let ey = i32(ceil((hw * s + hh * c) / 32767.0));
        return vec4<i32>(p.p0_x - ex, p.p0_y - ey, p.p0_x + ex, p.p0_y + ey);
    }
    let r = p.half_width;
    return vec4<i32>(p.p0_x - r, p.p0_y - r, p.p0_x + r, p.p0_y + r);
}

fn prim_cell_bounds(p: GpuPrimitive) -> vec4<u32> {
    let inflate = max(params.min_clearance_du, params.min_hole_to_copper_du);
    let b = prim_bbox_du(p);
    let max_gx = i32(params.grid_nx) - 1;
    let max_gy = i32(params.grid_ny) - 1;
    let gx0 = clamp(floor_div(b.x - inflate - params.grid_origin_x_du, params.grid_cell_du), 0, max_gx);
    let gy0 = clamp(floor_div(b.y - inflate - params.grid_origin_y_du, params.grid_cell_du), 0, max_gy);
    let gx1 = clamp(floor_div(b.z + inflate - params.grid_origin_x_du, params.grid_cell_du), 0, max_gx);
    let gy1 = clamp(floor_div(b.w + inflate - params.grid_origin_y_du, params.grid_cell_du), 0, max_gy);
    return vec4<u32>(u32(gx0), u32(gy0), u32(gx1), u32(gy1));
}

fn prim_center_du(p: GpuPrimitive) -> vec2<i32> {
    if ((p.kind_flags & 255u) == PRIM_SEGMENT) {
        return vec2<i32>((p.p0_x + p.p1_x) / 2, (p.p0_y + p.p1_y) / 2);
    }
    return vec2<i32>(p.p0_x, p.p0_y);
}

fn push_violation(
    rule_kind: u32,
    prim_a: u32,
    prim_b: u32,
    layer_mask: u32,
    actual_du: i32,
    required_du: i32,
    loc: vec2<i32>,
) {
    let slot = atomicAdd(&violation_count[0], 1u);
    if (slot < params.max_violations) {
        violations[slot] = GpuDrcViolation(
            rule_kind,
            prim_a,
            prim_b,
            layer_mask,
            actual_du,
            required_du,
            loc.x,
            loc.y
        );
    }
}

fn dist_point_seg(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let apx = px - ax;
    let apy = py - ay;
    let ab_len2 = abx * abx + aby * aby;
    var t = 0.0;
    if (ab_len2 > 1e-6) {
        t = clamp((apx * abx + apy * aby) / ab_len2, 0.0, 1.0);
    }
    let dx = apx - t * abx;
    let dy = apy - t * aby;
    return sqrt(dx * dx + dy * dy);
}

fn orient_f32(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

fn on_seg_f32(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
    return px >= min(ax, bx) - 1e-3
        && px <= max(ax, bx) + 1e-3
        && py >= min(ay, by) - 1e-3
        && py <= max(ay, by) + 1e-3;
}

fn segs_intersect(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, dx: f32, dy: f32) -> bool {
    let o1 = orient_f32(ax, ay, bx, by, cx, cy);
    let o2 = orient_f32(ax, ay, bx, by, dx, dy);
    let o3 = orient_f32(cx, cy, dx, dy, ax, ay);
    let o4 = orient_f32(cx, cy, dx, dy, bx, by);

    if (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
        && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)))
    {
        return true;
    }
    if (abs(o1) < 1e-3 && on_seg_f32(cx, cy, ax, ay, bx, by)) { return true; }
    if (abs(o2) < 1e-3 && on_seg_f32(dx, dy, ax, ay, bx, by)) { return true; }
    if (abs(o3) < 1e-3 && on_seg_f32(ax, ay, cx, cy, dx, dy)) { return true; }
    if (abs(o4) < 1e-3 && on_seg_f32(bx, by, cx, cy, dx, dy)) { return true; }
    return false;
}

fn dist_seg_seg(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, dx: f32, dy: f32) -> f32 {
    if (segs_intersect(ax, ay, bx, by, cx, cy, dx, dy)) {
        return 0.0;
    }
    let d1 = dist_point_seg(ax, ay, cx, cy, dx, dy);
    let d2 = dist_point_seg(bx, by, cx, cy, dx, dy);
    let d3 = dist_point_seg(cx, cy, ax, ay, bx, by);
    let d4 = dist_point_seg(dx, dy, ax, ay, bx, by);
    return min(min(d1, d2), min(d3, d4));
}

fn point_to_obb_dist(px: f32, py: f32, obb: GpuPrimitive) -> f32 {
    let dx = px - f32(obb.p0_x);
    let dy = py - f32(obb.p0_y);
    let c = f32(obb.rot_cos_q15) / 32767.0;
    let s = f32(obb.rot_sin_q15) / 32767.0;
    let lx = dx * c + dy * s;
    let ly = -dx * s + dy * c;
    let qx = max(abs(lx) - f32(obb.half_width), 0.0);
    let qy = max(abs(ly) - f32(obb.extra_param), 0.0);
    return sqrt(qx * qx + qy * qy);
}

fn obb_corner(obb: GpuPrimitive, idx: u32) -> vec2<f32> {
    let hw = f32(obb.half_width);
    let hh = f32(obb.extra_param);
    var lx = -hw;
    var ly = -hh;
    if (idx == 1u) { lx = hw; ly = -hh; }
    else if (idx == 2u) { lx = hw; ly = hh; }
    else if (idx == 3u) { lx = -hw; ly = hh; }
    let c = f32(obb.rot_cos_q15) / 32767.0;
    let s = f32(obb.rot_sin_q15) / 32767.0;
    return vec2<f32>(
        f32(obb.p0_x) + lx * c - ly * s,
        f32(obb.p0_y) + lx * s + ly * c
    );
}

fn seg_to_obb_dist(ax: f32, ay: f32, bx: f32, by: f32, obb: GpuPrimitive) -> f32 {
    if (point_to_obb_dist(ax, ay, obb) == 0.0 || point_to_obb_dist(bx, by, obb) == 0.0) {
        return 0.0;
    }
    var best = 1e30;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let c0 = obb_corner(obb, i);
        let c1 = obb_corner(obb, (i + 1u) & 3u);
        best = min(best, dist_seg_seg(ax, ay, bx, by, c0.x, c0.y, c1.x, c1.y));
    }
    return best;
}

fn obb_to_obb_dist(a: GpuPrimitive, b: GpuPrimitive) -> f32 {
    for (var i = 0u; i < 4u; i = i + 1u) {
        let pa = obb_corner(a, i);
        if (point_to_obb_dist(pa.x, pa.y, b) == 0.0) { return 0.0; }
        let pb = obb_corner(b, i);
        if (point_to_obb_dist(pb.x, pb.y, a) == 0.0) { return 0.0; }
    }
    var best = 1e30;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let a0 = obb_corner(a, i);
        let a1 = obb_corner(a, (i + 1u) & 3u);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let b0 = obb_corner(b, j);
            let b1 = obb_corner(b, (j + 1u) & 3u);
            best = min(best, dist_seg_seg(a0.x, a0.y, a1.x, a1.y, b0.x, b0.y, b1.x, b1.y));
        }
    }
    return best;
}

fn primitive_pair_clearance_du(a: GpuPrimitive, b: GpuPrimitive) -> f32 {
    let ka = a.kind_flags & 255u;
    let kb = b.kind_flags & 255u;
    let a_box = ka == PRIM_RECT_PAD || ka == PRIM_RF_KEEPOUT;
    let b_box = kb == PRIM_RECT_PAD || kb == PRIM_RF_KEEPOUT;

    if (a_box && b_box) {
        return obb_to_obb_dist(a, b);
    }
    if (a_box) {
        if (kb == PRIM_SEGMENT) {
            return seg_to_obb_dist(f32(b.p0_x), f32(b.p0_y), f32(b.p1_x), f32(b.p1_y), a) - f32(b.half_width);
        }
        return point_to_obb_dist(f32(b.p0_x), f32(b.p0_y), a) - f32(b.half_width);
    }
    if (b_box) {
        if (ka == PRIM_SEGMENT) {
            return seg_to_obb_dist(f32(a.p0_x), f32(a.p0_y), f32(a.p1_x), f32(a.p1_y), b) - f32(a.half_width);
        }
        return point_to_obb_dist(f32(a.p0_x), f32(a.p0_y), b) - f32(a.half_width);
    }

    var center_d = 0.0;
    if (ka == PRIM_SEGMENT && kb == PRIM_SEGMENT) {
        center_d = dist_seg_seg(
            f32(a.p0_x), f32(a.p0_y), f32(a.p1_x), f32(a.p1_y),
            f32(b.p0_x), f32(b.p0_y), f32(b.p1_x), f32(b.p1_y)
        );
    } else if (ka == PRIM_SEGMENT) {
        center_d = dist_point_seg(
            f32(b.p0_x), f32(b.p0_y),
            f32(a.p0_x), f32(a.p0_y), f32(a.p1_x), f32(a.p1_y)
        );
    } else if (kb == PRIM_SEGMENT) {
        center_d = dist_point_seg(
            f32(a.p0_x), f32(a.p0_y),
            f32(b.p0_x), f32(b.p0_y), f32(b.p1_x), f32(b.p1_y)
        );
    } else {
        let dx = f32(a.p0_x) - f32(b.p0_x);
        let dy = f32(a.p0_y) - f32(b.p0_y);
        center_d = sqrt(dx * dx + dy * dy);
    }
    return center_d - f32(a.half_width) - f32(b.half_width);
}

fn prim_to_outline_dist(p: GpuPrimitive, s: GpuOutlineSeg) -> f32 {
    let kind = p.kind_flags & 255u;
    let sx0 = f32(s.p0_x);
    let sy0 = f32(s.p0_y);
    let sx1 = f32(s.p1_x);
    let sy1 = f32(s.p1_y);
    if (kind == PRIM_SEGMENT) {
        return dist_seg_seg(f32(p.p0_x), f32(p.p0_y), f32(p.p1_x), f32(p.p1_y), sx0, sy0, sx1, sy1) - f32(p.half_width);
    }
    if (kind == PRIM_CIRCLE_PAD || kind == PRIM_VIA) {
        return dist_point_seg(f32(p.p0_x), f32(p.p0_y), sx0, sy0, sx1, sy1) - f32(p.half_width);
    }
    if (kind == PRIM_RECT_PAD) {
        return seg_to_obb_dist(sx0, sy0, sx1, sy1, p);
    }
    return 1e30;
}

// Pass 4a: Unary rules (min trace width, via drill/annular ring, board edge clearance).
@compute @workgroup_size(64)
fn drc_unary(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.prim_count) {
        return;
    }
    let p = prims[i];
    let kind = p.kind_flags & 255u;
    let center = prim_center_du(p);

    if (kind == PRIM_SEGMENT) {
        if (p.extra_param < params.min_trace_width_du) {
            push_violation(RULE_MIN_TRACE_WIDTH, i, 0xFFFFFFFFu, p.layer_mask, p.extra_param, params.min_trace_width_du, center);
        }
    } else if (kind == PRIM_VIA) {
        let drill_diam = p.extra_param * 2;
        if (drill_diam < params.min_via_drill_du) {
            push_violation(RULE_MIN_VIA_DRILL, i, 0xFFFFFFFFu, p.layer_mask, drill_diam, params.min_via_drill_du, center);
        }
        let annular = p.half_width - p.extra_param;
        if (annular < params.min_via_annular_du) {
            push_violation(RULE_MIN_VIA_ANNULAR_RING, i, 0xFFFFFFFFu, p.layer_mask, annular, params.min_via_annular_du, center);
        }
    }

    if (is_copper(kind) && params.outline_seg_count > 0u) {
        var best = 1e30;
        for (var k = 0u; k < params.outline_seg_count; k = k + 1u) {
            best = min(best, prim_to_outline_dist(p, outline_segs[k]));
        }
        let actual = round_to_i32(best);
        if (actual < params.min_edge_clearance_du) {
            push_violation(RULE_EDGE_CLEARANCE, i, 0xFFFFFFFFu, p.layer_mask, actual, params.min_edge_clearance_du, center);
        }
    }
}

// Pass 4b: Pairwise spatial-hash DRC with exact min-overlap-cell deduplication.
@compute @workgroup_size(64)
fn drc_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.prim_count) {
        return;
    }
    let a = prims[i];
    let ca = prim_cell_bounds(a);
    let ka = a.kind_flags & 255u;
    let a_cu = is_copper(ka);
    let center_a = prim_center_du(a);

    for (var gy = ca.y; gy <= ca.w; gy = gy + 1u) {
        let row = gy * params.grid_nx;
        for (var gx = ca.x; gx <= ca.z; gx = gx + 1u) {
            let cell = row + gx;
            let start = cell_offsets[cell];
            let end = cell_offsets[cell + 1u];
            for (var k = start; k < end; k = k + 1u) {
                let j = grid_entries[k];
                if (j <= i) {
                    continue;
                }
                let b = prims[j];
                let cb = prim_cell_bounds(b);
                let min_ox = max(ca.x, cb.x);
                let min_oy = max(ca.y, cb.y);
                if (gx != min_ox || gy != min_oy) {
                    continue;
                }
                let shared_layers = a.layer_mask & b.layer_mask;
                if (shared_layers == 0u) {
                    continue;
                }

                let kb = b.kind_flags & 255u;
                let b_cu = is_copper(kb);
                let center_b = prim_center_du(b);
                let mid = vec2<i32>((center_a.x + center_b.x) / 2, (center_a.y + center_b.y) / 2);

                if ((ka == PRIM_RF_KEEPOUT && b_cu) || (kb == PRIM_RF_KEEPOUT && a_cu)) {
                    let actual = round_to_i32(primitive_pair_clearance_du(a, b));
                    if (actual <= 0) {
                        push_violation(RULE_RF_KEEPOUT, i, j, shared_layers, actual, 0, mid);
                    }
                    continue;
                }

                if (a.net_id != 0u && a.net_id == b.net_id) {
                    continue;
                }

                if ((ka == PRIM_DRILL_HOLE && b_cu) || (kb == PRIM_DRILL_HOLE && a_cu)) {
                    let other_k = select(ka, kb, ka == PRIM_DRILL_HOLE);
                    let other_is_pad = other_k == PRIM_CIRCLE_PAD || other_k == PRIM_RECT_PAD;
                    if (other_is_pad && a.entity_index == b.entity_index) {
                        continue;
                    }
                    let actual = round_to_i32(primitive_pair_clearance_du(a, b));
                    if (actual < params.min_hole_to_copper_du) {
                        push_violation(RULE_HOLE_TO_COPPER, i, j, shared_layers, actual, params.min_hole_to_copper_du, mid);
                    }
                    continue;
                }

                if (a_cu && b_cu) {
                    let actual = round_to_i32(primitive_pair_clearance_du(a, b));
                    if (actual < params.min_clearance_du) {
                        push_violation(RULE_COPPER_CLEARANCE, i, j, shared_layers, actual, params.min_clearance_du, mid);
                    }
                }
            }
        }
    }
}
