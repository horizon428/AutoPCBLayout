// GPU 64-Population Parallel Physics-Aware PCB Placement Engine
// Each thread updates one component `(pop_id, comp_id)` simultaneously across all 64 populations!
// Strictly uses 4 storage buffers (<= 8 guaranteed across Vulkan / DX12 / Metal).

struct PlaceParams {
    pop_count: u32,
    comp_count: u32,
    board_w: f32,
    board_h: f32,

    edge_margin: f32,
    gap_mm: f32,
    step_size: f32,
    overlap_weight: f32,

    wire_weight: f32,
    edge_weight: f32,
    damping: f32,
    _pad: u32,
}

// 32 bytes, std430 16-byte aligned
struct GpuCompState {
    x: f32,
    y: f32,
    hw: f32,
    hh: f32,

    vx: f32,
    vy: f32,
    // bit 0: side (0=Top, 1=Bottom); bit 1: fixed anchor; bits 2..4: edge_pref (1=Top, 2=Bottom, 3=AnyEdge)
    flags: u32,
    _pad: u32,
}

// 16 bytes, std430 aligned
struct GpuPlaceEdge {
    other_comp: u32,
    weight: f32,
    min_dist: f32,
    is_repel: u32,
}

@group(0) @binding(0) var<uniform> params: PlaceParams;
@group(0) @binding(1) var<storage, read> states_in: array<GpuCompState>;
@group(0) @binding(2) var<storage, read_write> states_out: array<GpuCompState>;
@group(0) @binding(3) var<storage, read> edge_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> edges: array<GpuPlaceEdge>;

@compute @workgroup_size(64)
fn place_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.pop_count * params.comp_count;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let pop = idx / params.comp_count;
    let ci = idx - pop * params.comp_count;
    let base = pop * params.comp_count;

    var st = states_in[idx];
    // Fixed anchors (e.g., corner mounting holes) stay locked.
    if ((st.flags & 2u) != 0u) {
        states_out[idx] = st;
        return;
    }

    let my_side = st.flags & 1u;
    let my_both = (st.flags & 32u) != 0u;
    var fx = 0.0;
    var fy = 0.0;

    // 1. Net attraction & EMC/Thermal repulsion forces via CSR adjacency list
    let e_start = edge_offsets[ci];
    let e_end = edge_offsets[ci + 1u];
    for (var e = e_start; e < e_end; e = e + 1u) {
        let edge = edges[e];
        let other = states_in[base + edge.other_comp];
        let dx = other.x - st.x;
        let dy = other.y - st.y;
        let d2 = dx * dx + dy * dy + 0.04;
        let dist = sqrt(d2);

        if (edge.is_repel == 0u) {
            // Smooth Huber-like wirelength pull (linear at long range, quadratic near target)
            let pull = params.wire_weight * edge.weight / max(dist, 2.0);
            fx = fx + dx * pull;
            fy = fy + dy * pull;
        } else {
            // EMC/Thermal repulsion when closer than min_dist
            if (dist < edge.min_dist) {
                let push = edge.weight * (edge.min_dist - dist) / max(dist, 0.5);
                fx = fx - dx * push;
                fy = fy - dy * push;
            }
        }
    }

    // 2. Pairwise same-side courtyard overlap repulsion (exact AABB penetration push)
    let half_gap = 0.5 * params.gap_mm;
    for (var cj = 0u; cj < params.comp_count; cj = cj + 1u) {
        if (cj == ci) {
            continue;
        }
        let other = states_in[base + cj];
        let other_both = (other.flags & 32u) != 0u;
        if (!my_both && !other_both && (other.flags & 1u) != my_side) {
            continue;
        }
        let dx = st.x - other.x;
        let dy = st.y - other.y;
        let req_x = st.hw + other.hw + params.gap_mm;
        let req_y = st.hh + other.hh + params.gap_mm;
        let ox = req_x - abs(dx);
        let oy = req_y - abs(dy);

        if (ox > 0.0 && oy > 0.0) {
            // Push along minimum-penetration axis with tiny deterministic tie-break
            if (ox < oy) {
                var sgn = 1.0;
                if (dx < 0.0 || (dx == 0.0 && ci < cj)) { sgn = -1.0; }
                fx = fx + sgn * ox * params.overlap_weight;
            } else {
                var sgn = 1.0;
                if (dy < 0.0 || (dy == 0.0 && ci < cj)) { sgn = -1.0; }
                fy = fy + sgn * oy * params.overlap_weight;
            }
        } else if (ox > -half_gap && oy > -half_gap) {
            // Gentle breathing force when nearly touching
            let d = sqrt(dx * dx + dy * dy + 0.05);
            fx = fx + (dx / d) * 0.05 * params.overlap_weight;
            fy = fy + (dy / d) * 0.05 * params.overlap_weight;
        }
    }

    // 3. Edge preference attraction (RF antenna -> Top edge; USB/Connectors -> Bottom/Nearest edge)
    let edge_pref = (st.flags >> 2u) & 7u;
    let min_x = params.edge_margin + st.hw;
    let max_x = max(min_x, params.board_w - params.edge_margin - st.hw);
    let min_y = params.edge_margin + st.hh;
    let max_y = max(min_y, params.board_h - params.edge_margin - st.hh);

    if (edge_pref == 1u) {
        // Pull flush to Top edge (RF Antenna)
        fy = fy + (max_y - st.y) * params.edge_weight * 2.5;
    } else if (edge_pref == 2u) {
        // Pull flush to Bottom edge (USB-C opposite antenna)
        fy = fy + (min_y - st.y) * params.edge_weight * 2.0;
    } else if (edge_pref == 3u) {
        // Pull to nearest perimeter edge (general external connectors)
        let d_left = st.x - min_x;
        let d_right = max_x - st.x;
        let d_bot = st.y - min_y;
        let d_top = max_y - st.y;
        let dm = min(min(d_left, d_right), min(d_bot, d_top));
        if (dm == d_left) { fx = fx - d_left * params.edge_weight; }
        else if (dm == d_right) { fx = fx + d_right * params.edge_weight; }
        else if (dm == d_bot) { fy = fy - d_bot * params.edge_weight; }
        else { fy = fy + d_top * params.edge_weight; }
    }

    // Clamp max force to keep annealed integration rock-stable
    let f_mag = sqrt(fx * fx + fy * fy);
    let max_f = 15.0;
    if (f_mag > max_f) {
        let sc = max_f / f_mag;
        fx = fx * sc;
        fy = fy * sc;
    }

    // Momentum velocity update + strict board boundary projection
    st.vx = st.vx * params.damping + fx * params.step_size;
    st.vy = st.vy * params.damping + fy * params.step_size;
    let v_mag = sqrt(st.vx * st.vx + st.vy * st.vy);
    let max_step = 4.0;
    if (v_mag > max_step) {
        let sc = max_step / v_mag;
        st.vx = st.vx * sc;
        st.vy = st.vy * sc;
    }

    st.x = clamp(st.x + st.vx, min_x, max_x);
    st.y = clamp(st.y + st.vy, min_y, max_y);

    states_out[idx] = st;
}
