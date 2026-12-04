// Pass 1..3: GPU Uniform Grid Spatial Hash Builder (Count -> 2-Level Blelloch Scan -> Scatter)
// Strictly uses 6 storage buffers (<= 8 guaranteed minimum across Vulkan / DX12 / Metal).

const PRIM_SEGMENT: u32 = 0u;
const PRIM_CIRCLE_PAD: u32 = 1u;
const PRIM_RECT_PAD: u32 = 2u;
const PRIM_VIA: u32 = 3u;
const PRIM_DRILL_HOLE: u32 = 4u;
const PRIM_RF_KEEPOUT: u32 = 5u;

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

@group(0) @binding(0) var<uniform> params: DrcParams;
@group(0) @binding(1) var<storage, read> prims: array<GpuPrimitive>;
@group(0) @binding(2) var<storage, read_write> cell_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cell_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> cell_cursors: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(6) var<storage, read_write> grid_entries: array<u32>;

fn floor_div(a: i32, b: i32) -> i32 {
    var q = a / b;
    let r = a - q * b;
    if (r < 0) {
        q = q - 1;
    }
    return q;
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

// Pass 1: Count primitives landing in each grid cell.
@compute @workgroup_size(64)
fn count_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.prim_count) {
        return;
    }
    let cb = prim_cell_bounds(prims[i]);
    for (var gy = cb.y; gy <= cb.w; gy = gy + 1u) {
        let row = gy * params.grid_nx;
        for (var gx = cb.x; gx <= cb.z; gx = gx + 1u) {
            atomicAdd(&cell_counts[row + gx], 1u);
        }
    }
}

var<workgroup> scan_buf: array<u32, 256>;

// Pass 2a: Exclusive prefix scan inside each 256-cell workgroup.
@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let num_cells = params.grid_nx * params.grid_ny;
    let gid = wid.x * 256u + tid;
    var val = 0u;
    if (gid < num_cells) {
        val = atomicLoad(&cell_counts[gid]);
    }
    scan_buf[tid] = val;
    workgroupBarrier();

    for (var offset = 1u; offset < 256u; offset = offset * 2u) {
        var add_val = 0u;
        if (tid >= offset) {
            add_val = scan_buf[tid - offset];
        }
        workgroupBarrier();
        scan_buf[tid] = scan_buf[tid] + add_val;
        workgroupBarrier();
    }

    if (gid < num_cells) {
        cell_offsets[gid] = scan_buf[tid] - val;
    }
    if (tid == 255u) {
        block_sums[wid.x] = scan_buf[255u];
    }
}

// Pass 2b: Exclusive prefix scan over up to 256 block sums (covers up to 65,536 grid cells).
@compute @workgroup_size(256)
fn scan_block_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let num_cells = params.grid_nx * params.grid_ny;
    let num_blocks = (num_cells + 255u) / 256u;
    var val = 0u;
    if (tid < num_blocks) {
        val = block_sums[tid];
    }
    scan_buf[tid] = val;
    workgroupBarrier();

    for (var offset = 1u; offset < 256u; offset = offset * 2u) {
        var add_val = 0u;
        if (tid >= offset) {
            add_val = scan_buf[tid - offset];
        }
        workgroupBarrier();
        scan_buf[tid] = scan_buf[tid] + add_val;
        workgroupBarrier();
    }

    if (tid < num_blocks) {
        block_sums[tid] = scan_buf[tid] - val;
    }
    if (tid == 255u) {
        cell_offsets[num_cells] = scan_buf[255u];
    }
}

// Pass 2c: Add scanned block offsets and initialize atomic scatter cursors.
@compute @workgroup_size(256)
fn add_block_offsets(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let num_cells = params.grid_nx * params.grid_ny;
    let gid = wid.x * 256u + lid.x;
    if (gid >= num_cells) {
        return;
    }
    let off = cell_offsets[gid] + block_sums[wid.x];
    cell_offsets[gid] = off;
    atomicStore(&cell_cursors[gid], off);
}

// Pass 3: Scatter primitive indices into flat grid_entries array.
@compute @workgroup_size(64)
fn scatter_entries(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.prim_count) {
        return;
    }
    let cb = prim_cell_bounds(prims[i]);
    for (var gy = cb.y; gy <= cb.w; gy = gy + 1u) {
        let row = gy * params.grid_nx;
        for (var gx = cb.x; gx <= cb.z; gx = gx + 1u) {
            let pos = atomicAdd(&cell_cursors[row + gx], 1u);
            grid_entries[pos] = i;
        }
    }
}
