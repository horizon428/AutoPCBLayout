// Piecewise-constant FVM error prolongation (x_fine += x_coarse) & zero-fill pass.

struct TransferParams {
    fine_nx: u32,
    fine_ny: u32,
    coarse_nx: u32,
    coarse_ny: u32,
    layers: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> t_params: TransferParams;
@group(0) @binding(1) var<storage, read> c_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_x: array<f32>;

@compute @workgroup_size(64)
fn prolongate_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = t_params.fine_nx;
    let ny = t_params.fine_ny;
    let plane = nx * ny;
    let i = gid.x;
    if (i >= plane * t_params.layers) {
        return;
    }

    let l = i / plane;
    let rem = i - l * plane;
    let y = rem / nx;
    let x = rem - y * nx;

    let ci = (l * t_params.coarse_ny + (y / 2u)) * t_params.coarse_nx + (x / 2u);
    f_x[i] = f_x[i] + c_x[ci];
}

@compute @workgroup_size(64)
fn zero_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = t_params.fine_nx * t_params.fine_ny * t_params.layers;
    if (gid.x < total) {
        f_x[gid.x] = 0.0;
    }
}
