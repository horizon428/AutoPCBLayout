// Exact FVM 2x2 residual calculation & summation restriction (1 thread per COARSE cell -> zero atomics!)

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
@group(0) @binding(1) var<storage, read> f_kx: array<f32>;
@group(0) @binding(2) var<storage, read> f_ky: array<f32>;
@group(0) @binding(3) var<storage, read> f_kz: array<f32>;
@group(0) @binding(4) var<storage, read> f_g_extra: array<f32>;
@group(0) @binding(5) var<storage, read> f_rhs: array<f32>;
@group(0) @binding(6) var<storage, read> f_x: array<f32>;
@group(0) @binding(7) var<storage, read_write> c_rhs: array<f32>;

fn fine_residual(x: u32, y: u32, l: u32) -> f32 {
    let nx = t_params.fine_nx;
    let ny = t_params.fine_ny;
    let layers = t_params.layers;
    let plane = nx * ny;
    let i = (l * ny + y) * nx + x;
    let xi = f_x[i];

    var ax = f_g_extra[i] * xi;
    if (x + 1u < nx) {
        ax = ax + f_kx[i] * (xi - f_x[i + 1u]);
    }
    if (x > 0u) {
        ax = ax + f_kx[i - 1u] * (xi - f_x[i - 1u]);
    }
    if (y + 1u < ny) {
        ax = ax + f_ky[i] * (xi - f_x[i + nx]);
    }
    if (y > 0u) {
        ax = ax + f_ky[i - nx] * (xi - f_x[i - nx]);
    }
    if (l + 1u < layers) {
        ax = ax + f_kz[i] * (xi - f_x[i + plane]);
    }
    if (l > 0u) {
        ax = ax + f_kz[i - plane] * (xi - f_x[i - plane]);
    }
    return f_rhs[i] - ax;
}

@compute @workgroup_size(64)
fn restrict_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cnx = t_params.coarse_nx;
    let cny = t_params.coarse_ny;
    let layers = t_params.layers;
    let cplane = cnx * cny;
    let ci = gid.x;
    if (ci >= cplane * layers) {
        return;
    }

    let l = ci / cplane;
    let rem = ci - l * cplane;
    let cy = rem / cnx;
    let cx = rem - cy * cnx;

    let fx0 = cx * 2u;
    let fy0 = cy * 2u;
    var sum = fine_residual(fx0, fy0, l);
    if (fx0 + 1u < t_params.fine_nx) {
        sum = sum + fine_residual(fx0 + 1u, fy0, l);
    }
    if (fy0 + 1u < t_params.fine_ny) {
        sum = sum + fine_residual(fx0, fy0 + 1u, l);
    }
    if (fx0 + 1u < t_params.fine_nx && fy0 + 1u < t_params.fine_ny) {
        sum = sum + fine_residual(fx0 + 1u, fy0 + 1u, l);
    }
    c_rhs[ci] = sum;
}
