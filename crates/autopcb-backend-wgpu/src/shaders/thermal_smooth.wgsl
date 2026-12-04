// GPU 2.5D Thermal Geometric Multigrid V-Cycle Kernels:
// 1) rbgs_smooth       — Red-Black Gauss-Seidel smoother (6 storage buffers)
// 2) restrict_residual — Exact FVM 2x2 residual summation to coarse grid (7 storage buffers, atomic-free!)
// 3) prolongate_add    — Piecewise-constant FVM error prolongation (2 storage buffers)
// 4) zero_field        — Clears coarse error vector on GPU before descending V-cycle

struct SmoothParams {
    nx: u32,
    ny: u32,
    layers: u32,
    parity: u32,
}

@group(0) @binding(0) var<uniform> s_params: SmoothParams;
@group(0) @binding(1) var<storage, read> s_kx: array<f32>;
@group(0) @binding(2) var<storage, read> s_ky: array<f32>;
@group(0) @binding(3) var<storage, read> s_kz: array<f32>;
@group(0) @binding(4) var<storage, read> s_g_extra: array<f32>;
@group(0) @binding(5) var<storage, read> s_rhs: array<f32>;
@group(0) @binding(6) var<storage, read_write> s_x: array<f32>;

@compute @workgroup_size(64)
fn rbgs_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = s_params.nx;
    let ny = s_params.ny;
    let layers = s_params.layers;
    let plane = nx * ny;
    let total = plane * layers;
    let i = gid.x;
    if (i >= total) {
        return;
    }

    let l = i / plane;
    let rem = i - l * plane;
    let y = rem / nx;
    let x = rem - y * nx;

    if (((x + y + l) & 1u) != s_params.parity) {
        return;
    }

    var diag = s_g_extra[i];
    var sum = s_rhs[i];

    if (x + 1u < nx) {
        let k = s_kx[i];
        diag = diag + k;
        sum = sum + k * s_x[i + 1u];
    }
    if (x > 0u) {
        let k = s_kx[i - 1u];
        diag = diag + k;
        sum = sum + k * s_x[i - 1u];
    }
    if (y + 1u < ny) {
        let k = s_ky[i];
        diag = diag + k;
        sum = sum + k * s_x[i + nx];
    }
    if (y > 0u) {
        let k = s_ky[i - nx];
        diag = diag + k;
        sum = sum + k * s_x[i - nx];
    }
    if (l + 1u < layers) {
        let k = s_kz[i];
        diag = diag + k;
        sum = sum + k * s_x[i + plane];
    }
    if (l > 0u) {
        let k = s_kz[i - plane];
        diag = diag + k;
        sum = sum + k * s_x[i - plane];
    }

    if (diag > 1e-20) {
        s_x[i] = sum / diag;
    }
}
