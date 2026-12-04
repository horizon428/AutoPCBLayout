use autopcb_compute::{
    ComputeError, ExcitationKind, GpuPrimitive, GridField2D, PackedBoardData, PRIM_CIRCLE_PAD,
    PRIM_RECT_PAD, PRIM_SEGMENT, PRIM_VIA, ThermalIrDropConfig, ThermalIrDropResult,
};
use autopcb_geom::{point_in_polygon_with_holes, Nm, Point2};
use rayon::prelude::*;

/// Shared 2.5D finite-volume mesh built from `PackedBoardData` and `ThermalIrDropConfig`.
/// Reused directly by both CPU reference and `wgpu` GPU solvers for 100% identical discretization.
#[derive(Clone, Debug)]
pub struct ThermalMesh {
    pub origin: Point2,
    pub step_nm: i64,
    pub step_m: f32,
    pub nx: usize,
    pub ny: usize,
    pub layers: usize,
    pub cu_thick_m: Vec<f32>,
    pub diel_thick_m: Vec<f32>,
    pub fr4_eff_thick_m: Vec<f32>,
    pub cu_sigma_20c: f32,
    pub cu_k: f32,
    pub fr4_k: f32,

    /// Per-cell copper coverage fraction in `[0.0, 1.0]`, length = `layers * nx * ny`.
    pub cu_frac: Vec<f32>,
    /// Per-cell electrical net index (`0` = bare FR-4, `1..=N` = dense net).
    pub cell_net: Vec<u32>,
    /// Vertical via electrical conductance at 20C between layer `l` and `l+1` (S).
    /// Length = `(layers - 1) * nx * ny`.
    pub via_g_20c: Vec<f32>,
    /// Vertical via thermal conductance between layer `l` and `l+1` (W/K).
    pub via_k: Vec<f32>,

    /// Per-cell Dirichlet flag (`1` = fixed voltage boundary, `0` = free).
    pub dirichlet_mask: Vec<u8>,
    /// Shifted Dirichlet voltage `V - V_ref` (normally `0.0` for single-rail source).
    pub dirichlet_u: Vec<f32>,
    /// Reference voltage subtracted for `f32` numerical precision.
    pub v_ref: f32,
    /// Active net being solved in electrical domain (`0` if no excitations).
    pub active_elec_net: u32,
    /// Per-cell injected current `I_inj` (A; negative = current leaving into load).
    pub current_inj: Vec<f32>,
    /// Per-cell component power dissipation `P_comp` (W).
    pub comp_power_w: Vec<f32>,
}

impl ThermalMesh {
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.layers * self.nx * self.ny
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, l: usize) -> usize {
        (l * self.ny + y) * self.nx + x
    }

    #[inline]
    pub fn z_idx(&self, x: usize, y: usize, l: usize) -> usize {
        (l * self.ny + y) * self.nx + x
    }
}

#[inline]
fn prim_sdf_du(px: f32, py: f32, p: &GpuPrimitive) -> f32 {
    match p.kind() {
        PRIM_SEGMENT => {
            let ax = p.p0_x as f32;
            let ay = p.p0_y as f32;
            let bx = p.p1_x as f32;
            let by = p.p1_y as f32;
            let abx = bx - ax;
            let aby = by - ay;
            let apx = px - ax;
            let apy = py - ay;
            let len2 = abx * abx + aby * aby;
            let t = if len2 > 1e-6 {
                ((apx * abx + apy * aby) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dx = apx - t * abx;
            let dy = apy - t * aby;
            (dx * dx + dy * dy).sqrt() - p.half_width as f32
        }
        PRIM_CIRCLE_PAD | PRIM_VIA => {
            let dx = px - p.p0_x as f32;
            let dy = py - p.p0_y as f32;
            (dx * dx + dy * dy).sqrt() - p.half_width as f32
        }
        PRIM_RECT_PAD => {
            let dx = px - p.p0_x as f32;
            let dy = py - p.p0_y as f32;
            let c = p.rot_cos_q15 as f32 / 32_767.0;
            let s = p.rot_sin_q15 as f32 / 32_767.0;
            let lx = dx * c + dy * s;
            let ly = -dx * s + dy * c;
            let qx = lx.abs() - p.half_width as f32;
            let qy = ly.abs() - p.extra_param as f32;
            let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
            let inside = qx.max(qy).min(0.0);
            out + inside
        }
        _ => f32::MAX,
    }
}

/// Rasterizes copper tracks, pads, vias, filled zones, excitations, and heat sources into `ThermalMesh`.
pub fn build_thermal_mesh(
    data: &PackedBoardData,
    config: &ThermalIrDropConfig,
) -> Result<ThermalMesh, ComputeError> {
    let step_nm = config.grid_step_nm.max(25_000); // >= 25 um
    let step_du = (step_nm as f32) / 100.0; // in 0.1 um units
    let step_m = (step_nm as f32) * 1e-9;

    let bw = data.board_bbox.width().0.max(step_nm);
    let bh = data.board_bbox.height().0.max(step_nm);
    let nx = ((bw + step_nm - 1) / step_nm).max(2) as usize;
    let ny = ((bh + step_nm - 1) / step_nm).max(2) as usize;
    let layers = data.copper_layer_count.max(1) as usize;

    let cu_thick_m = if data.copper_thickness_m.len() >= layers {
        data.copper_thickness_m[..layers].to_vec()
    } else {
        vec![35e-6; layers]
    };
    let diel_thick_m = if layers > 1 {
        if data.dielectric_thickness_m.len() >= layers - 1 {
            data.dielectric_thickness_m[..layers - 1].to_vec()
        } else {
            vec![1.53e-3 / ((layers - 1) as f32); layers - 1]
        }
    } else {
        Vec::new()
    };

    // Allocate half of each adjacent dielectric core/prepreg to each copper layer for in-plane FR-4 conduction.
    let mut fr4_eff_thick_m = vec![0.0f32; layers];
    for (l, &d_m) in diel_thick_m.iter().enumerate() {
        fr4_eff_thick_m[l] += 0.5 * d_m;
        fr4_eff_thick_m[l + 1] += 0.5 * d_m;
    }
    if layers == 1 {
        fr4_eff_thick_m[0] = 1.6e-3;
    }

    let n_total = layers * nx * ny;
    let n_z = layers.saturating_sub(1) * nx * ny;

    let mut cu_frac = vec![0.0f32; n_total];
    let mut cell_net = vec![0u32; n_total];
    let mut via_g_20c = vec![0.0f32; n_z];
    let mut via_k = vec![0.0f32; n_z];

    // 1. Rasterize filled copper zones first (lower priority than explicit tracks/pads of same net).
    for zone in &data.filled_zones {
        let l = zone.layer as usize;
        if l >= layers {
            continue;
        }
        let Some(zb) = zone.polygon.bbox() else { continue };
        let gx0 = ((zb.min.x.0 - data.origin.x.0).div_euclid(step_nm)).clamp(0, nx as i64 - 1) as usize;
        let gx1 = ((zb.max.x.0 - data.origin.x.0).div_euclid(step_nm)).clamp(0, nx as i64 - 1) as usize;
        let gy0 = ((zb.min.y.0 - data.origin.y.0).div_euclid(step_nm)).clamp(0, ny as i64 - 1) as usize;
        let gy1 = ((zb.max.y.0 - data.origin.y.0).div_euclid(step_nm)).clamp(0, ny as i64 - 1) as usize;

        for y in gy0..=gy1 {
            let py = Nm(data.origin.y.0 + (y as i64) * step_nm + step_nm / 2);
            for x in gx0..=gx1 {
                let px = Nm(data.origin.x.0 + (x as i64) * step_nm + step_nm / 2);
                if point_in_polygon_with_holes(Point2::new(px, py), &zone.polygon) {
                    let idx = (l * ny + y) * nx + x;
                    cu_frac[idx] = 1.0;
                    cell_net[idx] = zone.net_id;
                }
            }
        }
    }

    // 2. Rasterize tracks, pads, and vias with anti-aliased sub-cell coverage for exact track width.
    for p in &data.primitives {
        let kind = p.kind();
        if !matches!(kind, PRIM_SEGMENT | PRIM_CIRCLE_PAD | PRIM_RECT_PAD | PRIM_VIA) {
            continue;
        }
        let (bx0, by0, bx1, by1) = p.local_bbox_du();
        let pad_margin = step_du.ceil() as i32;
        let gx0 = (((bx0 - pad_margin) as f32 / step_du).floor() as i32).clamp(0, nx as i32 - 1) as usize;
        let gx1 = (((bx1 + pad_margin) as f32 / step_du).ceil() as i32).clamp(0, nx as i32 - 1) as usize;
        let gy0 = (((by0 - pad_margin) as f32 / step_du).floor() as i32).clamp(0, ny as i32 - 1) as usize;
        let gy1 = (((by1 + pad_margin) as f32 / step_du).ceil() as i32).clamp(0, ny as i32 - 1) as usize;

        for l in 0..layers {
            if (p.layer_mask & (1u32 << l)) == 0 {
                continue;
            }
            for y in gy0..=gy1 {
                let cy = (y as f32 + 0.5) * step_du;
                for x in gx0..=gx1 {
                    let cx = (x as f32 + 0.5) * step_du;
                    let sdf = prim_sdf_du(cx, cy, p);
                    let frac = (0.5 - sdf / step_du).clamp(0.0, 1.0);
                    if frac > 1e-4 {
                        let idx = (l * ny + y) * nx + x;
                        if frac >= cu_frac[idx] {
                            cu_frac[idx] = frac;
                            if p.net_id != 0 {
                                cell_net[idx] = p.net_id;
                            }
                        }
                    }
                }
            }
        }

        // Accumulate vertical barrel electrical & thermal conductance for vias.
        if kind == PRIM_VIA && layers > 1 {
            let vx = ((p.p0_x as f32 / step_du).floor() as i32).clamp(0, nx as i32 - 1) as usize;
            let vy = ((p.p0_y as f32 / step_du).floor() as i32).clamp(0, ny as i32 - 1) as usize;
            let drill_d_m = (p.extra_param as f32 * 2.0) * 1e-7; // 0.1 um -> m
            let t_plate = config.via_plating_m.min(drill_d_m * 0.45).max(1e-6);
            let barrel_area_m2 =
                core::f32::consts::PI * t_plate * (drill_d_m - t_plate).max(t_plate);

            for (l, &d_m) in diel_thick_m.iter().enumerate() {
                let connects = (p.layer_mask & (1u32 << l)) != 0
                    && (p.layer_mask & (1u32 << (l + 1))) != 0;
                if connects {
                    let zidx = (l * ny + vy) * nx + vx;
                    via_g_20c[zidx] += data.copper_sigma_20c * barrel_area_m2 / d_m;
                    via_k[zidx] += data.copper_thermal_k * barrel_area_m2 / d_m;
                }
            }
        }
    }

    // 3. Apply electrical excitations (shifted by V_ref for maximum f32 precision).
    let mut dirichlet_mask = vec![0u8; n_total];
    let mut dirichlet_u = vec![0.0f32; n_total];
    let mut current_inj = vec![0.0f32; n_total];

    let v_ref = config
        .excitations
        .iter()
        .find_map(|e| match e.kind {
            ExcitationKind::VoltageSource { voltage_v } => Some(voltage_v),
            ExcitationKind::CurrentSink { .. } => None,
        })
        .unwrap_or(0.0);
    let active_elec_net = config.excitations.first().map(|e| e.net_id).unwrap_or(0);

    for exc in &config.excitations {
        let ex_du = (exc.center.x.0 - data.origin.x.0) as f32 / 100.0;
        let ey_du = (exc.center.y.0 - data.origin.y.0) as f32 / 100.0;
        let er_du = (exc.radius.0 as f32 / 100.0).max(step_du * 0.6);

        let gx0 = (((ex_du - er_du) / step_du).floor() as i32).clamp(0, nx as i32 - 1) as usize;
        let gx1 = (((ex_du + er_du) / step_du).ceil() as i32).clamp(0, nx as i32 - 1) as usize;
        let gy0 = (((ey_du - er_du) / step_du).floor() as i32).clamp(0, ny as i32 - 1) as usize;
        let gy1 = (((ey_du + er_du) / step_du).ceil() as i32).clamp(0, ny as i32 - 1) as usize;

        let mut matched: Vec<(usize, f32)> = Vec::new();
        for l in 0..layers {
            if !exc.layer_mask.contains(l as u8) {
                continue;
            }
            for y in gy0..=gy1 {
                let cy = (y as f32 + 0.5) * step_du;
                for x in gx0..=gx1 {
                    let cx = (x as f32 + 0.5) * step_du;
                    let d2 = (cx - ex_du).powi(2) + (cy - ey_du).powi(2);
                    if d2 <= er_du * er_du {
                        let idx = (l * ny + y) * nx + x;
                        if cu_frac[idx] > 1e-4 && (exc.net_id == 0 || cell_net[idx] == exc.net_id) {
                            matched.push((idx, cu_frac[idx]));
                        }
                    }
                }
            }
        }

        // Fallback to nearest cell if excitation center slightly misses grid center.
        if matched.is_empty() {
            let fx = ((ex_du / step_du).floor() as i32).clamp(0, nx as i32 - 1) as usize;
            let fy = ((ey_du / step_du).floor() as i32).clamp(0, ny as i32 - 1) as usize;
            for l in 0..layers {
                if exc.layer_mask.contains(l as u8) {
                    let idx = (l * ny + fy) * nx + fx;
                    if cu_frac[idx] > 1e-4 {
                        matched.push((idx, cu_frac[idx]));
                    }
                }
            }
        }

        match exc.kind {
            ExcitationKind::VoltageSource { voltage_v } => {
                for &(idx, _) in &matched {
                    dirichlet_mask[idx] = 1;
                    dirichlet_u[idx] = voltage_v - v_ref;
                }
            }
            ExcitationKind::CurrentSink { current_a } => {
                let total_w: f32 = matched
                    .iter()
                    .filter(|&&(idx, _)| dirichlet_mask[idx] == 0)
                    .map(|&(_, w)| w)
                    .sum();
                if total_w > 0.0 {
                    for &(idx, w) in &matched {
                        if dirichlet_mask[idx] == 0 {
                            current_inj[idx] -= current_a * (w / total_w);
                        }
                    }
                }
            }
        }
    }

    // 4. Distribute component heat sources uniformly over their footprint footprint area.
    let mut comp_power_w = vec![0.0f32; n_total];
    for hs in &config.heat_sources {
        let l = (hs.layer as usize).min(layers - 1);
        let cx_du = (hs.center.x.0 - data.origin.x.0) as f32 / 100.0;
        let cy_du = (hs.center.y.0 - data.origin.y.0) as f32 / 100.0;
        let hw_du = (hs.half_width.0 as f32 / 100.0).max(step_du * 0.5);
        let hh_du = (hs.half_height.0 as f32 / 100.0).max(step_du * 0.5);

        let gx0 = (((cx_du - hw_du) / step_du).floor() as i32).clamp(0, nx as i32 - 1) as usize;
        let gx1 = (((cx_du + hw_du) / step_du).floor() as i32).clamp(0, nx as i32 - 1) as usize;
        let gy0 = (((cy_du - hh_du) / step_du).floor() as i32).clamp(0, ny as i32 - 1) as usize;
        let gy1 = (((cy_du + hh_du) / step_du).floor() as i32).clamp(0, ny as i32 - 1) as usize;

        let count = ((gx1 - gx0 + 1) * (gy1 - gy0 + 1)).max(1) as f32;
        let per_cell = hs.power_w / count;
        for y in gy0..=gy1 {
            for x in gx0..=gx1 {
                comp_power_w[(l * ny + y) * nx + x] += per_cell;
            }
        }
    }

    Ok(ThermalMesh {
        origin: data.origin,
        step_nm,
        step_m,
        nx,
        ny,
        layers,
        cu_thick_m,
        diel_thick_m,
        fr4_eff_thick_m,
        cu_sigma_20c: data.copper_sigma_20c,
        cu_k: data.copper_thermal_k,
        fr4_k: data.dielectric_thermal_k,
        cu_frac,
        cell_net,
        via_g_20c,
        via_k,
        dirichlet_mask,
        dirichlet_u,
        v_ref,
        active_elec_net,
        current_inj,
        comp_power_w,
    })
}

/// Face conductances for a 2.5D grid level (used by both PCG electrical and Multigrid thermal solvers).
#[derive(Clone, Debug)]
pub struct StencilLevel {
    pub nx: usize,
    pub ny: usize,
    pub layers: usize,
    /// Horizontal +X face conductance between `(x, y, l)` and `(x+1, y, l)` (0 on right border).
    pub kx: Vec<f32>,
    /// Horizontal +Y face conductance between `(x, y, l)` and `(x, y+1, l)` (0 on top border).
    pub ky: Vec<f32>,
    /// Vertical +Z face conductance between `(x, y, l)` and `(x, y, l+1)` (len = `(layers-1)*nx*ny`).
    pub kz: Vec<f32>,
    /// Diagonal Robin/convection shift (e.g. `h_conv * A_cell` on outer board surfaces).
    pub g_diag_extra: Vec<f32>,
}

impl StencilLevel {
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.layers * self.nx * self.ny
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, l: usize) -> usize {
        (l * self.ny + y) * self.nx + x
    }

    /// Computes total diagonal entry `A_ii` at `(x, y, l)`.
    #[inline]
    pub fn diag_at(&self, x: usize, y: usize, l: usize) -> f32 {
        let i = self.idx(x, y, l);
        let mut d = self.g_diag_extra[i];
        if x + 1 < self.nx {
            d += self.kx[i];
        }
        if x > 0 {
            d += self.kx[i - 1];
        }
        if y + 1 < self.ny {
            d += self.ky[i];
        }
        if y > 0 {
            d += self.ky[i - self.nx];
        }
        if l + 1 < self.layers {
            d += self.kz[i];
        }
        if l > 0 {
            d += self.kz[i - self.nx * self.ny];
        }
        d
    }

    /// Builds a coarse FVM Galerkin level (`ceil(nx/2) x ceil(ny/2) x layers`) via exact flux summation.
    pub fn coarsen(&self) -> Self {
        let cnx = self.nx.div_ceil(2);
        let cny = self.ny.div_ceil(2);
        let l_cnt = self.layers;
        let cn = l_cnt * cnx * cny;
        let cnz = l_cnt.saturating_sub(1) * cnx * cny;

        let mut kx = vec![0.0f32; cn];
        let mut ky = vec![0.0f32; cn];
        let mut kz = vec![0.0f32; cnz];
        let mut g_diag_extra = vec![0.0f32; cn];

        for l in 0..l_cnt {
            for cy in 0..cny {
                let fy0 = cy * 2;
                let fy1 = (fy0 + 1).min(self.ny - 1);
                let has_fy1 = fy0 + 1 < self.ny;
                for cx in 0..cnx {
                    let fx0 = cx * 2;
                    let fx1 = (fx0 + 1).min(self.nx - 1);
                    let has_fx1 = fx0 + 1 < self.nx;
                    let ci = (l * cny + cy) * cnx + cx;

                    // Exact sum of fine surface convection & vertical conductances over the 2x2 block.
                    let mut g_sum = self.g_diag_extra[self.idx(fx0, fy0, l)];
                    if has_fx1 {
                        g_sum += self.g_diag_extra[self.idx(fx1, fy0, l)];
                    }
                    if has_fy1 {
                        g_sum += self.g_diag_extra[self.idx(fx0, fy1, l)];
                    }
                    if has_fx1 && has_fy1 {
                        g_sum += self.g_diag_extra[self.idx(fx1, fy1, l)];
                    }
                    g_diag_extra[ci] = g_sum;

                    if l + 1 < l_cnt {
                        let mut kz_sum = self.kz[self.idx(fx0, fy0, l)];
                        if has_fx1 {
                            kz_sum += self.kz[self.idx(fx1, fy0, l)];
                        }
                        if has_fy1 {
                            kz_sum += self.kz[self.idx(fx0, fy1, l)];
                        }
                        if has_fx1 && has_fy1 {
                            kz_sum += self.kz[self.idx(fx1, fy1, l)];
                        }
                        kz[ci] = kz_sum;
                    }

                    // Coarse +X interface lies at fine x = fx1 -> fx1 + 1; coarse center distance doubles (* 0.5).
                    if cx + 1 < cnx && fx1 + 1 < self.nx {
                        let mut sum_x = self.kx[self.idx(fx1, fy0, l)];
                        if has_fy1 {
                            sum_x += self.kx[self.idx(fx1, fy1, l)];
                        }
                        kx[ci] = 0.5 * sum_x;
                    }
                    // Coarse +Y interface lies at fine y = fy1 -> fy1 + 1.
                    if cy + 1 < cny && fy1 + 1 < self.ny {
                        let mut sum_y = self.ky[self.idx(fx0, fy1, l)];
                        if has_fx1 {
                            sum_y += self.ky[self.idx(fx1, fy1, l)];
                        }
                        ky[ci] = 0.5 * sum_y;
                    }
                }
            }
        }

        Self {
            nx: cnx,
            ny: cny,
            layers: l_cnt,
            kx,
            ky,
            kz,
            g_diag_extra,
        }
    }
}

/// Builds the electrical conductance stencil for the current temperature rise field `theta_c`.
pub fn build_electrical_stencil(
    mesh: &ThermalMesh,
    theta_c: &[f32],
    ambient_c: f32,
    alpha_cu: f32,
) -> StencilLevel {
    let n = mesh.cell_count();
    let nx = mesh.nx;
    let ny = mesh.ny;
    let layers = mesh.layers;

    let mut g_cell = vec![0.0f32; n];
    for l in 0..layers {
        let t_cu = mesh.cu_thick_m[l];
        for y in 0..ny {
            for x in 0..nx {
                let i = mesh.idx(x, y, l);
                if mesh.cu_frac[i] > 1e-4
                    && (mesh.active_elec_net == 0 || mesh.cell_net[i] == mesh.active_elec_net)
                {
                    let temp_c = ambient_c + theta_c[i];
                    let sigma = mesh.cu_sigma_20c / (1.0 + alpha_cu * (temp_c - 20.0)).max(0.2);
                    g_cell[i] = sigma * t_cu * mesh.cu_frac[i];
                }
            }
        }
    }

    let mut kx = vec![0.0f32; n];
    let mut ky = vec![0.0f32; n];
    let mut kz = vec![0.0f32; mesh.via_g_20c.len()];

    for l in 0..layers {
        for y in 0..ny {
            for x in 0..nx {
                let i = mesh.idx(x, y, l);
                let gi = g_cell[i];
                if gi <= 0.0 {
                    continue;
                }
                if x + 1 < nx {
                    let gj = g_cell[i + 1];
                    if gj > 0.0 {
                        kx[i] = 2.0 * gi * gj / (gi + gj);
                    }
                }
                if y + 1 < ny {
                    let gj = g_cell[i + nx];
                    if gj > 0.0 {
                        ky[i] = 2.0 * gi * gj / (gi + gj);
                    }
                }
                if l + 1 < layers {
                    let vg = mesh.via_g_20c[i];
                    if vg > 0.0 && g_cell[i + nx * ny] > 0.0 {
                        let t_avg = ambient_c + 0.5 * (theta_c[i] + theta_c[i + nx * ny]);
                        kz[i] = vg / (1.0 + alpha_cu * (t_avg - 20.0)).max(0.2);
                    }
                }
            }
        }
    }

    StencilLevel {
        nx,
        ny,
        layers,
        kx,
        ky,
        kz,
        g_diag_extra: vec![0.0f32; n],
    }
}

/// Builds the full-board 2.5D thermal conductance stencil (copper + FR-4 + vias + surface convection).
pub fn build_thermal_stencil(mesh: &ThermalMesh, convection_h: f32) -> StencilLevel {
    let n = mesh.cell_count();
    let nx = mesh.nx;
    let ny = mesh.ny;
    let layers = mesh.layers;
    let area_m2 = mesh.step_m * mesh.step_m;

    let mut k_in = vec![0.0f32; n];
    let mut g_conv = vec![0.0f32; n];

    for l in 0..layers {
        let t_cu = mesh.cu_thick_m[l];
        let t_fr4 = mesh.fr4_eff_thick_m[l];
        let is_outer = l == 0 || l + 1 == layers;
        let conv_val = if is_outer {
            // Single-layer board convects on both top & bottom faces.
            let faces = if layers == 1 { 2.0 } else { 1.0 };
            convection_h * area_m2 * faces
        } else {
            0.0
        };
        for y in 0..ny {
            for x in 0..nx {
                let i = mesh.idx(x, y, l);
                k_in[i] = mesh.cu_k * t_cu * mesh.cu_frac[i] + mesh.fr4_k * t_fr4;
                g_conv[i] = conv_val;
            }
        }
    }

    let mut kx = vec![0.0f32; n];
    let mut ky = vec![0.0f32; n];
    let mut kz = vec![0.0f32; mesh.via_k.len()];

    for l in 0..layers {
        for y in 0..ny {
            for x in 0..nx {
                let i = mesh.idx(x, y, l);
                let ki = k_in[i];
                if x + 1 < nx {
                    let kj = k_in[i + 1];
                    kx[i] = 2.0 * ki * kj / (ki + kj);
                }
                if y + 1 < ny {
                    let kj = k_in[i + nx];
                    ky[i] = 2.0 * ki * kj / (ki + kj);
                }
                if l + 1 < layers {
                    let k_fr4_z = mesh.fr4_k * area_m2 / mesh.diel_thick_m[l];
                    kz[i] = k_fr4_z + mesh.via_k[i];
                }
            }
        }
    }

    StencilLevel {
        nx,
        ny,
        layers,
        kx,
        ky,
        kz,
        g_diag_extra: g_conv,
    }
}

/// Applies the 2.5D finite-volume stencil `y = A * x` on non-Dirichlet cells (Dirichlet rows act as identity).
fn apply_stencil_elec(level: &StencilLevel, dirichlet: &[u8], x: &[f32], y: &mut [f32]) {
    let nx = level.nx;
    let ny = level.ny;
    let layers = level.layers;
    let plane = nx * ny;

    y.par_iter_mut().enumerate().for_each(|(i, out)| {
        if dirichlet[i] != 0 {
            *out = 0.0;
            return;
        }
        let l = i / plane;
        let rem = i % plane;
        let cy = rem / nx;
        let cx = rem % nx;

        let xi = x[i];
        let mut diag = 0.0f32;
        let mut off = 0.0f32;

        if cx + 1 < nx {
            let g = level.kx[i];
            diag += g;
            off += g * x[i + 1];
        }
        if cx > 0 {
            let g = level.kx[i - 1];
            diag += g;
            off += g * x[i - 1];
        }
        if cy + 1 < ny {
            let g = level.ky[i];
            diag += g;
            off += g * x[i + nx];
        }
        if cy > 0 {
            let g = level.ky[i - nx];
            diag += g;
            off += g * x[i - nx];
        }
        if l + 1 < layers {
            let g = level.kz[i];
            diag += g;
            off += g * x[i + plane];
        }
        if l > 0 {
            let g = level.kz[i - plane];
            diag += g;
            off += g * x[i - plane];
        }

        *out = if diag > 0.0 { diag * xi - off } else { 0.0 };
    });
}

/// Solves electrical shifted voltage `u = V - V_ref` via Jacobi-Preconditioned Conjugate Gradient (PCG).
pub fn solve_electrical_pcg(
    level: &StencilLevel,
    dirichlet: &[u8],
    dirichlet_u: &[f32],
    rhs_inj: &[f32],
    u: &mut [f32],
    tol: f32,
) {
    let n = level.cell_count();
    let nx = level.nx;
    let ny = level.ny;
    let plane = nx * ny;

    // Enforce Dirichlet boundary values in initial guess `u`.
    for i in 0..n {
        if dirichlet[i] != 0 {
            u[i] = dirichlet_u[i];
        }
    }

    // Build Jacobi inverse diagonal preconditioner & initial residual r = b - A*u.
    let mut inv_diag = vec![0.0f32; n];
    for l in 0..level.layers {
        for y in 0..ny {
            for x in 0..nx {
                let i = (l * ny + y) * nx + x;
                if dirichlet[i] == 0 {
                    let d = level.diag_at(x, y, l);
                    if d > 1e-12 {
                        inv_diag[i] = 1.0 / d;
                    }
                }
            }
        }
    }

    let mut au = vec![0.0f32; n];
    apply_stencil_elec(level, dirichlet, u, &mut au);

    let mut r = vec![0.0f32; n];
    let mut z = vec![0.0f32; n];
    let mut p = vec![0.0f32; n];
    let mut rhs_norm2 = 0.0f64;
    let mut rz_old = 0.0f64;

    for i in 0..n {
        if dirichlet[i] == 0 && inv_diag[i] > 0.0 {
            let ri = rhs_inj[i] - au[i];
            r[i] = ri;
            let zi = ri * inv_diag[i];
            z[i] = zi;
            p[i] = zi;
            rz_old += (ri as f64) * (zi as f64);
            rhs_norm2 += (rhs_inj[i] as f64) * (rhs_inj[i] as f64);
        }
    }
    if rhs_norm2 <= 1e-30 || rz_old <= 1e-30 {
        return;
    }

    let target_r2 = (tol as f64).powi(2) * rhs_norm2;
    let max_iters = (nx + ny).max(64) * 6;
    let mut ap = vec![0.0f32; n];

    for _ in 0..max_iters {
        apply_stencil_elec(level, dirichlet, &p, &mut ap);

        let pap: f64 = p
            .par_iter()
            .zip(ap.par_iter())
            .map(|(&pi, &api)| (pi as f64) * (api as f64))
            .sum();
        if pap <= 1e-30 {
            break;
        }
        let alpha = (rz_old / pap) as f32;

        let (r2, rz_new): (f64, f64) = u
            .par_iter_mut()
            .zip(r.par_iter_mut())
            .zip(z.par_iter_mut())
            .zip(p.par_iter())
            .zip(ap.par_iter())
            .zip(inv_diag.par_iter())
            .map(|(((((ui, ri), zi), &pi), &api), &id)| {
                if id > 0.0 {
                    *ui += alpha * pi;
                    *ri -= alpha * api;
                    *zi = *ri * id;
                    ((*ri as f64) * (*ri as f64), (*ri as f64) * (*zi as f64))
                } else {
                    (0.0, 0.0)
                }
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

        if r2 <= target_r2 || rz_new <= 1e-30 {
            break;
        }

        let beta = (rz_new / rz_old) as f32;
        p.par_iter_mut()
            .zip(z.par_iter())
            .for_each(|(pi, &zi)| *pi = zi + beta * *pi);
        rz_old = rz_new;
    }

    let _ = plane;
}

/// Computes per-cell Joule heating power `P_joule = 0.5 * sum_j G_ij * (u_i - u_j)^2` (W).
pub fn compute_joule_heat(level: &StencilLevel, u: &[f32]) -> (Vec<f32>, f32) {
    let n = level.cell_count();
    let nx = level.nx;
    let ny = level.ny;
    let layers = level.layers;
    let plane = nx * ny;

    let mut p_joule = vec![0.0f32; n];
    let mut total_w = 0.0f64;

    for l in 0..layers {
        for y in 0..ny {
            for x in 0..nx {
                let i = (l * ny + y) * nx + x;
                let ui = u[i];
                if x + 1 < nx {
                    let g = level.kx[i];
                    if g > 0.0 {
                        let du = ui - u[i + 1];
                        let pe = g * du * du;
                        p_joule[i] += 0.5 * pe;
                        p_joule[i + 1] += 0.5 * pe;
                        total_w += pe as f64;
                    }
                }
                if y + 1 < ny {
                    let g = level.ky[i];
                    if g > 0.0 {
                        let du = ui - u[i + nx];
                        let pe = g * du * du;
                        p_joule[i] += 0.5 * pe;
                        p_joule[i + nx] += 0.5 * pe;
                        total_w += pe as f64;
                    }
                }
                if l + 1 < layers {
                    let g = level.kz[i];
                    if g > 0.0 {
                        let du = ui - u[i + plane];
                        let pe = g * du * du;
                        p_joule[i] += 0.5 * pe;
                        p_joule[i + plane] += 0.5 * pe;
                        total_w += pe as f64;
                    }
                }
            }
        }
    }

    (p_joule, total_w as f32)
}

/// Red-Black Gauss-Seidel smoother for a 2.5D thermal Multigrid level.
fn smooth_rbgs(level: &StencilLevel, rhs: &[f32], x: &mut [f32], sweeps: u32) {
    let nx = level.nx;
    let ny = level.ny;
    let layers = level.layers;
    let plane = nx * ny;

    for _ in 0..sweeps {
        for parity in 0..2 {
            for l in 0..layers {
                for y in 0..ny {
                    let x_start = (parity + y + l) & 1;
                    let mut cx = x_start;
                    while cx < nx {
                        let i = (l * ny + y) * nx + cx;
                        let mut diag = level.g_diag_extra[i];
                        let mut sum = rhs[i];
                        if cx + 1 < nx {
                            let k = level.kx[i];
                            diag += k;
                            sum += k * x[i + 1];
                        }
                        if cx > 0 {
                            let k = level.kx[i - 1];
                            diag += k;
                            sum += k * x[i - 1];
                        }
                        if y + 1 < ny {
                            let k = level.ky[i];
                            diag += k;
                            sum += k * x[i + nx];
                        }
                        if y > 0 {
                            let k = level.ky[i - nx];
                            diag += k;
                            sum += k * x[i - nx];
                        }
                        if l + 1 < layers {
                            let k = level.kz[i];
                            diag += k;
                            sum += k * x[i + plane];
                        }
                        if l > 0 {
                            let k = level.kz[i - plane];
                            diag += k;
                            sum += k * x[i - plane];
                        }
                        if diag > 1e-20 {
                            x[i] = sum / diag;
                        }
                        cx += 2;
                    }
                }
            }
        }
    }
}

fn compute_residual_and_restrict(
    fine: &StencilLevel,
    coarse: &StencilLevel,
    rhs_f: &[f32],
    x_f: &[f32],
    rhs_c: &mut [f32],
) {
    rhs_c.fill(0.0);
    let nx = fine.nx;
    let ny = fine.ny;
    let layers = fine.layers;
    let plane = nx * ny;

    for l in 0..layers {
        for y in 0..ny {
            let cy = y / 2;
            for x in 0..nx {
                let i = (l * ny + y) * nx + x;
                let xi = x_f[i];
                let mut ax = fine.g_diag_extra[i] * xi;
                if x + 1 < nx {
                    ax += fine.kx[i] * (xi - x_f[i + 1]);
                }
                if x > 0 {
                    ax += fine.kx[i - 1] * (xi - x_f[i - 1]);
                }
                if y + 1 < ny {
                    ax += fine.ky[i] * (xi - x_f[i + nx]);
                }
                if y > 0 {
                    ax += fine.ky[i - nx] * (xi - x_f[i - nx]);
                }
                if l + 1 < layers {
                    ax += fine.kz[i] * (xi - x_f[i + plane]);
                }
                if l > 0 {
                    ax += fine.kz[i - plane] * (xi - x_f[i - plane]);
                }
                let res = rhs_f[i] - ax;
                let ci = (l * coarse.ny + cy) * coarse.nx + (x / 2);
                rhs_c[ci] += res;
            }
        }
    }
}

fn prolongate_add(fine: &StencilLevel, coarse: &StencilLevel, x_c: &[f32], x_f: &mut [f32]) {
    let nx = fine.nx;
    let ny = fine.ny;
    for l in 0..fine.layers {
        for y in 0..ny {
            let cy = y / 2;
            for x in 0..nx {
                let i = (l * ny + y) * nx + x;
                let ci = (l * coarse.ny + cy) * coarse.nx + (x / 2);
                x_f[i] += x_c[ci];
            }
        }
    }
}

fn v_cycle(levels: &[StencilLevel], lvl: usize, rhs: &[f32], x: &mut [f32]) {
    if lvl + 1 == levels.len() {
        smooth_rbgs(&levels[lvl], rhs, x, 60);
        return;
    }
    smooth_rbgs(&levels[lvl], rhs, x, 3);

    let mut rhs_c = vec![0.0f32; levels[lvl + 1].cell_count()];
    compute_residual_and_restrict(&levels[lvl], &levels[lvl + 1], rhs, x, &mut rhs_c);

    let mut e_c = vec![0.0f32; levels[lvl + 1].cell_count()];
    v_cycle(levels, lvl + 1, &rhs_c, &mut e_c);

    prolongate_add(&levels[lvl], &levels[lvl + 1], &e_c, x);
    smooth_rbgs(&levels[lvl], rhs, x, 3);
}

/// Builds a 4-level geometric multigrid hierarchy for the 2.5D thermal stencil.
pub fn build_multigrid_hierarchy(fine: StencilLevel, max_levels: usize) -> Vec<StencilLevel> {
    let mut levels = vec![fine];
    while levels.len() < max_levels {
        let last = levels.last().unwrap();
        if last.nx.max(last.ny) <= 8 {
            break;
        }
        levels.push(last.coarsen());
    }
    levels
}

/// Solves full bidirectional coupled 2.5D DC IR-Drop + Steady-State Thermal FVM on CPU.
pub fn solve_cpu_thermal_irdrop(
    data: &PackedBoardData,
    config: &ThermalIrDropConfig,
) -> Result<ThermalIrDropResult, ComputeError> {
    let mesh = build_thermal_mesh(data, config)?;
    let n = mesh.cell_count();

    let thermal_fine = build_thermal_stencil(&mesh, config.convection_h_w_m2k);
    let thermal_levels = build_multigrid_hierarchy(thermal_fine, 5);

    let mut theta_c = vec![0.0f32; n]; // Temperature rise above ambient
    let mut u_v = vec![0.0f32; n]; // Voltage shift V - V_ref
    let mut total_joule_w = 0.0f32;

    let has_elec = !config.excitations.is_empty();
    let max_outer = if has_elec {
        config.max_outer_iters.max(1)
    } else {
        1
    };
    let mut outer_done = 0u32;

    for outer in 0..max_outer {
        outer_done = outer + 1;

        // Step A: Electrical DC IR-Drop solve at current temperature field
        let p_joule = if has_elec {
            let elec_stencil = build_electrical_stencil(
                &mesh,
                &theta_c,
                config.ambient_temp_c,
                config.copper_temp_coeff,
            );
            solve_electrical_pcg(
                &elec_stencil,
                &mesh.dirichlet_mask,
                &mesh.dirichlet_u,
                &mesh.current_inj,
                &mut u_v,
                config.residual_tol,
            );
            let (pj, jw) = compute_joule_heat(&elec_stencil, &u_v);
            total_joule_w = jw;
            pj
        } else {
            vec![0.0f32; n]
        };

        // Step B: Thermal 2.5D steady-state solve via 5-level Geometric Multigrid V-Cycle
        let mut rhs_thermal = vec![0.0f32; n];
        for i in 0..n {
            rhs_thermal[i] = p_joule[i] + mesh.comp_power_w[i];
        }

        let prev_max_theta = theta_c.iter().copied().fold(0.0f32, f32::max);
        for _ in 0..24 {
            v_cycle(&thermal_levels, 0, &rhs_thermal, &mut theta_c);
        }
        let new_max_theta = theta_c.iter().copied().fold(0.0f32, f32::max);

        if outer > 0 && (new_max_theta - prev_max_theta).abs() < 0.02 {
            break;
        }
    }

    // Collect global physical telemetry & verify energy balance
    let mut max_temp_c = config.ambient_temp_c;
    let mut temp_values = vec![0.0f32; n];
    let mut volt_values = vec![0.0f32; n];
    let mut min_u = 0.0f32;
    let mut max_u = 0.0f32;
    let mut total_conv_w = 0.0f64;

    for i in 0..n {
        let t = config.ambient_temp_c + theta_c[i];
        temp_values[i] = t;
        if t > max_temp_c {
            max_temp_c = t;
        }
        total_conv_w += (thermal_levels[0].g_diag_extra[i] as f64) * (theta_c[i] as f64);

        if mesh.cu_frac[i] > 1e-4
            && (mesh.active_elec_net == 0 || mesh.cell_net[i] == mesh.active_elec_net)
        {
            let ui = u_v[i];
            volt_values[i] = mesh.v_ref + ui;
            if ui < min_u {
                min_u = ui;
            }
            if ui > max_u {
                max_u = ui;
            }
        }
    }

    let max_ir_drop_mv = if has_elec {
        (max_u - min_u) * 1000.0
    } else {
        0.0
    };

    Ok(ThermalIrDropResult {
        temp_field_c: GridField2D {
            origin: mesh.origin,
            step_nm: mesh.step_nm,
            nx: mesh.nx as u32,
            ny: mesh.ny as u32,
            layers: mesh.layers as u8,
            values: temp_values,
        },
        voltage_field_v: GridField2D {
            origin: mesh.origin,
            step_nm: mesh.step_nm,
            nx: mesh.nx as u32,
            ny: mesh.ny as u32,
            layers: mesh.layers as u8,
            values: volt_values,
        },
        max_temp_c,
        max_ir_drop_mv,
        total_joule_power_w: total_joule_w,
        total_convected_power_w: total_conv_w as f32,
        outer_iterations: outer_done,
    })
}
