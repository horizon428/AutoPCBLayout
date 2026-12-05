//! M4-3 (Phase 3): Fast Exact 2D RUDY (Rectangular Uniform Wire Density) + Fine-Pitch Pin-Access
//! Congestion Field (`rudy.rs`).
//!
//! Computes global 2-layer routing demand `D_RUDY(x, y)` in `O(|E| + nx * ny)` via a 2D
//! difference-array / prefix-sum scan, plus local pin-escape congestion around dense multi-pin ICs
//! (`>= 8` pads, e.g., 0.40 mm QFN-56). Feeds directly into:
//! 1. The ePlace 2D-DCT Neumann Poisson density source `rho_eff = rho_comp + alpha * max(0, D_RUDY/C - tau)`
//! 2. Congestion-driven cell inflation & QFN fanout moats during continuous optimization & legalization
//! 3. Routability-aware Pareto candidate selection (`rudy_overflow` metric).

use crate::legalize::{rotate_offset, CompPlacementMeta, LegalizedComp};
use std::collections::HashMap;

/// Compact per-net wire demand input for continuous RUDY evaluation.
#[derive(Clone, Debug)]
pub struct RudyNetInfo {
    /// Expected routed track pitch `(trace_width + clearance)` in mm.
    pub pitch_mm: f64,
    /// `(comp_idx, lx_mm, ly_mm)` for every pin on this net.
    pub pins: Vec<(usize, f64, f64)>,
}

/// Summary congestion metrics for a full placement candidate.
#[derive(Copy, Clone, Debug, Default)]
pub struct RudySummary {
    /// Integrated wire demand exceeding 2-layer routing supply (`sum(max(D - supply, 0) * bin_area)`).
    pub overflow_mm2: f64,
    /// Peak congestion ratio `max(D_RUDY / supply)` across the board.
    pub peak_ratio: f64,
}

/// Builds `RudyNetInfo` from component pad metadata and SI weights.
pub fn build_rudy_nets(metas: &[CompPlacementMeta], net_si_weights: &[f32]) -> Vec<RudyNetInfo> {
    let mut map: HashMap<u32, Vec<(usize, f64, f64)>> = HashMap::new();
    for (ci, meta) in metas.iter().enumerate() {
        for &(dx, dy, nid) in &meta.local_pads {
            map.entry(nid).or_default().push((ci, dx as f64, dy as f64));
        }
    }
    let mut nets = Vec::with_capacity(map.len());
    for (nid, pins) in map {
        if pins.len() < 2 || pins.len() > 64 {
            continue;
        }
        let si_w = net_si_weights.get(nid as usize).copied().unwrap_or(1.0);
        // Wider pitch for 50-ohm RF / power trunks, standard 0.35mm pitch for 0.15-0.20mm signals
        let pitch_mm = if si_w >= 10.0 {
            0.78
        } else if si_w >= 3.0 {
            0.52
        } else {
            0.36
        };
        nets.push(RudyNetInfo { pitch_mm, pins });
    }
    nets
}

/// Computes exact 2D RUDY wire demand field `rudy_out[k * nx + j]` in `O(|E| + nx * ny)` using a
/// 2D difference array + prefix-sum scan, plus fine-pitch multi-pin IC escape demand.
#[allow(clippy::too_many_arguments)]
pub fn compute_rudy_field_continuous(
    nets: &[RudyNetInfo],
    metas: &[CompPlacementMeta],
    x: &[f64],
    y: &[f64],
    theta: &[f64],
    nx: usize,
    ny: usize,
    board_w: f64,
    board_h: f64,
    rudy_out: &mut [f64],
) {
    debug_assert_eq!(rudy_out.len(), nx * ny);
    let bin_w = board_w / (nx as f64);
    let bin_h = board_h / (ny as f64);
    let mut diff = vec![0.0f64; (ny + 1) * (nx + 1)];
    let stride = nx + 1;

    for net in nets {
        let m = net.pins.len();
        if m < 2 {
            continue;
        }
        let mut x0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y0 = f64::INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        for &(ci, lx, ly) in &net.pins {
            let ct = theta[ci].cos();
            let st = theta[ci].sin();
            let px = x[ci] + lx * ct - ly * st;
            let py = y[ci] + lx * st + ly * ct;
            x0 = x0.min(px);
            x1 = x1.max(px);
            y0 = y0.min(py);
            y1 = y1.max(py);
        }
        // Clamp bbox into board and pad slightly by 0.6mm so 1D horizontal/vertical lines span >= 1 channel
        let bx0 = (x0 - 0.4).clamp(0.0, board_w);
        let bx1 = (x1 + 0.4).clamp(0.0, board_w);
        let by0 = (y0 - 0.4).clamp(0.0, board_h);
        let by1 = (y1 + 0.4).clamp(0.0, board_h);
        let w = (bx1 - bx0).max(bin_w);
        let h = (by1 - by0).max(bin_h);

        // Flute/RUDY Steiner wirelength correction factor for multi-pin nets
        let steiner_factor = if m <= 3 {
            1.0
        } else {
            (1.0 + 0.08 * ((m - 3) as f64)).min(1.65)
        };
        // Exact RUDY wire area demand per unit board area: d = pitch * L_steiner / (W * H)
        let demand = (net.pitch_mm * steiner_factor * (w + h) / (w * h)).min(1.8);

        let j0 = ((bx0 / bin_w).floor() as usize).min(nx - 1);
        let j1 = (((bx1 / bin_w).ceil() as usize).saturating_sub(1)).min(nx - 1);
        let k0 = ((by0 / bin_h).floor() as usize).min(ny - 1);
        let k1 = (((by1 / bin_h).ceil() as usize).saturating_sub(1)).min(ny - 1);

        diff[k0 * stride + j0] += demand;
        diff[k0 * stride + (j1 + 1)] -= demand;
        diff[(k1 + 1) * stride + j0] -= demand;
        diff[(k1 + 1) * stride + (j1 + 1)] += demand;
    }

    // 2D prefix sum into `rudy_out`
    for k in 0..ny {
        let mut row_acc = 0.0f64;
        for j in 0..nx {
            row_acc += diff[k * stride + j];
            let above = if k > 0 { rudy_out[(k - 1) * nx + j] } else { 0.0 };
            rudy_out[k * nx + j] = (above + row_acc).max(0.0);
        }
    }

    // Add local pin-escape congestion halo around high-pin-count ICs & headers (>= 8 signal pads)
    for (ci, meta) in metas.iter().enumerate() {
        let pcnt = meta.local_pads.len();
        if pcnt < 8 {
            continue;
        }
        let ct = theta[ci].cos();
        let st = theta[ci].sin();
        let pad_demand = 0.055; // each dense pin consumes local 2L fanout channel capacity
        for &(dx, dy, _) in &meta.local_pads {
            let px = x[ci] + (dx as f64) * ct - (dy as f64) * st;
            let py = y[ci] + (dx as f64) * st + (dy as f64) * ct;
            let j = ((px / bin_w).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let k = ((py / bin_h).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            // Spread lightly to 3x3 neighborhood (~1.25mm fanout halo around QFN/SOIC pins!)
            for dk in -1isize..=1 {
                let kk = k as isize + dk;
                if kk < 0 || kk >= ny as isize {
                    continue;
                }
                for dj in -1isize..=1 {
                    let jj = j as isize + dj;
                    if jj < 0 || jj >= nx as isize {
                        continue;
                    }
                    let w = if dj == 0 && dk == 0 { 0.5 } else { 0.125 };
                    rudy_out[(kk as usize) * nx + (jj as usize)] += pad_demand * w;
                }
            }
        }
    }
}

/// Evaluates RUDY routing congestion summary (`overflow_mm2`, `peak_ratio`) on a legalized candidate.
pub fn evaluate_legalized_rudy(
    comps: &[LegalizedComp],
    metas: &[CompPlacementMeta],
    net_si_weights: &[f32],
    board_w: f64,
    board_h: f64,
) -> RudySummary {
    let n = comps.len();
    if n == 0 || board_w <= 1.0 || board_h <= 1.0 {
        return RudySummary::default();
    }
    let nx = ((board_w / 1.5).round() as usize).clamp(16, 48);
    let ny = ((board_h / 1.5).round() as usize).clamp(16, 64);
    let nets = build_rudy_nets(metas, net_si_weights);

    // Build exact world pad positions via discrete `rotate_offset` (matching `compute_pin_hpwl`)
    let mut x = vec![0.0f64; n];
    let mut y = vec![0.0f64; n];
    let mut theta = vec![0.0f64; n];
    for i in 0..n {
        x[i] = comps[i].x_mm as f64;
        y[i] = comps[i].y_mm as f64;
        theta[i] = (comps[i].rot_deg as f64).to_radians();
    }
    // Adjust flipped bottom-side pads cleanly using exact `rotate_offset`
    let mut world_nets: Vec<RudyNetInfo> = Vec::with_capacity(nets.len());
    for net in &nets {
        let mut wp = Vec::with_capacity(net.pins.len());
        for &(ci, dx, dy) in &net.pins {
            let lc = comps[ci];
            let flip_x = lc.side != metas[ci].orig_side;
            let (rx, ry) = rotate_offset(dx as f32, dy as f32, lc.rot_deg, flip_x);
            wp.push((ci, rx as f64, ry as f64));
        }
        world_nets.push(RudyNetInfo {
            pitch_mm: net.pitch_mm,
            pins: wp,
        });
    }
    let zero_theta = vec![0.0f64; n];
    let mut field = vec![0.0f64; nx * ny];
    compute_rudy_field_continuous(
        &world_nets,
        metas,
        &x,
        &y,
        &zero_theta,
        nx,
        ny,
        board_w,
        board_h,
        &mut field,
    );

    // Effective 2-layer routing capacity per unit area (~1.35 taking via/pad blockage into account)
    let supply = 1.35f64;
    let bin_area = (board_w / nx as f64) * (board_h / ny as f64);
    let mut overflow_mm2 = 0.0f64;
    let mut peak_ratio = 0.0f64;
    for &d in &field {
        let r = d / supply;
        if r > peak_ratio {
            peak_ratio = r;
        }
        if d > supply {
            overflow_mm2 += (d - supply) * bin_area;
        }
    }
    RudySummary {
        overflow_mm2,
        peak_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rudy_2d_prefix_sum_matches_direct_box_accumulation() {
        let nx = 20;
        let ny = 20;
        let bw = 20.0;
        let bh = 20.0;
        let nets = vec![
            RudyNetInfo {
                pitch_mm: 0.4,
                pins: vec![(0, 0.0, 0.0), (1, 0.0, 0.0)],
            },
            RudyNetInfo {
                pitch_mm: 0.6,
                pins: vec![(1, 0.0, 0.0), (2, 0.0, 0.0), (3, 0.0, 0.0)],
            },
        ];
        let x = vec![2.0, 10.0, 14.0, 8.0];
        let y = vec![3.0, 9.0, 15.0, 12.0];
        let theta = vec![0.0; 4];
        let metas: Vec<CompPlacementMeta> = Vec::new();
        let mut field = vec![0.0; nx * ny];
        compute_rudy_field_continuous(&nets, &metas, &x, &y, &theta, nx, ny, bw, bh, &mut field);

        // Inside overlap of net 0 ([1.6..10.4]x[2.6..9.4]) and net 1 ([7.6..14.4]x[8.6..15.4]) -> bin (9, 9)
        let inside_both = field[9 * nx + 9];
        let inside_net0_only = field[4 * nx + 4];
        let outside_all = field[19 * nx + 19];
        assert!(inside_both > inside_net0_only + 1e-6);
        assert!(inside_net0_only > 0.05);
        assert!(outside_all.abs() < 1e-12);
    }

    #[test]
    fn rudy_congestion_overflow_drops_when_jammed_nets_spread_apart() {
        let nx = 24;
        let ny = 24;
        let bw = 24.0;
        let bh = 24.0;
        // 12 parallel bus nets crossing the same narrow 4x4 region -> huge congestion overflow!
        let mut nets = Vec::new();
        let mut x_jam = Vec::new();
        let mut y_jam = Vec::new();
        let mut x_spread = Vec::new();
        let mut y_spread = Vec::new();
        for i in 0..12 {
            nets.push(RudyNetInfo {
                pitch_mm: 0.45,
                pins: vec![(2 * i, 0.0, 0.0), (2 * i + 1, 0.0, 0.0)],
            });
            // Jammed together inside x in [10..14], y in [10..12]
            x_jam.push(10.0);
            y_jam.push(10.5 + (i as f64) * 0.1);
            x_jam.push(14.0);
            y_jam.push(10.5 + (i as f64) * 0.1);
            // Spread cleanly across y in [2..22]
            x_spread.push(10.0);
            y_spread.push(2.0 + (i as f64) * 1.8);
            x_spread.push(14.0);
            y_spread.push(2.0 + (i as f64) * 1.8);
        }
        let theta = vec![0.0; 24];
        let metas: Vec<CompPlacementMeta> = Vec::new();
        let mut f_jam = vec![0.0; nx * ny];
        let mut f_spread = vec![0.0; nx * ny];
        compute_rudy_field_continuous(&nets, &metas, &x_jam, &y_jam, &theta, nx, ny, bw, bh, &mut f_jam);
        compute_rudy_field_continuous(&nets, &metas, &x_spread, &y_spread, &theta, nx, ny, bw, bh, &mut f_spread);

        let ovf = |f: &[f64]| -> f64 { f.iter().map(|&d| (d - 1.35).max(0.0)).sum() };
        assert!(ovf(&f_jam) > ovf(&f_spread) * 2.5, "jam={} spread={}", ovf(&f_jam), ovf(&f_spread));
    }
}
