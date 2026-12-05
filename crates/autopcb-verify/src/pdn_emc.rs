//! M3-T3 Frequency-Domain PDN Impedance & Board-Level EMC Analyzer (`pdn_emc.rs`).
//!
//! Runs in `< 1 ms` in pure safe Rust, implementing:
//! - **Hall §6.3 & §10.3 + Freescale AN2321**: 60-point logarithmic frequency sweep
//!   (`100 kHz – 1 GHz`) computing parallel RLC admittance of real decoupling networks
//!   (`C_pkg + ESR + L_pkg + L_plane(31.9*D*H/W)`) in parallel with interplane capacitance
//!   `C_plane = eps0 * er * A / H` (Johnson Eq. 12.5) to locate parallel anti-resonance peaks!
//! - **Howard Johnson §13.9**: 2D rectangular parallel-plate board cavity resonance modes
//!   `f_mn = (c / (2*sqrt(er))) * sqrt((m/Lx)^2 + (n/Ly)^2)`.
//! - **Hall §10.1**: Differential-mode DC-DC switching loop polygon area `A` via Green's theorem.

use autopcb_ir::{CanonicalBoard, ComponentId, LayerKind, NetId, PdnEmcSummary, Stackup};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

const C_MM_PER_S: f64 = 2.997_924_58e11;
const EPS0_F_PER_M: f64 = 8.854_187_817e-12;

/// Detailed frequency-domain PDN telemetry for one power rail.
#[derive(Clone, Debug)]
pub struct RailPdnResult {
    pub net_name: String,
    pub cap_count: usize,
    pub avg_cap_dist_mm: f32,
    pub peak_impedance_ohm: f32,
    pub peak_freq_mhz: f32,
    pub min_impedance_ohm: f32,
}

/// Complete PDN & board-level EMC analysis bundle.
#[derive(Clone, Debug)]
pub struct PdnEmcReport {
    pub summary: PdnEmcSummary,
    pub rails: Vec<RailPdnResult>,
}

/// Parses real capacitance in Farads from common schematic/BOM value strings
/// (`100nF`, `0.1uF`, `10u`, `22uF`, `1nF`, `100pF`, EIA `104`/`105`/`106`).
pub fn parse_capacitance_f(value: &str, is_bulk: bool) -> f64 {
    let s = value.trim().to_ascii_uppercase();
    // Extract first numeric token + unit suffix
    let mut num_str = String::new();
    let mut rest = String::new();
    let mut seen_digit = false;
    for ch in s.chars() {
        if ch.is_ascii_digit() || (ch == '.' && seen_digit) {
            if !rest.is_empty() {
                break;
            }
            num_str.push(ch);
            seen_digit = true;
        } else if seen_digit {
            if ch == ' ' || ch == '/' || ch == '_' || ch == '-' {
                if !rest.is_empty() {
                    break;
                }
                continue;
            }
            rest.push(ch);
        }
    }
    if let Ok(val) = num_str.parse::<f64>() {
        if val > 0.0 {
            if rest.starts_with('P') {
                return val * 1e-12;
            } else if rest.starts_with('N') {
                return val * 1e-9;
            } else if rest.starts_with('U') || rest.starts_with('Μ') || rest.starts_with('µ') {
                return val * 1e-6;
            } else if rest.starts_with('M') && !rest.starts_with("MHZ") {
                return val * 1e-3;
            } else if rest.is_empty() && num_str.len() == 3 {
                // 3-digit EIA code (e.g. 104 = 10 * 10^4 pF = 100 nF)
                let bytes = num_str.as_bytes();
                let sig = ((bytes[0] - b'0') as f64) * 10.0 + ((bytes[1] - b'0') as f64);
                let exp = (bytes[2] - b'0') as i32;
                if exp <= 7 {
                    return sig * 10.0f64.powi(exp) * 1e-12;
                }
            }
        }
    }
    if is_bulk {
        10e-6
    } else {
        100e-9
    }
}

/// Estimates package ESL (Henries) and ESR (Ohms) from footprint name (Freescale AN2321).
fn estimate_cap_esl_esr(footprint: &str, cap_f: f64) -> (f64, f64) {
    let fp = footprint.to_ascii_uppercase();
    let esl_nh = if fp.contains("0201") {
        0.35
    } else if fp.contains("0402") {
        0.50
    } else if fp.contains("0603") {
        0.70
    } else if fp.contains("0805") {
        0.95
    } else if fp.contains("1206") {
        1.25
    } else if fp.contains("BD") || fp.contains("ELEC") || fp.contains("RADIAL") {
        2.80
    } else {
        0.85
    };
    let esr_ohm = if cap_f >= 4.7e-6 {
        0.045
    } else if cap_f >= 0.47e-6 {
        0.030
    } else {
        0.060
    };
    (esl_nh * 1e-9, esr_ohm)
}

/// Runs frequency-domain PDN impedance sweep, parallel-plate cavity resonance check,
/// DC-DC switching loop area measurement, and GND via pitch audit on `board`.
pub fn analyze_pdn_and_emc(board: &CanonicalBoard) -> PdnEmcReport {
    let bbox = board.board_bbox();
    let (lx_mm, ly_mm) = bbox
        .map(|b| (b.width().to_mm_f64().max(5.0), b.height().to_mm_f64().max(5.0)))
        .unwrap_or((50.0, 50.0));

    // Extract dielectric permittivity and effective plane spacing H from stackup
    let mut er = Stackup::FR4_EPSILON_R as f64;
    let mut plane_h_mm = 1.53f64;
    for l in &board.stackup.layers {
        if l.kind != LayerKind::Copper {
            er = l.epsilon_r as f64;
            plane_h_mm = plane_h_mm.min(l.thickness.to_mm_f64().max(0.08));
        }
    }

    // 1. Howard Johnson §13.9 Parallel-Plate Board Cavity Resonance modes (MHz)
    let v_wave_mm_s = C_MM_PER_S / er.sqrt();
    let cavity_f10_mhz = ((v_wave_mm_s / (2.0 * lx_mm)) / 1e6) as f32;
    let cavity_f01_mhz = ((v_wave_mm_s / (2.0 * ly_mm)) / 1e6) as f32;

    // Interplane capacitance C_plane = eps0 * er * A / H (Johnson Eq. 12.5)
    let area_m2 = (lx_mm * 1e-3) * (ly_mm * 1e-3);
    let c_plane_f = EPS0_F_PER_M * er * area_m2 / (plane_h_mm * 1e-3).max(1e-4);

    // 2. Identify GND & Power nets
    let mut gnd_nets = HashSet::new();
    let mut power_nets = HashSet::new();
    for (nid, net) in &board.nets {
        let u = net.name.to_ascii_uppercase();
        if u == "GND" || u == "AGND" || u == "DGND" || u == "PGND" || u.ends_with("_GND") {
            gnd_nets.insert(nid);
        } else if !u.contains("SCL")
            && !u.contains("SDA")
            && !u.contains("TXD")
            && !u.contains("RXD")
            && !u.contains("INT")
            && !u.contains("CLK")
            && !u.contains("RST")
            && (u.starts_with('+')
                || u.contains("VCC")
                || u.contains("VDD")
                || u.contains("VBUS")
                || u.contains("VBAT")
                || u.contains("VLIBAT")
                || u.contains("3V3")
                || u.contains("3.3V")
                || u.contains("1.8V")
                || u.contains("5V"))
        {
            power_nets.insert(nid);
        }
    }

    struct DecapSample {
        pos: [f64; 2],
        c_f: f64,
        esl: f64,
        esr: f64,
    }
    // Map net -> active IC pin positions & decoupling capacitors
    let mut net_ic_pins: HashMap<NetId, Vec<[f64; 2]>> = HashMap::new();
    let mut net_caps: HashMap<NetId, Vec<DecapSample>> = HashMap::new();
    let mut inductors: Vec<(ComponentId, [f64; 2], Vec<NetId>)> = Vec::new();
    let mut comp_pos_by_net: HashMap<NetId, Vec<(ComponentId, [f64; 2])>> = HashMap::new();

    for (cid, comp) in &board.components {
        let des = comp.designator.to_ascii_uppercase();
        let pos = comp.origin.to_mm();
        let mut c_nets = Vec::new();
        for &pid in &comp.pads {
            if let Some(pad) = board.pads.get(pid) {
                if let Some(nid) = pad.net {
                    if !c_nets.contains(&nid) {
                        c_nets.push(nid);
                    }
                    if des.starts_with('U') && power_nets.contains(&nid) {
                        net_ic_pins.entry(nid).or_default().push(pad.position.to_mm());
                    }
                }
            }
        }
        for &nid in &c_nets {
            comp_pos_by_net.entry(nid).or_default().push((cid, pos));
        }
        if des.starts_with('L') && !des.starts_with("LED") && !des.starts_with("LS") {
            let fp_u = comp.footprint_name.to_ascii_uppercase();
            let val_u = comp.value.to_ascii_uppercase();
            // Only treat genuine power inductors (not 0201/0402 nH RF matching inductors) as DC-DC loops
            if !fp_u.contains("0402") && !fp_u.contains("0201") && !val_u.contains("NH") {
                inductors.push((cid, pos, c_nets.clone()));
            }
        }
        if des.starts_with('C') && !des.starts_with("CN") && !des.starts_with("CARD") {
            let has_gnd = c_nets.iter().any(|n| gnd_nets.contains(n));
            if has_gnd {
                for &nid in &c_nets {
                    if power_nets.contains(&nid) {
                        let is_bulk = comp.footprint_name.to_ascii_uppercase().contains("BD");
                        let c_f = parse_capacitance_f(&comp.value, is_bulk);
                        let (esl, esr) = estimate_cap_esl_esr(&comp.footprint_name, c_f);
                        net_caps.entry(nid).or_default().push(DecapSample {
                            pos,
                            c_f,
                            esl,
                            esr,
                        });
                    }
                }
            }
        }
    }

    // 3. 60-point log-spaced Frequency-Domain PDN Impedance Sweep (100 kHz – 1 GHz)
    let mut rails = Vec::new();
    let mut worst_peak_ohm = 0.0f32;
    let mut worst_peak_freq_mhz = 0.0f32;
    let mut worst_rail_name: Option<String> = None;

    for (&nid, caps) in &net_caps {
        if caps.is_empty() {
            continue;
        }
        let ic_pins = net_ic_pins.get(&nid);
        let mut branches: Vec<(f64, f64, f64)> = Vec::with_capacity(caps.len()); // (C, L_tot, ESR)
        let mut dist_sum = 0.0f64;

        for cap in caps {
            let d_mm = ic_pins
                .and_then(|pins| {
                    pins.iter()
                        .map(|p| (p[0] - cap.pos[0]).hypot(p[1] - cap.pos[1]))
                        .min_by(|a, b| a.total_cmp(b))
                })
                .unwrap_or(5.0)
                .clamp(0.5, 50.0);
            dist_sum += d_mm;
            // Hall §6.3 spreading inductance: L_plane ≈ 31.9 * D * H / W (nH, inches; assume W ≈ 4mm trace/pour)
            let l_plane_nh = 31.9 * (d_mm / 25.4) * (plane_h_mm.min(0.45) / 25.4) / (4.0 / 25.4);
            let l_tot = cap.esl + l_plane_nh * 1e-9;
            branches.push((cap.c_f, l_tot, cap.esr));
        }

        let mut peak_z = 0.0f64;
        let mut peak_f_hz = 1e6f64;
        let mut min_z = f64::MAX;

        // Sweep 100 kHz (1e5) -> 1 GHz (1e9) across 60 log steps
        let f_min = 1e5f64;
        let f_max = 1e9f64;
        let steps = 60usize;
        for s in 0..=steps {
            let frac = s as f64 / steps as f64;
            let f_hz = f_min * (f_max / f_min).powf(frac);
            let w = 2.0 * PI * f_hz;

            // Parallel admittance Y = j*w*C_plane_eff + sum_k 1 / (R_k + j*(w*L_k - 1/(w*C_k)))
            let mut y_re = 0.0f64;
            // Effective local plane capacitance seen by one rail (~25% of board area)
            let mut y_im = w * (c_plane_f * 0.25);

            for &(c_f, l_h, r_ohm) in &branches {
                let x = w * l_h - 1.0 / (w * c_f);
                let denom = r_ohm * r_ohm + x * x;
                y_re += r_ohm / denom;
                y_im += -x / denom;
            }
            let z_mag = 1.0 / y_re.hypot(y_im).max(1e-12);
            if z_mag < min_z {
                min_z = z_mag;
            }
            // Anti-resonance peak detection (above 1 MHz where ESL/C interactions live)
            if (1e6..=300e6).contains(&f_hz) && z_mag > peak_z {
                peak_z = z_mag;
                peak_f_hz = f_hz;
            }
        }

        let name = board.net_name(Some(nid)).to_string();
        if (peak_z as f32) > worst_peak_ohm {
            worst_peak_ohm = peak_z as f32;
            worst_peak_freq_mhz = (peak_f_hz / 1e6) as f32;
            worst_rail_name = Some(name.clone());
        }
        rails.push(RailPdnResult {
            net_name: name,
            cap_count: caps.len(),
            avg_cap_dist_mm: (dist_sum / caps.len() as f64) as f32,
            peak_impedance_ohm: peak_z as f32,
            peak_freq_mhz: (peak_f_hz / 1e6) as f32,
            min_impedance_ohm: min_z as f32,
        });
    }

    // 4. Hall §10.1 DC-DC Switching Loop Area `A` (mm^2) via convex polygon shoelace formula
    let mut max_loop_area = 0.0f64;
    for &(l_cid, l_pos, ref l_nets) in &inductors {
        let mut pts = vec![l_pos];
        for &nid in l_nets {
            if gnd_nets.contains(&nid) {
                continue;
            }
            if let Some(peers) = comp_pos_by_net.get(&nid) {
                if peers.len() > 8 {
                    continue;
                }
                for &(p_cid, p_pos) in peers {
                    if p_cid != l_cid && (p_pos[0] - l_pos[0]).hypot(p_pos[1] - l_pos[1]) <= 22.0 {
                        pts.push(p_pos);
                    }
                }
            }
        }
        if pts.len() >= 3 {
            let area = convex_hull_area_mm2(&pts);
            if area > max_loop_area {
                max_loop_area = area;
            }
        }
    }

    // 5. Average nearest-neighbor GND via pitch (mm)
    let gnd_vias: Vec<[f64; 2]> = board
        .vias
        .values()
        .filter(|v| v.net.is_some_and(|n| gnd_nets.contains(&n)))
        .map(|v| v.position.to_mm())
        .collect();
    let avg_gnd_via_pitch_mm = if gnd_vias.len() >= 2 {
        let sum: f64 = gnd_vias
            .iter()
            .enumerate()
            .map(|(i, a)| {
                gnd_vias
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
                    .min_by(|x, y| x.total_cmp(y))
                    .unwrap_or(0.0)
            })
            .sum();
        (sum / gnd_vias.len() as f64) as f32
    } else {
        0.0
    };

    let summary = PdnEmcSummary {
        cavity_f10_mhz,
        cavity_f01_mhz,
        worst_pdn_peak_ohm: worst_peak_ohm,
        worst_pdn_peak_freq_mhz: worst_peak_freq_mhz,
        worst_pdn_rail: worst_rail_name,
        power_rails_analyzed: rails.len() as u32,
        max_switching_loop_area_mm2: max_loop_area as f32,
        avg_gnd_via_pitch_mm,
    };

    PdnEmcReport { summary, rails }
}

/// Computes exact 2D convex hull polygon area (mm^2) via Andrew's monotone chain + Green's shoelace.
fn convex_hull_area_mm2(points: &[[f64; 2]]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0f64;
    for i in 0..lower.len() {
        let a = lower[i];
        let b = lower[(i + 1) % lower.len()];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * area2.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacitance_parser_handles_standard_and_eia_formats() {
        assert!((parse_capacitance_f("100nF", false) - 100e-9).abs() < 1e-12);
        assert!((parse_capacitance_f("0.1uF", false) - 100e-9).abs() < 1e-12);
        assert!((parse_capacitance_f("22u", true) - 22e-6).abs() < 1e-9);
        assert!((parse_capacitance_f("104", false) - 100e-9).abs() < 1e-12);
        assert!((parse_capacitance_f("10pF", false) - 10e-12).abs() < 1e-15);
    }

    #[test]
    fn cavity_resonance_matches_johnson_13_9_formula() {
        let mut board = CanonicalBoard::new("Cavity-Test", Stackup::jlcpcb_4l_jlc04161h());
        board.outline = autopcb_geom::PolygonWithHoles {
            outer: vec![
                autopcb_geom::Point2::from_mm(0.0, 0.0),
                autopcb_geom::Point2::from_mm(100.0, 0.0),
                autopcb_geom::Point2::from_mm(100.0, 50.0),
                autopcb_geom::Point2::from_mm(0.0, 50.0),
            ],
            holes: vec![],
        };
        let rep = analyze_pdn_and_emc(&board);
        // c / (2 * sqrt(4.4) * 100mm) ≈ 714 MHz; for 50mm ≈ 1429 MHz
        assert!(
            (680.0..=750.0).contains(&rep.summary.cavity_f10_mhz),
            "unexpected f10: {} MHz",
            rep.summary.cavity_f10_mhz
        );
        assert!(
            (1360.0..=1500.0).contains(&rep.summary.cavity_f01_mhz),
            "unexpected f01: {} MHz",
            rep.summary.cavity_f01_mhz
        );
    }
}
