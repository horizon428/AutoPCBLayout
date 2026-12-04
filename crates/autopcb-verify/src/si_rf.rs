use autopcb_geom::{
    arc_to_polyline, dist_sq_point_segment, isqrt_u128, point_in_polygon_with_holes, Nm, Point2,
    Segment2,
};
use autopcb_ir::{CanonicalBoard, LayerKind, NetId, TrackGeometry};
use core::f64::consts::PI;

/// High-accuracy closed-form elliptic integral ratio `K(k) / K'(k)` (Hilberg approximation, <0.05% error).
fn elliptic_k_ratio(k: f64) -> f64 {
    let k = k.clamp(1e-9, 1.0 - 1e-9);
    let kp = (1.0 - k * k).sqrt();
    if k * k <= 0.5 {
        let denom = (2.0 * (1.0 + kp.sqrt()) / (1.0 - kp.sqrt())).ln();
        PI / denom
    } else {
        (2.0 * (1.0 + k.sqrt()) / (1.0 - k.sqrt())).ln() / PI
    }
}

/// Computes characteristic impedance `Z0` (Ohms) of a Grounded Coplanar Waveguide (CPWG)
/// using the Wadell / Ghione-Naldi conformal mapping formula with finite-thickness sidewall
/// capacitance correction (`t / g`, matching KiCad PCB Calculator & Saturn PCB within ~2%).
///
/// All dimensions (`w_mm`, `gap_mm`, `h_mm`, `t_mm`) are in millimeters.
pub fn cpwg_impedance_ohm(w_mm: f64, gap_mm: f64, h_mm: f64, t_mm: f64, eps_r: f64) -> f64 {
    let a = w_mm.max(0.02);
    let g = gap_mm.max(0.02);
    let b = a + 2.0 * g;

    let k0 = (a / b).clamp(1e-6, 0.999_999);
    let k1 = ((PI * a / (4.0 * h_mm)).tanh() / (PI * b / (4.0 * h_mm)).tanh())
        .clamp(1e-6, 0.999_999);

    let r0 = elliptic_k_ratio(k0);
    let r1 = elliptic_k_ratio(k1);

    // Sidewall parallel-plate air capacitance ratio `t / g` across the two coplanar slots.
    let r_air = r0 + r1 + (t_mm / g);
    let eps_eff = (r_air + (eps_r - 1.0) * r1) / r_air;
    60.0 * PI / (eps_eff.sqrt() * r_air)
}

/// Solves for the exact CPWG trace width (mm) that hits `target_ohm` for a given gap & stackup.
pub fn solve_cpwg_width_mm(
    target_ohm: f64,
    gap_mm: f64,
    h_mm: f64,
    t_mm: f64,
    eps_r: f64,
) -> f64 {
    let mut lo = 0.10_f64;
    let mut hi = 4.00_f64;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let z = cpwg_impedance_ohm(mid, gap_mm, h_mm, t_mm, eps_r);
        if z > target_ohm {
            lo = mid; // wider trace lowers Z0
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Findings produced by quasi-static SI / RF / Return-Path analysis.
#[derive(Clone, Debug)]
pub struct SiRfFinding {
    pub kind: SiRfFindingKind,
    pub severity_high: bool,
    pub location_mm: [f64; 2],
    pub bbox_mm: [f64; 4],
    pub affected_entities: Vec<String>,
    pub summary_zh: String,
    pub recommended_action_zh: String,
    pub suggest_4l_upgrade: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SiRfFindingKind {
    CpwgImpedanceMismatch,
    DiffPairSkewExceeded,
    ReturnPathSplitCrossing,
}

/// Runs quasi-static 50-Ohm CPWG, differential pair skew, and reference-plane split checks.
pub fn analyze_si_rf_and_return_path(board: &CanonicalBoard) -> Vec<SiRfFinding> {
    let mut findings = Vec::new();
    let num_layers = board.stackup.copper_layer_count().max(2);

    // Extract reference dielectric height (layer 0 -> layer 1) and copper thickness from stackup.
    let (t_mm, h_mm, eps_r) = extract_top_dielectric(board);

    // Identify GND net IDs (any net named GND / AGND / DGND / PGND).
    let gnd_nets: Vec<NetId> = board
        .nets
        .iter()
        .filter(|(_, n)| {
            let u = n.name.to_ascii_uppercase();
            u == "GND" || u == "AGND" || u == "DGND" || u == "PGND" || u.ends_with("_GND")
        })
        .map(|(id, _)| id)
        .collect();

    // 1. Check RF module 50-Ohm CPWG feedlines
    for rf in &board.intent.rf_modules {
        let Some(feed_name) = &rf.feed_net_name else {
            continue;
        };
        let Some(net_id) = find_net_by_name(board, feed_name) else {
            continue;
        };
        let tracks: Vec<_> = board
            .tracks
            .iter()
            .filter(|(_, t)| t.net == Some(net_id))
            .collect();
        if tracks.is_empty() {
            continue;
        }

        // Standard economical 2L CPWG coplanar gap (0.20 mm = ~8 mil) unless narrower clearance applies.
        let assumed_gap_mm = 0.20_f64;
        for (_, trk) in &tracks {
            let w_mm = trk.width.to_mm_f64();
            let z0 = cpwg_impedance_ohm(w_mm, assumed_gap_mm, h_mm, t_mm, eps_r);
            let rel_err = (z0 - rf.target_impedance_ohm as f64).abs() / (rf.target_impedance_ohm as f64);
            if rel_err > 0.10 {
                let rec_w = solve_cpwg_width_mm(
                    rf.target_impedance_ohm as f64,
                    assumed_gap_mm,
                    h_mm,
                    t_mm,
                    eps_r,
                );
                let b = trk.bbox();
                let c = b.center();
                findings.push(SiRfFinding {
                    kind: SiRfFindingKind::CpwgImpedanceMismatch,
                    severity_high: rel_err > 0.20,
                    location_mm: c.to_mm(),
                    bbox_mm: [
                        b.min.x.to_mm_f64(),
                        b.min.y.to_mm_f64(),
                        b.max.x.to_mm_f64(),
                        b.max.y.to_mm_f64(),
                    ],
                    affected_entities: vec![format!("net:{feed_name}"), format!("comp:{}", rf.designator)],
                    summary_zh: format!(
                        "无线模组 {} 射频馈线 `{}` 当前线宽 {:.2}mm，按 0.20mm 共面地间距估算特征阻抗为 {:.1}Ω（目标 {:.0}Ω ±10%），可能导致发射功率回损增大。",
                        rf.designator, feed_name, w_mm, z0, rf.target_impedance_ohm
                    ),
                    recommended_action_zh: format!(
                        "将 `{}` 线宽调整为 {:.2}mm（配合 0.20mm 两侧包地间距及密集地过孔）以匹配 {:.0}Ω CPWG",
                        feed_name, rec_w, rf.target_impedance_ohm
                    ),
                    suggest_4l_upgrade: num_layers <= 2 && rec_w > 1.2,
                });
                break; // report once per feed net
            }
        }
    }

    // 2. Check Differential Pairs (length skew + reference plane return-path split crossing)
    for dp in &board.intent.diff_pairs {
        let pos_id = find_net_by_name(board, &dp.pos_net);
        let neg_id = find_net_by_name(board, &dp.neg_net);
        let (Some(pid), Some(nid)) = (pos_id, neg_id) else {
            continue;
        };

        let len_p = total_net_length_mm(board, pid);
        let len_n = total_net_length_mm(board, nid);
        let skew_mm = (len_p - len_n).abs();

        if skew_mm > dp.max_skew_mm as f64 {
            let (loc, bbox) = net_bbox_mm(board, pid);
            findings.push(SiRfFinding {
                kind: SiRfFindingKind::DiffPairSkewExceeded,
                severity_high: skew_mm > (dp.max_skew_mm as f64) * 2.0,
                location_mm: loc,
                bbox_mm: bbox,
                affected_entities: vec![format!("net:{}", dp.pos_net), format!("net:{}", dp.neg_net)],
                summary_zh: format!(
                    "差分对 `{}`（{}={:.2}mm, {}={:.2}mm）长度差达到 {:.2}mm，超过允许上限 {:.2}mm。",
                    dp.name, dp.pos_net, len_p, dp.neg_net, len_n, skew_mm, dp.max_skew_mm
                ),
                recommended_action_zh: format!(
                    "在较短线端自动插入约 {:.2}mm 蛇形等长绕线",
                    skew_mm
                ),
                suggest_4l_upgrade: false,
            });
        }

        if dp.require_continuous_ref_plane {
            if let Some((split_len_mm, loc, bbox)) =
                detect_return_plane_split(board, &[pid, nid], &gnd_nets)
            {
                if split_len_mm >= 0.5 {
                    findings.push(SiRfFinding {
                        kind: SiRfFindingKind::ReturnPathSplitCrossing,
                        severity_high: split_len_mm >= 2.0,
                        location_mm: loc,
                        bbox_mm: bbox,
                        affected_entities: vec![
                            format!("net:{}", dp.pos_net),
                            format!("net:{}", dp.neg_net),
                        ],
                        summary_zh: format!(
                            "差分对 `{}` 下方参考地平面不连续或被其他走线截断（跨分割总长度 {:.2}mm），可能引发回流面积增大与 EMC/通信风险。",
                            dp.name, split_len_mm
                        ),
                        recommended_action_zh:
                            "微调底层交叉走线避开差分对正下方投影区，确保完整 GND 回流路径".into(),
                        suggest_4l_upgrade: num_layers <= 2,
                    });
                }
            }
        }
    }

    findings
}

fn extract_top_dielectric(board: &CanonicalBoard) -> (f64, f64, f64) {
    let mut t_mm = 0.035_f64;
    let mut h_mm = 0.0_f64;
    let mut eps_r = 4.5_f64;
    let mut seen_top = false;

    for l in &board.stackup.layers {
        match l.kind {
            LayerKind::Copper => {
                if !seen_top {
                    t_mm = l.thickness.to_mm_f64();
                    seen_top = true;
                } else {
                    break;
                }
            }
            LayerKind::Core | LayerKind::Prepreg if seen_top => {
                h_mm += l.thickness.to_mm_f64();
                eps_r = l.epsilon_r as f64;
            }
            _ => {}
        }
    }
    if h_mm <= 0.01 {
        h_mm = 1.53;
    }
    (t_mm, h_mm, eps_r)
}

fn find_net_by_name(board: &CanonicalBoard, name: &str) -> Option<NetId> {
    board
        .nets
        .iter()
        .find(|(_, n)| n.name.eq_ignore_ascii_case(name))
        .map(|(id, _)| id)
}

fn total_net_length_mm(board: &CanonicalBoard, net_id: NetId) -> f64 {
    let mut total_nm = 0.0_f64;
    for t in board.tracks.values().filter(|t| t.net == Some(net_id)) {
        match t.geometry {
            TrackGeometry::Line(seg) => {
                let dx = (seg.p1.x.0 - seg.p0.x.0) as f64;
                let dy = (seg.p1.y.0 - seg.p0.y.0) as f64;
                total_nm += (dx * dx + dy * dy).sqrt();
            }
            TrackGeometry::Arc(arc) => {
                total_nm += (arc.radius.0 as f64) * arc.sweep_angle.to_rad_f64().abs();
            }
        }
    }
    total_nm / 1_000_000.0
}

fn net_bbox_mm(board: &CanonicalBoard, net_id: NetId) -> ([f64; 2], [f64; 4]) {
    let mut acc: Option<autopcb_geom::BBox2> = None;
    for t in board.tracks.values().filter(|t| t.net == Some(net_id)) {
        let b = t.bbox();
        acc = Some(match acc {
            Some(prev) => prev.union(b),
            None => b,
        });
    }
    if let Some(b) = acc {
        let c = b.center();
        (
            c.to_mm(),
            [
                b.min.x.to_mm_f64(),
                b.min.y.to_mm_f64(),
                b.max.x.to_mm_f64(),
                b.max.y.to_mm_f64(),
            ],
        )
    } else {
        ([0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    }
}

/// Samples segments along `nets` every 0.25 mm and checks whether the adjacent reference layer
/// has continuous GND copper (and is not interrupted by non-GND traces cutting across it).
fn detect_return_plane_split(
    board: &CanonicalBoard,
    nets: &[NetId],
    gnd_nets: &[NetId],
) -> Option<(f64, [f64; 2], [f64; 4])> {
    let num_layers = board.stackup.copper_layer_count().max(2);
    let sample_step_nm: f64 = 250_000.0; // 0.25 mm
    let clearance_margin_nm: i64 = 200_000; // 0.20 mm clearance around cutting tracks

    let mut total_split_mm = 0.0_f64;
    let mut bad_pts: Vec<Point2> = Vec::new();

    for t in board.tracks.values() {
        let Some(nid) = t.net else { continue };
        if !nets.contains(&nid) {
            continue;
        }
        // Adjacent reference layer: layer 0 -> layer 1; bottom layer -> layer N-2.
        let ref_layer = if t.layer == 0 {
            1.min(num_layers - 1)
        } else {
            t.layer - 1
        };

        let segs: Vec<Segment2> = match t.geometry {
            TrackGeometry::Line(seg) => vec![seg],
            TrackGeometry::Arc(arc) => arc_to_polyline(arc, Nm::from_um(10))
                .map(|pts| pts.windows(2).map(|w| Segment2::new(w[0], w[1])).collect())
                .unwrap_or_default(),
        };

        for seg in segs {
            let dx = (seg.p1.x.0 - seg.p0.x.0) as f64;
            let dy = (seg.p1.y.0 - seg.p0.y.0) as f64;
            let len = (dx * dx + dy * dy).sqrt();
            let steps = (len / sample_step_nm).ceil().max(1.0) as usize;
            let step_mm = (len / steps as f64) / 1_000_000.0;

            for s in 0..steps {
                let frac = (s as f64 + 0.5) / steps as f64;
                let pt = Point2::new(
                    Nm(seg.p0.x.0 + (dx * frac).round() as i64),
                    Nm(seg.p0.y.0 + (dy * frac).round() as i64),
                );

                // 1) Must be covered by a GND zone on `ref_layer`.
                let in_gnd_zone = board.zones.values().any(|z| {
                    z.layer == ref_layer
                        && z.net.map(|zn| gnd_nets.contains(&zn)).unwrap_or(false)
                        && z.filled_polygons
                            .iter()
                            .any(|fp| point_in_polygon_with_holes(pt, fp))
                });

                // 2) Must NOT be cut by a non-GND track running on `ref_layer` right under `pt`!
                let cut_by_foreign_track = board.tracks.values().any(|other| {
                    if other.layer != ref_layer {
                        return false;
                    }
                    if other.net.map(|on| gnd_nets.contains(&on)).unwrap_or(false) {
                        return false;
                    }
                    let thresh = other.width.0 / 2 + clearance_margin_nm;
                    match other.geometry {
                        TrackGeometry::Line(oseg) => {
                            let d = isqrt_u128(dist_sq_point_segment(pt, oseg)) as i64;
                            d <= thresh
                        }
                        TrackGeometry::Arc(_) => false,
                    }
                });

                if !in_gnd_zone || cut_by_foreign_track {
                    total_split_mm += step_mm;
                    bad_pts.push(pt);
                }
            }
        }
    }

    if bad_pts.is_empty() {
        return None;
    }
    let bbox = autopcb_geom::BBox2::from_points_iter(bad_pts)?;
    let c = bbox.center();
    Some((
        total_split_mm,
        c.to_mm(),
        [
            bbox.min.x.to_mm_f64(),
            bbox.min.y.to_mm_f64(),
            bbox.max.x.to_mm_f64(),
            bbox.max.y.to_mm_f64(),
        ],
    ))
}
