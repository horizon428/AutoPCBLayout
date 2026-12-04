use crate::error::IoError;
use autopcb_geom::{arc_to_polyline, MicroDeg, Nm, PadShape, Point2, Segment2};
use autopcb_ir::{BoardSide, CanonicalBoard, Pad, TrackGeometry};
use std::collections::BTreeMap;

/// Exact 1 nm Gerber integer coordinate format (`%FSLAX46Y46*%` in mm => 1 unit = 1 nm).
#[inline]
fn g_xy(p: Point2) -> String {
    format!("X{}Y{}", p.x.0, p.y.0)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ApertureKey {
    Circle(i64),
    Rect(i64, i64),
    Obround(i64, i64),
}

struct ApertureTable {
    map: BTreeMap<ApertureKey, u32>,
    next_id: u32,
}

impl ApertureTable {
    fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            next_id: 10,
        }
    }

    fn get_or_insert(&mut self, key: ApertureKey) -> u32 {
        if let Some(&id) = self.map.get(&key) {
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.map.insert(key, id);
        id
    }

    fn emit_definitions(&self, out: &mut String) {
        let mut by_id: Vec<(u32, &ApertureKey)> = self.map.iter().map(|(k, &v)| (v, k)).collect();
        by_id.sort_unstable_by_key(|(id, _)| *id);
        for (id, key) in by_id {
            match key {
                ApertureKey::Circle(d) => {
                    out.push_str(&format!("%ADD{id}C,{:.6}*%\n", Nm(*d).to_mm_f64()));
                }
                ApertureKey::Rect(w, h) => {
                    out.push_str(&format!(
                        "%ADD{id}R,{:.6}X{:.6}*%\n",
                        Nm(*w).to_mm_f64(),
                        Nm(*h).to_mm_f64()
                    ));
                }
                ApertureKey::Obround(w, h) => {
                    out.push_str(&format!(
                        "%ADD{id}O,{:.6}X{:.6}*%\n",
                        Nm(*w).to_mm_f64(),
                        Nm(*h).to_mm_f64()
                    ));
                }
            }
        }
    }
}

/// Emits a Gerber X2 copper layer file (`F.Cu`, `B.Cu`, `In*.Cu`).
pub fn emit_copper_gerber(
    board: &CanonicalBoard,
    layer_idx: u8,
    total_copper_layers: u8,
) -> Result<String, IoError> {
    let mut apertures = ApertureTable::new();
    let mut body = String::new();
    let mut active_ap: Option<u32> = None;

    let mut select_ap = |body: &mut String, ap: u32| {
        if active_ap != Some(ap) {
            body.push_str(&format!("D{ap}*\n"));
            active_ap = Some(ap);
        }
    };

    // 1. Filled copper zones first (rendered as Gerber regions G36..G37).
    for zone in board.zones.values().filter(|z| z.layer == layer_idx) {
        for poly in &zone.filled_polygons {
            emit_region_polygon(&mut body, &poly.outer);
            if !poly.holes.is_empty() {
                body.push_str("%LPC*%\n");
                for hole in &poly.holes {
                    emit_region_polygon(&mut body, hole);
                }
                body.push_str("%LPD*%\n");
            }
        }
    }

    // 2. Routed copper tracks (segments and bounded-error arcs).
    for track in board.tracks.values().filter(|t| t.layer == layer_idx) {
        let ap = apertures.get_or_insert(ApertureKey::Circle(track.width.0.max(1_000)));
        select_ap(&mut body, ap);
        match track.geometry {
            TrackGeometry::Line(seg) => {
                body.push_str(&format!("{}D02*\n{}D01*\n", g_xy(seg.p0), g_xy(seg.p1)));
            }
            TrackGeometry::Arc(arc) => {
                let pts = arc_to_polyline(arc, Nm::from_um(5))?;
                if let Some((&first, rest)) = pts.split_first() {
                    body.push_str(&format!("{}D02*\n", g_xy(first)));
                    for &pt in rest {
                        body.push_str(&format!("{}D01*\n", g_xy(pt)));
                    }
                }
            }
        }
    }

    // 3. Vias touching this copper layer.
    for via in board.vias.values() {
        if via.copper_layers().contains(layer_idx) {
            let ap = apertures.get_or_insert(ApertureKey::Circle(via.outer_diameter.0.max(1_000)));
            select_ap(&mut body, ap);
            body.push_str(&format!("{}D03*\n", g_xy(via.position)));
        }
    }

    // 4. Pads touching this copper layer.
    for pad in board.pads.values() {
        if pad.copper_layers.contains(layer_idx) {
            emit_pad(&mut body, &mut apertures, &mut active_ap, pad, Nm::ZERO);
        }
    }

    let side_tag = if layer_idx == 0 {
        "Top"
    } else if layer_idx + 1 == total_copper_layers {
        "Bot"
    } else {
        "Inr"
    };
    let file_fn = format!("Copper,L{},{side_tag}", layer_idx + 1);
    Ok(wrap_gerber_x2(&file_fn, &apertures, &body))
}

/// Emits a Gerber X2 solder mask opening layer (`F.Mask` or `B.Mask`).
pub fn emit_solder_mask_gerber(board: &CanonicalBoard, side: BoardSide) -> String {
    let mut apertures = ApertureTable::new();
    let mut body = String::new();
    let mut active_ap: Option<u32> = None;

    let layer_idx = match side {
        BoardSide::Top => 0,
        BoardSide::Bottom => board.stackup.copper_layer_count().saturating_sub(1),
    };

    for pad in board.pads.values() {
        if pad.copper_layers.contains(layer_idx) {
            // Default 50 um solder mask expansion if pad margin is 0.
            let expansion = if pad.solder_mask_margin.0 > 0 {
                pad.solder_mask_margin
            } else {
                Nm::from_um(50)
            };
            emit_pad(&mut body, &mut apertures, &mut active_ap, pad, expansion);
        }
    }

    let file_fn = match side {
        BoardSide::Top => "Soldermask,Top",
        BoardSide::Bottom => "Soldermask,Bot",
    };
    wrap_gerber_x2(file_fn, &apertures, &body)
}

/// Emits a Gerber X2 silkscreen (legend) layer (`F.SilkS` or `B.SilkS`).
pub fn emit_silkscreen_gerber(board: &CanonicalBoard, side: BoardSide) -> String {
    let mut apertures = ApertureTable::new();
    let mut body = String::new();
    let mut active_ap: Option<u32> = None;

    for item in board.silkscreen.iter().filter(|s| s.side == side) {
        let ap = apertures.get_or_insert(ApertureKey::Circle(item.stroke_width.0.max(100_000)));
        if active_ap != Some(ap) {
            body.push_str(&format!("D{ap}*\n"));
            active_ap = Some(ap);
        }
        for &Segment2 { p0, p1 } in &item.segments {
            body.push_str(&format!("{}D02*\n{}D01*\n", g_xy(p0), g_xy(p1)));
        }
    }

    let file_fn = match side {
        BoardSide::Top => "Legend,Top",
        BoardSide::Bottom => "Legend,Bot",
    };
    wrap_gerber_x2(file_fn, &apertures, &body)
}

/// Emits the Gerber X2 board outline (`Edge.Cuts` / `Profile,NP`).
pub fn emit_profile_gerber(board: &CanonicalBoard) -> String {
    let mut apertures = ApertureTable::new();
    let mut body = String::new();
    let stroke_ap = apertures.get_or_insert(ApertureKey::Circle(100_000)); // 0.1 mm profile stroke
    body.push_str(&format!("D{stroke_ap}*\n"));

    emit_stroked_ring(&mut body, &board.outline.outer);
    for hole in &board.outline.holes {
        emit_stroked_ring(&mut body, hole);
    }

    wrap_gerber_x2("Profile,NP", &apertures, &body)
}

fn emit_stroked_ring(body: &mut String, ring: &[Point2]) {
    if ring.len() < 2 {
        return;
    }
    body.push_str(&format!("{}D02*\n", g_xy(ring[0])));
    for &p in ring.iter().skip(1) {
        body.push_str(&format!("{}D01*\n", g_xy(p)));
    }
    body.push_str(&format!("{}D01*\n", g_xy(ring[0])));
}

fn emit_region_polygon(body: &mut String, ring: &[Point2]) {
    if ring.len() < 3 {
        return;
    }
    body.push_str("G36*\n");
    body.push_str(&format!("{}D02*\n", g_xy(ring[0])));
    for &p in ring.iter().skip(1) {
        body.push_str(&format!("{}D01*\n", g_xy(p)));
    }
    body.push_str(&format!("{}D01*\n", g_xy(ring[0])));
    body.push_str("G37*\n");
}

fn emit_pad(
    body: &mut String,
    apertures: &mut ApertureTable,
    active_ap: &mut Option<u32>,
    pad: &Pad,
    expand: Nm,
) {
    let rot_norm = pad.rotation.normalized().0;
    let is_0_180 = rot_norm == 0 || rot_norm == 180_000_000;
    let is_90_270 = rot_norm == 90_000_000 || rot_norm == 270_000_000;
    let d_exp = Nm(expand.0 * 2);

    match &pad.shape {
        PadShape::Circle { diameter } => {
            let ap = apertures.get_or_insert(ApertureKey::Circle((*diameter + d_exp).0.max(1_000)));
            if *active_ap != Some(ap) {
                body.push_str(&format!("D{ap}*\n"));
                *active_ap = Some(ap);
            }
            body.push_str(&format!("{}D03*\n", g_xy(pad.position)));
        }
        PadShape::Rect { width, height } if is_0_180 || is_90_270 => {
            let (w, h) = if is_90_270 {
                (*height + d_exp, *width + d_exp)
            } else {
                (*width + d_exp, *height + d_exp)
            };
            let ap = apertures.get_or_insert(ApertureKey::Rect(w.0.max(1_000), h.0.max(1_000)));
            if *active_ap != Some(ap) {
                body.push_str(&format!("D{ap}*\n"));
                *active_ap = Some(ap);
            }
            body.push_str(&format!("{}D03*\n", g_xy(pad.position)));
        }
        PadShape::Oval { width, height } if is_0_180 || is_90_270 => {
            let (w, h) = if is_90_270 {
                (*height + d_exp, *width + d_exp)
            } else {
                (*width + d_exp, *height + d_exp)
            };
            let ap = apertures.get_or_insert(ApertureKey::Obround(w.0.max(1_000), h.0.max(1_000)));
            if *active_ap != Some(ap) {
                body.push_str(&format!("D{ap}*\n"));
                *active_ap = Some(ap);
            }
            body.push_str(&format!("{}D03*\n", g_xy(pad.position)));
        }
        PadShape::Rect { width, height } | PadShape::Oval { width, height } => {
            let pts = rotated_rect_points(pad.position, *width + d_exp, *height + d_exp, pad.rotation);
            emit_region_polygon(body, &pts);
        }
        PadShape::RoundRect {
            width,
            height,
            corner_radius,
        } => {
            let pts = rotated_roundrect_points(
                pad.position,
                *width + d_exp,
                *height + d_exp,
                *corner_radius + expand,
                pad.rotation,
            );
            emit_region_polygon(body, &pts);
        }
        PadShape::CustomPolygon { outline } => {
            let pts: Vec<Point2> = outline
                .iter()
                .map(|&p| pad.position + p.rotate(pad.rotation))
                .collect();
            emit_region_polygon(body, &pts);
        }
    }
}

fn rotated_rect_points(center: Point2, width: Nm, height: Nm, rot: MicroDeg) -> [Point2; 4] {
    let hw = Nm(width.0 / 2);
    let hh = Nm(height.0 / 2);
    [
        center + Point2::new(-hw, -hh).rotate(rot),
        center + Point2::new(hw, -hh).rotate(rot),
        center + Point2::new(hw, hh).rotate(rot),
        center + Point2::new(-hw, hh).rotate(rot),
    ]
}

fn rotated_roundrect_points(
    center: Point2,
    width: Nm,
    height: Nm,
    corner_r: Nm,
    rot: MicroDeg,
) -> Vec<Point2> {
    let hw = width.0 as f64 * 0.5;
    let hh = height.0 as f64 * 0.5;
    let r = (corner_r.0 as f64).clamp(0.0, hw.min(hh));
    if r < 1_000.0 {
        return rotated_rect_points(center, width, height, rot).to_vec();
    }
    let corners = [
        (hw - r, hh - r, 0.0_f64),
        (-(hw - r), hh - r, core::f64::consts::FRAC_PI_2),
        (-(hw - r), -(hh - r), core::f64::consts::PI),
        (hw - r, -(hh - r), 3.0 * core::f64::consts::FRAC_PI_2),
    ];
    let steps = 4usize;
    let mut pts = Vec::with_capacity(4 * (steps + 1));
    for (cx, cy, a0) in corners {
        for s in 0..=steps {
            let a = a0 + core::f64::consts::FRAC_PI_2 * (s as f64 / steps as f64);
            let (sa, ca) = a.sin_cos();
            let local = Point2::new(Nm((cx + r * ca).round() as i64), Nm((cy + r * sa).round() as i64));
            pts.push(center + local.rotate(rot));
        }
    }
    pts
}

fn wrap_gerber_x2(file_function: &str, apertures: &ApertureTable, body: &str) -> String {
    let mut out = String::with_capacity(body.len() + 512);
    out.push_str("%TF.GenerationSoftware,AutoPCB,Compiler,0.1.0*%\n");
    out.push_str("%TF.Part,Single*%\n");
    out.push_str(&format!("%TF.FileFunction,{file_function}*%\n"));
    out.push_str("%FSLAX46Y46*%\n");
    out.push_str("%MOMM*%\n");
    out.push_str("%LPD*%\n");
    apertures.emit_definitions(&mut out);
    out.push_str("G01*\n");
    out.push_str(body);
    out.push_str("M02*\n");
    out
}
