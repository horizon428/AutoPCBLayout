pub mod epru;

use crate::error::IoError;
use crate::traits::{BoardExporter, BoardImporter};
use autopcb_geom::{
    arc_from_three_points, ensure_ccw, ensure_cw, signed_area_2x, DrillSpec, MicroDeg, Nm,
    PadShape, Point2, PolygonWithHoles, Segment2,
};
use autopcb_ir::{
    BoardSide, CanonicalBoard, Component, ComponentId, CopperLayerMask, CopperZone, KeepoutKind,
    KeepoutRegion, Net, NetId, Pad, Stackup, Track, TrackGeometry, Via,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

/// EasyEDA Pro standard layer identifiers.
const EPRO_LAYER_TOP: i64 = 1;
const EPRO_LAYER_BOTTOM: i64 = 2;
const EPRO_LAYER_OUTLINE: i64 = 11;
const EPRO_LAYER_MULTI: i64 = 12;
const EPRO_LAYER_INNER_START: i64 = 15;
const EPRO_LAYER_KEEPOUT: i64 = 47;

/// Bidirectional EasyEDA Pro (立创 EDA 专业版 `.epro`) ZIP + NDJSON adapter.
///
/// Natively extracts `Supplier Part` / `LCSC Part` (`Cxxxxx`) for downstream BOM & semantic analysis.
#[derive(Copy, Clone, Debug, Default)]
pub struct EproAdapter;

impl BoardImporter for EproAdapter {
    fn format_name(&self) -> &'static str {
        "EasyEDA Pro (.epro)"
    }

    fn detect(&self, path: &Path) -> bool {
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("epro") || e.eq_ignore_ascii_case("epro2"))
            .unwrap_or(false)
    }

    fn import(&self, path: &Path) -> Result<CanonicalBoard, IoError> {
        let file = File::open(path)?;
        let mut board = parse_epro_reader(file)?;
        board.metadata.source_format = Some(BoardImporter::format_name(self).to_string());
        board.metadata.source_path = Some(path.display().to_string());
        Ok(board)
    }
}

impl BoardExporter for EproAdapter {
    fn format_name(&self) -> &'static str {
        "EasyEDA Pro (.epro)"
    }

    fn export(&self, board: &CanonicalBoard, out_path: &Path) -> Result<(), IoError> {
        let bytes = write_epro_bytes(board)?;
        std::fs::write(out_path, bytes)?;
        Ok(())
    }
}

/// Parses an `.epro` ZIP archive from any `Read + Seek` stream (file or in-memory buffer).
pub fn parse_epro_reader<R: Read + std::io::Seek>(reader: R) -> Result<CanonicalBoard, IoError> {
    let mut archive = ZipArchive::new(reader)?;

    let mut project_title = "EasyEDA Pro Import".to_string();
    let mut epcb_text: Option<String> = None;
    let mut epru_text: Option<String> = None;
    let mut device_lcsc_map: HashMap<String, String> = HashMap::new();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let name = entry.name().to_string();

        if name.eq_ignore_ascii_case("project.json") || name.eq_ignore_ascii_case("project2.json") {
            let mut s = String::new();
            entry.read_to_string(&mut s)?;
            if let Ok(v) = serde_json::from_str::<Value>(&s) {
                if let Some(t) = v.get("title").and_then(Value::as_str) {
                    project_title = t.to_string();
                }
                if let Some(devices) = v.get("devices").and_then(Value::as_object) {
                    for (dev_id, dev_obj) in devices {
                        if let Some(lcsc) = extract_lcsc_from_json(dev_obj) {
                            device_lcsc_map.insert(dev_id.clone(), lcsc);
                        }
                    }
                }
            }
        } else if name.to_ascii_lowercase().ends_with(".epru") && epru_text.is_none() {
            let mut s = String::new();
            entry.read_to_string(&mut s)?;
            epru_text = Some(s);
        } else if name.to_ascii_lowercase().ends_with(".epcb") && epcb_text.is_none() {
            let mut s = String::new();
            entry.read_to_string(&mut s)?;
            epcb_text = Some(s);
        } else if name.to_ascii_lowercase().starts_with("device/")
            && name.to_ascii_lowercase().ends_with(".json")
        {
            let mut s = String::new();
            entry.read_to_string(&mut s)?;
            if let Ok(v) = serde_json::from_str::<Value>(&s) {
                let stem = Path::new(&name)
                    .file_stem()
                    .and_then(|x| x.to_str())
                    .unwrap_or("")
                    .to_string();
                if let Some(lcsc) = extract_lcsc_from_json(&v) {
                    device_lcsc_map.insert(stem, lcsc);
                }
            }
        }
    }

    if let Some(epru) = epru_text {
        return epru::parse_epru_stream(&epru, &project_title);
    }

    let epcb = epcb_text.ok_or_else(|| IoError::InvalidFormat {
        format: "epro",
        message: "archive does not contain a PCB/*.epcb or *.epru file".to_string(),
    })?;

    let mut board = parse_epcb_ndjson(&epcb, &device_lcsc_map)?;
    if board.metadata.title.is_empty() || board.metadata.title == "EasyEDA Pro Import" {
        board.metadata.title = project_title;
    }
    Ok(board)
}

/// Parses an `.epro` ZIP archive directly from an in-memory byte slice.
pub fn parse_epro_bytes(bytes: &[u8]) -> Result<CanonicalBoard, IoError> {
    parse_epro_reader(Cursor::new(bytes))
}

fn extract_lcsc_from_json(v: &Value) -> Option<String> {
    let attrs = v.get("attributes").unwrap_or(v);
    for key in ["Supplier Part", "LCSC Part", "LCSC", "lcsc_part"] {
        if let Some(val) = attrs.get(key).and_then(Value::as_str) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Parses EasyEDA Pro `.epcb` newline-delimited JSON array records into `CanonicalBoard`.
pub fn parse_epcb_ndjson(
    epcb: &str,
    device_lcsc_map: &HashMap<String, String>,
) -> Result<CanonicalBoard, IoError> {
    let mut records: Vec<Vec<Value>> = Vec::new();
    for line in epcb.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)?;
        if let Value::Array(arr) = val {
            if !arr.is_empty() {
                records.push(arr);
            }
        }
    }

    // Pass 1: discover coordinate unit & copper layer count.
    let mut unit_scale_nm: f64 = 25_400.0; // default EasyEDA Pro base unit: 1 mil = 25_400 nm
    let mut inner_layer_count: u8 = 0;
    let mut title = "EasyEDA Pro Import".to_string();

    for rec in &records {
        let kind = rec[0].as_str().unwrap_or("");
        match kind {
            "HEAD" => {
                if let Some(obj) = rec.get(1).and_then(Value::as_object) {
                    if let Some(u) = obj.get("unit").and_then(Value::as_str) {
                        unit_scale_nm = match u.to_ascii_lowercase().as_str() {
                            "mm" => 1_000_000.0,
                            "10mil" => 254_000.0,
                            "um" => 1_000.0,
                            _ => 25_400.0, // "mil"
                        };
                    }
                    if let Some(t) = obj.get("title").and_then(Value::as_str) {
                        title = t.to_string();
                    }
                }
            }
            "LAYER" => {
                if let Some(lid) = rec.get(1).and_then(Value::as_i64) {
                    if (EPRO_LAYER_INNER_START..EPRO_LAYER_KEEPOUT).contains(&lid) {
                        inner_layer_count = inner_layer_count.saturating_add(1);
                    }
                }
            }
            _ => {}
        }
    }

    let num_copper = (2 + inner_layer_count).max(2);
    let stackup = if num_copper >= 4 {
        Stackup::jlcpcb_4l_jlc04161h()
    } else {
        Stackup::jlcpcb_2l_1_6mm_1oz()
    };
    let mut board = CanonicalBoard::new(title, stackup);

    let to_nm = |v: f64| Nm((v * unit_scale_nm).round() as i64);
    let to_pt = |x: f64, y: f64| Point2::new(to_nm(x), to_nm(y));

    let map_copper_layer = |lid: i64| -> Option<u8> {
        if lid == EPRO_LAYER_TOP {
            Some(0)
        } else if lid == EPRO_LAYER_BOTTOM {
            Some(num_copper - 1)
        } else if (EPRO_LAYER_INNER_START..EPRO_LAYER_KEEPOUT).contains(&lid) {
            let idx = (lid - EPRO_LAYER_INNER_START + 1) as u8;
            (idx < num_copper - 1).then_some(idx)
        } else {
            None
        }
    };

    let mut net_by_name: HashMap<String, NetId> = HashMap::new();
    let mut ensure_net = |board: &mut CanonicalBoard, name: &str| -> Option<NetId> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(&id) = net_by_name.get(trimmed) {
            return Some(id);
        }
        let id = board.nets.insert(Net {
            name: trimmed.to_string(),
            class_name: None,
        });
        net_by_name.insert(trimmed.to_string(), id);
        Some(id)
    };

    // Pass 2: nets & components first (so ATTR and PAD can attach by parent string ID).
    let mut comp_by_epro_id: HashMap<String, ComponentId> = HashMap::new();
    for rec in &records {
        let kind = rec[0].as_str().unwrap_or("");
        match kind {
            "NET" => {
                if let Some(name) = rec.get(1).and_then(Value::as_str) {
                    ensure_net(&mut board, name);
                }
            }
            "COMPONENT" => {
                // ["COMPONENT", id, layer_id, x, y, rot_deg, {optional attrs}]
                let epro_id = rec.get(1).and_then(Value::as_str).unwrap_or("").to_string();
                let lid = rec.get(2).and_then(Value::as_i64).unwrap_or(EPRO_LAYER_TOP);
                let x = rec.get(3).and_then(Value::as_f64).unwrap_or(0.0);
                let y = rec.get(4).and_then(Value::as_f64).unwrap_or(0.0);
                let rot = rec.get(5).and_then(Value::as_f64).unwrap_or(0.0);

                let attrs = rec.get(6);
                let designator = attrs
                    .and_then(|a| a.get("Designator").and_then(Value::as_str))
                    .unwrap_or("")
                    .to_string();
                let value = attrs
                    .and_then(|a| {
                        a.get("Value")
                            .or_else(|| a.get("Name"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("")
                    .to_string();
                let footprint_name = attrs
                    .and_then(|a| a.get("Footprint").and_then(Value::as_str))
                    .unwrap_or("")
                    .to_string();
                let mut lcsc_part = attrs.and_then(extract_lcsc_from_json);
                if lcsc_part.is_none() {
                    if let Some(dev_uuid) = attrs.and_then(|a| a.get("Device").and_then(Value::as_str))
                    {
                        lcsc_part = device_lcsc_map.get(dev_uuid).cloned();
                    }
                }

                let cid = board.components.insert(Component {
                    designator,
                    value,
                    footprint_name,
                    lcsc_part,
                    side: if lid == EPRO_LAYER_BOTTOM {
                        BoardSide::Bottom
                    } else {
                        BoardSide::Top
                    },
                    origin: to_pt(x, y),
                    rotation: MicroDeg::from_deg_f64(rot),
                    pads: Vec::new(),
                    courtyard: None,
                    power_dissipation_mw: None,
                    vendor_uuid: Some(epro_id.clone()),
                });
                comp_by_epro_id.insert(epro_id, cid);
            }
            _ => {}
        }
    }

    // Pass 3: standalone ATTR records attaching Designator / Value / LCSC to parent COMPONENT.
    for rec in &records {
        if rec[0].as_str() == Some("ATTR") {
            // ["ATTR", attr_id, parent_id, key, value]
            let parent_id = rec.get(2).and_then(Value::as_str).unwrap_or("");
            let key = rec.get(3).and_then(Value::as_str).unwrap_or("");
            let val = rec.get(4).and_then(Value::as_str).unwrap_or("");
            if let Some(&cid) = comp_by_epro_id.get(parent_id) {
                let comp = &mut board.components[cid];
                match key {
                    "Designator" if !val.is_empty() => comp.designator = val.to_string(),
                    "Value" | "Name" if !val.is_empty() => comp.value = val.to_string(),
                    "Footprint" if !val.is_empty() => comp.footprint_name = val.to_string(),
                    "Supplier Part" | "LCSC Part" | "LCSC" if !val.is_empty() => {
                        comp.lcsc_part = Some(val.to_string());
                    }
                    _ => {}
                }
            }
        }
    }

    // Pass 4: pads, tracks, arcs, vias, outlines, zones, keepouts.
    let mut outline_rings: Vec<Vec<Point2>> = Vec::new();
    for rec in &records {
        let kind = rec[0].as_str().unwrap_or("");
        match kind {
            "PAD" => {
                // ["PAD", id, parent_comp_id, net_name, layer_id, pad_num, x, y, rot_deg, hole_spec, shape_spec]
                let parent_id = rec.get(2).and_then(Value::as_str).unwrap_or("");
                let Some(&comp_id) = comp_by_epro_id.get(parent_id) else {
                    continue;
                };
                let net_name = rec.get(3).and_then(Value::as_str).unwrap_or("");
                let net = ensure_net(&mut board, net_name);
                let lid = rec.get(4).and_then(Value::as_i64).unwrap_or(EPRO_LAYER_TOP);
                let number = rec.get(5).and_then(Value::as_str).unwrap_or("").to_string();
                let x = rec.get(6).and_then(Value::as_f64).unwrap_or(0.0);
                let y = rec.get(7).and_then(Value::as_f64).unwrap_or(0.0);
                let rot = rec.get(8).and_then(Value::as_f64).unwrap_or(0.0);

                let drill = rec.get(9).and_then(|h| parse_epro_drill(h, to_nm));
                let shape = rec
                    .get(10)
                    .and_then(|s| parse_epro_pad_shape(s, to_nm))
                    .unwrap_or(PadShape::Rect {
                        width: Nm::from_mm(1),
                        height: Nm::from_mm(1),
                    });

                let copper_layers = if lid == EPRO_LAYER_MULTI || drill.is_some() {
                    CopperLayerMask::range(0, num_copper - 1)
                } else if let Some(ci) = map_copper_layer(lid) {
                    CopperLayerMask::single(ci)
                } else {
                    CopperLayerMask::TOP
                };

                let pid = board.pads.insert(Pad {
                    component: comp_id,
                    number,
                    net,
                    position: to_pt(x, y),
                    rotation: MicroDeg::from_deg_f64(rot),
                    shape,
                    drill,
                    copper_layers,
                    solder_mask_margin: Nm::ZERO,
                });
                board.components[comp_id].pads.push(pid);
            }
            "LINE" | "TRACK" => {
                // ["LINE", id, net_name, layer_id, x0, y0, x1, y1, width]
                let net_name = rec.get(2).and_then(Value::as_str).unwrap_or("");
                let lid = rec.get(3).and_then(Value::as_i64).unwrap_or(EPRO_LAYER_TOP);
                let Some(layer) = map_copper_layer(lid) else {
                    continue;
                };
                let (Some(x0), Some(y0), Some(x1), Some(y1), Some(w)) = (
                    rec.get(4).and_then(Value::as_f64),
                    rec.get(5).and_then(Value::as_f64),
                    rec.get(6).and_then(Value::as_f64),
                    rec.get(7).and_then(Value::as_f64),
                    rec.get(8).and_then(Value::as_f64),
                ) else {
                    continue;
                };
                let net = ensure_net(&mut board, net_name);
                board.tracks.insert(Track {
                    net,
                    layer,
                    width: to_nm(w),
                    geometry: TrackGeometry::Line(Segment2::new(to_pt(x0, y0), to_pt(x1, y1))),
                    vendor_uuid: rec.get(1).and_then(Value::as_str).map(str::to_string),
                });
            }
            "ARC" => {
                // ["ARC", id, net_name, layer_id, sx, sy, mx, my, ex, ey, width]
                let net_name = rec.get(2).and_then(Value::as_str).unwrap_or("");
                let lid = rec.get(3).and_then(Value::as_i64).unwrap_or(EPRO_LAYER_TOP);
                let Some(layer) = map_copper_layer(lid) else {
                    continue;
                };
                let (Some(sx), Some(sy), Some(mx), Some(my), Some(ex), Some(ey), Some(w)) = (
                    rec.get(4).and_then(Value::as_f64),
                    rec.get(5).and_then(Value::as_f64),
                    rec.get(6).and_then(Value::as_f64),
                    rec.get(7).and_then(Value::as_f64),
                    rec.get(8).and_then(Value::as_f64),
                    rec.get(9).and_then(Value::as_f64),
                    rec.get(10).and_then(Value::as_f64),
                ) else {
                    continue;
                };
                let arc = arc_from_three_points(to_pt(sx, sy), to_pt(mx, my), to_pt(ex, ey))?;
                let net = ensure_net(&mut board, net_name);
                board.tracks.insert(Track {
                    net,
                    layer,
                    width: to_nm(w),
                    geometry: TrackGeometry::Arc(arc),
                    vendor_uuid: rec.get(1).and_then(Value::as_str).map(str::to_string),
                });
            }
            "VIA" => {
                // ["VIA", id, net_name, layer_id, x, y, drill_diam, outer_diam, start_l, end_l]
                let net_name = rec.get(2).and_then(Value::as_str).unwrap_or("");
                let (Some(x), Some(y), Some(drill), Some(outer)) = (
                    rec.get(4).and_then(Value::as_f64),
                    rec.get(5).and_then(Value::as_f64),
                    rec.get(6).and_then(Value::as_f64),
                    rec.get(7).and_then(Value::as_f64),
                ) else {
                    continue;
                };
                let start_layer = rec.get(8).and_then(Value::as_u64).unwrap_or(0) as u8;
                let end_layer = rec
                    .get(9)
                    .and_then(Value::as_u64)
                    .unwrap_or((num_copper - 1) as u64) as u8;
                let net = ensure_net(&mut board, net_name);
                board.vias.insert(Via {
                    net,
                    position: to_pt(x, y),
                    outer_diameter: to_nm(outer),
                    drill_diameter: to_nm(drill),
                    start_layer,
                    end_layer,
                    plating_thickness: Via::DEFAULT_PLATING_NM,
                    vendor_uuid: rec.get(1).and_then(Value::as_str).map(str::to_string),
                });
            }
            "POLY" => {
                // ["POLY", id, name, layer_id, kind_tag, [x0, y0, x1, y1, ...]]
                let name = rec.get(2).and_then(Value::as_str).unwrap_or("").to_string();
                let lid = rec.get(3).and_then(Value::as_i64).unwrap_or(EPRO_LAYER_OUTLINE);
                let tag = rec.get(4).and_then(Value::as_str).unwrap_or("");
                let pts = rec
                    .get(5)
                    .and_then(Value::as_array)
                    .map(|arr| parse_flat_xy(arr, &to_pt))
                    .unwrap_or_default();
                if pts.len() < 3 {
                    continue;
                }
                if lid == EPRO_LAYER_OUTLINE {
                    outline_rings.push(pts);
                } else if lid == EPRO_LAYER_KEEPOUT || tag.eq_ignore_ascii_case("KEEPOUT") || tag.eq_ignore_ascii_case("RF_ANTENNA") {
                    let mut outer = pts;
                    ensure_ccw(&mut outer);
                    let upper = format!("{name} {tag}").to_ascii_uppercase();
                    let ko_kind = if upper.contains("RF") || upper.contains("ANT") {
                        KeepoutKind::RfAntenna
                    } else {
                        KeepoutKind::Copper
                    };
                    board.keepouts.insert(KeepoutRegion {
                        name: if name.is_empty() { "keepout".into() } else { name },
                        kind: ko_kind,
                        layers: CopperLayerMask::range(0, num_copper - 1),
                        polygon: PolygonWithHoles {
                            outer,
                            holes: Vec::new(),
                        },
                    });
                }
            }
            "POUR" => {
                // ["POUR", id, net_name, layer_id, priority, clearance, min_thickness, [outline], [[fill1], ...]]
                let net_name = rec.get(2).and_then(Value::as_str).unwrap_or("");
                let lid = rec.get(3).and_then(Value::as_i64).unwrap_or(EPRO_LAYER_BOTTOM);
                let Some(layer) = map_copper_layer(lid) else {
                    continue;
                };
                let priority = rec.get(4).and_then(Value::as_u64).unwrap_or(0) as u32;
                let clearance = rec.get(5).and_then(Value::as_f64).map(to_nm).unwrap_or(Nm::from_um(250));
                let min_thickness = rec.get(6).and_then(Value::as_f64).map(to_nm).unwrap_or(Nm::from_um(250));
                let mut outer = rec
                    .get(7)
                    .and_then(Value::as_array)
                    .map(|arr| parse_flat_xy(arr, &to_pt))
                    .unwrap_or_default();
                if outer.len() < 3 {
                    continue;
                }
                ensure_ccw(&mut outer);

                let mut filled_polygons = Vec::new();
                if let Some(fills) = rec.get(8).and_then(Value::as_array) {
                    for f in fills {
                        if let Some(arr) = f.as_array() {
                            let mut fpts = parse_flat_xy(arr, &to_pt);
                            if fpts.len() >= 3 {
                                ensure_ccw(&mut fpts);
                                filled_polygons.push(PolygonWithHoles {
                                    outer: fpts,
                                    holes: Vec::new(),
                                });
                            }
                        }
                    }
                }
                let net = ensure_net(&mut board, net_name);
                board.zones.insert(CopperZone {
                    net,
                    layer,
                    priority,
                    clearance,
                    min_thickness,
                    outline: PolygonWithHoles {
                        outer,
                        holes: Vec::new(),
                    },
                    filled_polygons,
                    thermal_relief: None,
                    vendor_uuid: rec.get(1).and_then(Value::as_str).map(str::to_string),
                });
            }
            _ => {}
        }
    }

    if !outline_rings.is_empty() {
        outline_rings.sort_by_key(|r| std::cmp::Reverse(signed_area_2x(r).unsigned_abs()));
        let mut outer = outline_rings.remove(0);
        ensure_ccw(&mut outer);
        board.outline.outer = outer;
        for mut hole in outline_rings {
            ensure_cw(&mut hole);
            board.outline.holes.push(hole);
        }
    }

    Ok(board)
}

fn parse_epro_drill<F: Fn(f64) -> Nm>(v: &Value, to_nm: F) -> Option<DrillSpec> {
    let arr = v.as_array()?;
    let tag = arr.first()?.as_str()?;
    match tag {
        "ROUND" => {
            let d = to_nm(arr.get(1)?.as_f64()?);
            let plated = arr.get(2).and_then(Value::as_bool).unwrap_or(true);
            Some(DrillSpec {
                diameter: d,
                slot_length: None,
                plated,
                offset: Point2::ORIGIN,
            })
        }
        "SLOT" => {
            let d = to_nm(arr.get(1)?.as_f64()?);
            let len = to_nm(arr.get(2)?.as_f64()?);
            let plated = arr.get(3).and_then(Value::as_bool).unwrap_or(true);
            Some(DrillSpec {
                diameter: d.min(len),
                slot_length: Some(d.max(len)),
                plated,
                offset: Point2::ORIGIN,
            })
        }
        _ => None,
    }
}

fn parse_epro_pad_shape<F: Fn(f64) -> Nm>(v: &Value, to_nm: F) -> Option<PadShape> {
    let arr = v.as_array()?;
    let tag = arr.first()?.as_str()?;
    match tag {
        "ELLIPSE" | "CIRCLE" => {
            let w = to_nm(arr.get(1)?.as_f64()?);
            let h = arr.get(2).and_then(Value::as_f64).map(&to_nm).unwrap_or(w);
            if w == h {
                Some(PadShape::Circle { diameter: w })
            } else {
                Some(PadShape::Oval {
                    width: w,
                    height: h,
                })
            }
        }
        "OVAL" => {
            let w = to_nm(arr.get(1)?.as_f64()?);
            let h = to_nm(arr.get(2)?.as_f64()?);
            Some(PadShape::Oval {
                width: w,
                height: h,
            })
        }
        "RECT" => {
            let w = to_nm(arr.get(1)?.as_f64()?);
            let h = to_nm(arr.get(2)?.as_f64()?);
            let r = arr
                .get(3)
                .and_then(Value::as_f64)
                .map(&to_nm)
                .unwrap_or(Nm::ZERO);
            if r.0 > 0 {
                Some(PadShape::RoundRect {
                    width: w,
                    height: h,
                    corner_radius: r,
                })
            } else {
                Some(PadShape::Rect {
                    width: w,
                    height: h,
                })
            }
        }
        "POLY" => {
            let coords = arr.get(1)?.as_array()?;
            let mut pts = Vec::with_capacity(coords.len() / 2);
            let mut i = 0;
            while i + 1 < coords.len() {
                if let (Some(x), Some(y)) = (coords[i].as_f64(), coords[i + 1].as_f64()) {
                    pts.push(Point2::new(to_nm(x), to_nm(y)));
                }
                i += 2;
            }
            if pts.len() >= 3 {
                ensure_ccw(&mut pts);
                Some(PadShape::CustomPolygon { outline: pts })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_flat_xy<F: Fn(f64, f64) -> Point2>(arr: &[Value], to_pt: &F) -> Vec<Point2> {
    let mut pts = Vec::with_capacity(arr.len() / 2);
    let mut i = 0;
    while i + 1 < arr.len() {
        if let (Some(x), Some(y)) = (arr[i].as_f64(), arr[i + 1].as_f64()) {
            pts.push(to_pt(x, y));
        }
        i += 2;
    }
    pts
}

/// Serializes a `CanonicalBoard` to an in-memory `.epro` ZIP archive (mm unit, exact 1 nm precision).
pub fn write_epro_bytes(board: &CanonicalBoard) -> Result<Vec<u8>, IoError> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = ZipWriter::new(&mut cursor);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        let project_json = json!({
            "version": "1.0",
            "generator": "autopcb_compiler",
            "title": board.metadata.title,
            "pcbs": ["PCB/board.epcb"]
        });
        zip.start_file("project.json", opts)?;
        zip.write_all(serde_json::to_string_pretty(&project_json)?.as_bytes())?;

        let epcb_ndjson = write_epcb_ndjson(board)?;
        zip.start_file("PCB/board.epcb", opts)?;
        zip.write_all(epcb_ndjson.as_bytes())?;

        zip.finish()?;
    }
    Ok(cursor.into_inner())
}

fn write_epcb_ndjson(board: &CanonicalBoard) -> Result<String, IoError> {
    let mut lines: Vec<String> = Vec::new();
    let num_copper = board.stackup.copper_layer_count().max(2);

    let layer_to_epro = |ci: u8| -> i64 {
        if ci == 0 {
            EPRO_LAYER_TOP
        } else if ci == num_copper - 1 {
            EPRO_LAYER_BOTTOM
        } else {
            EPRO_LAYER_INNER_START + (ci as i64 - 1)
        }
    };

    lines.push(serde_json::to_string(&json!([
        "HEAD",
        { "unit": "mm", "title": board.metadata.title, "generator": "autopcb_compiler" }
    ]))?);

    // Layer definitions
    lines.push(serde_json::to_string(&json!(["LAYER", EPRO_LAYER_TOP, "TopLayer"]))?);
    for ci in 1..(num_copper - 1) {
        lines.push(serde_json::to_string(&json!([
            "LAYER",
            layer_to_epro(ci),
            format!("InnerLayer{ci}")
        ]))?);
    }
    lines.push(serde_json::to_string(&json!(["LAYER", EPRO_LAYER_BOTTOM, "BottomLayer"]))?);
    lines.push(serde_json::to_string(&json!(["LAYER", EPRO_LAYER_OUTLINE, "BoardOutLine"]))?);

    // Nets (sorted)
    let mut net_names: Vec<&str> = board.nets.values().map(|n| n.name.as_str()).collect();
    net_names.sort_unstable();
    for name in net_names {
        lines.push(serde_json::to_string(&json!(["NET", name]))?);
    }

    // Board outline & holes
    if board.outline.outer.len() >= 3 {
        let coords = flatten_ring_mm(&board.outline.outer);
        lines.push(serde_json::to_string(&json!([
            "POLY",
            "outline_outer",
            "BoardOutLine",
            EPRO_LAYER_OUTLINE,
            "OUTLINE",
            coords
        ]))?);
    }
    for (idx, hole) in board.outline.holes.iter().enumerate() {
        if hole.len() >= 3 {
            let coords = flatten_ring_mm(hole);
            lines.push(serde_json::to_string(&json!([
                "POLY",
                format!("outline_hole_{idx}"),
                "Cutout",
                EPRO_LAYER_OUTLINE,
                "CUTOUT",
                coords
            ]))?);
        }
    }

    // Components & pads
    let mut comps: Vec<&_> = board.components.values().collect();
    comps.sort_unstable_by(|a, b| a.designator.cmp(&b.designator));
    for (idx, comp) in comps.iter().enumerate() {
        let cid_str = comp
            .vendor_uuid
            .clone()
            .unwrap_or_else(|| format!("comp_{idx}"));
        let side_lid = match comp.side {
            BoardSide::Top => EPRO_LAYER_TOP,
            BoardSide::Bottom => EPRO_LAYER_BOTTOM,
        };
        let mut attrs = serde_json::Map::new();
        attrs.insert("Designator".into(), json!(comp.designator));
        attrs.insert("Value".into(), json!(comp.value));
        attrs.insert("Footprint".into(), json!(comp.footprint_name));
        if let Some(lcsc) = &comp.lcsc_part {
            attrs.insert("Supplier Part".into(), json!(lcsc));
        }

        lines.push(serde_json::to_string(&json!([
            "COMPONENT",
            cid_str,
            side_lid,
            comp.origin.x.to_mm_f64(),
            comp.origin.y.to_mm_f64(),
            comp.rotation.to_deg_f64(),
            Value::Object(attrs)
        ]))?);

        for (pidx, &pid) in comp.pads.iter().enumerate() {
            let Some(pad) = board.pads.get(pid) else {
                continue;
            };
            let pad_lid = if pad.drill.is_some() {
                EPRO_LAYER_MULTI
            } else if pad.copper_layers.contains(0) {
                EPRO_LAYER_TOP
            } else {
                EPRO_LAYER_BOTTOM
            };
            let drill_json = match pad.drill {
                None => Value::Null,
                Some(d) => match d.slot_length {
                    Some(len) => json!(["SLOT", d.diameter.to_mm_f64(), len.to_mm_f64(), d.plated]),
                    None => json!(["ROUND", d.diameter.to_mm_f64(), d.plated]),
                },
            };
            let shape_json = match &pad.shape {
                PadShape::Circle { diameter } => {
                    json!(["ELLIPSE", diameter.to_mm_f64(), diameter.to_mm_f64()])
                }
                PadShape::Rect { width, height } => {
                    json!(["RECT", width.to_mm_f64(), height.to_mm_f64(), 0.0])
                }
                PadShape::RoundRect {
                    width,
                    height,
                    corner_radius,
                } => json!([
                    "RECT",
                    width.to_mm_f64(),
                    height.to_mm_f64(),
                    corner_radius.to_mm_f64()
                ]),
                PadShape::Oval { width, height } => {
                    json!(["OVAL", width.to_mm_f64(), height.to_mm_f64()])
                }
                PadShape::CustomPolygon { outline } => {
                    json!(["POLY", flatten_ring_mm(outline)])
                }
            };

            lines.push(serde_json::to_string(&json!([
                "PAD",
                format!("{cid_str}_p{pidx}"),
                cid_str,
                board.net_name(pad.net),
                pad_lid,
                pad.number,
                pad.position.x.to_mm_f64(),
                pad.position.y.to_mm_f64(),
                pad.rotation.to_deg_f64(),
                drill_json,
                shape_json
            ]))?);
        }
    }

    // Tracks
    for (idx, track) in board.tracks.values().enumerate() {
        let lid = layer_to_epro(track.layer);
        let net = board.net_name(track.net);
        match track.geometry {
            TrackGeometry::Line(seg) => {
                lines.push(serde_json::to_string(&json!([
                    "LINE",
                    format!("trk_{idx}"),
                    net,
                    lid,
                    seg.p0.x.to_mm_f64(),
                    seg.p0.y.to_mm_f64(),
                    seg.p1.x.to_mm_f64(),
                    seg.p1.y.to_mm_f64(),
                    track.width.to_mm_f64()
                ]))?);
            }
            TrackGeometry::Arc(arc) => {
                let r = arc.radius.0 as f64;
                let a0 = arc.start_angle.to_rad_f64();
                let am = a0 + arc.sweep_angle.to_rad_f64() * 0.5;
                let a1 = (arc.start_angle + arc.sweep_angle).to_rad_f64();
                let pt = |ang: f64| {
                    let (s, c) = ang.sin_cos();
                    (
                        Nm(arc.center.x.0 + (r * c).round() as i64).to_mm_f64(),
                        Nm(arc.center.y.0 + (r * s).round() as i64).to_mm_f64(),
                    )
                };
                let (sx, sy) = pt(a0);
                let (mx, my) = pt(am);
                let (ex, ey) = pt(a1);
                lines.push(serde_json::to_string(&json!([
                    "ARC",
                    format!("arc_{idx}"),
                    net,
                    lid,
                    sx, sy, mx, my, ex, ey,
                    track.width.to_mm_f64()
                ]))?);
            }
        }
    }

    // Vias
    for (idx, via) in board.vias.values().enumerate() {
        lines.push(serde_json::to_string(&json!([
            "VIA",
            format!("via_{idx}"),
            board.net_name(via.net),
            EPRO_LAYER_MULTI,
            via.position.x.to_mm_f64(),
            via.position.y.to_mm_f64(),
            via.drill_diameter.to_mm_f64(),
            via.outer_diameter.to_mm_f64(),
            via.start_layer,
            via.end_layer
        ]))?);
    }

    // Copper zones
    for (idx, zone) in board.zones.values().enumerate() {
        let fills: Vec<Vec<f64>> = zone
            .filled_polygons
            .iter()
            .map(|fp| flatten_ring_mm(&fp.outer))
            .collect();
        lines.push(serde_json::to_string(&json!([
            "POUR",
            format!("pour_{idx}"),
            board.net_name(zone.net),
            layer_to_epro(zone.layer),
            zone.priority,
            zone.clearance.to_mm_f64(),
            zone.min_thickness.to_mm_f64(),
            flatten_ring_mm(&zone.outline.outer),
            fills
        ]))?);
    }

    // Keepout regions
    for (idx, ko) in board.keepouts.values().enumerate() {
        let tag = match ko.kind {
            KeepoutKind::RfAntenna => "RF_ANTENNA",
            _ => "KEEPOUT",
        };
        lines.push(serde_json::to_string(&json!([
            "POLY",
            format!("ko_{idx}"),
            ko.name,
            EPRO_LAYER_KEEPOUT,
            tag,
            flatten_ring_mm(&ko.polygon.outer)
        ]))?);
    }

    Ok(lines.join("\n") + "\n")
}

fn flatten_ring_mm(ring: &[Point2]) -> Vec<f64> {
    let mut coords = Vec::with_capacity(ring.len() * 2);
    for &p in ring {
        coords.push(p.x.to_mm_f64());
        coords.push(p.y.to_mm_f64());
    }
    coords
}
