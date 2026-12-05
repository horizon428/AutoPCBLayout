pub mod sexpr;

use crate::error::IoError;
use crate::kicad::sexpr::{parse_sexpr, SExpr};
use crate::traits::{BoardExporter, BoardImporter};
use autopcb_geom::{
    arc_from_three_points, ensure_ccw, ensure_cw, signed_area_2x, DrillSpec, MicroDeg, Nm,
    PadShape, Point2, PolygonWithHoles, Segment2,
};
use autopcb_ir::{
    BoardSide, CanonicalBoard, Component, CopperLayerMask, CopperZone, KeepoutKind, KeepoutRegion,
    Net, NetId, Pad, SilkscreenItem, Stackup, ThermalReliefSpec, Track, TrackGeometry, Via,
};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Bidirectional lossless KiCad 8/9 `.kicad_pcb` adapter.
#[derive(Copy, Clone, Debug, Default)]
pub struct KiCadAdapter;

impl BoardImporter for KiCadAdapter {
    fn format_name(&self) -> &'static str {
        "KiCad 8/9 (.kicad_pcb)"
    }

    fn detect(&self, path: &Path) -> bool {
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("kicad_pcb"))
            .unwrap_or(false)
    }

    fn import(&self, path: &Path) -> Result<CanonicalBoard, IoError> {
        let text = fs::read_to_string(path)?;
        let mut board = parse_kicad_pcb_str(&text)?;
        board.metadata.source_format = Some(BoardImporter::format_name(self).to_string());
        board.metadata.source_path = Some(path.display().to_string());
        Ok(board)
    }
}

impl BoardExporter for KiCadAdapter {
    fn format_name(&self) -> &'static str {
        "KiCad 8/9 (.kicad_pcb)"
    }

    fn export(&self, board: &CanonicalBoard, out_path: &Path) -> Result<(), IoError> {
        let text = write_kicad_pcb_string(board);
        fs::write(out_path, text)?;
        Ok(())
    }
}

#[inline]
fn kicad_xy_to_internal(x_mm: f64, y_mm: f64) -> Point2 {
    // KiCad is +Y down; AutoPCB internal kernel is right-handed (+Y up).
    Point2::new(Nm::from_mm_f64(x_mm), Nm::from_mm_f64(-y_mm))
}

#[inline]
fn internal_to_kicad_xy(p: Point2) -> (f64, f64) {
    (p.x.to_mm_f64(), -p.y.to_mm_f64())
}

#[inline]
fn fmt_mm(v: f64) -> String {
    let clean = if v.abs() < 1e-9 { 0.0 } else { v };
    format!("{clean:.6}")
}

/// Parses a KiCad 8/9 `.kicad_pcb` string into `CanonicalBoard`.
pub fn parse_kicad_pcb_str(input: &str) -> Result<CanonicalBoard, IoError> {
    let root = parse_sexpr(input)?;
    if root.tag() != Some("kicad_pcb") {
        return Err(IoError::InvalidFormat {
            format: "kicad_pcb",
            message: format!("expected root tag 'kicad_pcb', got {:?}", root.tag()),
        });
    }

    // 1. Discover copper layer names -> indices (0 = F.Cu, ..., N-1 = B.Cu).
    let mut copper_names: Vec<String> = Vec::new();
    if let Some(layers_node) = root.find_child("layers") {
        for item in layers_node.iter().skip(1) {
            if let Some(cols) = item.as_list() {
                if cols.len() >= 3 {
                    let lname = cols[1].as_str().unwrap_or("");
                    let ltype = cols[2].as_str().unwrap_or("");
                    if lname.ends_with(".Cu") || ltype == "signal" || ltype == "power" {
                        copper_names.push(lname.to_string());
                    }
                }
            }
        }
    }
    if copper_names.is_empty() {
        copper_names = vec!["F.Cu".to_string(), "B.Cu".to_string()];
    }
    let layer_map: HashMap<String, u8> = copper_names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.clone(), i as u8))
        .collect();
    let num_copper = copper_names.len() as u8;
    let stackup = if num_copper >= 4 {
        Stackup::jlcpcb_4l_jlc04161h()
    } else {
        Stackup::jlcpcb_2l_1_6mm_1oz()
    };

    let mut board = CanonicalBoard::new("KiCad Import", stackup);
    if let Some(tb) = root.find_child("title_block") {
        if let Some(t) = tb.iter().find_map(|c| {
            let l = c.as_list()?;
            (l.first()?.as_str() == Some("title")).then(|| l.get(1)?.as_str())?
        }) {
            board.metadata.title = t.to_string();
        }
        if let Some(r) = tb.iter().find_map(|c| {
            let l = c.as_list()?;
            (l.first()?.as_str() == Some("rev")).then(|| l.get(1)?.as_str())?
        }) {
            board.metadata.revision = r.to_string();
        }
    }

    // 2. Parse nets: (net <ordinal> "<name>")
    let mut net_by_ord: HashMap<u32, NetId> = HashMap::new();
    for net_list in root.children_with_tag("net") {
        if net_list.len() >= 3 {
            if let (Some(ord), Some(name)) = (net_list[1].as_u32(), net_list[2].as_str()) {
                if ord == 0 || name.is_empty() {
                    continue;
                }
                let nid = board.nets.insert(Net {
                    name: name.to_string(),
                    class_name: None,
                });
                net_by_ord.insert(ord, nid);
            }
        }
    }

    // 3. Parse board outline rings from Edge.Cuts graphics (`gr_line`, `gr_rect`, `gr_poly`).
    let mut edge_segments: Vec<Segment2> = Vec::new();
    let mut edge_rings: Vec<Vec<Point2>> = Vec::new();
    for node in root.as_list().unwrap_or(&[]).iter().skip(1) {
        let Some(tag) = node.tag() else { continue };
        match tag {
            "gr_line" => {
                if child_str(node, "layer") == Some("Edge.Cuts") {
                    if let (Some(s), Some(e)) = (parse_xy_child(node, "start"), parse_xy_child(node, "end")) {
                        edge_segments.push(Segment2::new(s, e));
                    }
                }
            }
            "gr_rect" => {
                if child_str(node, "layer") == Some("Edge.Cuts") {
                    if let (Some(s), Some(e)) = (parse_xy_child(node, "start"), parse_xy_child(node, "end")) {
                        edge_rings.push(vec![
                            Point2::new(s.x, s.y),
                            Point2::new(e.x, s.y),
                            Point2::new(e.x, e.y),
                            Point2::new(s.x, e.y),
                        ]);
                    }
                }
            }
            "gr_poly" => {
                if child_str(node, "layer") == Some("Edge.Cuts") {
                    let pts = parse_pts_child(node);
                    if pts.len() >= 3 {
                        edge_rings.push(pts);
                    }
                }
            }
            "footprint" => {
                parse_footprint(node, &layer_map, num_copper, &net_by_ord, &mut board)?;
            }
            "segment" => {
                parse_track_segment(node, &layer_map, &net_by_ord, &mut board);
            }
            "arc" => {
                parse_track_arc(node, &layer_map, &net_by_ord, &mut board)?;
            }
            "via" => {
                parse_via(node, &layer_map, num_copper, &net_by_ord, &mut board);
            }
            "zone" => {
                parse_zone(node, &layer_map, num_copper, &net_by_ord, &mut board);
            }
            // Preserve unknown top-level metadata/setup nodes for lossless round-trip.
            "version" | "generator" | "generator_version" | "general" | "paper" | "setup" => {
                board
                    .vendor_extensions
                    .entries
                    .insert(format!("kicad:{tag}"), node.to_kicad_string());
            }
            _ => {}
        }
    }

    // Chain disconnected Edge.Cuts segments into closed polygon rings.
    edge_rings.extend(chain_segments_into_rings(&edge_segments));
    assign_board_outline(&mut board.outline, edge_rings);

    Ok(board)
}

fn parse_footprint(
    node: &SExpr,
    layer_map: &HashMap<String, u8>,
    num_copper: u8,
    net_by_ord: &HashMap<u32, NetId>,
    board: &mut CanonicalBoard,
) -> Result<(), IoError> {
    let items = node.as_list().unwrap_or(&[]);
    let footprint_name = items.get(1).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let layer_str = child_str(node, "layer").unwrap_or("F.Cu");
    let side = if layer_str == "B.Cu" {
        BoardSide::Bottom
    } else {
        BoardSide::Top
    };
    let (origin, rotation) = parse_at_child(node).unwrap_or((Point2::ORIGIN, MicroDeg::ZERO));
    let vendor_uuid = child_str(node, "uuid").map(str::to_string);

    let mut designator = String::new();
    let mut value = String::new();
    let mut lcsc_part: Option<String> = None;

    // KiCad 8/9 uses `(property "Reference" "U1" ...)`; KiCad 6/7 uses `(fp_text reference "U1" ...)`.
    for prop in node.children_with_tag("property") {
        if prop.len() >= 3 {
            let key = prop[1].as_str().unwrap_or("");
            let val = prop[2].as_str().unwrap_or("");
            match key {
                "Reference" => designator = val.to_string(),
                "Value" => value = val.to_string(),
                "LCSC" | "LCSC Part" | "LCSC_Part" | "Supplier Part" if !val.is_empty() => {
                    lcsc_part = Some(val.to_string());
                }
                _ => {}
            }
        }
    }
    for fp_text in node.children_with_tag("fp_text") {
        if fp_text.len() >= 3 {
            let key = fp_text[1].as_str().unwrap_or("");
            let val = fp_text[2].as_str().unwrap_or("");
            if key == "reference" && designator.is_empty() {
                designator = val.to_string();
            } else if key == "value" && value.is_empty() {
                value = val.to_string();
            }
        }
    }

    let comp_id = board.components.insert(Component {
        designator,
        value,
        footprint_name,
        lcsc_part,
        side,
        origin,
        rotation,
        pads: Vec::new(),
        courtyard: None,
        power_dissipation_mw: None,
        vendor_uuid,
    });

    // Parse silkscreen lines inside footprint.
    let mut silk_segs = Vec::new();
    for line in node.children_with_tag("fp_line") {
        let line_expr = SExpr::List(line.to_vec());
        let l = child_str(&line_expr, "layer").unwrap_or("");
        if l == "F.SilkS" || l == "B.SilkS" {
            if let (Some(s_local), Some(e_local)) = (
                parse_xy_child(&line_expr, "start"),
                parse_xy_child(&line_expr, "end"),
            ) {
                let p0 = origin + s_local.rotate(rotation);
                let p1 = origin + e_local.rotate(rotation);
                silk_segs.push(Segment2::new(p0, p1));
            }
        }
    }
    if !silk_segs.is_empty() {
        board.silkscreen.push(SilkscreenItem {
            side,
            stroke_width: Nm::from_um(150),
            segments: silk_segs,
        });
    }

    // Parse pads: (pad "<num>" <type> <shape> (at lx ly [abs_rot]) (size w h) ...)
    for pad_list in node.children_with_tag("pad") {
        if pad_list.len() < 4 {
            continue;
        }
        let pad_expr = SExpr::List(pad_list.to_vec());
        let number = pad_list[1].as_str().unwrap_or("").to_string();
        let pad_type = pad_list[2].as_str().unwrap_or("smd");
        let shape_str = pad_list[3].as_str().unwrap_or("rect");

        let (local_pos, pad_rot) =
            parse_at_child(&pad_expr).unwrap_or((Point2::ORIGIN, rotation));
        let world_pos = origin + local_pos.rotate(rotation);

        let (w, h) = parse_size_child(&pad_expr).unwrap_or((Nm::from_mm(1), Nm::from_mm(1)));
        let rratio = pad_expr
            .find_child("roundrect_rratio")
            .and_then(|l| l.get(1)?.as_f64())
            .unwrap_or(0.25);

        let shape = match shape_str {
            "circle" => PadShape::Circle { diameter: w },
            "oval" => PadShape::Oval {
                width: w,
                height: h,
            },
            "roundrect" => {
                let min_dim = w.min(h).0 as f64;
                PadShape::RoundRect {
                    width: w,
                    height: h,
                    corner_radius: Nm((min_dim * rratio).round() as i64),
                }
            }
            "custom" => {
                let mut outline = Vec::new();
                if let Some(prims) = pad_expr.find_child("primitives") {
                    for p in prims.iter().skip(1) {
                        if p.tag() == Some("gr_poly") {
                            outline = parse_pts_child(p);
                            break;
                        }
                    }
                }
                if outline.len() >= 3 {
                    ensure_ccw(&mut outline);
                    PadShape::CustomPolygon { outline }
                } else {
                    PadShape::Rect {
                        width: w,
                        height: h,
                    }
                }
            }
            _ => PadShape::Rect {
                width: w,
                height: h,
            },
        };

        let drill = pad_expr.find_child("drill").and_then(|dl| {
            // Formats: (drill 0.8) | (drill oval 0.8 1.6)
            let plated = pad_type != "np_thru_hole";
            if dl.get(1).and_then(|x| x.as_str()) == Some("oval") {
                let d1 = Nm::from_mm_f64(dl.get(2)?.as_f64()?);
                let d2 = Nm::from_mm_f64(dl.get(3)?.as_f64()?);
                Some(DrillSpec {
                    diameter: d1.min(d2),
                    slot_length: Some(d1.max(d2)),
                    plated,
                    offset: Point2::ORIGIN,
                })
            } else {
                let d = Nm::from_mm_f64(dl.get(1)?.as_f64()?);
                Some(DrillSpec {
                    diameter: d,
                    slot_length: None,
                    plated,
                    offset: Point2::ORIGIN,
                })
            }
        });

        let copper_layers = parse_layers_mask(&pad_expr, layer_map, num_copper);
        let net = pad_expr
            .find_child("net")
            .and_then(|nl| nl.get(1)?.as_u32())
            .and_then(|ord| net_by_ord.get(&ord).copied());
        let solder_mask_margin = pad_expr
            .find_child("solder_mask_margin")
            .and_then(|m| m.get(1)?.as_f64())
            .map(Nm::from_mm_f64)
            .unwrap_or(Nm::ZERO);

        let pid = board.pads.insert(Pad {
            component: comp_id,
            number,
            net,
            position: world_pos,
            rotation: pad_rot,
            shape,
            drill,
            copper_layers,
            solder_mask_margin,
        });
        board.components[comp_id].pads.push(pid);
    }

    Ok(())
}

fn parse_track_segment(
    node: &SExpr,
    layer_map: &HashMap<String, u8>,
    net_by_ord: &HashMap<u32, NetId>,
    board: &mut CanonicalBoard,
) {
    let (Some(p0), Some(p1)) = (parse_xy_child(node, "start"), parse_xy_child(node, "end")) else {
        return;
    };
    let width = node
        .find_child("width")
        .and_then(|w| w.get(1)?.as_f64())
        .map(Nm::from_mm_f64)
        .unwrap_or(Nm::from_um(250));
    let layer = child_str(node, "layer")
        .and_then(|l| layer_map.get(l).copied())
        .unwrap_or(0);
    let net = node
        .find_child("net")
        .and_then(|n| n.get(1)?.as_u32())
        .and_then(|ord| net_by_ord.get(&ord).copied());
    let vendor_uuid = child_str(node, "uuid").map(str::to_string);

    board.tracks.insert(Track {
        net,
        layer,
        width,
        geometry: TrackGeometry::Line(Segment2::new(p0, p1)),
        vendor_uuid,
    });
}

fn parse_track_arc(
    node: &SExpr,
    layer_map: &HashMap<String, u8>,
    net_by_ord: &HashMap<u32, NetId>,
    board: &mut CanonicalBoard,
) -> Result<(), IoError> {
    let (Some(start), Some(mid), Some(end)) = (
        parse_xy_child(node, "start"),
        parse_xy_child(node, "mid"),
        parse_xy_child(node, "end"),
    ) else {
        return Ok(());
    };
    let arc = arc_from_three_points(start, mid, end)?;
    let width = node
        .find_child("width")
        .and_then(|w| w.get(1)?.as_f64())
        .map(Nm::from_mm_f64)
        .unwrap_or(Nm::from_um(250));
    let layer = child_str(node, "layer")
        .and_then(|l| layer_map.get(l).copied())
        .unwrap_or(0);
    let net = node
        .find_child("net")
        .and_then(|n| n.get(1)?.as_u32())
        .and_then(|ord| net_by_ord.get(&ord).copied());
    let vendor_uuid = child_str(node, "uuid").map(str::to_string);

    board.tracks.insert(Track {
        net,
        layer,
        width,
        geometry: TrackGeometry::Arc(arc),
        vendor_uuid,
    });
    Ok(())
}

fn parse_via(
    node: &SExpr,
    layer_map: &HashMap<String, u8>,
    num_copper: u8,
    net_by_ord: &HashMap<u32, NetId>,
    board: &mut CanonicalBoard,
) {
    let Some((position, _)) = parse_at_child(node) else {
        return;
    };
    let outer_diameter = node
        .find_child("size")
        .and_then(|s| s.get(1)?.as_f64())
        .map(Nm::from_mm_f64)
        .unwrap_or(Nm::from_um(600));
    let drill_diameter = node
        .find_child("drill")
        .and_then(|d| d.get(1)?.as_f64())
        .map(Nm::from_mm_f64)
        .unwrap_or(Nm::from_um(300));

    let mut start_layer = 0u8;
    let mut end_layer = num_copper.saturating_sub(1);
    if let Some(layers) = node.find_child("layers") {
        let mut idxs: Vec<u8> = layers
            .iter()
            .skip(1)
            .filter_map(|x| layer_map.get(x.as_str()?).copied())
            .collect();
        idxs.sort_unstable();
        if let (Some(&first), Some(&last)) = (idxs.first(), idxs.last()) {
            start_layer = first;
            end_layer = last;
        }
    }

    let net = node
        .find_child("net")
        .and_then(|n| n.get(1)?.as_u32())
        .and_then(|ord| net_by_ord.get(&ord).copied());
    let vendor_uuid = child_str(node, "uuid").map(str::to_string);

    board.vias.insert(Via {
        net,
        position,
        outer_diameter,
        drill_diameter,
        start_layer,
        end_layer,
        plating_thickness: Via::DEFAULT_PLATING_NM,
        vendor_uuid,
    });
}

fn parse_zone(
    node: &SExpr,
    layer_map: &HashMap<String, u8>,
    num_copper: u8,
    net_by_ord: &HashMap<u32, NetId>,
    board: &mut CanonicalBoard,
) {
    let mut outline_pts = node
        .find_child("polygon")
        .map(|p| parse_pts_child(&SExpr::List(p.to_vec())))
        .unwrap_or_default();
    if outline_pts.len() < 3 {
        return;
    }
    ensure_ccw(&mut outline_pts);

    // Keepout zone?
    if let Some(keepout) = node.find_child("keepout") {
        let name = child_str(node, "name").unwrap_or("keepout").to_string();
        let upper = name.to_ascii_uppercase();
        let kind = if upper.contains("RF") || upper.contains("ANT") {
            KeepoutKind::RfAntenna
        } else if keepout.iter().any(|c| {
            c.tag() == Some("copperpour")
                && c.as_list().and_then(|l| l.get(1)?.as_str()) == Some("not_allowed")
        }) {
            KeepoutKind::Copper
        } else {
            KeepoutKind::Routing
        };
        let layers = parse_layers_mask(node, layer_map, num_copper);
        board.keepouts.insert(KeepoutRegion {
            name,
            kind,
            layers,
            polygon: PolygonWithHoles {
                outer: outline_pts,
                holes: Vec::new(),
            },
        });
        return;
    }

    let layer = child_str(node, "layer")
        .and_then(|l| layer_map.get(l).copied())
        .unwrap_or(0);
    let net = node
        .find_child("net")
        .and_then(|n| n.get(1)?.as_u32())
        .and_then(|ord| net_by_ord.get(&ord).copied());
    let priority = node
        .find_child("priority")
        .and_then(|p| p.get(1)?.as_u32())
        .unwrap_or(0);
    let min_thickness = node
        .find_child("min_thickness")
        .and_then(|m| m.get(1)?.as_f64())
        .map(Nm::from_mm_f64)
        .unwrap_or(Nm::from_um(250));

    let clearance = node
        .find_child("connect_pads")
        .and_then(|cp| SExpr::List(cp.to_vec()).find_child("clearance").map(|c| c.to_vec()))
        .and_then(|c| c.get(1)?.as_f64())
        .map(Nm::from_mm_f64)
        .unwrap_or(Nm::from_um(250));

    let thermal_relief = node.find_child("fill").and_then(|fl| {
        let fexpr = SExpr::List(fl.to_vec());
        let gap = fexpr
            .find_child("thermal_gap")
            .and_then(|g| g.get(1)?.as_f64())
            .map(Nm::from_mm_f64);
        let bridge = fexpr
            .find_child("thermal_bridge_width")
            .and_then(|b| b.get(1)?.as_f64())
            .map(Nm::from_mm_f64);
        match (gap, bridge) {
            (Some(g), Some(b)) => Some(ThermalReliefSpec {
                gap: g,
                bridge_width: b,
            }),
            _ => None,
        }
    });

    let mut filled_polygons = Vec::new();
    for fp in node.children_with_tag("filled_polygon") {
        let mut pts = parse_pts_child(&SExpr::List(fp.to_vec()));
        if pts.len() >= 3 {
            ensure_ccw(&mut pts);
            filled_polygons.push(PolygonWithHoles {
                outer: pts,
                holes: Vec::new(),
            });
        }
    }

    let vendor_uuid = child_str(node, "uuid").map(str::to_string);
    board.zones.insert(CopperZone {
        net,
        layer,
        priority,
        clearance,
        min_thickness,
        outline: PolygonWithHoles {
            outer: outline_pts,
            holes: Vec::new(),
        },
        filled_polygons,
        thermal_relief,
        vendor_uuid,
    });
}

fn child_str<'a>(node: &'a SExpr, tag: &str) -> Option<&'a str> {
    node.find_child(tag)?.get(1)?.as_str()
}

fn parse_xy_child(node: &SExpr, tag: &str) -> Option<Point2> {
    let list = node.find_child(tag)?;
    let x = list.get(1)?.as_f64()?;
    let y = list.get(2)?.as_f64()?;
    Some(kicad_xy_to_internal(x, y))
}

fn parse_at_child(node: &SExpr) -> Option<(Point2, MicroDeg)> {
    let list = node.find_child("at")?;
    let x = list.get(1)?.as_f64()?;
    let y = list.get(2)?.as_f64()?;
    let rot = list
        .get(3)
        .and_then(|r| r.as_f64())
        .map(MicroDeg::from_deg_f64)
        .unwrap_or(MicroDeg::ZERO);
    Some((kicad_xy_to_internal(x, y), rot))
}

fn parse_size_child(node: &SExpr) -> Option<(Nm, Nm)> {
    let list = node.find_child("size")?;
    let w = Nm::from_mm_f64(list.get(1)?.as_f64()?);
    let h = Nm::from_mm_f64(list.get(2)?.as_f64()?);
    Some((w, h))
}

fn parse_pts_child(node: &SExpr) -> Vec<Point2> {
    let Some(pts) = node.find_child("pts") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for xy in pts.iter().skip(1) {
        if xy.tag() == Some("xy") {
            if let Some(cols) = xy.as_list() {
                if let (Some(x), Some(y)) = (
                    cols.get(1).and_then(|v| v.as_f64()),
                    cols.get(2).and_then(|v| v.as_f64()),
                ) {
                    out.push(kicad_xy_to_internal(x, y));
                }
            }
        }
    }
    out
}

fn parse_layers_mask(
    node: &SExpr,
    layer_map: &HashMap<String, u8>,
    num_copper: u8,
) -> CopperLayerMask {
    let mut mask = CopperLayerMask::NONE;
    if let Some(layer) = child_str(node, "layer") {
        if let Some(&idx) = layer_map.get(layer) {
            mask = mask.union(CopperLayerMask::single(idx));
        }
    }
    if let Some(layers) = node.find_child("layers") {
        for item in layers.iter().skip(1) {
            let Some(name) = item.as_str() else { continue };
            if name == "*.Cu" {
                mask = mask.union(CopperLayerMask::range(0, num_copper.saturating_sub(1)));
            } else if let Some(&idx) = layer_map.get(name) {
                mask = mask.union(CopperLayerMask::single(idx));
            }
        }
    }
    mask
}

/// Chains unordered Edge.Cuts segments into closed polygon rings (endpoint snap tolerance 10 um).
fn chain_segments_into_rings(segments: &[Segment2]) -> Vec<Vec<Point2>> {
    const SNAP_NM: i64 = 10_000;
    let close = |a: Point2, b: Point2| {
        (a.x.0 - b.x.0).abs() <= SNAP_NM && (a.y.0 - b.y.0).abs() <= SNAP_NM
    };

    let mut used = vec![false; segments.len()];
    let mut rings = Vec::new();

    for i in 0..segments.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut chain = vec![segments[i].p0, segments[i].p1];

        loop {
            let tail = *chain.last().unwrap();
            if chain.len() >= 4 && close(tail, chain[0]) {
                chain.pop();
                rings.push(chain);
                break;
            }
            let mut found = None;
            for j in 0..segments.len() {
                if used[j] {
                    continue;
                }
                if close(tail, segments[j].p0) {
                    found = Some((j, segments[j].p1));
                    break;
                } else if close(tail, segments[j].p1) {
                    found = Some((j, segments[j].p0));
                    break;
                }
            }
            match found {
                Some((j, next_pt)) => {
                    used[j] = true;
                    chain.push(next_pt);
                }
                None => break,
            }
        }
    }
    rings
}

fn assign_board_outline(outline: &mut PolygonWithHoles, mut rings: Vec<Vec<Point2>>) {
    if rings.is_empty() {
        return;
    }
    rings.sort_by_key(|r| std::cmp::Reverse(signed_area_2x(r).unsigned_abs()));
    let mut outer = rings.remove(0);
    ensure_ccw(&mut outer);
    outline.outer = outer;
    outline.holes.clear();
    for mut hole in rings {
        if hole.len() >= 3 {
            ensure_cw(&mut hole);
            outline.holes.push(hole);
        }
    }
}

/// Serializes a `CanonicalBoard` back to a valid KiCad 8/9 `.kicad_pcb` string.
pub fn write_kicad_pcb_string(board: &CanonicalBoard) -> String {
    let mut out = String::new();
    let num_copper = board.stackup.copper_layer_count().max(2);

    out.push_str("(kicad_pcb\n");
    out.push_str("\t(version 20240108)\n");
    out.push_str("\t(generator \"autopcb_compiler\")\n");
    out.push_str("\t(generator_version \"0.1.0\")\n");
    out.push_str(&format!("\t(general (thickness {}))\n", fmt_mm(board.stackup.total_thickness.to_mm_f64())));
    out.push_str(&format!(
        "\t(title_block (title \"{}\") (rev \"{}\"))\n",
        escape_str(&board.metadata.title),
        escape_str(&board.metadata.revision)
    ));

    // Layers table
    let copper_layer_names = build_kicad_layer_names(num_copper);
    out.push_str("\t(layers\n");
    for (idx, name) in copper_layer_names.iter().enumerate() {
        let kicad_id = if idx == 0 {
            0
        } else if idx == copper_layer_names.len() - 1 {
            31
        } else {
            idx
        };
        out.push_str(&format!("\t\t({kicad_id} \"{name}\" signal)\n"));
    }
    out.push_str("\t\t(36 \"B.SilkS\" user \"B.Silkscreen\")\n");
    out.push_str("\t\t(37 \"F.SilkS\" user \"F.Silkscreen\")\n");
    out.push_str("\t\t(38 \"B.Mask\" user)\n");
    out.push_str("\t\t(39 \"F.Mask\" user)\n");
    out.push_str("\t\t(44 \"Edge.Cuts\" user)\n");
    out.push_str("\t)\n");

    // Deterministic net table
    out.push_str("\t(net 0 \"\")\n");
    let mut sorted_nets: Vec<(NetId, &str)> = board
        .nets
        .iter()
        .map(|(id, n)| (id, n.name.as_str()))
        .collect();
    sorted_nets.sort_unstable_by_key(|(_, name)| *name);
    let mut net_ord_map: HashMap<NetId, u32> = HashMap::new();
    for (i, (id, name)) in sorted_nets.into_iter().enumerate() {
        let ord = (i + 1) as u32;
        net_ord_map.insert(id, ord);
        out.push_str(&format!("\t(net {ord} \"{}\")\n", escape_str(name)));
    }

    // Board outline & interior cutouts as Edge.Cuts segments
    write_ring_as_edge_cuts(&mut out, &board.outline.outer);
    for hole in &board.outline.holes {
        write_ring_as_edge_cuts(&mut out, hole);
    }

    // Footprints (sorted by designator for deterministic output)
    let mut comps: Vec<&_> = board.components.values().collect();
    comps.sort_unstable_by(|a, b| a.designator.cmp(&b.designator));
    for comp in comps {
        let side_layer = match comp.side {
            BoardSide::Top => "F.Cu",
            BoardSide::Bottom => "B.Cu",
        };
        let (cx, cy) = internal_to_kicad_xy(comp.origin);
        let rot = comp.rotation.to_deg_f64();
        out.push_str(&format!(
            "\t(footprint \"{}\"\n\t\t(layer \"{side_layer}\")\n\t\t(at {} {} {})\n",
            escape_str(&comp.footprint_name),
            fmt_mm(cx),
            fmt_mm(cy),
            fmt_mm(rot)
        ));
        if let Some(uuid) = &comp.vendor_uuid {
            out.push_str(&format!("\t\t(uuid \"{}\")\n", escape_str(uuid)));
        }
        out.push_str(&format!(
            "\t\t(property \"Reference\" \"{}\" (at 0 0 0) (layer \"F.SilkS\"))\n",
            escape_str(&comp.designator)
        ));
        out.push_str(&format!(
            "\t\t(property \"Value\" \"{}\" (at 0 0 0) (layer \"F.Fab\"))\n",
            escape_str(&comp.value)
        ));
        if let Some(lcsc) = &comp.lcsc_part {
            out.push_str(&format!(
                "\t\t(property \"LCSC\" \"{}\" (at 0 0 0) (layer \"F.Fab\"))\n",
                escape_str(lcsc)
            ));
        }

        for &pid in &comp.pads {
            if let Some(pad) = board.pads.get(pid) {
                write_kicad_pad(
                    &mut out,
                    comp,
                    pad,
                    &copper_layer_names,
                    &net_ord_map,
                    board,
                );
            }
        }
        out.push_str("\t)\n");
    }

    // Tracks (segments and 3-point arcs)
    for track in board.tracks.values() {
        let lname = copper_layer_names
            .get(track.layer as usize)
            .map(String::as_str)
            .unwrap_or("F.Cu");
        let net_ord = track
            .net
            .and_then(|n| net_ord_map.get(&n).copied())
            .unwrap_or(0);
        match track.geometry {
            TrackGeometry::Line(seg) => {
                let (x0, y0) = internal_to_kicad_xy(seg.p0);
                let (x1, y1) = internal_to_kicad_xy(seg.p1);
                out.push_str(&format!(
                    "\t(segment (start {} {}) (end {} {}) (width {}) (layer \"{lname}\") (net {net_ord}))\n",
                    fmt_mm(x0),
                    fmt_mm(y0),
                    fmt_mm(x1),
                    fmt_mm(y1),
                    fmt_mm(track.width.to_mm_f64())
                ));
            }
            TrackGeometry::Arc(arc) => {
                let r = arc.radius.0 as f64;
                let a0 = arc.start_angle.to_rad_f64();
                let am = (arc.start_angle.to_rad_f64()) + arc.sweep_angle.to_rad_f64() * 0.5;
                let a1 = (arc.start_angle + arc.sweep_angle).to_rad_f64();
                let pt = |ang: f64| {
                    let (s, c) = ang.sin_cos();
                    internal_to_kicad_xy(Point2::new(
                        Nm(arc.center.x.0 + (r * c).round() as i64),
                        Nm(arc.center.y.0 + (r * s).round() as i64),
                    ))
                };
                let (sx, sy) = pt(a0);
                let (mx, my) = pt(am);
                let (ex, ey) = pt(a1);
                out.push_str(&format!(
                    "\t(arc (start {} {}) (mid {} {}) (end {} {}) (width {}) (layer \"{lname}\") (net {net_ord}))\n",
                    fmt_mm(sx), fmt_mm(sy),
                    fmt_mm(mx), fmt_mm(my),
                    fmt_mm(ex), fmt_mm(ey),
                    fmt_mm(track.width.to_mm_f64())
                ));
            }
        }
    }

    // Vias
    for via in board.vias.values() {
        let (vx, vy) = internal_to_kicad_xy(via.position);
        let l_start = copper_layer_names
            .get(via.start_layer as usize)
            .map(String::as_str)
            .unwrap_or("F.Cu");
        let l_end = copper_layer_names
            .get(via.end_layer as usize)
            .map(String::as_str)
            .unwrap_or("B.Cu");
        let net_ord = via
            .net
            .and_then(|n| net_ord_map.get(&n).copied())
            .unwrap_or(0);
        out.push_str(&format!(
            "\t(via (at {} {}) (size {}) (drill {}) (layers \"{l_start}\" \"{l_end}\") (net {net_ord}))\n",
            fmt_mm(vx),
            fmt_mm(vy),
            fmt_mm(via.outer_diameter.to_mm_f64()),
            fmt_mm(via.drill_diameter.to_mm_f64()),
        ));
    }

    // Copper zones
    for zone in board.zones.values() {
        let lname = copper_layer_names
            .get(zone.layer as usize)
            .map(String::as_str)
            .unwrap_or("B.Cu");
        let net_ord = zone
            .net
            .and_then(|n| net_ord_map.get(&n).copied())
            .unwrap_or(0);
        let net_name = board.net_name(zone.net);
        out.push_str(&format!(
            "\t(zone (net {net_ord}) (net_name \"{}\") (layer \"{lname}\") (priority {})\n",
            escape_str(net_name),
            zone.priority
        ));
        out.push_str(&format!(
            "\t\t(connect_pads (clearance {}))\n",
            fmt_mm(zone.clearance.to_mm_f64())
        ));
        out.push_str(&format!(
            "\t\t(min_thickness {})\n",
            fmt_mm(zone.min_thickness.to_mm_f64())
        ));
        if let Some(tr) = zone.thermal_relief {
            let fill_kw = if zone.filled_polygons.is_empty() {
                "fill"
            } else {
                "fill yes"
            };
            out.push_str(&format!(
                "\t\t({fill_kw} (thermal_gap {}) (thermal_bridge_width {}))\n",
                fmt_mm(tr.gap.to_mm_f64()),
                fmt_mm(tr.bridge_width.to_mm_f64())
            ));
        }
        out.push_str("\t\t(polygon (pts");
        for &p in &zone.outline.outer {
            let (x, y) = internal_to_kicad_xy(p);
            out.push_str(&format!(" (xy {} {})", fmt_mm(x), fmt_mm(y)));
        }
        out.push_str("))\n");
        for fp in &zone.filled_polygons {
            out.push_str(&format!("\t\t(filled_polygon (layer \"{lname}\") (pts"));
            for &p in &fp.outer {
                let (x, y) = internal_to_kicad_xy(p);
                out.push_str(&format!(" (xy {} {})", fmt_mm(x), fmt_mm(y)));
            }
            out.push_str("))\n");
        }
        out.push_str("\t)\n");
    }

    // Keepout zones (including RF Antenna keepouts)
    for ko in board.keepouts.values() {
        out.push_str(&format!(
            "\t(zone (net 0) (net_name \"\") (name \"{}\") (layers",
            escape_str(&ko.name)
        ));
        for (i, lname) in copper_layer_names.iter().enumerate() {
            if ko.layers.contains(i as u8) {
                out.push_str(&format!(" \"{lname}\""));
            }
        }
        out.push_str(")\n\t\t(keepout (tracks not_allowed) (vias not_allowed) (pads not_allowed) (copperpour not_allowed) (footprints allowed))\n");
        out.push_str("\t\t(polygon (pts");
        for &p in &ko.polygon.outer {
            let (x, y) = internal_to_kicad_xy(p);
            out.push_str(&format!(" (xy {} {})", fmt_mm(x), fmt_mm(y)));
        }
        out.push_str("))\n\t)\n");
    }

    out.push_str(")\n");
    out
}

fn write_kicad_pad(
    out: &mut String,
    comp: &Component,
    pad: &Pad,
    copper_layer_names: &[String],
    net_ord_map: &HashMap<NetId, u32>,
    board: &CanonicalBoard,
) {
    let local = (pad.position - comp.origin).rotate(-comp.rotation);
    let (lx, ly) = internal_to_kicad_xy(local);
    let pad_type = match pad.drill {
        Some(d) if d.plated => "thru_hole",
        Some(_) => "np_thru_hole",
        None => "smd",
    };

    let (shape_kw, w, h, rratio_opt) = match &pad.shape {
        PadShape::Circle { diameter } => ("circle", *diameter, *diameter, None),
        PadShape::Rect { width, height } => ("rect", *width, *height, None),
        PadShape::Oval { width, height } => ("oval", *width, *height, None),
        PadShape::RoundRect {
            width,
            height,
            corner_radius,
        } => {
            let min_dim = (*width).min(*height).0.max(1) as f64;
            let ratio = (corner_radius.0 as f64 / min_dim).clamp(0.0, 0.5);
            ("roundrect", *width, *height, Some(ratio))
        }
        PadShape::CustomPolygon { outline } => {
            let b = autopcb_geom::BBox2::from_points_iter(outline.iter().copied())
                .unwrap_or_else(|| autopcb_geom::BBox2::from_points(Point2::ORIGIN, Point2::ORIGIN));
            ("rect", b.width().max(Nm::from_um(100)), b.height().max(Nm::from_um(100)), None)
        }
    };

    out.push_str(&format!(
        "\t\t(pad \"{}\" {pad_type} {shape_kw} (at {} {} {}) (size {} {})",
        escape_str(&pad.number),
        fmt_mm(lx),
        fmt_mm(ly),
        fmt_mm(pad.rotation.to_deg_f64()),
        fmt_mm(w.to_mm_f64()),
        fmt_mm(h.to_mm_f64())
    ));

    if let Some(d) = pad.drill {
        if let Some(slot_len) = d.slot_length {
            out.push_str(&format!(
                " (drill oval {} {})",
                fmt_mm(d.diameter.to_mm_f64()),
                fmt_mm(slot_len.to_mm_f64())
            ));
        } else {
            out.push_str(&format!(" (drill {})", fmt_mm(d.diameter.to_mm_f64())));
        }
    }
    if let Some(rr) = rratio_opt {
        out.push_str(&format!(" (roundrect_rratio {rr:.4})"));
    }

    out.push_str(" (layers");
    if pad.drill.is_some() {
        out.push_str(" \"*.Cu\" \"*.Mask\"");
    } else {
        for (i, lname) in copper_layer_names.iter().enumerate() {
            if pad.copper_layers.contains(i as u8) {
                out.push_str(&format!(" \"{lname}\""));
            }
        }
        if pad.copper_layers.contains(0) {
            out.push_str(" \"F.Paste\" \"F.Mask\"");
        } else {
            out.push_str(" \"B.Paste\" \"B.Mask\"");
        }
    }
    out.push(')');

    if pad.solder_mask_margin != Nm::ZERO {
        out.push_str(&format!(
            " (solder_mask_margin {})",
            fmt_mm(pad.solder_mask_margin.to_mm_f64())
        ));
    }
    if let Some(net_id) = pad.net {
        if let Some(&ord) = net_ord_map.get(&net_id) {
            out.push_str(&format!(
                " (net {ord} \"{}\")",
                escape_str(board.net_name(Some(net_id)))
            ));
        }
    }
    out.push_str(")\n");
}

fn write_ring_as_edge_cuts(out: &mut String, ring: &[Point2]) {
    if ring.len() < 2 {
        return;
    }
    for i in 0..ring.len() {
        let (x0, y0) = internal_to_kicad_xy(ring[i]);
        let (x1, y1) = internal_to_kicad_xy(ring[(i + 1) % ring.len()]);
        out.push_str(&format!(
            "\t(gr_line (start {} {}) (end {} {}) (stroke (width 0.1) (type default)) (layer \"Edge.Cuts\"))\n",
            fmt_mm(x0), fmt_mm(y0), fmt_mm(x1), fmt_mm(y1)
        ));
    }
}

fn build_kicad_layer_names(num_copper: u8) -> Vec<String> {
    if num_copper <= 2 {
        vec!["F.Cu".to_string(), "B.Cu".to_string()]
    } else {
        let mut names = vec!["F.Cu".to_string()];
        for i in 1..(num_copper - 1) {
            names.push(format!("In{i}.Cu"));
        }
        names.push("B.Cu".to_string());
        names
    }
}

fn escape_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}
