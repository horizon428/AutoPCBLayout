use crate::error::IoError;
use autopcb_geom::{
    ensure_ccw, ensure_cw, signed_area_2x, BBox2, DrillSpec, MicroDeg, Nm, PadShape, Point2,
    PolygonWithHoles, Segment2,
};
use autopcb_ir::{
    BoardSide, CanonicalBoard, Component, ComponentId, CopperLayerMask, DiffPairConstraint,
    KeepoutKind, KeepoutRegion, LayerKind, Net, NetId, Pad, Stackup, StackupLayer, Track,
    TrackGeometry, Via,
};
use serde_json::Value;
use std::collections::HashMap;

const EPRO_LAYER_TOP: i64 = 1;
const EPRO_LAYER_BOTTOM: i64 = 2;
const EPRO_LAYER_MULTI: i64 = 12;
const EPRO_LAYER_INNER_START: i64 = 15;
const EPRO_LAYER_KEEPOUT: i64 = 47;

#[derive(Clone, Debug)]
struct FootprintPadDef {
    fp_pad_id: String,
    num: String,
    layer_id: i64,
    local_pos: Point2,
    pad_angle: MicroDeg,
    shape: PadShape,
    drill: Option<DrillSpec>,
    solder_mask_margin: Nm,
}

#[derive(Clone, Debug, Default)]
struct FootprintDef {
    title: String,
    pads: Vec<FootprintPadDef>,
    local_courtyard: Option<BBox2>,
}

#[derive(Clone, Debug, Default)]
struct DeviceDef {
    title: String,
    footprint_uuid: Option<String>,
    lcsc_part: Option<String>,
    value: Option<String>,
}

#[inline]
fn mil_to_nm(mil: f64) -> Nm {
    Nm::from_mil_f64(mil)
}

#[inline]
fn mil_pt(x: f64, y: f64) -> Point2 {
    Point2::new(mil_to_nm(x), mil_to_nm(y))
}

/// Parses an EasyEDA Pro v2/v4 `.epru` streaming multi-document file (`header_json||body_json|`)
/// into a complete `CanonicalBoard` with instantiated footprint pads, nets, diff pairs, stackup,
/// board outline, tracks, vias, and LCSC part numbers.
pub fn parse_epru_stream(text: &str, project_title: &str) -> Result<CanonicalBoard, IoError> {
    let mut footprints: HashMap<String, FootprintDef> = HashMap::new();
    let mut devices: HashMap<String, DeviceDef> = HashMap::new();
    let mut pcb_records: Vec<(Value, Value)> = Vec::new();
    let mut sch_comp_xy: HashMap<(String, String), [i64; 2]> = HashMap::new();
    let mut sch_comp_des: HashMap<(String, String), String> = HashMap::new();

    // Split stream into typed documents by DOCHEAD markers.
    let mut cur_doc_type = String::new();
    let mut cur_doc_uuid = String::new();

    for raw_line in text.lines() {
        let line = raw_line.trim().trim_end_matches('|').trim();
        if line.is_empty() {
            continue;
        }
        let Some((h_str, b_str)) = line.split_once("||") else {
            continue;
        };
        let b_clean = b_str.trim().trim_end_matches('|').trim();
        let Ok(h) = serde_json::from_str::<Value>(h_str) else {
            continue;
        };
        let b = if b_clean.is_empty() {
            Value::Null
        } else {
            serde_json::from_str::<Value>(b_clean).unwrap_or(Value::Null)
        };

        let rec_type = h.get("type").and_then(Value::as_str).unwrap_or("");
        if rec_type == "DOCHEAD" {
            cur_doc_type = b
                .get("docType")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            cur_doc_uuid = b
                .get("uuid")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            continue;
        }

        match cur_doc_type.as_str() {
            "FOOTPRINT" => {
                let fp = footprints.entry(cur_doc_uuid.clone()).or_default();
                if rec_type == "META" {
                    if let Some(t) = b.get("title").and_then(Value::as_str) {
                        fp.title = t.to_string();
                    }
                } else if rec_type == "PAD" {
                    if let Some(pad_def) = parse_epru_footprint_pad(&h, &b) {
                        let pb = pad_def.shape.world_bbox(pad_def.local_pos, pad_def.pad_angle);
                        fp.local_courtyard = Some(match fp.local_courtyard {
                            Some(prev) => prev.union(pb),
                            None => pb,
                        });
                        fp.pads.push(pad_def);
                    }
                } else if rec_type == "POLY" {
                    if let Some(tokens) = b.get("path").and_then(Value::as_array) {
                        let pts = decode_epru_path(tokens);
                        if let Some(pb) = BBox2::from_points_iter(pts) {
                            fp.local_courtyard = Some(match fp.local_courtyard {
                                Some(prev) => prev.union(pb),
                                None => pb,
                            });
                        }
                    }
                }
            }
            "DEVICE" => {
                let dev = devices.entry(cur_doc_uuid.clone()).or_default();
                if rec_type == "META" {
                    if let Some(t) = b.get("title").and_then(Value::as_str) {
                        dev.title = t.to_string();
                    }
                    if let Some(attrs) = b.get("attributes") {
                        if let Some(fp_u) = attrs.get("Footprint").and_then(Value::as_str) {
                            if !fp_u.is_empty() {
                                dev.footprint_uuid = Some(fp_u.to_string());
                            }
                        }
                        if let Some(val) = attrs.get("Name").and_then(Value::as_str) {
                            if !val.is_empty() {
                                dev.value = Some(val.to_string());
                            }
                        }
                        for key in [
                            "Supplier Part",
                            "SuppliersPartNumber",
                            "LCSC Part",
                            "LCSC",
                            "lcsc_part",
                        ] {
                            if let Some(s) = attrs.get(key).and_then(Value::as_str) {
                                let trimmed = s.trim();
                                if !trimmed.is_empty() {
                                    dev.lcsc_part = Some(trimmed.to_string());
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            "SCH" | "SCH_PAGE" => {
                if rec_type == "COMPONENT" {
                    if let (Some(id), Some(x), Some(y)) = (
                        h.get("id").and_then(Value::as_str),
                        b.get("x").and_then(Value::as_f64),
                        b.get("y").and_then(Value::as_f64),
                    ) {
                        sch_comp_xy.insert(
                            (cur_doc_uuid.clone(), id.to_string()),
                            [(x * 1000.0).round() as i64, (y * 1000.0).round() as i64],
                        );
                    }
                } else if rec_type == "ATTR"
                    && b.get("key").and_then(Value::as_str) == Some("Designator")
                {
                    if let (Some(pid), Some(val)) = (
                        b.get("parentId").and_then(Value::as_str),
                        b.get("value").and_then(Value::as_str),
                    ) {
                        let trimmed = val.trim();
                        if !trimmed.is_empty() {
                            sch_comp_des.insert(
                                (cur_doc_uuid.clone(), pid.to_string()),
                                trimmed.to_string(),
                            );
                        }
                    }
                }
            }
            "PCB" => {
                pcb_records.push((h, b));
            }
            _ => {}
        }
    }

    if pcb_records.is_empty() {
        return Err(IoError::InvalidFormat {
            format: "epro2",
            message: "no PCB document found inside .epru stream".to_string(),
        });
    }

    // Determine copper layer count and build physical stackup from LAYER / LAYER_PHYS.
    let mut inner_copper_ids: Vec<i64> = Vec::new();
    let mut phys_thick_mil: HashMap<i64, (f64, String, f64)> = HashMap::new();
    for (h, b) in &pcb_records {
        match h.get("type").and_then(Value::as_str).unwrap_or("") {
            "LAYER" => {
                if b.get("use").and_then(Value::as_bool).unwrap_or(false) {
                    if let Some(lid) = parse_id_i64(h.get("id")) {
                        let lt = b.get("layerType").and_then(Value::as_str).unwrap_or("");
                        if lt.starts_with("INNER") || (EPRO_LAYER_INNER_START..EPRO_LAYER_KEEPOUT).contains(&lid) {
                            inner_copper_ids.push(lid);
                        }
                    }
                }
            }
            "LAYER_PHYS" => {
                if let Some(lid) = parse_id_i64(h.get("id")) {
                    let thick = b.get("thickness").and_then(Value::as_f64).unwrap_or(0.0);
                    let mat = b
                        .get("material")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let er = b.get("permittivity").and_then(Value::as_f64).unwrap_or(4.5);
                    if thick > 0.0 {
                        phys_thick_mil.insert(lid, (thick, mat, er));
                    }
                }
            }
            _ => {}
        }
    }
    inner_copper_ids.sort_unstable();
    inner_copper_ids.dedup();
    let num_copper = (2 + inner_copper_ids.len()) as u8;

    let stackup = build_stackup_from_epru(num_copper, &phys_thick_mil);
    let mut board = CanonicalBoard::new(project_title, stackup);
    for (key, des) in sch_comp_des {
        if let Some(&xy) = sch_comp_xy.get(&key) {
            board.metadata.schematic_positions.insert(des, xy);
        }
    }

    // Map EasyEDA layer ID -> copper index.
    let map_copper_layer = |lid: i64| -> Option<u8> {
        if lid == EPRO_LAYER_TOP {
            Some(0)
        } else if lid == EPRO_LAYER_BOTTOM {
            Some(num_copper - 1)
        } else {
            inner_copper_ids
                .iter()
                .position(|&x| x == lid)
                .map(|pos| (pos + 1) as u8)
        }
    };

    // 1. Parse NET records & auto-extract differential pairs!
    let mut net_by_name_upper: HashMap<String, NetId> = HashMap::new();
    let mut diff_pair_acc: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
    let mut ensure_net = |board: &mut CanonicalBoard, raw_name: &str| -> Option<NetId> {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            return None;
        }
        let key = trimmed.to_ascii_uppercase();
        if let Some(&id) = net_by_name_upper.get(&key) {
            return Some(id);
        }
        let id = board.nets.insert(Net {
            name: trimmed.to_string(),
            class_name: None,
        });
        net_by_name_upper.insert(key, id);
        Some(id)
    };

    for (h, b) in &pcb_records {
        if h.get("type").and_then(Value::as_str) == Some("NET") {
            if let Some(net_name) = parse_id_string_at(h.get("id"), 1) {
                if ensure_net(&mut board, &net_name).is_some() {
                    if let Some(dp_name) = b.get("differentialName").and_then(Value::as_str) {
                        if !dp_name.is_empty() {
                            let is_pos = b
                                .get("isPositiveNet")
                                .and_then(Value::as_bool)
                                .unwrap_or(true);
                            let entry = diff_pair_acc.entry(dp_name.to_string()).or_default();
                            if is_pos {
                                entry.0 = Some(net_name);
                            } else {
                                entry.1 = Some(net_name);
                            }
                        }
                    }
                }
            }
        }
    }
    for (dp_name, (pos_opt, neg_opt)) in diff_pair_acc {
        if let (Some(pos_net), Some(neg_net)) = (pos_opt, neg_opt) {
            let target_z = if dp_name.to_ascii_uppercase().contains("USB") {
                90.0
            } else {
                100.0
            };
            board.intent.diff_pairs.push(DiffPairConstraint {
                name: dp_name,
                pos_net,
                neg_net,
                target_diff_impedance_ohm: target_z,
                max_skew_mm: 0.5,
                require_continuous_ref_plane: true,
            });
        }
    }

    // 2. Parse BOARD outline (with rounded ARC corners discretized smoothly).
    let mut outline_rings: Vec<Vec<Point2>> = Vec::new();
    for (h, b) in &pcb_records {
        if h.get("type").and_then(Value::as_str) == Some("BOARD") {
            if let Some(paths) = b.get("path").and_then(Value::as_array) {
                for sub in paths {
                    if let Some(tokens) = sub.as_array() {
                        let ring = decode_epru_path(tokens);
                        if ring.len() >= 3 {
                            outline_rings.push(ring);
                        }
                    }
                }
            }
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

    // 3. Parse COMPONENT records & attach ATTRs (Device UUID, Designator, Name/Value).
    let mut comp_by_epru_id: HashMap<String, ComponentId> = HashMap::new();
    let mut comp_device_uuid: HashMap<String, String> = HashMap::new();
    let mut comp_fp_hint: HashMap<String, String> = HashMap::new();

    for (h, b) in &pcb_records {
        if h.get("type").and_then(Value::as_str) == Some("COMPONENT") {
            let cid_str = h.get("id").and_then(Value::as_str).unwrap_or("").to_string();
            let lid = b.get("layerId").and_then(Value::as_i64).unwrap_or(EPRO_LAYER_TOP);
            let x = b.get("x").and_then(Value::as_f64).unwrap_or(0.0);
            let y = b.get("y").and_then(Value::as_f64).unwrap_or(0.0);
            let angle = b.get("angle").and_then(Value::as_f64).unwrap_or(0.0);
            let attrs = b.get("attrs");
            let fp_name = attrs
                .and_then(|a| a.get("Name").and_then(Value::as_str))
                .unwrap_or("")
                .to_string();
            let lib_ref = attrs
                .and_then(|a| a.get("Library Ref").and_then(Value::as_str))
                .unwrap_or("")
                .to_string();

            let comp_id = board.components.insert(Component {
                designator: cid_str.clone(),
                value: lib_ref,
                footprint_name: fp_name.clone(),
                lcsc_part: None,
                side: if lid == EPRO_LAYER_BOTTOM {
                    BoardSide::Bottom
                } else {
                    BoardSide::Top
                },
                origin: mil_pt(x, y),
                rotation: MicroDeg::from_deg_f64(angle),
                pads: Vec::new(),
                courtyard: None,
                power_dissipation_mw: None,
                vendor_uuid: Some(cid_str.clone()),
            });
            comp_by_epru_id.insert(cid_str.clone(), comp_id);
            if !fp_name.is_empty() {
                comp_fp_hint.insert(cid_str, fp_name);
            }
        }
    }

    for (h, b) in &pcb_records {
        if h.get("type").and_then(Value::as_str) == Some("ATTR") {
            let parent = b.get("parentId").and_then(Value::as_str).unwrap_or("");
            let key = b.get("key").and_then(Value::as_str).unwrap_or("");
            let val = b.get("value").and_then(Value::as_str).unwrap_or("");
            if let Some(&cid) = comp_by_epru_id.get(parent) {
                let comp = &mut board.components[cid];
                match key {
                    "Designator" if !val.is_empty() => comp.designator = val.to_string(),
                    "Name" | "Value" if !val.is_empty() => comp.value = val.to_string(),
                    "Device" if !val.is_empty() => {
                        comp_device_uuid.insert(parent.to_string(), val.to_string());
                        if let Some(dev) = devices.get(val) {
                            if comp.lcsc_part.is_none() {
                                comp.lcsc_part = dev.lcsc_part.clone();
                            }
                            if comp.value.is_empty() {
                                if let Some(dv) = &dev.value {
                                    comp.value = dv.clone();
                                }
                            }
                        }
                    }
                    "Supplier Part" | "SuppliersPartNumber" | "LCSC Part" | "LCSC"
                        if !val.is_empty() =>
                    {
                        comp.lcsc_part = Some(val.to_string());
                    }
                    _ => {}
                }
            }
        }
    }

    // 4. Collect PAD_NET bindings: (comp_epru_id, fp_pad_id_or_num) -> net_name
    let mut pad_net_by_fpid: HashMap<(String, String), String> = HashMap::new();
    let mut pad_net_by_num: HashMap<(String, String), String> = HashMap::new();
    for (h, b) in &pcb_records {
        if h.get("type").and_then(Value::as_str) == Some("PAD_NET") {
            let net_name = b.get("padNet").and_then(Value::as_str).unwrap_or("").trim();
            if net_name.is_empty() {
                continue;
            }
            if let (Some(comp_eid), Some(pad_num)) = (
                parse_id_string_at(h.get("id"), 1),
                parse_id_string_at(h.get("id"), 2),
            ) {
                pad_net_by_num.insert((comp_eid.clone(), pad_num), net_name.to_string());
                if let Some(fp_pid) = parse_id_string_at(h.get("id"), 3) {
                    pad_net_by_fpid.insert((comp_eid, fp_pid), net_name.to_string());
                }
            }
        }
    }

    // Build fallback footprint lookup by title in case a Device lacks an explicit Footprint UUID.
    let fp_by_title: HashMap<&str, &FootprintDef> = footprints
        .values()
        .filter(|f| !f.title.is_empty())
        .map(|f| (f.title.as_str(), f))
        .collect();

    // 5. Instantiate every component's footprint pads in exact world coordinates!
    let comp_entries: Vec<(String, ComponentId)> =
        comp_by_epru_id.iter().map(|(k, &v)| (k.clone(), v)).collect();

    for (comp_eid, cid) in comp_entries {
        let fp_opt = comp_device_uuid
            .get(&comp_eid)
            .and_then(|du| devices.get(du))
            .and_then(|d| d.footprint_uuid.as_ref())
            .and_then(|fu| footprints.get(fu))
            .or_else(|| {
                comp_fp_hint
                    .get(&comp_eid)
                    .and_then(|t| fp_by_title.get(t.as_str()).copied())
            });

        let Some(fp_def) = fp_opt else {
            continue;
        };

        let (origin, comp_rot, side) = {
            let c = &mut board.components[cid];
            if c.courtyard.is_none() {
                c.courtyard = fp_def.local_courtyard;
            }
            (c.origin, c.rotation, c.side)
        };
        let is_bottom = side == BoardSide::Bottom;

        for pdef in &fp_def.pads {
            let net_name_opt = pad_net_by_fpid
                .get(&(comp_eid.clone(), pdef.fp_pad_id.clone()))
                .or_else(|| pad_net_by_num.get(&(comp_eid.clone(), pdef.num.clone())));
            let net = net_name_opt.and_then(|n| ensure_net(&mut board, n));

            let local = if is_bottom {
                Point2::new(-pdef.local_pos.x, pdef.local_pos.y)
            } else {
                pdef.local_pos
            };
            let world_pos = origin + local.rotate(comp_rot);
            let world_rot = if is_bottom {
                (comp_rot - pdef.pad_angle).normalized()
            } else {
                (comp_rot + pdef.pad_angle).normalized()
            };

            let copper_layers = if pdef.layer_id == EPRO_LAYER_MULTI || pdef.drill.is_some() {
                CopperLayerMask::range(0, num_copper - 1)
            } else if is_bottom {
                if pdef.layer_id == EPRO_LAYER_TOP {
                    CopperLayerMask::single(num_copper - 1)
                } else {
                    CopperLayerMask::TOP
                }
            } else {
                map_copper_layer(pdef.layer_id)
                    .map(CopperLayerMask::single)
                    .unwrap_or(CopperLayerMask::TOP)
            };

            let pid = board.pads.insert(Pad {
                component: cid,
                number: pdef.num.clone(),
                net,
                position: world_pos,
                rotation: world_rot,
                shape: pdef.shape.clone(),
                drill: pdef.drill,
                copper_layers,
                solder_mask_margin: pdef.solder_mask_margin,
            });
            board.components[cid].pads.push(pid);
        }
    }

    // 6. Parse any routed LINE/TRACK, VIA, REGION keepouts present in PCB document.
    for (h, b) in &pcb_records {
        let rtype = h.get("type").and_then(Value::as_str).unwrap_or("");
        match rtype {
            "LINE" | "TRACK" => {
                let lid = b.get("layerId").and_then(Value::as_i64).unwrap_or(EPRO_LAYER_TOP);
                let Some(layer) = map_copper_layer(lid) else {
                    continue;
                };
                let net_name = b.get("netName").and_then(Value::as_str).unwrap_or("");
                let net = ensure_net(&mut board, net_name);
                let width = mil_to_nm(b.get("width").and_then(Value::as_f64).unwrap_or(10.0));
                // Skip sub-25um EasyEDA copper-pour hatch/fill helper strokes (not electrical tracks)
                if width.0 < 25_000 {
                    continue;
                }
                if let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
                    b.get("startX").and_then(Value::as_f64),
                    b.get("startY").and_then(Value::as_f64),
                    b.get("endX").and_then(Value::as_f64),
                    b.get("endY").and_then(Value::as_f64),
                ) {
                    board.tracks.insert(Track {
                        net,
                        layer,
                        width,
                        geometry: TrackGeometry::Line(Segment2::new(mil_pt(x0, y0), mil_pt(x1, y1))),
                        vendor_uuid: h.get("id").and_then(Value::as_str).map(str::to_string),
                    });
                }
            }
            "VIA" => {
                let net_name = b.get("netName").and_then(Value::as_str).unwrap_or("");
                let net = ensure_net(&mut board, net_name);
                if let (Some(x), Some(y)) = (
                    b.get("centerX").or_else(|| b.get("x")).and_then(Value::as_f64),
                    b.get("centerY").or_else(|| b.get("y")).and_then(Value::as_f64),
                ) {
                    let drill = mil_to_nm(
                        b.get("holeDiameter")
                            .or_else(|| b.get("innerDiameter"))
                            .and_then(Value::as_f64)
                            .unwrap_or(12.0),
                    );
                    let outer = mil_to_nm(
                        b.get("diameter")
                            .or_else(|| b.get("outerDiameter"))
                            .and_then(Value::as_f64)
                            .unwrap_or(24.0),
                    );
                    board.vias.insert(Via {
                        net,
                        position: mil_pt(x, y),
                        outer_diameter: outer,
                        drill_diameter: drill,
                        start_layer: 0,
                        end_layer: num_copper - 1,
                        plating_thickness: Via::DEFAULT_PLATING_NM,
                        vendor_uuid: h.get("id").and_then(Value::as_str).map(str::to_string),
                    });
                }
            }
            "REGION" => {
                let prohibit = b
                    .get("prohibitType")
                    .and_then(Value::as_array)
                    .map(|a| !a.is_empty())
                    .unwrap_or(false);
                if prohibit {
                    if let Some(paths) = b.get("path").and_then(Value::as_array) {
                        for sub in paths {
                            if let Some(tokens) = sub.as_array() {
                                let mut poly = decode_epru_path(tokens);
                                if poly.len() >= 3 {
                                    ensure_ccw(&mut poly);
                                    board.keepouts.insert(KeepoutRegion {
                                        name: h
                                            .get("id")
                                            .and_then(Value::as_str)
                                            .unwrap_or("keepout")
                                            .to_string(),
                                        kind: KeepoutKind::Copper,
                                        layers: CopperLayerMask::range(0, num_copper - 1),
                                        polygon: PolygonWithHoles {
                                            outer: poly,
                                            holes: Vec::new(),
                                        },
                                    });
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok(board)
}

fn parse_epru_footprint_pad(h: &Value, b: &Value) -> Option<FootprintPadDef> {
    let fp_pad_id = h.get("id").and_then(Value::as_str)?.to_string();
    let num = b.get("num").and_then(Value::as_str).unwrap_or("").to_string();
    let layer_id = b.get("layerId").and_then(Value::as_i64).unwrap_or(EPRO_LAYER_TOP);
    let cx = b.get("centerX").and_then(Value::as_f64).unwrap_or(0.0);
    let cy = b.get("centerY").and_then(Value::as_f64).unwrap_or(0.0);
    let pad_angle = MicroDeg::from_deg_f64(b.get("padAngle").and_then(Value::as_f64).unwrap_or(0.0));
    let plated = b.get("plated").and_then(Value::as_bool).unwrap_or(true);

    let dp = b.get("defaultPad")?;
    let pad_type = dp.get("padType").and_then(Value::as_str).unwrap_or("RECT");
    let w = mil_to_nm(dp.get("width").and_then(Value::as_f64).unwrap_or(20.0));
    let h_dim = mil_to_nm(dp.get("height").and_then(Value::as_f64).unwrap_or(20.0));
    let rad = mil_to_nm(dp.get("radius").and_then(Value::as_f64).unwrap_or(0.0));

    let shape = match pad_type {
        "ELLIPSE" | "CIRCLE" => {
            if w == h_dim {
                PadShape::Circle { diameter: w }
            } else {
                PadShape::Oval {
                    width: w,
                    height: h_dim,
                }
            }
        }
        "OVAL" => PadShape::Oval {
            width: w,
            height: h_dim,
        },
        _ => {
            if rad.0 > 0 {
                PadShape::RoundRect {
                    width: w,
                    height: h_dim,
                    corner_radius: rad,
                }
            } else {
                PadShape::Rect {
                    width: w,
                    height: h_dim,
                }
            }
        }
    };

    let drill = b.get("hole").and_then(|hl| {
        let hw = hl.get("width").and_then(Value::as_f64).unwrap_or(0.0);
        let hh = hl.get("height").and_then(Value::as_f64).unwrap_or(0.0);
        if hw <= 0.0 && hh <= 0.0 {
            return None;
        }
        let htype = hl.get("holeType").and_then(Value::as_str).unwrap_or("ROUND");
        if htype == "SLOT" && hh > 0.0 && (hw - hh).abs() > 1e-3 {
            let d = mil_to_nm(hw.min(hh));
            let len = mil_to_nm(hw.max(hh));
            Some(DrillSpec {
                diameter: d,
                slot_length: Some(len),
                plated,
                offset: Point2::ORIGIN,
            })
        } else {
            let d = mil_to_nm(hw.max(hh));
            Some(DrillSpec {
                diameter: d,
                slot_length: None,
                plated,
                offset: Point2::ORIGIN,
            })
        }
    });

    let sm_margin = b
        .get("topSolderExpansion")
        .or_else(|| b.get("bottomSolderExpansion"))
        .and_then(Value::as_f64)
        .map(mil_to_nm)
        .unwrap_or(Nm::ZERO);

    Some(FootprintPadDef {
        fp_pad_id,
        num,
        layer_id,
        local_pos: mil_pt(cx, cy),
        pad_angle,
        shape,
        drill,
        solder_mask_margin: sm_margin,
    })
}

/// Decodes an EasyEDA Pro path token array `[x0, y0, "L", x1, y1, "ARC", sweep_deg, x2, y2, ...]`
/// into an exact polygon ring (discretizing circular ARC segments cleanly).
fn decode_epru_path(tokens: &[Value]) -> Vec<Point2> {
    if tokens.len() < 2 {
        return Vec::new();
    }
    let (Some(mut cx), Some(mut cy)) = (tokens[0].as_f64(), tokens[1].as_f64()) else {
        return Vec::new();
    };
    let mut pts = vec![mil_pt(cx, cy)];
    let mut i = 2usize;

    while i < tokens.len() {
        if let Some(cmd) = tokens[i].as_str() {
            match cmd {
                "L" => {
                    if i + 2 < tokens.len() {
                        if let (Some(nx), Some(ny)) = (tokens[i + 1].as_f64(), tokens[i + 2].as_f64()) {
                            pts.push(mil_pt(nx, ny));
                            cx = nx;
                            cy = ny;
                        }
                        i += 3;
                    } else {
                        break;
                    }
                }
                "ARC" => {
                    if i + 3 < tokens.len() {
                        if let (Some(sweep_deg), Some(nx), Some(ny)) = (
                            tokens[i + 1].as_f64(),
                            tokens[i + 2].as_f64(),
                            tokens[i + 3].as_f64(),
                        ) {
                            append_epru_arc_points(&mut pts, cx, cy, nx, ny, sweep_deg);
                            cx = nx;
                            cy = ny;
                        }
                        i += 4;
                    } else {
                        break;
                    }
                }
                _ => i += 1,
            }
        } else if i + 1 < tokens.len() {
            if let (Some(nx), Some(ny)) = (tokens[i].as_f64(), tokens[i + 1].as_f64()) {
                pts.push(mil_pt(nx, ny));
                cx = nx;
                cy = ny;
            }
            i += 2;
        } else {
            break;
        }
    }

    // Remove closing duplicate if last point equals first point.
    if pts.len() >= 2 && pts.first() == pts.last() {
        pts.pop();
    }
    pts
}

fn append_epru_arc_points(
    pts: &mut Vec<Point2>,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    sweep_deg: f64,
) {
    let sweep_rad = sweep_deg.to_radians();
    let dx = x1 - x0;
    let dy = y1 - y0;
    let chord = (dx * dx + dy * dy).sqrt();
    if chord < 1e-6 || sweep_rad.abs() < 1e-4 {
        pts.push(mil_pt(x1, y1));
        return;
    }
    let half = 0.5 * sweep_rad;
    let r = (0.5 * chord) / half.sin().abs();
    let mx = 0.5 * (x0 + x1);
    let my = 0.5 * (y0 + y1);
    let dist_mid = (r * r - 0.25 * chord * chord).max(0.0).sqrt();
    // Perpendicular unit vector rotated +90 deg (left of chord) for positive CCW sweep.
    let sign = if sweep_rad >= 0.0 { 1.0 } else { -1.0 };
    let ux = -dy / chord;
    let uy = dx / chord;
    let cx = mx + sign * ux * dist_mid;
    let cy = my + sign * uy * dist_mid;
    let a0 = (y0 - cy).atan2(x0 - cx);

    let steps = ((sweep_rad.abs() / (15.0_f64.to_radians())).ceil() as usize).clamp(2, 32);
    for s in 1..=steps {
        let a = a0 + sweep_rad * (s as f64 / steps as f64);
        let (sa, ca) = a.sin_cos();
        pts.push(mil_pt(cx + r * ca, cy + r * sa));
    }
}

fn build_stackup_from_epru(
    num_copper: u8,
    phys: &HashMap<i64, (f64, String, f64)>,
) -> Stackup {
    if num_copper >= 4 {
        return Stackup::jlcpcb_4l_jlc04161h();
    }
    let t_top = phys
        .get(&EPRO_LAYER_TOP)
        .map(|(t, _, _)| mil_to_nm(*t))
        .unwrap_or(Nm::from_um(35));
    let t_bot = phys
        .get(&EPRO_LAYER_BOTTOM)
        .map(|(t, _, _)| mil_to_nm(*t))
        .unwrap_or(Nm::from_um(35));
    // Core dielectric entry (often layer 361 or any FR-4 entry)
    let (t_core, er_core) = phys
        .values()
        .find(|(_, m, _)| m.to_ascii_uppercase().contains("FR"))
        .map(|(t, _, er)| (mil_to_nm(*t), *er as f32))
        .unwrap_or((Nm::from_um(1_530), Stackup::FR4_EPSILON_R));

    let total = t_top + t_core + t_bot;
    Stackup {
        name: format!("EasyEDA-Pro-2L-{:.2}mm", total.to_mm_f64()),
        total_thickness: total,
        layers: vec![
            StackupLayer {
                copper_index: Some(0),
                name: "F.Cu".into(),
                kind: LayerKind::Copper,
                thickness: t_top,
                epsilon_r: 1.0,
                thermal_conductivity: Stackup::CU_THERMAL_K,
                electrical_conductivity: Stackup::CU_SIGMA_20C,
            },
            StackupLayer {
                copper_index: None,
                name: "Core".into(),
                kind: LayerKind::Core,
                thickness: t_core,
                epsilon_r: er_core,
                thermal_conductivity: Stackup::FR4_THERMAL_K,
                electrical_conductivity: 0.0,
            },
            StackupLayer {
                copper_index: Some(1),
                name: "B.Cu".into(),
                kind: LayerKind::Copper,
                thickness: t_bot,
                epsilon_r: 1.0,
                thermal_conductivity: Stackup::CU_THERMAL_K,
                electrical_conductivity: Stackup::CU_SIGMA_20C,
            },
        ],
    }
}

fn parse_id_i64(id_val: Option<&Value>) -> Option<i64> {
    let s = id_val?.as_str()?;
    let arr: Value = serde_json::from_str(s).ok()?;
    arr.as_array()?.get(1)?.as_i64()
}

fn parse_id_string_at(id_val: Option<&Value>, idx: usize) -> Option<String> {
    let s = id_val?.as_str()?;
    let arr: Value = serde_json::from_str(s).ok()?;
    arr.as_array()?.get(idx)?.as_str().map(str::to_string)
}
