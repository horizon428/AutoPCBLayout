use autopcb_compute::{
    extract_stackup_physics, pack_soa_to_gpu, ComputeError, ElectricalExcitation, ExcitationKind,
    HeatSourceRegion, PackedBoardData, PackedZonePoly, ThermalIrDropConfig,
};
use autopcb_geom::{Nm, Point2, PolygonWithHoles};
use autopcb_ir::{
    BoardSide, CanonicalBoard, CopperLayerMask, KeepoutKind, KeepoutRegion, NetId, PinRef,
    SoABoardView,
};
use std::collections::HashMap;

/// Converts `CanonicalBoard` + `CircuitIntentIR` into GPU-ready `PackedBoardData` and `ThermalIrDropConfig`.
pub fn build_verification_inputs(
    board: &CanonicalBoard,
    grid_step_nm: i64,
) -> Result<(SoABoardView, PackedBoardData, ThermalIrDropConfig), ComputeError> {
    // Inject explicit RF module antenna keepouts from intent if not already present as board keepouts.
    let mut augmented = board.clone();
    let num_layers = augmented.stackup.copper_layer_count().max(2);
    for rf in &board.intent.rf_modules {
        if rf.antenna_keepout_poly_mm.len() >= 3 {
            let poly: Vec<Point2> = rf
                .antenna_keepout_poly_mm
                .iter()
                .map(|&[x, y]| Point2::from_mm(x, y))
                .collect();
            let already_exists = augmented
                .keepouts
                .values()
                .any(|k| k.kind == KeepoutKind::RfAntenna && k.name.contains(&rf.designator));
            if !already_exists {
                augmented.keepouts.insert(KeepoutRegion {
                    name: format!("RF_ANTENNA_{}", rf.designator),
                    kind: KeepoutKind::RfAntenna,
                    layers: CopperLayerMask::range(0, num_layers - 1),
                    polygon: PolygonWithHoles {
                        outer: poly,
                        holes: Vec::new(),
                    },
                });
            }
        }
    }

    let soa = augmented
        .compile_soa(Nm::from_mm(4), Nm::from_um(5))
        .map_err(|e| ComputeError::GpuExecution(format!("SoA compilation failed: {e}")))?;

    let outline_refs: Vec<&[Point2]> = std::iter::once(augmented.outline.outer.as_slice())
        .chain(augmented.outline.holes.iter().map(Vec::as_slice))
        .collect();
    let mut packed = pack_soa_to_gpu(&soa, &outline_refs)?;

    // Populate exact stackup physics from the board.
    let (cu_t, diel_t, diel_k, cu_sigma, cu_k) = extract_stackup_physics(&augmented.stackup);
    packed.copper_thickness_m = cu_t;
    packed.dielectric_thickness_m = diel_t;
    packed.dielectric_thermal_k = diel_k;
    packed.copper_sigma_20c = cu_sigma;
    packed.copper_thermal_k = cu_k;

    // Build reverse net name -> dense net_id map (`1..=N`).
    let mut net_id_by_key: HashMap<NetId, u32> = HashMap::new();
    let mut net_id_by_name: HashMap<String, u32> = HashMap::new();
    for (idx, &nid) in soa.net_ids.iter().enumerate() {
        let dense = (idx + 1) as u32;
        net_id_by_key.insert(nid, dense);
        if let Some(net) = augmented.nets.get(nid) {
            net_id_by_name.insert(net.name.to_ascii_uppercase(), dense);
        }
    }

    // Pack all filled copper zones for 2.5D thermal & IR-drop rasterization.
    for zone in augmented.zones.values() {
        let dense_net = zone
            .net
            .and_then(|nid| net_id_by_key.get(&nid).copied())
            .unwrap_or(0);
        for fp in &zone.filled_polygons {
            packed.filled_zones.push(PackedZonePoly {
                layer: zone.layer,
                net_id: dense_net,
                polygon: fp.clone(),
            });
        }
    }

    // Build electrical excitations from highest-current power rail in `CircuitIntentIR`.
    let mut excitations = Vec::new();
    if let Some(rail) = augmented
        .intent
        .power_rails
        .iter()
        .max_by(|a, b| a.max_current_a.total_cmp(&b.max_current_a))
    {
        if let Some(&dense_net) = net_id_by_name.get(&rail.net_name.to_ascii_uppercase()) {
            for src_pin in &rail.source_pins {
                if let Some((pos, layers)) = locate_pin(&augmented, src_pin) {
                    excitations.push(ElectricalExcitation {
                        net_id: dense_net,
                        kind: ExcitationKind::VoltageSource {
                            voltage_v: rail.voltage_v,
                        },
                        center: pos,
                        radius: Nm::from_um(800),
                        layer_mask: layers,
                    });
                }
            }
            let sink_count = rail.sink_pins.len().max(1) as f32;
            for sink_pin in &rail.sink_pins {
                if let Some((pos, layers)) = locate_pin(&augmented, sink_pin) {
                    excitations.push(ElectricalExcitation {
                        net_id: dense_net,
                        kind: ExcitationKind::CurrentSink {
                            current_a: rail.max_current_a / sink_count,
                        },
                        center: pos,
                        radius: Nm::from_um(800),
                        layer_mask: layers,
                    });
                }
            }
        }
    }

    // Build component heat sources from both `intent.thermal_sources` and `Component.power_dissipation_mw`.
    let mut heat_sources = Vec::new();
    for ts in &augmented.intent.thermal_sources {
        if let Some(comp) = augmented
            .components
            .values()
            .find(|c| c.designator.eq_ignore_ascii_case(&ts.designator))
        {
            let layer = match comp.side {
                BoardSide::Top => 0,
                BoardSide::Bottom => num_layers - 1,
            };
            let (hw, hh) = comp
                .courtyard
                .map(|b| (Nm(b.width().0 / 2), Nm(b.height().0 / 2)))
                .unwrap_or((Nm::from_mm(2), Nm::from_mm(2)));
            heat_sources.push(HeatSourceRegion {
                label: comp.designator.clone(),
                power_w: ts.power_dissipation_mw * 1e-3,
                center: comp.origin,
                half_width: hw.max(Nm::from_um(500)),
                half_height: hh.max(Nm::from_um(500)),
                layer,
            });
        }
    }
    for comp in augmented.components.values() {
        if let Some(mw) = comp.power_dissipation_mw {
            let already = heat_sources
                .iter()
                .any(|h| h.label.eq_ignore_ascii_case(&comp.designator));
            if !already && mw > 1.0 {
                let layer = match comp.side {
                    BoardSide::Top => 0,
                    BoardSide::Bottom => num_layers - 1,
                };
                heat_sources.push(HeatSourceRegion {
                    label: comp.designator.clone(),
                    power_w: mw * 1e-3,
                    center: comp.origin,
                    half_width: Nm::from_mm(2),
                    half_height: Nm::from_mm(2),
                    layer,
                });
            }
        }
    }

    let thermal_cfg = ThermalIrDropConfig {
        grid_step_nm,
        ambient_temp_c: augmented.intent.ambient_temp_c.unwrap_or(25.0),
        excitations,
        heat_sources,
        ..ThermalIrDropConfig::default()
    };

    Ok((soa, packed, thermal_cfg))
}

fn locate_pin(board: &CanonicalBoard, pin_ref: &PinRef) -> Option<(Point2, CopperLayerMask)> {
    let comp = board
        .components
        .values()
        .find(|c| c.designator.eq_ignore_ascii_case(&pin_ref.designator))?;
    for &pid in &comp.pads {
        if let Some(pad) = board.pads.get(pid) {
            if pad.number.eq_ignore_ascii_case(&pin_ref.pad_number) {
                return Some((pad.position, pad.copper_layers));
            }
        }
    }
    None
}
