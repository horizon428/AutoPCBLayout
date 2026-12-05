//! Canonical PCB intermediate representation (`CanonicalBoard`), flattened SoA compute view,
//! fabrication profiles, circuit intent IR, and standardized AI-friendly review report schemas.

pub mod board;
pub mod fab_profile;
pub mod ids;
pub mod intent;
pub mod report;
pub mod soa;
pub mod stackup;

pub use board::{
    BoardMetadata, CanonicalBoard, Component, CopperZone, KeepoutKind, KeepoutRegion, Net, Pad,
    SilkscreenItem, ThermalReliefSpec, Track, TrackGeometry, VendorExtensionStore, Via,
};
pub use fab_profile::FabProfile;
pub use ids::{
    BoardSide, ComponentId, CopperLayerMask, KeepoutId, LayerKind, NetId, PadId, TrackId, ViaId,
    ZoneId,
};
pub use intent::{
    CircuitIntentIR, DiffCouplingMode, DiffPairConstraint, PinRef, PowerRailConstraint,
    RfModuleConstraint, SignalPhysicsSpec, ThermalSourceSpec,
};
pub use report::{
    DimensionScores, GridMeta, OverlayFiles, PdnEmcSummary, PhysicsSummary, ReviewReport,
    RiskCategory, RiskItem, RiskSeverity, SuggestedAction, WorstIrDrop,
};
pub use soa::{SoABoardView, SoACompileError, TileDirtyMask};
pub use stackup::{Stackup, StackupLayer};

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_geom::{
        arc_from_three_points, MicroDeg, Nm, PadShape, Point2, PolygonWithHoles, Segment2,
    };

    fn make_sample_board(reverse_insert_order: bool) -> CanonicalBoard {
        let mut board = CanonicalBoard::new("STM32-Demo-2L", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(60.0, 0.0),
                Point2::from_mm(60.0, 40.0),
                Point2::from_mm(0.0, 40.0),
            ],
            holes: vec![],
        };

        let (net_gnd, net_24v) = if reverse_insert_order {
            let n24 = board.nets.insert(Net {
                name: "+24V".into(),
                class_name: Some("POWER".into()),
            });
            let ngnd = board.nets.insert(Net {
                name: "GND".into(),
                class_name: Some("POWER".into()),
            });
            (ngnd, n24)
        } else {
            let ngnd = board.nets.insert(Net {
                name: "GND".into(),
                class_name: Some("POWER".into()),
            });
            let n24 = board.nets.insert(Net {
                name: "+24V".into(),
                class_name: Some("POWER".into()),
            });
            (ngnd, n24)
        };

        let comp = board.components.insert(Component {
            designator: "U1".into(),
            value: "STM32F407VET6".into(),
            footprint_name: "LQFP-100".into(),
            lcsc_part: Some("C12345".into()),
            side: BoardSide::Top,
            origin: Point2::from_mm(30.0, 20.0),
            rotation: MicroDeg::ZERO,
            pads: vec![],
            courtyard: None,
            power_dissipation_mw: Some(350.0),
            vendor_uuid: None,
        });

        let pad1 = board.pads.insert(Pad {
            component: comp,
            number: "1".into(),
            net: Some(net_24v),
            position: Point2::from_mm(25.0, 20.0),
            rotation: MicroDeg::ZERO,
            shape: PadShape::RoundRect {
                width: Nm::from_um(1_200),
                height: Nm::from_um(600),
                corner_radius: Nm::from_um(150),
            },
            drill: None,
            copper_layers: CopperLayerMask::TOP,
            solder_mask_margin: Nm::from_um(50),
        });
        board.components[comp].pads.push(pad1);

        // Straight 24V power track (2.5 mm wide)
        let line_track = Track {
            net: Some(net_24v),
            layer: 0,
            width: Nm::from_um(2_500),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(5.0, 20.0),
                Point2::from_mm(25.0, 20.0),
            )),
            vendor_uuid: None,
        };

        // Curved GND track (quarter arc)
        let arc = arc_from_three_points(
            Point2::from_mm(10.0, 10.0),
            Point2::from_mm(17.071068, 12.928932),
            Point2::from_mm(20.0, 20.0),
        )
        .expect("valid arc");
        let arc_track = Track {
            net: Some(net_gnd),
            layer: 1,
            width: Nm::from_um(500),
            geometry: TrackGeometry::Arc(arc),
            vendor_uuid: None,
        };

        if reverse_insert_order {
            board.tracks.insert(arc_track);
            board.tracks.insert(line_track);
        } else {
            board.tracks.insert(line_track);
            board.tracks.insert(arc_track);
        }

        board.vias.insert(Via {
            net: Some(net_gnd),
            position: Point2::from_mm(20.0, 20.0),
            outer_diameter: Nm::from_um(600),
            drill_diameter: Nm::from_um(300),
            start_layer: 0,
            end_layer: 1,
            plating_thickness: Via::DEFAULT_PLATING_NM,
            vendor_uuid: None,
        });

        board
    }

    #[test]
    fn fingerprint_is_invariant_to_insertion_order() {
        let a = make_sample_board(false);
        let b = make_sample_board(true);
        assert_eq!(a.compute_fingerprint(), b.compute_fingerprint());
    }

    #[test]
    fn soa_compilation_discretizes_arcs_and_tracks_dirty_tiles() {
        let board = make_sample_board(false);
        let mut soa = board
            .compile_soa(Nm::from_mm(4), Nm::from_um(5))
            .expect("soa compile succeeds");

        // 60x40 mm board with 4x4 mm tiles => 15 x 10 = 150 dirty tiles initially.
        assert_eq!(soa.dirty_tiles.tiles_x, 15);
        assert_eq!(soa.dirty_tiles.tiles_y, 10);
        assert_eq!(soa.dirty_tiles.dirty_tile_count(), 150);

        // 1 straight segment + >=10 linearized arc segments.
        assert!(soa.track_segment_count() > 10);
        assert_eq!(soa.via_count(), 1);
        assert_eq!(soa.pad_count(), 1);
        assert_eq!(soa.copper_layer_count, 2);

        // Incremental dirty mark test.
        soa.dirty_tiles.clear_all();
        assert_eq!(soa.dirty_tiles.dirty_tile_count(), 0);
        soa.dirty_tiles.mark_bbox_dirty(autopcb_geom::BBox2::from_points(
            Point2::from_mm(5.0, 5.0),
            Point2::from_mm(7.0, 7.0),
        ));
        assert_eq!(soa.dirty_tiles.dirty_tile_count(), 1);
        assert!(soa.dirty_tiles.is_dirty(1, 1));
    }

    #[test]
    fn review_report_json_schema_is_valid() {
        let schema_str = ReviewReport::json_schema_pretty().expect("schema generation");
        assert!(schema_str.contains("dimension_scores"));
        assert!(schema_str.contains("risk_items"));
        assert!(schema_str.contains("fab_gate_passed"));
    }

    #[test]
    fn fab_profiles_and_stackups_match_v1_spec() {
        let p2 = FabProfile::jlcpcb_2l_standard();
        assert_eq!(p2.min_trace_width, Nm(127_000));
        assert_eq!(p2.min_clearance, Nm(127_000));
        let s4 = Stackup::jlcpcb_4l_jlc04161h();
        assert_eq!(s4.copper_layer_count(), 4);
    }
}
