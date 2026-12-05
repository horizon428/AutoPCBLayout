//! M0 Verification Orchestrator: combines GPU/CPU DRC, 2.5D coupled thermal/IR-drop,
//! quasi-static 50-Ohm CPWG & return-path split-plane analysis, and 5-axis scoring.

pub mod intent_bridge;
pub mod pdn_emc;
pub mod scoring;
pub mod si_rf;

use autopcb_compute::{BackendKind, ComputeError, ComputeRouter, ThermalIrDropResult};
use autopcb_ir::{CanonicalBoard, FabProfile, ReviewReport};
use intent_bridge::build_verification_inputs;
use pdn_emc::analyze_pdn_and_emc;
use scoring::synthesize_review_report;
use si_rf::analyze_si_rf_and_return_path;

/// Verification execution options.
#[derive(Copy, Clone, Debug)]
pub struct VerifyOptions {
    /// 2.5D thermal/IR-drop grid pitch in nm (default 500_000 nm = 0.5 mm; 200_000 nm = 0.2 mm high-res).
    pub thermal_grid_step_nm: i64,
    /// Whether to run 2.5D thermal/IR-drop when excitations or heat sources exist.
    pub enable_thermal_irdrop: bool,
    /// Populate binary overlay file paths inside `ReviewReport`.
    pub include_overlay_paths: bool,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            thermal_grid_step_nm: 500_000,
            enable_thermal_irdrop: true,
            include_overlay_paths: true,
        }
    }
}

/// Complete output bundle of `verify_board`.
#[derive(Clone, Debug)]
pub struct VerificationOutput {
    pub report: ReviewReport,
    pub drc_backend: BackendKind,
    pub thermal_backend: Option<BackendKind>,
    pub thermal_result: Option<ThermalIrDropResult>,
}

/// Runs the complete M0 verification pipeline on `board`.
pub fn verify_board(
    board: &CanonicalBoard,
    profile: &FabProfile,
    router: &ComputeRouter,
    options: VerifyOptions,
) -> Result<VerificationOutput, ComputeError> {
    let (_soa, packed, thermal_cfg) = build_verification_inputs(board, options.thermal_grid_step_nm)?;

    // 1. Full-board DRC / DFM via routed GPU/CPU backend
    let (drc_backend, drc_violations) = router.run_drc(&packed, profile)?;

    // 2. 2.5D Coupled Electrical-Thermal FVM solve (when power rails or heat sources are present)
    let has_physics_load =
        !thermal_cfg.excitations.is_empty() || !thermal_cfg.heat_sources.is_empty();
    let (thermal_backend, thermal_result) = if options.enable_thermal_irdrop && has_physics_load {
        let (bk, res) = router.solve_thermal_irdrop(&packed, &thermal_cfg)?;
        (Some(bk), Some(res))
    } else {
        (None, None)
    };

    // 3. Quasi-static SI / RF CPWG & return-path split-plane analysis
    let si_findings = analyze_si_rf_and_return_path(board);

    // 3b. M3-T3 Frequency-Domain PDN Impedance & Board-Level EMC Cavity / Switching-Loop Analysis
    let pdn_emc_report = analyze_pdn_and_emc(board);

    // 4. Synthesize 5-axis ReviewReport with Chinese risk explanations & suggested actions
    let report = synthesize_review_report(
        board,
        profile,
        packed.board_hash,
        &drc_violations,
        thermal_result.as_ref(),
        &si_findings,
        Some(&pdn_emc_report.summary),
        options.include_overlay_paths,
    );

    Ok(VerificationOutput {
        report,
        drc_backend,
        thermal_backend,
        thermal_result,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_backend_cpu::CpuSimdBackend;
    use autopcb_compute::RoutingPolicy;
    use autopcb_geom::{Nm, Point2, PolygonWithHoles, Segment2};
    use autopcb_ir::{
        CanonicalBoard, CopperZone, DiffPairConstraint, Net, RfModuleConstraint, Stackup, Track,
        TrackGeometry,
    };
    use std::sync::Arc;

    #[test]
    fn cpwg_50_ohm_formula_matches_standard_2l_fr4_reference() {
        // 2L 1.6mm FR-4 (h=1.53mm, t=0.035mm, er=4.5), gap=0.20mm:
        // Standard Saturn PCB / Wadell 50-Ohm CPWG width is ~0.95..1.15 mm.
        let w_50 = si_rf::solve_cpwg_width_mm(50.0, 0.20, 1.53, 0.035, 4.5);
        assert!(
            (0.85..=1.35).contains(&w_50),
            "unexpected 50-ohm CPWG width on 2L 1.6mm FR-4: {w_50:.3} mm"
        );
        let z_check = si_rf::cpwg_impedance_ohm(w_50, 0.20, 1.53, 0.035, 4.5);
        assert!((z_check - 50.0).abs() < 0.1);
    }

    #[test]
    fn end_to_end_verify_flags_split_plane_cpwg_mismatch_and_scores_board() {
        let mut board = CanonicalBoard::new("Verify-E2E", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(60.0, 0.0),
                Point2::from_mm(60.0, 40.0),
                Point2::from_mm(0.0, 40.0),
            ],
            holes: vec![],
        };
        let n_gnd = board.nets.insert(Net { name: "GND".into(), class_name: None });
        let n_pwr = board.nets.insert(Net { name: "+24V".into(), class_name: None });
        let n_dp = board.nets.insert(Net { name: "USB_DP".into(), class_name: None });
        let n_dm = board.nets.insert(Net { name: "USB_DM".into(), class_name: None });
        let n_rf = board.nets.insert(Net { name: "RF_ANT".into(), class_name: None });

        // Bottom GND pour covers the board, EXCEPT a 24V power trace on B.Cu cuts across USB_DP/DM!
        board.zones.insert(CopperZone {
            net: Some(n_gnd),
            layer: 1,
            priority: 0,
            clearance: Nm::from_um(250),
            min_thickness: Nm::from_um(250),
            outline: board.outline.clone(),
            filled_polygons: vec![board.outline.clone()],
            thermal_relief: None,
            vendor_uuid: None,
        });

        // USB diff pair on F.Cu (with deliberate 2.5mm skew!)
        board.tracks.insert(Track {
            net: Some(n_dp),
            layer: 0,
            width: Nm::from_um(250),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(10.0, 20.0),
                Point2::from_mm(30.0, 20.0),
            )),
            vendor_uuid: None,
        });
        board.tracks.insert(Track {
            net: Some(n_dm),
            layer: 0,
            width: Nm::from_um(250),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(10.0, 20.5),
                Point2::from_mm(27.5, 20.5),
            )),
            vendor_uuid: None,
        });
        // Foreign 24V power track on B.Cu cutting straight underneath USB_DP/DM!
        board.tracks.insert(Track {
            net: Some(n_pwr),
            layer: 1,
            width: Nm::from_mm(2),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(20.0, 10.0),
                Point2::from_mm(20.0, 30.0),
            )),
            vendor_uuid: None,
        });

        // RF feed trace way too skinny (0.2mm instead of ~1.0mm for 50 Ohm CPWG!)
        board.tracks.insert(Track {
            net: Some(n_rf),
            layer: 0,
            width: Nm::from_um(200),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(40.0, 10.0),
                Point2::from_mm(50.0, 10.0),
            )),
            vendor_uuid: None,
        });

        board.intent.diff_pairs.push(DiffPairConstraint {
            name: "USB_FS".into(),
            pos_net: "USB_DP".into(),
            neg_net: "USB_DM".into(),
            target_diff_impedance_ohm: 90.0,
            max_skew_mm: 0.5,
            require_continuous_ref_plane: true,
        });
        board.intent.rf_modules.push(RfModuleConstraint {
            designator: "MOD1".into(),
            module_model: "ESP32-WROOM-32E".into(),
            antenna_keepout_poly_mm: vec![],
            feed_net_name: Some("RF_ANT".into()),
            target_impedance_ohm: 50.0,
        });

        let cpu = Arc::new(CpuSimdBackend::new());
        let router = ComputeRouter::new(cpu, None, None, RoutingPolicy::Auto);
        let out = verify_board(
            &board,
            &FabProfile::jlcpcb_2l_standard(),
            &router,
            VerifyOptions::default(),
        )
        .expect("verify pipeline runs cleanly");

        // Expect 3 SI/RF/EMC risks: CPWG impedance mismatch, diff pair skew, and return plane split!
        assert!(out.report.risk_items.len() >= 3);
        assert!(out.report.dimension_scores.si_and_rf < 90);
        assert!(out.report.dimension_scores.emc_and_return_path < 90);
        assert!(out
            .report
            .risk_items
            .iter()
            .any(|r| r.suggested_actions.iter().any(|a| a.action_id == "upgrade_4l")));
    }
}
