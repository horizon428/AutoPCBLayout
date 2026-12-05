//! Multi-stage physics-aware 45° PathFinder auto-router, Dual-Side GND Copper Pour +
//! Stitching Via generator, and closed-loop Place+Route Co-Optimizer (`autopcb-route`).

pub mod cdt_rubberband;
pub mod co_opt;
pub mod diff_meander;
pub mod em_fields;
pub mod gpu_wavefront;
pub mod grid;
pub mod legalize_copper;
pub mod mcf_escape;
pub mod post_emc;
pub mod router;
pub mod si_model;
pub mod topology;

use autopcb_ir::CanonicalBoard;
use autopcb_semantic::{analyze_board, SemanticAnalysis};
use thiserror::Error;

pub use co_opt::{
    co_optimize_place_and_route, co_optimize_place_and_route_multi,
    co_optimize_place_and_route_with_snapshots, CoOptConfig, CoOptParetoEntry, CoOptQdSummary,
    CoOptReport, CoOptRoundLog,
};
pub use diff_meander::{detect_differential_pairs, match_differential_pairs_in_place, DiffMatchReport, DiffPairSpec};
pub use legalize_copper::{legalize_routed_copper, CopperLegalizeReport};
pub use post_emc::{harden_post_route_emc_and_silkscreen, PostEmcReport};
pub use router::{route_board_in_place, NetRouteMetric, RouteConfig, RouteReport};
pub use si_model::{evaluate_board_si, BoardSiMetrics};
pub use topology::SignalTopologyKind;

#[derive(Debug, Error)]
pub enum RouteError {
    #[error("board has no valid outline bounding box")]
    MissingOutline,
}

/// Output of `route_board`.
#[derive(Clone, Debug)]
pub struct RouteResult {
    pub board: CanonicalBoard,
    pub semantics: SemanticAnalysis,
    pub report: RouteReport,
}

/// Output of `co_optimize_board` (closed-loop Place↔Route co-optimization).
#[derive(Clone, Debug)]
pub struct CoOptResult {
    pub board: CanonicalBoard,
    pub semantics: SemanticAnalysis,
    pub report: CoOptReport,
    /// Optional stage-by-stage intermediate board snapshots when `CoOptConfig::capture_stage_snapshots` is enabled.
    pub stage_snapshots: Vec<(String, CanonicalBoard)>,
}

/// Runs standalone PathFinder 45° routing + dual-side GND pour & stitching on a placed board.
pub fn route_board(
    input_board: &CanonicalBoard,
    config: RouteConfig,
) -> Result<RouteResult, RouteError> {
    let semantics = analyze_board(input_board);
    let mut board = input_board.clone();
    let (report, _) =
        route_board_in_place(&mut board, &semantics, config).ok_or(RouteError::MissingOutline)?;
    Ok(RouteResult {
        board,
        semantics,
        report,
    })
}

/// Runs closed-loop Route-Driven Placement Co-Optimization (spins + local micro-shoves + re-routing
/// + final dual-side GND pour & stitching vias).
pub fn co_optimize_board(
    input_board: &CanonicalBoard,
    route_cfg: RouteConfig,
    co_cfg: CoOptConfig,
) -> Result<CoOptResult, RouteError> {
    let semantics = analyze_board(input_board);
    let seeds = vec![("Primary".to_string(), input_board.clone())];
    let (board, report, stage_snapshots) =
        co_optimize_place_and_route_with_snapshots(&seeds, &semantics, route_cfg, co_cfg)
            .ok_or(RouteError::MissingOutline)?;
    Ok(CoOptResult {
        board,
        semantics,
        report,
        stage_snapshots,
    })
}

/// Runs closed-loop MAP-Elites + NSGA-III Multi-Seed Place↔Route Co-Optimization starting from
/// multiple diverse Pareto-optimal placement boards evaluated concurrently at Round 0.
pub fn co_optimize_from_pareto_seeds(
    seed_boards: &[(String, CanonicalBoard)],
    route_cfg: RouteConfig,
    co_cfg: CoOptConfig,
) -> Result<CoOptResult, RouteError> {
    let first_board = &seed_boards.first().ok_or(RouteError::MissingOutline)?.1;
    let semantics = analyze_board(first_board);
    let (board, report, stage_snapshots) =
        co_optimize_place_and_route_with_snapshots(seed_boards, &semantics, route_cfg, co_cfg)
            .ok_or(RouteError::MissingOutline)?;
    Ok(CoOptResult {
        board,
        semantics,
        report,
        stage_snapshots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_geom::{BBox2, MicroDeg, Nm, PadShape, Point2, PolygonWithHoles};
    use autopcb_ir::{BoardSide, Component, CopperLayerMask, Net, Pad, Stackup};
    use autopcb_place::{auto_place_board, PlaceConfig};

    #[test]
    fn place_then_co_opt_route_achieves_100pct_completion_and_zero_conflicts() {
        let mut board = CanonicalBoard::new("CoOpt-Test", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(40.0, 0.0),
                Point2::from_mm(40.0, 30.0),
                Point2::from_mm(0.0, 30.0),
            ],
            holes: vec![],
        };
        let n_usb_p = board.nets.insert(Net { name: "USB_P".into(), class_name: None });
        let n_usb_n = board.nets.insert(Net { name: "USB_N".into(), class_name: None });
        let n_pwr = board.nets.insert(Net { name: "+3.3V".into(), class_name: None });
        let n_clk = board.nets.insert(Net { name: "XIN".into(), class_name: None });
        let n_gnd = board.nets.insert(Net { name: "GND".into(), class_name: None });

        let specs = [
            ("U1", "STM32F407", "LQFP-32", 8.0, 8.0, vec![n_usb_p, n_usb_n, n_pwr, n_clk, n_gnd]),
            ("USB1", "TYPE-C", "USB-C", 8.0, 6.0, vec![n_usb_p, n_usb_n, n_gnd]),
            ("Y1", "12MHZ", "SMD-3225", 3.4, 2.6, vec![n_clk, n_gnd]),
            ("C1", "100nF", "0402", 1.8, 1.0, vec![n_pwr, n_gnd]),
            ("R1", "22R", "0402", 1.8, 1.0, vec![n_usb_p, n_pwr]),
        ];

        for (idx, (des, val, fp, w, h, nets)) in specs.into_iter().enumerate() {
            let origin = Point2::from_mm(60.0 + idx as f64 * 12.0, 15.0);
            let cid = board.components.insert(Component {
                designator: des.into(),
                value: val.into(),
                footprint_name: fp.into(),
                lcsc_part: None,
                side: BoardSide::Top,
                origin,
                rotation: MicroDeg::ZERO,
                pads: vec![],
                courtyard: Some(BBox2::from_points(
                    Point2::from_mm(-w * 0.5, -h * 0.5),
                    Point2::from_mm(w * 0.5, h * 0.5),
                )),
                power_dissipation_mw: None,
                vendor_uuid: None,
            });
            for (pi, nid) in nets.into_iter().enumerate() {
                let offset_x = -w * 0.35 + (pi as f64) * 1.2;
                let pid = board.pads.insert(Pad {
                    component: cid,
                    number: format!("{}", pi + 1),
                    net: Some(nid),
                    position: origin + Point2::from_mm(offset_x, 0.0),
                    rotation: MicroDeg::ZERO,
                    shape: PadShape::Rect {
                        width: Nm::from_um(450),
                        height: Nm::from_um(450),
                    },
                    drill: None,
                    copper_layers: CopperLayerMask::TOP,
                    solder_mask_margin: Nm::ZERO,
                });
                board.components[cid].pads.push(pid);
            }
        }

        let placed = auto_place_board(
            &board,
            PlaceConfig {
                iterations: 260,
                ..PlaceConfig::default()
            },
        )
        .expect("placement ok");
        assert!(!placed.pareto_boards.is_empty());
        assert!(placed.report.qd_archive.is_some());
        assert!(placed.report.gnn_surrogate.is_some());
        let routed = co_optimize_from_pareto_seeds(
            &placed.pareto_boards,
            RouteConfig::default(),
            CoOptConfig {
                max_rounds: 6,
                ..CoOptConfig::default()
            },
        )
        .expect("co-opt route ok");
        assert_eq!(routed.report.final_route.conflict_cells, 0);
        assert_eq!(routed.report.final_route.same_layer_crossings, 0);
        assert!((routed.report.final_completion_pct - 100.0).abs() < 1e-3);
        assert!(routed.report.final_route.total_track_segments > 0);
        assert_eq!(routed.report.final_route.gnd_pour_zones, 2);
        let qd = routed.report.qd_archive.as_ref().expect("QD archive present");
        assert!(qd.map_elites_occupied >= 1);
        assert!(qd.pareto_front_size >= 1);
        let gnn = routed
            .report
            .gnn_surrogate
            .as_ref()
            .expect("GNN surrogate summary present");
        assert!(gnn.online_rls_updates >= 1);
    }
}
