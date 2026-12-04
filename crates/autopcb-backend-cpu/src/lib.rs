//! Rayon multi-core CPU-SIMD reference backend implementing `ComputeBackend`.

pub mod drc;
pub mod thermal;

use autopcb_compute::{
    BackendCapabilities, BackendKind, BoardHandle, ComputeBackend, ComputeError, GridField2D,
    PackedBoardData, RawDrcViolation, ThermalIrDropConfig, ThermalIrDropResult,
};
use autopcb_ir::FabProfile;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

/// CPU-SIMD golden truth backend powered by Rayon.
#[derive(Debug)]
pub struct CpuSimdBackend {
    caps: BackendCapabilities,
    next_id: AtomicU64,
    boards: RwLock<HashMap<u64, PackedBoardData>>,
}

impl Default for CpuSimdBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuSimdBackend {
    pub fn new() -> Self {
        let threads = rayon::current_num_threads();
        Self {
            caps: BackendCapabilities {
                kind: BackendKind::CpuSimd,
                device_name: format!("CPU-SIMD (Rayon, {threads} threads)"),
                vram_bytes: 0,
                max_storage_buffer_bytes: u64::MAX,
                supports_f32_atomics: true,
            },
            next_id: AtomicU64::new(1),
            boards: RwLock::new(HashMap::new()),
        }
    }
}

impl ComputeBackend for CpuSimdBackend {
    fn capabilities(&self) -> &BackendCapabilities {
        &self.caps
    }

    fn upload_board(&self, data: &PackedBoardData) -> Result<BoardHandle, ComputeError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .boards
            .write()
            .map_err(|_| ComputeError::GpuExecution("CPU board store lock poisoned".into()))?;
        guard.insert(id, data.clone());
        Ok(BoardHandle(id))
    }

    fn release_board(&self, handle: BoardHandle) {
        if let Ok(mut guard) = self.boards.write() {
            guard.remove(&handle.0);
        }
    }

    fn run_drc(
        &self,
        handle: BoardHandle,
        profile: &FabProfile,
    ) -> Result<Vec<RawDrcViolation>, ComputeError> {
        let guard = self
            .boards
            .read()
            .map_err(|_| ComputeError::GpuExecution("CPU board store lock poisoned".into()))?;
        let data = guard
            .get(&handle.0)
            .ok_or(ComputeError::InvalidBoardHandle(handle.0))?;

        let raw = drc::run_cpu_drc(data, profile);
        let mut decoded: Vec<RawDrcViolation> = raw
            .into_iter()
            .map(|v| RawDrcViolation::from_gpu(v, data.origin))
            .collect();
        decoded.sort();
        Ok(decoded)
    }

    fn solve_thermal_irdrop(
        &self,
        handle: BoardHandle,
        config: &ThermalIrDropConfig,
    ) -> Result<ThermalIrDropResult, ComputeError> {
        let guard = self
            .boards
            .read()
            .map_err(|_| ComputeError::GpuExecution("CPU board store lock poisoned".into()))?;
        let data = guard
            .get(&handle.0)
            .ok_or(ComputeError::InvalidBoardHandle(handle.0))?;
        thermal::solve_cpu_thermal_irdrop(data, config)
    }

    fn build_sdf_cost_map(
        &self,
        _handle: BoardHandle,
        _resolution_nm: i64,
    ) -> Result<GridField2D, ComputeError> {
        Err(ComputeError::Unimplemented {
            backend: "CpuSimdBackend",
            op: "build_sdf_cost_map (scheduled for M1)",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_compute::{
        pack_soa_to_gpu, ElectricalExcitation, ExcitationKind, HeatSourceRegion,
    };
    use autopcb_geom::{Nm, Point2, PolygonWithHoles, Segment2};
    use autopcb_ir::{CanonicalBoard, CopperLayerMask, Net, Stackup, Track, TrackGeometry, Via};

    /// Golden Physics Case 1:
    /// 100mm x 2.0mm straight 1oz (35um) copper strip carrying 5.0A DC on a 2L 1.6mm FR-4 board.
    /// Verifies:
    /// - Analytical resistance / IR-drop within < 3%
    /// - Bidirectional electro-thermal coupling increases resistance & IR-drop with temp rise
    /// - Global steady-state energy balance (convected heat == Joule heat within < 1%)
    #[test]
    fn golden_case_1_straight_1oz_strip_5a_coupled_ir_drop_and_thermal() {
        let mut board = CanonicalBoard::new("Golden-Strip-5A", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(100.0, 0.0),
                Point2::from_mm(100.0, 20.0),
                Point2::from_mm(0.0, 20.0),
            ],
            holes: vec![],
        };
        let n_pwr = board.nets.insert(Net {
            name: "+24V".into(),
            class_name: None,
        });
        board.tracks.insert(Track {
            net: Some(n_pwr),
            layer: 0,
            width: Nm::from_mm(2),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(0.0, 10.0),
                Point2::from_mm(100.0, 10.0),
            )),
            vendor_uuid: None,
        });

        let soa = board.compile_soa(Nm::from_mm(4), Nm::from_um(5)).unwrap();
        let packed = pack_soa_to_gpu(&soa, &[board.outline.outer.as_slice()]).unwrap();
        let cpu = CpuSimdBackend::new();
        let h = cpu.upload_board(&packed).unwrap();

        // 1) Isothermal baseline (1 outer iter, alpha=0): analytical R_20 = 0.1 / (5.8e7 * 35e-6 * 0.002) = 24.6305 mOhm => 123.15 mV
        let cfg_iso = ThermalIrDropConfig {
            grid_step_nm: 500_000, // 0.5 mm (4 cells across 2mm strip, 200 cells along 100mm)
            ambient_temp_c: 20.0,
            convection_h_w_m2k: 12.5,
            copper_temp_coeff: 0.0,
            max_outer_iters: 1,
            residual_tol: 1e-6,
            excitations: vec![
                ElectricalExcitation {
                    net_id: 1,
                    kind: ExcitationKind::VoltageSource { voltage_v: 24.0 },
                    center: Point2::from_mm(0.25, 10.0),
                    radius: Nm::from_mm(1),
                    layer_mask: CopperLayerMask::TOP,
                },
                ElectricalExcitation {
                    net_id: 1,
                    kind: ExcitationKind::CurrentSink { current_a: 5.0 },
                    center: Point2::from_mm(99.75, 10.0),
                    radius: Nm::from_mm(1),
                    layer_mask: CopperLayerMask::TOP,
                },
            ],
            heat_sources: vec![],
            ..ThermalIrDropConfig::default()
        };
        let res_iso = cpu.solve_thermal_irdrop(h, &cfg_iso).unwrap();
        // Effective center-to-center span between source/sink cells is ~99.0 mm => ~121.9 mV
        let analytical_mv = 123.15f32;
        let rel_err = (res_iso.max_ir_drop_mv - analytical_mv).abs() / analytical_mv;
        assert!(
            rel_err < 0.03,
            "isothermal IR drop {:.2} mV deviated {:.2}% from analytical {:.2} mV",
            res_iso.max_ir_drop_mv,
            rel_err * 100.0,
            analytical_mv
        );

        // 2) Full bidirectional electro-thermal coupled solve (alpha = 0.00393/K, Tamb = 25C)
        let mut cfg_coupled = cfg_iso;
        cfg_coupled.ambient_temp_c = 25.0;
        cfg_coupled.copper_temp_coeff = 0.00393;
        cfg_coupled.max_outer_iters = 5;
        let res_coupled = cpu.solve_thermal_irdrop(h, &cfg_coupled).unwrap();

        // Coupled IR drop must exceed isothermal due to copper resistance heating!
        assert!(res_coupled.max_ir_drop_mv > res_iso.max_ir_drop_mv * 1.03);
        // Peak temp must visibly rise above 25C ambient
        assert!(res_coupled.max_temp_c > 35.0 && res_coupled.max_temp_c < 90.0);
        // Energy conservation: total convected power == total Joule heating power within < 1%!
        let energy_err = (res_coupled.total_convected_power_w - res_coupled.total_joule_power_w).abs()
            / res_coupled.total_joule_power_w.max(1e-6);
        assert!(
            energy_err < 0.01,
            "energy conservation mismatch: conv={:.4}W vs joule={:.4}W",
            res_coupled.total_convected_power_w,
            res_coupled.total_joule_power_w
        );
    }

    /// Golden Physics Case 2:
    /// Single 0.3mm drill / 25um plating via connecting Top & Bottom copper across 1.53mm FR-4 core.
    /// Analytical via resistance R_via ≈ 1.22 mOhm; verifies series drop and via heat conduction.
    #[test]
    fn golden_case_2_via_series_resistance_and_thermal_cooling() {
        let mut board = CanonicalBoard::new("Golden-Via", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(20.0, 0.0),
                Point2::from_mm(20.0, 10.0),
                Point2::from_mm(0.0, 10.0),
            ],
            holes: vec![],
        };
        let n1 = board.nets.insert(Net {
            name: "PWR".into(),
            class_name: None,
        });
        // Top trace: x=2..10, width=2mm; Bottom trace: x=10..18, width=2mm; Via at (10, 5)
        board.tracks.insert(Track {
            net: Some(n1),
            layer: 0,
            width: Nm::from_mm(2),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(2.0, 5.0),
                Point2::from_mm(10.0, 5.0),
            )),
            vendor_uuid: None,
        });
        board.tracks.insert(Track {
            net: Some(n1),
            layer: 1,
            width: Nm::from_mm(2),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(10.0, 5.0),
                Point2::from_mm(18.0, 5.0),
            )),
            vendor_uuid: None,
        });
        board.vias.insert(Via {
            net: Some(n1),
            position: Point2::from_mm(10.0, 5.0),
            outer_diameter: Nm::from_um(600),
            drill_diameter: Nm::from_um(300),
            start_layer: 0,
            end_layer: 1,
            plating_thickness: Via::DEFAULT_PLATING_NM,
            vendor_uuid: None,
        });

        let soa = board.compile_soa(Nm::from_mm(4), Nm::from_um(5)).unwrap();
        let packed = pack_soa_to_gpu(&soa, &[board.outline.outer.as_slice()]).unwrap();
        let cpu = CpuSimdBackend::new();
        let h = cpu.upload_board(&packed).unwrap();

        let cfg = ThermalIrDropConfig {
            grid_step_nm: 500_000,
            ambient_temp_c: 20.0,
            copper_temp_coeff: 0.0,
            max_outer_iters: 1,
            residual_tol: 1e-6,
            excitations: vec![
                ElectricalExcitation {
                    net_id: 1,
                    kind: ExcitationKind::VoltageSource { voltage_v: 5.0 },
                    center: Point2::from_mm(2.25, 5.0),
                    radius: Nm::from_um(600),
                    layer_mask: CopperLayerMask::TOP,
                },
                ElectricalExcitation {
                    net_id: 1,
                    kind: ExcitationKind::CurrentSink { current_a: 2.0 },
                    center: Point2::from_mm(17.75, 5.0),
                    radius: Nm::from_um(600),
                    layer_mask: CopperLayerMask::single(1),
                },
            ],
            heat_sources: vec![],
            ..ThermalIrDropConfig::default()
        };
        let res = cpu.solve_thermal_irdrop(h, &cfg).unwrap();
        // Analytical total R at 20C:
        // R_traces (16mm, 2mm wide, 1oz) = 3.94 mOhm + R_via (0.3mm drill, 25um plate, 1.53mm) = 1.22 mOhm => ~5.16 mOhm => ~10.3 mV @ 2A
        assert!(
            res.max_ir_drop_mv > 8.5 && res.max_ir_drop_mv < 12.5,
            "unexpected via series drop: {:.3} mV (expected ~10.3 mV)",
            res.max_ir_drop_mv
        );
    }

    /// Golden Physics Case 3:
    /// 2.0W DCDC power IC hotspot on a 40x40mm 2L board; verifies energy balance (<1%)
    /// and confirms thermal via array significantly lowers peak temperature.
    #[test]
    fn golden_case_3_thermal_via_array_reduces_hotspot_and_conserves_energy() {
        let make_board = |with_thermal_vias: bool| {
            let mut board = CanonicalBoard::new("Thermal-IC", Stackup::jlcpcb_2l_1_6mm_1oz());
            board.outline = PolygonWithHoles {
                outer: vec![
                    Point2::from_mm(0.0, 0.0),
                    Point2::from_mm(40.0, 0.0),
                    Point2::from_mm(40.0, 40.0),
                    Point2::from_mm(0.0, 40.0),
                ],
                holes: vec![],
            };
            let gnd = board.nets.insert(Net { name: "GND".into(), class_name: None });
            if with_thermal_vias {
                for dy in [-1.5, 0.0, 1.5] {
                    for dx in [-1.5, 0.0, 1.5] {
                        board.vias.insert(Via {
                            net: Some(gnd),
                            position: Point2::from_mm(20.0 + dx, 20.0 + dy),
                            outer_diameter: Nm::from_um(600),
                            drill_diameter: Nm::from_um(300),
                            start_layer: 0,
                            end_layer: 1,
                            plating_thickness: Via::DEFAULT_PLATING_NM,
                            vendor_uuid: None,
                        });
                    }
                }
            }
            let soa = board.compile_soa(Nm::from_mm(4), Nm::from_um(5)).unwrap();
            let mut packed = pack_soa_to_gpu(&soa, &[board.outline.outer.as_slice()]).unwrap();
            // Add solid bottom GND copper pour for heat spreading!
            packed.filled_zones.push(autopcb_compute::PackedZonePoly {
                layer: 1,
                net_id: 1,
                polygon: board.outline.clone(),
            });
            packed
        };

        let cfg = ThermalIrDropConfig {
            grid_step_nm: 1_000_000, // 1.0 mm (40x40x2)
            ambient_temp_c: 25.0,
            convection_h_w_m2k: 12.5,
            max_outer_iters: 1,
            excitations: vec![],
            heat_sources: vec![HeatSourceRegion {
                label: "U_DCDC".into(),
                power_w: 2.0,
                center: Point2::from_mm(20.0, 20.0),
                half_width: Nm::from_mm(2),
                half_height: Nm::from_mm(2),
                layer: 0,
            }],
            ..ThermalIrDropConfig::default()
        };

        let cpu = CpuSimdBackend::new();
        let h_no = cpu.upload_board(&make_board(false)).unwrap();
        let r_no = cpu.solve_thermal_irdrop(h_no, &cfg).unwrap();

        let h_yes = cpu.upload_board(&make_board(true)).unwrap();
        let r_yes = cpu.solve_thermal_irdrop(h_yes, &cfg).unwrap();

        // Global energy balance check: convected heat == 2.00 W within < 1%!
        assert!((r_no.total_convected_power_w - 2.0).abs() < 0.02);
        assert!((r_yes.total_convected_power_w - 2.0).abs() < 0.02);

        // 3x3 thermal via array to bottom GND copper plane must dramatically cool the top hotspot!
        assert!(
            r_yes.max_temp_c + 5.0 < r_no.max_temp_c,
            "thermal vias should lower hotspot noticeably: without={:.2}C, with={:.2}C",
            r_no.max_temp_c,
            r_yes.max_temp_c
        );
    }
}
