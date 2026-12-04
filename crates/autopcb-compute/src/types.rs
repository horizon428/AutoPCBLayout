use crate::gpu_types::{
    GpuDrcViolation, RULE_COPPER_CLEARANCE, RULE_EDGE_CLEARANCE, RULE_HOLE_TO_COPPER,
    RULE_MIN_TRACE_WIDTH, RULE_MIN_VIA_ANNULAR_RING, RULE_MIN_VIA_DRILL, RULE_RF_KEEPOUT,
};
use autopcb_geom::{Nm, Point2};
use autopcb_ir::CopperLayerMask;
use serde::{Deserialize, Serialize};

/// Available compute execution backend tiers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendKind {
    /// Cross-platform default (`wgpu`: Vulkan / DX12 / Metal).
    Wgpu,
    /// Optional NVIDIA CUDA Turbo backend (M3 / V2+).
    Cuda,
    /// Multi-core Rayon CPU-SIMD fallback and golden verification reference.
    CpuSimd,
}

/// Hardware & driver capabilities reported by a `ComputeBackend`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub device_name: String,
    pub vram_bytes: u64,
    pub max_storage_buffer_bytes: u64,
    pub supports_f32_atomics: bool,
}

/// Opaque handle to a board resident in backend memory.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BoardHandle(pub u64);

/// Strongly-typed DRC / DFM violation category.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DrcRuleKind {
    CopperClearance,
    MinTraceWidth,
    MinViaDrill,
    MinViaAnnularRing,
    HoleToCopper,
    EdgeClearance,
    RfKeepoutViolation,
}

impl DrcRuleKind {
    pub fn from_u32(v: u32) -> Self {
        match v {
            RULE_COPPER_CLEARANCE => Self::CopperClearance,
            RULE_MIN_TRACE_WIDTH => Self::MinTraceWidth,
            RULE_MIN_VIA_DRILL => Self::MinViaDrill,
            RULE_MIN_VIA_ANNULAR_RING => Self::MinViaAnnularRing,
            RULE_HOLE_TO_COPPER => Self::HoleToCopper,
            RULE_EDGE_CLEARANCE => Self::EdgeClearance,
            RULE_RF_KEEPOUT => Self::RfKeepoutViolation,
            _ => Self::CopperClearance,
        }
    }

    pub const fn to_u32(self) -> u32 {
        match self {
            Self::CopperClearance => RULE_COPPER_CLEARANCE,
            Self::MinTraceWidth => RULE_MIN_TRACE_WIDTH,
            Self::MinViaDrill => RULE_MIN_VIA_DRILL,
            Self::MinViaAnnularRing => RULE_MIN_VIA_ANNULAR_RING,
            Self::HoleToCopper => RULE_HOLE_TO_COPPER,
            Self::EdgeClearance => RULE_EDGE_CLEARANCE,
            Self::RfKeepoutViolation => RULE_RF_KEEPOUT,
        }
    }
}

/// Decoded, canonically sortable DRC violation returned by any `ComputeBackend`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RawDrcViolation {
    pub rule: DrcRuleKind,
    pub prim_a: u32,
    pub prim_b: Option<u32>,
    pub layers: CopperLayerMask,
    pub actual: Nm,
    pub required: Nm,
    pub location: Point2,
}

impl RawDrcViolation {
    pub fn from_gpu(v: GpuDrcViolation, origin: Point2) -> Self {
        Self {
            rule: DrcRuleKind::from_u32(v.rule_kind),
            prim_a: v.prim_a,
            prim_b: (v.prim_b != u32::MAX).then_some(v.prim_b),
            layers: CopperLayerMask(v.layer_mask),
            actual: Nm(v.actual_du as i64 * 100),
            required: Nm(v.required_du as i64 * 100),
            location: Point2::new(
                Nm(origin.x.0 + v.loc_x_du as i64 * 100),
                Nm(origin.y.0 + v.loc_y_du as i64 * 100),
            ),
        }
    }
}

/// Electrical boundary excitation applied to a copper net during 2.5D IR-Drop solve.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ExcitationKind {
    /// Fixed Dirichlet voltage boundary (e.g., 24.0 V power supply pin).
    VoltageSource { voltage_v: f32 },
    /// Neumann current sink/source (positive `current_a` = current leaving the net into load).
    CurrentSink { current_a: f32 },
}

/// Spatial region where an electrical voltage source or current load connects to a copper net.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ElectricalExcitation {
    /// Dense net index in `SoABoardView` (`1..=N`).
    pub net_id: u32,
    pub kind: ExcitationKind,
    pub center: Point2,
    pub radius: Nm,
    pub layer_mask: CopperLayerMask,
}

/// Localized component power dissipation heat source (e.g., DCDC IC, MOSFET, STM32).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatSourceRegion {
    pub label: String,
    pub power_w: f32,
    pub center: Point2,
    pub half_width: Nm,
    pub half_height: Nm,
    pub layer: u8,
}

/// Configuration for 2.5D coupled DC IR-drop & steady-state thermal FVM solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalIrDropConfig {
    pub grid_step_nm: i64,
    pub ambient_temp_c: f32,
    /// Equivalent surface convection + radiation coefficient in `W/(m^2·K)` (natural ≈ 12.5).
    pub convection_h_w_m2k: f32,
    /// Copper barrel plating thickness for via conductance calculation (default 25 um).
    pub via_plating_m: f32,
    /// Copper temperature coefficient of resistivity alpha (1/K, default 0.00393).
    pub copper_temp_coeff: f32,
    pub max_outer_iters: u32,
    pub residual_tol: f32,
    pub excitations: Vec<ElectricalExcitation>,
    pub heat_sources: Vec<HeatSourceRegion>,
}

impl Default for ThermalIrDropConfig {
    fn default() -> Self {
        Self {
            grid_step_nm: 200_000, // 0.2 mm
            ambient_temp_c: 25.0,
            convection_h_w_m2k: 12.5,
            via_plating_m: 25e-6,
            copper_temp_coeff: 0.00393,
            max_outer_iters: 4,
            residual_tol: 1e-5,
            excitations: Vec::new(),
            heat_sources: Vec::new(),
        }
    }
}

/// 2D/2.5D scalar grid field produced by physics or SDF passes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridField2D {
    pub origin: Point2,
    pub step_nm: i64,
    pub nx: u32,
    pub ny: u32,
    pub layers: u8,
    pub values: Vec<f32>,
}

/// Output of the 2.5D coupled electrical-thermal FVM solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalIrDropResult {
    pub temp_field_c: GridField2D,
    pub voltage_field_v: GridField2D,
    pub max_temp_c: f32,
    pub max_ir_drop_mv: f32,
    pub total_joule_power_w: f32,
    pub total_convected_power_w: f32,
    pub outer_iterations: u32,
}
