//! Coarse-grained heterogeneous compute routing layer (`ComputeBackend`, `ComputeRouter`)
//! and strict `std430`-aligned GPU POD structures shared across CPU, `wgpu`, and `CUDA`.

pub mod backend;
pub mod error;
pub mod gpu_types;
pub mod types;

pub use backend::{ComputeBackend, ComputeRouter, RoutingPolicy};
pub use error::ComputeError;
pub use gpu_types::{
    extract_stackup_physics, pack_soa_to_gpu, GpuDrcParams, GpuDrcViolation, GpuOutlineSeg,
    GpuPrimitive, PackedBoardData, PackedZonePoly, PRIM_CIRCLE_PAD, PRIM_DRILL_HOLE,
    PRIM_FLAG_PLATED_DRILL, PRIM_RECT_PAD, PRIM_RF_KEEPOUT, PRIM_SEGMENT, PRIM_VIA,
    RULE_COPPER_CLEARANCE, RULE_EDGE_CLEARANCE, RULE_HOLE_TO_COPPER, RULE_MIN_TRACE_WIDTH,
    RULE_MIN_VIA_ANNULAR_RING, RULE_MIN_VIA_DRILL, RULE_RF_KEEPOUT,
};
pub use types::{
    BackendCapabilities, BackendKind, BoardHandle, DrcRuleKind, ElectricalExcitation,
    ExcitationKind, GridField2D, HeatSourceRegion, RawDrcViolation, ThermalIrDropConfig,
    ThermalIrDropResult,
};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn gpu_structs_satisfy_std430_alignment() {
        assert_eq!(size_of::<GpuPrimitive>(), 48);
        assert_eq!(size_of::<GpuOutlineSeg>(), 16);
        assert_eq!(size_of::<GpuDrcParams>(), 64);
        assert_eq!(size_of::<GpuDrcViolation>(), 32);
    }
}
