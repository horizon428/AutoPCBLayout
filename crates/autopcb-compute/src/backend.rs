use crate::error::ComputeError;
use crate::gpu_types::PackedBoardData;
use crate::types::{
    BackendCapabilities, BackendKind, BoardHandle, GridField2D, RawDrcViolation,
    ThermalIrDropConfig, ThermalIrDropResult,
};
use autopcb_ir::FabProfile;
use std::sync::Arc;

/// Coarse-grained heterogeneous compute backend trait.
///
/// Dispatch occurs at whole-pass boundaries (milliseconds per call), yielding effectively 0%
/// routing overhead while enabling seamless switching between `wgpu`, `CUDA`, and `CPU-SIMD`.
pub trait ComputeBackend: Send + Sync {
    fn capabilities(&self) -> &BackendCapabilities;

    /// Uploads or synchronizes a packed board snapshot to backend memory.
    fn upload_board(&self, data: &PackedBoardData) -> Result<BoardHandle, ComputeError>;

    /// Releases device buffers associated with `handle`.
    fn release_board(&self, handle: BoardHandle);

    /// Executes full-board precision DRC / DFM checks (spatial hash broad-phase + narrow-phase).
    fn run_drc(
        &self,
        handle: BoardHandle,
        profile: &FabProfile,
    ) -> Result<Vec<RawDrcViolation>, ComputeError>;

    /// Executes 2.5D coupled DC IR-drop + steady-state thermal FVM solve (Sprint 4).
    fn solve_thermal_irdrop(
        &self,
        handle: BoardHandle,
        config: &ThermalIrDropConfig,
    ) -> Result<ThermalIrDropResult, ComputeError>;

    /// Computes a 2D Signed Distance Field / congestion cost map (M1/M2).
    fn build_sdf_cost_map(
        &self,
        handle: BoardHandle,
        resolution_nm: i64,
    ) -> Result<GridField2D, ComputeError>;
}

/// Runtime backend selection policy for `ComputeRouter`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum RoutingPolicy {
    /// Automatically selects the best backend for board size & available hardware.
    Auto,
    /// Forces execution on a specific backend tier.
    Force(BackendKind),
    /// CI / validation mode: runs primary GPU backend AND CPU golden reference and asserts parity.
    VerifyAgainstCpu { max_relative_err: f32 },
}

/// Zero-overhead runtime router dispatching coarse-grained solver passes across registered backends.
#[derive(Clone)]
pub struct ComputeRouter {
    wgpu: Option<Arc<dyn ComputeBackend>>,
    cuda: Option<Arc<dyn ComputeBackend>>,
    cpu: Arc<dyn ComputeBackend>,
    policy: RoutingPolicy,
}

impl std::fmt::Debug for ComputeRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputeRouter")
            .field("policy", &self.policy)
            .field("has_wgpu", &self.wgpu.is_some())
            .field("has_cuda", &self.cuda.is_some())
            .field("cpu_device", &self.cpu.capabilities().device_name)
            .finish()
    }
}

impl ComputeRouter {
    /// Primitive threshold below which CPU-SIMD avoids GPU launch overhead in `Auto` mode.
    pub const AUTO_GPU_MIN_PRIMITIVES: usize = 128;

    pub fn new(
        cpu: Arc<dyn ComputeBackend>,
        wgpu: Option<Arc<dyn ComputeBackend>>,
        cuda: Option<Arc<dyn ComputeBackend>>,
        policy: RoutingPolicy,
    ) -> Self {
        Self {
            wgpu,
            cuda,
            cpu,
            policy,
        }
    }

    pub fn policy(&self) -> RoutingPolicy {
        self.policy
    }

    pub fn select_backend(&self, prim_count: usize) -> Result<Arc<dyn ComputeBackend>, ComputeError> {
        match self.policy {
            RoutingPolicy::Force(BackendKind::CpuSimd) => Ok(Arc::clone(&self.cpu)),
            RoutingPolicy::Force(BackendKind::Wgpu) => self
                .wgpu
                .as_ref()
                .map(Arc::clone)
                .ok_or_else(|| ComputeError::BackendUnavailable("wgpu backend not initialized".into())),
            RoutingPolicy::Force(BackendKind::Cuda) => self
                .cuda
                .as_ref()
                .map(Arc::clone)
                .ok_or_else(|| ComputeError::BackendUnavailable("cuda backend not enabled".into())),
            RoutingPolicy::Auto => {
                if prim_count < Self::AUTO_GPU_MIN_PRIMITIVES {
                    Ok(Arc::clone(&self.cpu))
                } else if let Some(cuda) = &self.cuda {
                    Ok(Arc::clone(cuda))
                } else if let Some(wgpu) = &self.wgpu {
                    Ok(Arc::clone(wgpu))
                } else {
                    Ok(Arc::clone(&self.cpu))
                }
            }
            RoutingPolicy::VerifyAgainstCpu { .. } => {
                if let Some(wgpu) = &self.wgpu {
                    Ok(Arc::clone(wgpu))
                } else if let Some(cuda) = &self.cuda {
                    Ok(Arc::clone(cuda))
                } else {
                    Ok(Arc::clone(&self.cpu))
                }
            }
        }
    }

    /// Runs full DRC via the routed backend; under `VerifyAgainstCpu`, runs both GPU and CPU
    /// and enforces exact violation-set equality.
    pub fn run_drc(
        &self,
        data: &PackedBoardData,
        profile: &FabProfile,
    ) -> Result<(BackendKind, Vec<RawDrcViolation>), ComputeError> {
        let primary = self.select_backend(data.primitives.len())?;
        let primary_kind = primary.capabilities().kind;

        let h_primary = primary.upload_board(data)?;
        let mut primary_res = primary.run_drc(h_primary, profile)?;
        primary.release_board(h_primary);
        primary_res.sort();

        if let RoutingPolicy::VerifyAgainstCpu { .. } = self.policy {
            if primary_kind != BackendKind::CpuSimd {
                let h_cpu = self.cpu.upload_board(data)?;
                let mut cpu_res = self.cpu.run_drc(h_cpu, profile)?;
                self.cpu.release_board(h_cpu);
                cpu_res.sort();

                if primary_res != cpu_res {
                    return Err(ComputeError::ParityMismatch(format!(
                        "{primary_kind:?} produced {} DRC violations vs CPU reference {} violations.\nGPU: {:?}\nCPU: {:?}",
                        primary_res.len(),
                        cpu_res.len(),
                        primary_res,
                        cpu_res
                    )));
                }
            }
        }

        Ok((primary_kind, primary_res))
    }

    /// Runs 2.5D coupled DC IR-drop + steady-state thermal solve via the routed backend.
    /// Under `VerifyAgainstCpu`, runs both GPU and CPU golden reference and enforces relative error bounds.
    pub fn solve_thermal_irdrop(
        &self,
        data: &PackedBoardData,
        config: &ThermalIrDropConfig,
    ) -> Result<(BackendKind, ThermalIrDropResult), ComputeError> {
        let primary = self.select_backend(data.primitives.len().max(Self::AUTO_GPU_MIN_PRIMITIVES))?;
        let primary_kind = primary.capabilities().kind;

        let h_primary = primary.upload_board(data)?;
        let primary_res = primary.solve_thermal_irdrop(h_primary, config)?;
        primary.release_board(h_primary);

        if let RoutingPolicy::VerifyAgainstCpu { max_relative_err } = self.policy {
            if primary_kind != BackendKind::CpuSimd {
                let h_cpu = self.cpu.upload_board(data)?;
                let cpu_res = self.cpu.solve_thermal_irdrop(h_cpu, config)?;
                self.cpu.release_board(h_cpu);

                let temp_rel = (primary_res.max_temp_c - cpu_res.max_temp_c).abs()
                    / cpu_res.max_temp_c.abs().max(1.0);
                let drop_rel = if cpu_res.max_ir_drop_mv > 1e-3 {
                    (primary_res.max_ir_drop_mv - cpu_res.max_ir_drop_mv).abs()
                        / cpu_res.max_ir_drop_mv.abs()
                } else {
                    (primary_res.max_ir_drop_mv - cpu_res.max_ir_drop_mv).abs()
                };

                if temp_rel > max_relative_err || drop_rel > max_relative_err {
                    return Err(ComputeError::ParityMismatch(format!(
                        "{primary_kind:?} thermal/IR-drop mismatch vs CPU: GPU max_T={:.4}C (CPU {:.4}C, rel={:.5}), GPU drop={:.4}mV (CPU {:.4}mV, rel={:.5})",
                        primary_res.max_temp_c,
                        cpu_res.max_temp_c,
                        temp_rel,
                        primary_res.max_ir_drop_mv,
                        cpu_res.max_ir_drop_mv,
                        drop_rel
                    )));
                }
            }
        }

        Ok((primary_kind, primary_res))
    }
}
