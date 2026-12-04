//! Optional NVIDIA CUDA Turbo backend stub implementing `ComputeBackend`.
//!
//! Kept zero-dependency in M0 so the workspace compiles cleanly on all machines without
//! requiring the NVIDIA CUDA Toolkit. In M3/V2+, enabling `--features cuda` mounts PTX/cuBQL/AmgX.

#[cfg(feature = "cuda")]
use autopcb_compute::BackendKind;
use autopcb_compute::{
    BackendCapabilities, BoardHandle, ComputeBackend, ComputeError, GridField2D,
    PackedBoardData, RawDrcViolation, ThermalIrDropConfig, ThermalIrDropResult,
};
use autopcb_ir::FabProfile;

/// Feature-gated NVIDIA CUDA Turbo compute backend.
#[derive(Debug)]
pub struct CudaTurboBackend {
    caps: BackendCapabilities,
}

impl CudaTurboBackend {
    /// Attempts to initialize the CUDA Turbo backend (returns `BackendUnavailable` in M0 stub).
    pub fn try_new() -> Result<Self, ComputeError> {
        #[cfg(not(feature = "cuda"))]
        {
            Err(ComputeError::BackendUnavailable(
                "CUDA Turbo backend requires `--features cuda` (planned for M3/V2+)".to_string(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            let _ = Self {
                caps: BackendCapabilities {
                    kind: BackendKind::Cuda,
                    device_name: "NVIDIA CUDA (M3 Stub)".to_string(),
                    vram_bytes: 0,
                    max_storage_buffer_bytes: 0,
                    supports_f32_atomics: true,
                },
            };
            Err(ComputeError::BackendUnavailable(
                "CUDA kernel binding is scheduled for M3".to_string(),
            ))
        }
    }
}

impl ComputeBackend for CudaTurboBackend {
    fn capabilities(&self) -> &BackendCapabilities {
        &self.caps
    }

    fn upload_board(&self, _data: &PackedBoardData) -> Result<BoardHandle, ComputeError> {
        Err(ComputeError::Unimplemented {
            backend: "CudaTurboBackend",
            op: "upload_board",
        })
    }

    fn release_board(&self, _handle: BoardHandle) {}

    fn run_drc(
        &self,
        _handle: BoardHandle,
        _profile: &FabProfile,
    ) -> Result<Vec<RawDrcViolation>, ComputeError> {
        Err(ComputeError::Unimplemented {
            backend: "CudaTurboBackend",
            op: "run_drc",
        })
    }

    fn solve_thermal_irdrop(
        &self,
        _handle: BoardHandle,
        _config: &ThermalIrDropConfig,
    ) -> Result<ThermalIrDropResult, ComputeError> {
        Err(ComputeError::Unimplemented {
            backend: "CudaTurboBackend",
            op: "solve_thermal_irdrop",
        })
    }

    fn build_sdf_cost_map(
        &self,
        _handle: BoardHandle,
        _resolution_nm: i64,
    ) -> Result<GridField2D, ComputeError> {
        Err(ComputeError::Unimplemented {
            backend: "CudaTurboBackend",
            op: "build_sdf_cost_map",
        })
    }
}
