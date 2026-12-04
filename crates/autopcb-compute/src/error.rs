use thiserror::Error;

/// Errors raised by compute backends or the `ComputeRouter`.
#[derive(Debug, Error)]
pub enum ComputeError {
    #[error("requested compute backend is unavailable: {0}")]
    BackendUnavailable(String),
    #[error("invalid board handle: {0}")]
    InvalidBoardHandle(u64),
    #[error("board geometry exceeds GPU local coordinate range (+/- 214 m at 0.1 um)")]
    CoordinateOverflow,
    #[error("GPU execution failure: {0}")]
    GpuExecution(String),
    #[error("operation not yet implemented in backend '{backend}': {op}")]
    Unimplemented {
        backend: &'static str,
        op: &'static str,
    },
    #[error("CPU vs GPU parity mismatch: {0}")]
    ParityMismatch(String),
}
