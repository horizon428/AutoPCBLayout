use thiserror::Error;

/// Errors returned by geometric operations in `autopcb-geom`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GeomError {
    #[error("three points are collinear or coincident; cannot construct an arc")]
    CollinearArcPoints,
    #[error("invalid non-positive tolerance or radius: {0} nm")]
    InvalidPositiveLength(i64),
    #[error("polygon must have at least 3 vertices, got {0}")]
    DegeneratePolygon(usize),
}
