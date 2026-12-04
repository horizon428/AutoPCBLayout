use thiserror::Error;

/// Unified error type for EDA import, export, and manufacturing bundle generation.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("filesystem I/O error: {0}")]
    Fs(#[from] std::io::Error),
    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("JSON parse/serialize error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("geometry conversion error: {0}")]
    Geom(#[from] autopcb_geom::GeomError),
    #[error("S-expression syntax error at byte {offset}: {message}")]
    SExprSyntax { offset: usize, message: String },
    #[error("invalid {format} data: {message}")]
    InvalidFormat {
        format: &'static str,
        message: String,
    },
    #[error("unsupported file format for path: {0}")]
    UnsupportedFormat(String),
}
