use crate::error::IoError;
use autopcb_ir::CanonicalBoard;
use std::path::Path;

/// Unified importer interface for upstream EDA formats (KiCad 8/9, EasyEDA Pro `.epro`, etc.).
pub trait BoardImporter: Send + Sync {
    fn format_name(&self) -> &'static str;
    fn detect(&self, path: &Path) -> bool;
    fn import(&self, path: &Path) -> Result<CanonicalBoard, IoError>;
}

/// Unified exporter interface for lossless editable EDA output.
pub trait BoardExporter: Send + Sync {
    fn format_name(&self) -> &'static str;
    fn export(&self, board: &CanonicalBoard, out_path: &Path) -> Result<(), IoError>;
}
