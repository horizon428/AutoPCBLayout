pub mod bom_cpl;
pub mod excellon;
pub mod gerber;

use crate::error::IoError;
use autopcb_ir::{BoardSide, CanonicalBoard};
use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use std::path::Path;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

/// Complete in-memory manufacturing bundle (Gerber X2 + Excellon + JLCPCB BOM & CPL).
#[derive(Clone, Debug)]
pub struct FabBundle {
    /// Map of relative archive path -> file contents (UTF-8 text).
    pub files: BTreeMap<String, String>,
}

impl FabBundle {
    /// Generates a ready-to-manufacture bundle from a `CanonicalBoard`.
    pub fn generate(board: &CanonicalBoard) -> Result<Self, IoError> {
        let mut files = BTreeMap::new();
        let num_copper = board.stackup.copper_layer_count().max(2);

        // Copper layers
        for idx in 0..num_copper {
            let fname = if idx == 0 {
                "gerber/F_Cu.gtl".to_string()
            } else if idx + 1 == num_copper {
                "gerber/B_Cu.gbl".to_string()
            } else {
                format!("gerber/In{idx}_Cu.g{idx}")
            };
            let gbr = gerber::emit_copper_gerber(board, idx, num_copper)?;
            files.insert(fname, gbr);
        }

        // Solder masks
        files.insert(
            "gerber/F_Mask.gts".into(),
            gerber::emit_solder_mask_gerber(board, BoardSide::Top),
        );
        files.insert(
            "gerber/B_Mask.gbs".into(),
            gerber::emit_solder_mask_gerber(board, BoardSide::Bottom),
        );

        // Silkscreen legends
        files.insert(
            "gerber/F_SilkS.gto".into(),
            gerber::emit_silkscreen_gerber(board, BoardSide::Top),
        );
        files.insert(
            "gerber/B_SilkS.gbo".into(),
            gerber::emit_silkscreen_gerber(board, BoardSide::Bottom),
        );

        // Board outline
        files.insert("gerber/Edge_Cuts.gm1".into(), gerber::emit_profile_gerber(board));

        // Excellon drills
        let (pth, npth_opt) = excellon::emit_excellon_drills(board);
        files.insert("gerber/PTH.drl".into(), pth);
        if let Some(npth) = npth_opt {
            files.insert("gerber/NPTH.drl".into(), npth);
        }

        // SMT BOM & CPL
        files.insert("smt/bom_jlcpcb.csv".into(), bom_cpl::emit_jlcpcb_bom_csv(board));
        files.insert("smt/cpl_jlcpcb.csv".into(), bom_cpl::emit_jlcpcb_cpl_csv(board));

        Ok(Self { files })
    }

    /// Packs the entire bundle into a ZIP byte buffer ready for JLCPCB / Huaqiu / PCBWay upload.
    pub fn to_zip_bytes(&self) -> Result<Vec<u8>, IoError> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zip = ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            for (rel_path, content) in &self.files {
                zip.start_file(rel_path, opts)?;
                zip.write_all(content.as_bytes())?;
            }
            zip.finish()?;
        }
        Ok(cursor.into_inner())
    }

    /// Writes the ZIP bundle directly to `out_zip_path`.
    pub fn write_zip(&self, out_zip_path: &Path) -> Result<(), IoError> {
        let bytes = self.to_zip_bytes()?;
        std::fs::write(out_zip_path, bytes)?;
        Ok(())
    }
}
