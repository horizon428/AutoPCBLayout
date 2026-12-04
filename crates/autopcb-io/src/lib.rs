//! Bidirectional EDA adapters (KiCad 8/9 `.kicad_pcb` & EasyEDA Pro `.epro`)
//! and one-click manufacturing bundle exporters (Gerber X2, Excellon, JLCPCB BOM/CPL).

pub mod epro;
pub mod error;
pub mod fab;
pub mod kicad;
pub mod traits;

pub use epro::{parse_epro_bytes, parse_epro_reader, write_epro_bytes, EproAdapter};
pub use error::IoError;
pub use fab::FabBundle;
pub use kicad::{parse_kicad_pcb_str, write_kicad_pcb_string, KiCadAdapter};
pub use traits::{BoardExporter, BoardImporter};

use autopcb_ir::CanonicalBoard;
use std::path::Path;

/// Auto-detects format by extension (`.kicad_pcb` or `.epro`) and imports into `CanonicalBoard`.
pub fn import_auto(path: &Path) -> Result<CanonicalBoard, IoError> {
    let kicad = KiCadAdapter;
    if kicad.detect(path) {
        return kicad.import(path);
    }
    let epro = EproAdapter;
    if epro.detect(path) {
        return epro.import(path);
    }
    Err(IoError::UnsupportedFormat(path.display().to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_geom::Nm;
    use autopcb_ir::KeepoutKind;

    const SAMPLE_KICAD_PCB: &str = r#"(kicad_pcb
	(version 20240108)
	(generator "pcbnew")
	(general (thickness 1.6))
	(title_block (title "STM32-ESP32-Demo") (rev "1.0"))
	(layers
		(0 "F.Cu" signal)
		(31 "B.Cu" signal)
		(36 "B.SilkS" user "B.Silkscreen")
		(37 "F.SilkS" user "F.Silkscreen")
		(38 "B.Mask" user)
		(39 "F.Mask" user)
		(44 "Edge.Cuts" user)
	)
	(net 0 "")
	(net 1 "+24V")
	(net 2 "GND")
	(net 3 "USB_DP")
	(gr_line (start 0 0) (end 60 0) (stroke (width 0.1)) (layer "Edge.Cuts"))
	(gr_line (start 60 0) (end 60 -40) (stroke (width 0.1)) (layer "Edge.Cuts"))
	(gr_line (start 60 -40) (end 0 -40) (stroke (width 0.1)) (layer "Edge.Cuts"))
	(gr_line (start 0 -40) (end 0 0) (stroke (width 0.1)) (layer "Edge.Cuts"))
	(footprint "Package_QFP:LQFP-64"
		(layer "F.Cu")
		(at 30 -20 90)
		(property "Reference" "U1" (at 0 0 0) (layer "F.SilkS"))
		(property "Value" "STM32F407VET6" (at 0 0 0) (layer "F.Fab"))
		(property "LCSC" "C12345" (at 0 0 0) (layer "F.Fab"))
		(fp_line (start -5 -5) (end 5 -5) (layer "F.SilkS"))
		(pad "1" smd roundrect (at -2 0 90) (size 1.2 0.6) (roundrect_rratio 0.25) (layers "F.Cu" "F.Paste" "F.Mask") (net 1 "+24V"))
		(pad "2" thru_hole oval (at 2 0 0) (size 1.8 1.2) (drill oval 0.8 1.4) (layers "*.Cu" "*.Mask") (net 2 "GND"))
	)
	(footprint "RF_Module:ESP32-WROOM-32E"
		(layer "F.Cu")
		(at 52 -20 0)
		(property "Reference" "MOD1" (at 0 0 0) (layer "F.SilkS"))
		(property "Value" "ESP32-WROOM-32E" (at 0 0 0) (layer "F.Fab"))
		(property "LCSC" "C701342" (at 0 0 0) (layer "F.Fab"))
		(pad "1" smd rect (at -4 0 0) (size 1.5 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (net 2 "GND"))
	)
	(segment (start 10 -20) (end 30 -18) (width 2.5) (layer "F.Cu") (net 1))
	(arc (start 10 -10) (mid 17.071068 -12.928932) (end 20 -20) (width 0.25) (layer "F.Cu") (net 3))
	(via (at 30 -18) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
	(zone (net 2) (net_name "GND") (layer "B.Cu") (priority 0)
		(connect_pads (clearance 0.25))
		(min_thickness 0.25)
		(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
		(polygon (pts (xy 1 -1) (xy 59 -1) (xy 59 -39) (xy 1 -39)))
		(filled_polygon (layer "B.Cu") (pts (xy 1 -1) (xy 59 -1) (xy 59 -39) (xy 1 -39)))
	)
	(zone (net 0) (net_name "") (name "RF_ANTENNA_KEEPOUT") (layers "F.Cu" "B.Cu")
		(keepout (tracks not_allowed) (vias not_allowed) (pads not_allowed) (copperpour not_allowed))
		(polygon (pts (xy 52 -12) (xy 60 -12) (xy 60 -28) (xy 52 -28)))
	)
)"#;

    #[test]
    fn kicad_round_trip_preserves_exact_fingerprint_and_entities() {
        let board1 = parse_kicad_pcb_str(SAMPLE_KICAD_PCB).expect("parse sample kicad");
        assert_eq!(board1.metadata.title, "STM32-ESP32-Demo");
        assert_eq!(board1.outline.outer.len(), 4);
        assert_eq!(board1.components.len(), 2);
        assert_eq!(board1.pads.len(), 3);
        assert_eq!(board1.tracks.len(), 2); // 1 straight + 1 arc
        assert_eq!(board1.vias.len(), 1);
        assert_eq!(board1.zones.len(), 1);
        assert_eq!(board1.keepouts.len(), 1);
        assert_eq!(
            board1.keepouts.values().next().unwrap().kind,
            KeepoutKind::RfAntenna
        );

        let exported = write_kicad_pcb_string(&board1);
        let board2 = parse_kicad_pcb_str(&exported).expect("re-parse exported kicad");
        assert_eq!(board1.compute_fingerprint(), board2.compute_fingerprint());
    }

    #[test]
    fn epro_round_trip_and_lcsc_extraction() {
        // Start from parsed KiCad board -> export to .epro -> parse .epro -> re-export -> re-parse.
        let src = parse_kicad_pcb_str(SAMPLE_KICAD_PCB).expect("parse sample kicad");
        let epro_bytes = write_epro_bytes(&src).expect("write epro zip");
        let epro_board1 = parse_epro_bytes(&epro_bytes).expect("parse epro zip");

        // Verify cross-format fingerprint matches source KiCad board!
        assert_eq!(src.compute_fingerprint(), epro_board1.compute_fingerprint());

        // Verify LCSC part numbers survived intact.
        let mut lcsc_parts: Vec<&str> = epro_board1
            .components
            .values()
            .filter_map(|c| c.lcsc_part.as_deref())
            .collect();
        lcsc_parts.sort_unstable();
        assert_eq!(lcsc_parts, vec!["C12345", "C701342"]);

        // Re-export .epro and verify idempotent round-trip.
        let epro_bytes2 = write_epro_bytes(&epro_board1).expect("re-write epro zip");
        let epro_board2 = parse_epro_bytes(&epro_bytes2).expect("re-parse epro zip");
        assert_eq!(
            epro_board1.compute_fingerprint(),
            epro_board2.compute_fingerprint()
        );
    }

    #[test]
    fn epro_mil_unit_and_standalone_attr_parsing() {
        let epcb = r#"["HEAD",{"unit":"mil","title":"EasyEDA-Mil-Board"}]
["LAYER",1,"TopLayer"]
["LAYER",2,"BottomLayer"]
["NET","GND"]
["COMPONENT","c1",1,1000,1000,0,{}]
["ATTR","a1","c1","Designator","R1"]
["ATTR","a2","c1","Value","10k"]
["ATTR","a3","c1","Footprint","R0603"]
["ATTR","a4","c1","Supplier Part","C25804"]
["PAD","p1","c1","GND",1,"1",1000,1000,0,null,["RECT",40,30,5]]
["LINE","l1","GND",1,1000,1000,2000,1000,10]
["POLY","o1","BoardOutLine",11,"OUTLINE",[0,0,2000,0,2000,2000,0,2000]]
"#;
        let board =
            epro::parse_epcb_ndjson(epcb, &std::collections::HashMap::new()).expect("parse mil epcb");
        assert_eq!(board.metadata.title, "EasyEDA-Mil-Board");
        let comp = board.components.values().next().unwrap();
        assert_eq!(comp.designator, "R1");
        assert_eq!(comp.lcsc_part.as_deref(), Some("C25804"));
        // 1000 mil = 25.4 mm = 25_400_000 nm
        assert_eq!(comp.origin.x, Nm(25_400_000));
        let track = board.tracks.values().next().unwrap();
        assert_eq!(track.width, Nm::from_mil(10));
    }

    #[test]
    fn fab_bundle_generates_valid_gerber_x2_excellon_and_jlcpcb_smt() {
        let board = parse_kicad_pcb_str(SAMPLE_KICAD_PCB).expect("parse sample kicad");
        let bundle = FabBundle::generate(&board).expect("generate fab bundle");

        // Verify Gerber X2 headers & 1 nm format specification
        let top_cu = bundle.files.get("gerber/F_Cu.gtl").expect("F_Cu exists");
        assert!(top_cu.contains("%FSLAX46Y46*%"));
        assert!(top_cu.contains("%TF.FileFunction,Copper,L1,Top*%"));
        assert!(top_cu.contains("M02*"));

        let bot_cu = bundle.files.get("gerber/B_Cu.gbl").expect("B_Cu exists");
        assert!(bot_cu.contains("%TF.FileFunction,Copper,L2,Bot*%"));
        assert!(bot_cu.contains("G36*")); // filled GND pour region

        // Verify Excellon drill contains both round via (0.3mm) and G85 oblong slot (0.8x1.4mm)
        let pth = bundle.files.get("gerber/PTH.drl").expect("PTH drill exists");
        assert!(pth.contains("METRIC,TZ"));
        assert!(pth.contains("C0.3000"));
        assert!(pth.contains("G85"));

        // Verify JLCPCB BOM & CPL include LCSC parts
        let bom = bundle.files.get("smt/bom_jlcpcb.csv").expect("BOM exists");
        assert!(bom.contains("C12345"));
        assert!(bom.contains("C701342"));

        let cpl = bundle.files.get("smt/cpl_jlcpcb.csv").expect("CPL exists");
        assert!(cpl.contains("U1,30.0000mm,20.0000mm,Top,90.00"));
        assert!(cpl.contains("MOD1,52.0000mm,20.0000mm,Top,0.00"));

        // Verify ZIP bundle packs cleanly
        let zip_bytes = bundle.to_zip_bytes().expect("zip fab bundle");
        assert!(zip_bytes.len() > 500);
    }
}
