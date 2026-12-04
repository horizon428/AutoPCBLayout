use autopcb_ir::{BoardSide, CanonicalBoard};
use std::collections::BTreeMap;

/// Emits a JLCPCB-ready SMT BOM CSV (`Comment,Designator,Footprint,LCSC Part #`),
/// grouping identical components deterministically.
pub fn emit_jlcpcb_bom_csv(board: &CanonicalBoard) -> String {
    // Key: (value, footprint, lcsc_part) -> list of designators
    let mut groups: BTreeMap<(String, String, String), Vec<String>> = BTreeMap::new();

    for comp in board.components.values() {
        let key = (
            comp.value.clone(),
            comp.footprint_name.clone(),
            comp.lcsc_part.clone().unwrap_or_default(),
        );
        groups.entry(key).or_default().push(comp.designator.clone());
    }

    let mut out = String::from("Comment,Designator,Footprint,LCSC Part #\n");
    for ((comment, footprint, lcsc), mut desigs) in groups {
        desigs.sort_unstable();
        let desig_joined = desigs.join(",");
        out.push_str(&format!(
            "{},{},{},{}\n",
            csv_escape(&comment),
            csv_escape(&desig_joined),
            csv_escape(&footprint),
            csv_escape(&lcsc)
        ));
    }
    out
}

/// Emits a JLCPCB-ready SMT Pick-and-Place CPL CSV (`Designator,Mid X,Mid Y,Layer,Rotation`).
pub fn emit_jlcpcb_cpl_csv(board: &CanonicalBoard) -> String {
    let mut comps: Vec<&_> = board.components.values().collect();
    comps.sort_unstable_by(|a, b| a.designator.cmp(&b.designator));

    let mut out = String::from("Designator,Mid X,Mid Y,Layer,Rotation\n");
    for comp in comps {
        let layer = match comp.side {
            BoardSide::Top => "Top",
            BoardSide::Bottom => "Bottom",
        };
        let rot = comp.rotation.normalized().to_deg_f64();
        out.push_str(&format!(
            "{},{:.4}mm,{:.4}mm,{},{:.2}\n",
            csv_escape(&comp.designator),
            comp.origin.x.to_mm_f64(),
            comp.origin.y.to_mm_f64(),
            layer,
            rot
        ));
    }
    out
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}
