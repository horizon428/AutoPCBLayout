use autopcb_geom::{MicroDeg, Nm, Point2};
use autopcb_ir::CanonicalBoard;
use std::collections::BTreeMap;

#[derive(Copy, Clone, Debug)]
enum DrillOp {
    Hit(Point2),
    Slot(Point2, Point2),
}

/// Emits standard metric Excellon drill files for plated (`PTH.drl`) and non-plated (`NPTH.drl`) holes & slots.
pub fn emit_excellon_drills(board: &CanonicalBoard) -> (String, Option<String>) {
    let mut pth: BTreeMap<i64, Vec<DrillOp>> = BTreeMap::new();
    let mut npth: BTreeMap<i64, Vec<DrillOp>> = BTreeMap::new();

    // 1. All vias are plated round drills.
    for via in board.vias.values() {
        pth.entry(via.drill_diameter.0)
            .or_default()
            .push(DrillOp::Hit(via.position));
    }

    // 2. Pad drills & oblong slots (PTH vs NPTH).
    for pad in board.pads.values() {
        let Some(d) = pad.drill else { continue };
        let center = pad.position + d.offset.rotate(pad.rotation);
        let op = if let Some(slot_len) = d.slot_length {
            let travel = Nm(((slot_len.0 - d.diameter.0) / 2).max(0));
            if travel.0 > 0 {
                let delta = Point2::new(travel, Nm::ZERO).rotate(pad.rotation);
                DrillOp::Slot(center - delta, center + delta)
            } else {
                DrillOp::Hit(center)
            }
        } else {
            DrillOp::Hit(center)
        };
        let target = if d.plated { &mut pth } else { &mut npth };
        target.entry(d.diameter.0).or_default().push(op);
    }

    let pth_str = format_excellon("PTH", &pth);
    let npth_str = (!npth.is_empty()).then(|| format_excellon("NPTH", &npth));
    (pth_str, npth_str)
}

fn format_excellon(label: &str, tools: &BTreeMap<i64, Vec<DrillOp>>) -> String {
    let mut out = String::new();
    out.push_str("M48\n");
    out.push_str(&format!("; DRILL file {{AutoPCB Compiler 0.1.0 - {label}}}\n"));
    out.push_str("; FORMAT={-:-/ absolute / metric / decimal}\n");
    out.push_str("FMAT,2\n");
    out.push_str("METRIC,TZ\n");

    for (idx, (&diam_nm, _)) in tools.iter().enumerate() {
        let t_num = idx + 1;
        out.push_str(&format!("T{t_num}C{:.4}\n", Nm(diam_nm).to_mm_f64()));
    }
    out.push_str("%\nG90\nG05\n");

    for (idx, (_, ops)) in tools.iter().enumerate() {
        let t_num = idx + 1;
        out.push_str(&format!("T{t_num}\n"));
        for op in ops {
            match *op {
                DrillOp::Hit(p) => {
                    out.push_str(&format!("X{:.4}Y{:.4}\n", p.x.to_mm_f64(), p.y.to_mm_f64()));
                }
                DrillOp::Slot(p0, p1) => {
                    out.push_str(&format!(
                        "X{:.4}Y{:.4}G85X{:.4}Y{:.4}\n",
                        p0.x.to_mm_f64(),
                        p0.y.to_mm_f64(),
                        p1.x.to_mm_f64(),
                        p1.y.to_mm_f64()
                    ));
                }
            }
        }
    }

    out.push_str("T0\nM30\n");
    let _ = MicroDeg::ZERO; // keep import clean if needed
    out
}
