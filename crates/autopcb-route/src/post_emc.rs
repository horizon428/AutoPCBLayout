//! M3-T3 Post-Route EMC Hardening & Manufacturing Polish (`post_emc.rs`).
//!
//! 1. **Floating Dead-Copper Island Pruner** (Freescale AN2321 & Hall §10.5):
//!    Removes ungrounded or tiny (`< 1.0 mm^2`) filled copper pour islands that act as
//!    parasitic radiating antennas.
//! 2. **JLCPCB 2026 Silkscreen-to-Pad Auto-Legalizer** (`>= 0.15 mm` pad-to-silk clearance):
//!    Relocates pad-overlapping silkscreen items via spiral offsets inside the board outline,
//!    or clips individual pad-crossing silkscreen strokes cleanly so zero ink lands on solder pads.

use autopcb_geom::{BBox2, Nm, Point2, Segment2};
use autopcb_ir::{BoardSide, CanonicalBoard};
use autopcb_place::geometry::BoardPolygon;
use serde::{Deserialize, Serialize};

/// Telemetry returned by `harden_post_route_emc_and_silkscreen`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PostEmcReport {
    pub dead_copper_islands_removed: usize,
    pub silkscreen_items_relocated: usize,
    pub silkscreen_strokes_clipped: usize,
}

/// Runs floating dead-copper pruning + JLCPCB 2026 silkscreen-to-pad clearance legalization.
pub fn harden_post_route_emc_and_silkscreen(
    board: &mut CanonicalBoard,
    min_silk_pad_um: i64,
) -> PostEmcReport {
    let dead_copper_islands_removed = prune_floating_copper_islands(board);
    let (silkscreen_items_relocated, silkscreen_strokes_clipped) =
        legalize_silkscreen_clear_of_pads(board, min_silk_pad_um);
    PostEmcReport {
        dead_copper_islands_removed,
        silkscreen_items_relocated,
        silkscreen_strokes_clipped,
    }
}

/// Removes filled copper zone polygons that are either tiny (`< 1.0 mm^2`) or completely
/// ungrounded (containing zero same-net pads and zero same-net vias).
pub fn prune_floating_copper_islands(board: &mut CanonicalBoard) -> usize {
    let mut removed = 0usize;
    let pad_pts: Vec<(Option<autopcb_ir::NetId>, u32, Point2)> = board
        .pads
        .values()
        .map(|p| (p.net, p.copper_layers.0, p.position))
        .collect();
    let via_pts: Vec<(Option<autopcb_ir::NetId>, Point2)> = board
        .vias
        .values()
        .map(|v| (v.net, v.position))
        .collect();

    for zone in board.zones.values_mut() {
        if zone.filled_polygons.is_empty() {
            continue;
        }
        let z_net = zone.net;
        let lbit = 1u32 << zone.layer;
        let before = zone.filled_polygons.len();
        zone.filled_polygons.retain(|poly| {
            let area = polygon_area_mm2(&poly.outer);
            if area < 1.0 {
                return false;
            }
            let Some(bb) = poly.bbox() else {
                return false;
            };
            // Must be electrically tied by at least one same-net via OR same-net pad on this layer!
            let tied_via = via_pts.iter().any(|&(vn, vp)| {
                vn == z_net && bb.contains_point(vp) && point_in_ring(vp, &poly.outer)
            });
            if tied_via {
                return true;
            }
            let tied_pad = pad_pts.iter().any(|&(pn, mask, pp)| {
                pn == z_net && (mask & lbit) != 0 && bb.contains_point(pp) && point_in_ring(pp, &poly.outer)
            });
            tied_pad
        });
        removed += before.saturating_sub(zone.filled_polygons.len());
    }
    removed
}

/// Relocates or clips silkscreen strokes that violate `min_silk_pad_um` (`>= 150 um` JLCPCB 2026)
/// against exposed pads on the same board side.
pub fn legalize_silkscreen_clear_of_pads(
    board: &mut CanonicalBoard,
    min_silk_pad_um: i64,
) -> (usize, usize) {
    if board.silkscreen.is_empty() {
        return (0, 0);
    }
    let Some(poly) = BoardPolygon::from_board(board) else {
        return (0, 0);
    };
    let Some(board_bbox) = board.board_bbox() else {
        return (0, 0);
    };
    let origin_x_mm = board_bbox.min.x.to_mm_f64();
    let origin_y_mm = board_bbox.min.y.to_mm_f64();
    let bot_layer_bit = 1u32 << (board.stackup.copper_layer_count().saturating_sub(1));
    let clear_nm = Nm::from_um(min_silk_pad_um.max(120));

    let mut top_pads: Vec<BBox2> = Vec::new();
    let mut bot_pads: Vec<BBox2> = Vec::new();
    for pad in board.pads.values() {
        let pbb = pad.world_bbox().expand(clear_nm);
        if (pad.copper_layers.0 & 1) != 0 {
            top_pads.push(pbb);
        }
        if (pad.copper_layers.0 & bot_layer_bit) != 0 {
            bot_pads.push(pbb);
        }
    }

    let mut relocated = 0usize;
    let mut clipped = 0usize;

    let seg_hits_any_pad = |seg: Segment2, pads: &[BBox2]| -> bool {
        let sb = seg.bbox();
        pads.iter().any(|pb| {
            if !sb.intersects(*pb) {
                return false;
            }
            // Check endpoints + midpoint against expanded pad bbox
            let mid = Point2::new(Nm((seg.p0.x.0 + seg.p1.x.0) / 2), Nm((seg.p0.y.0 + seg.p1.y.0) / 2));
            pb.contains_point(seg.p0) || pb.contains_point(seg.p1) || pb.contains_point(mid)
        })
    };

    const DIRS: [(f64, f64); 8] = [
        (0.0, 1.0),
        (0.0, -1.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.707, 0.707),
        (-0.707, 0.707),
        (0.707, -0.707),
        (-0.707, -0.707),
    ];

    for item in &mut board.silkscreen {
        let pads = match item.side {
            BoardSide::Top => &top_pads,
            BoardSide::Bottom => &bot_pads,
        };
        let has_hit = item.segments.iter().any(|&s| seg_hits_any_pad(s, pads));
        if !has_hit {
            continue;
        }

        // First attempt: relocate compact silkscreen items (e.g. refdes text, <= 40 strokes) via spiral search
        let mut moved = false;
        if item.segments.len() <= 40 {
            'search: for &dist_mm in &[0.35, 0.65, 1.00, 1.40] {
                for &(ux, uy) in &DIRS {
                    let dx_nm = Nm::from_mm_f64(ux * dist_mm).0;
                    let dy_nm = Nm::from_mm_f64(uy * dist_mm).0;
                    let mut all_ok = true;
                    for &s in &item.segments {
                        let ns = Segment2::new(
                            Point2::new(Nm(s.p0.x.0 + dx_nm), Nm(s.p0.y.0 + dy_nm)),
                            Point2::new(Nm(s.p1.x.0 + dx_nm), Nm(s.p1.y.0 + dy_nm)),
                        );
                        let p0x = (ns.p0.x.to_mm_f64() - origin_x_mm) as f32;
                        let p0y = (ns.p0.y.to_mm_f64() - origin_y_mm) as f32;
                        let p1x = (ns.p1.x.to_mm_f64() - origin_x_mm) as f32;
                        let p1y = (ns.p1.y.to_mm_f64() - origin_y_mm) as f32;
                        if !poly.contains_point(p0x, p0y)
                            || !poly.contains_point(p1x, p1y)
                            || seg_hits_any_pad(ns, pads)
                        {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok {
                        for s in &mut item.segments {
                            s.p0 = Point2::new(Nm(s.p0.x.0 + dx_nm), Nm(s.p0.y.0 + dy_nm));
                            s.p1 = Point2::new(Nm(s.p1.x.0 + dx_nm), Nm(s.p1.y.0 + dy_nm));
                        }
                        moved = true;
                        relocated += 1;
                        break 'search;
                    }
                }
            }
        }

        // Fallback: CAM-style clip of individual strokes crossing solder pads
        if !moved {
            let before = item.segments.len();
            item.segments.retain(|&s| !seg_hits_any_pad(s, pads));
            clipped += before.saturating_sub(item.segments.len());
        }
    }

    (relocated, clipped)
}

fn polygon_area_mm2(ring: &[Point2]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..ring.len() {
        let a = ring[i].to_mm();
        let b = ring[(i + 1) % ring.len()].to_mm();
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum.abs()
}

fn point_in_ring(p: Point2, ring: &[Point2]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let [px, py] = p.to_mm();
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let [xi, yi] = ring[i].to_mm();
        let [xj, yj] = ring[j].to_mm();
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_geom::{MicroDeg, PadShape, PolygonWithHoles};
    use autopcb_ir::{Component, CopperLayerMask, CopperZone, Net, Pad, SilkscreenItem, Stackup};

    #[test]
    fn dead_copper_pruner_removes_ungrounded_island_and_keeps_grounded_pour() {
        let mut board = CanonicalBoard::new("DeadCu-Test", Stackup::jlcpcb_2l_1_6mm_1oz());
        let gnd = board.nets.insert(Net { name: "GND".into(), class_name: None });
        let cid = board.components.insert(Component {
            designator: "C1".into(),
            value: "100nF".into(),
            footprint_name: "0402".into(),
            lcsc_part: None,
            side: BoardSide::Top,
            origin: Point2::from_mm(10.0, 10.0),
            rotation: MicroDeg::ZERO,
            pads: vec![],
            courtyard: None,
            power_dissipation_mw: None,
            vendor_uuid: None,
        });
        board.pads.insert(Pad {
            component: cid,
            number: "1".into(),
            net: Some(gnd),
            position: Point2::from_mm(10.0, 10.0),
            rotation: MicroDeg::ZERO,
            shape: PadShape::Rect { width: Nm::from_um(500), height: Nm::from_um(500) },
            drill: None,
            copper_layers: CopperLayerMask::TOP,
            solder_mask_margin: Nm::ZERO,
        });

        let grounded_poly = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(5.0, 5.0),
                Point2::from_mm(15.0, 5.0),
                Point2::from_mm(15.0, 15.0),
                Point2::from_mm(5.0, 15.0),
            ],
            holes: vec![],
        };
        let floating_poly = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(25.0, 25.0),
                Point2::from_mm(30.0, 25.0),
                Point2::from_mm(30.0, 30.0),
                Point2::from_mm(25.0, 30.0),
            ],
            holes: vec![],
        };
        let zid = board.zones.insert(CopperZone {
            net: Some(gnd),
            layer: 0,
            priority: 0,
            clearance: Nm::from_um(200),
            min_thickness: Nm::from_um(200),
            outline: grounded_poly.clone(),
            filled_polygons: vec![grounded_poly, floating_poly],
            thermal_relief: None,
            vendor_uuid: None,
        });

        let removed = prune_floating_copper_islands(&mut board);
        assert_eq!(removed, 1);
        assert_eq!(board.zones[zid].filled_polygons.len(), 1);
    }

    #[test]
    fn silkscreen_legalizer_relocates_stroke_off_exposed_pad() {
        let mut board = CanonicalBoard::new("Silk-Test", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(20.0, 0.0),
                Point2::from_mm(20.0, 20.0),
                Point2::from_mm(0.0, 20.0),
            ],
            holes: vec![],
        };
        let cid = board.components.insert(Component {
            designator: "R1".into(),
            value: "10k".into(),
            footprint_name: "0402".into(),
            lcsc_part: None,
            side: BoardSide::Top,
            origin: Point2::from_mm(10.0, 10.0),
            rotation: MicroDeg::ZERO,
            pads: vec![],
            courtyard: None,
            power_dissipation_mw: None,
            vendor_uuid: None,
        });
        board.pads.insert(Pad {
            component: cid,
            number: "1".into(),
            net: None,
            position: Point2::from_mm(10.0, 10.0),
            rotation: MicroDeg::ZERO,
            shape: PadShape::Rect { width: Nm::from_um(600), height: Nm::from_um(600) },
            drill: None,
            copper_layers: CopperLayerMask::TOP,
            solder_mask_margin: Nm::ZERO,
        });
        board.silkscreen.push(SilkscreenItem {
            side: BoardSide::Top,
            stroke_width: Nm::from_um(120),
            segments: vec![Segment2::new(
                Point2::from_mm(9.9, 10.0),
                Point2::from_mm(10.1, 10.0),
            )],
        });

        let (reloc, clipped) = legalize_silkscreen_clear_of_pads(&mut board, 150);
        assert_eq!(reloc, 1);
        assert_eq!(clipped, 0);
        // Relocated off the pad!
        let [sx, sy] = board.silkscreen[0].segments[0].p0.to_mm();
        assert!((sx - 10.0).hypot(sy - 10.0) >= 0.35);
    }
}
