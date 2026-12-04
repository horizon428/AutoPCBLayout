//! Structured Intra-Block Micro-Array Packer (`blocks.rs`):
//! Packs passives and satellites of a `FunctionalBlock` into crisp, collinear
//! horizontal rows and vertical columns hugging their anchor IC/transistor/connector,
//! matching senior PCB craftsmanship (>75-85% row/col alignment + dense room packing).

use crate::geometry::{BoardPolygon, KeepoutBox};
use crate::legalize::{
    has_full_collision, snap_grid, CompPlacementMeta, LegalizedComp, WorldKeepoutBoxes,
};
use autopcb_ir::BoardSide;

/// Attempts to place a satellite component `ci` into a clean, collinear row (North/South)
/// or column (East/West) tightly hugging its host anchor `anchor` on `try_side`.
///
/// Passives (`R`, `C`, `D`, `LED`) are oriented with their long axis perpendicular to the
/// strip (just like standard SMT 0402/0603 parallel banks), maximizing packing density and
/// achieving exact `0.00 mm` row/column center alignment.
#[allow(clippy::too_many_arguments)]
pub fn place_in_aligned_strip(
    ci: usize,
    raw_hw: f32,
    raw_hh: f32,
    hint_x: f32,
    hint_y: f32,
    anchor: LegalizedComp,
    try_side: BoardSide,
    meta: &CompPlacementMeta,
    poly: &BoardPolygon,
    placed: &[Option<LegalizedComp>],
    placed_opp: &[WorldKeepoutBoxes],
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) -> Option<LegalizedComp> {
    let is_small_passive = (raw_hw * raw_hh * 4.0) <= 6.5 && !meta.has_th_pads;
    // Long side vs short side half-extents
    let (short_h, long_h, vert_rot, horiz_rot) = if raw_hw >= raw_hh {
        (raw_hh, raw_hw, 90i32, 0i32)
    } else {
        (raw_hw, raw_hh, 0i32, 90i32)
    };

    // For a horizontal strip (North/South of anchor): align centers on identical Y.
    // Small passives orient vertically (`hw = short_h, hh = long_h`) for tight parallel banks;
    // multi-pin bus-mates/sub-macros (like P2 behind P1 or U9 beside U10) orient PARALLEL to the strip!
    let (h_rot, h_hw, h_hh) = if is_small_passive {
        (vert_rot, short_h, long_h)
    } else {
        (horiz_rot, long_h, short_h)
    };
    // For a vertical column (East/West of anchor): align centers on identical X.
    let (v_rot, v_hw, v_hh) = if is_small_passive {
        (horiz_rot, long_h, short_h)
    } else {
        (vert_rot, short_h, long_h)
    };

    let pitch_x = (2.0 * h_hw + gap_mm).max(0.8);
    let pitch_y = (2.0 * v_hh + gap_mm).max(0.8);
    let row_step = (2.0 * h_hh + gap_mm).max(1.2);
    let col_step = (2.0 * v_hw + gap_mm).max(1.2);

    // Search up to 4 concentric aligned rows/columns around the anchor!
    let mut best: Option<(f32, LegalizedComp)> = None;
    let span_slots = if is_small_passive { 9i32 } else { 5i32 };

    for tier in 0..4 {
        let tf = tier as f32;
        // 1. North & South horizontal collinear rows (constant Y per row!)
        let y_north = snap_grid(anchor.y_mm + anchor.hh_mm + gap_mm + h_hh + tf * row_step);
        let y_south = snap_grid(anchor.y_mm - anchor.hh_mm - gap_mm - h_hh - tf * row_step);
        for &y in &[y_north, y_south] {
            let x_base = snap_grid(anchor.x_mm);
            for slot in -span_slots..=span_slots {
                let x = snap_grid(x_base + slot as f32 * pitch_x);
                if !poly.box_strictly_inside(x, y, h_hw, h_hh, edge_margin) {
                    continue;
                }
                if has_full_collision(
                    ci, x, y, h_hw, h_hh, h_rot, try_side, meta, placed, placed_opp, keepouts,
                    gap_mm,
                ) {
                    continue;
                }
                // Cost: tight to anchor + subtle bias toward GPU/schematic flow hint + bonus for aligning with existing neighbors!
                let d_anchor = (x - anchor.x_mm).hypot(y - anchor.y_mm);
                let d_hint = (x - hint_x).hypot(y - hint_y);
                let align_bonus = collinear_neighbor_bonus(x, y, try_side, placed);
                let cost = d_anchor * 1.15 + d_hint * 0.28 + tf * 1.2 - align_bonus;
                if best.as_ref().map(|b| cost < b.0).unwrap_or(true) {
                    best = Some((
                        cost,
                        LegalizedComp {
                            x_mm: x,
                            y_mm: y,
                            hw_mm: h_hw,
                            hh_mm: h_hh,
                            rot_deg: h_rot,
                            side: try_side,
                            occupies_both_sides: meta.has_both_copper_sides,
                            edge_flushed: false,
                            in_aligned_strip: true,
                        },
                    ));
                }
            }
        }

        // 2. East & West vertical collinear columns (constant X per column!)
        let x_east = snap_grid(anchor.x_mm + anchor.hw_mm + gap_mm + v_hw + tf * col_step);
        let x_west = snap_grid(anchor.x_mm - anchor.hw_mm - gap_mm - v_hw - tf * col_step);
        for &x in &[x_east, x_west] {
            let y_base = snap_grid(anchor.y_mm);
            for slot in -span_slots..=span_slots {
                let y = snap_grid(y_base + slot as f32 * pitch_y);
                if !poly.box_strictly_inside(x, y, v_hw, v_hh, edge_margin) {
                    continue;
                }
                if has_full_collision(
                    ci, x, y, v_hw, v_hh, v_rot, try_side, meta, placed, placed_opp, keepouts,
                    gap_mm,
                ) {
                    continue;
                }
                let d_anchor = (x - anchor.x_mm).hypot(y - anchor.y_mm);
                let d_hint = (x - hint_x).hypot(y - hint_y);
                let align_bonus = collinear_neighbor_bonus(x, y, try_side, placed);
                let cost = d_anchor * 1.15 + d_hint * 0.28 + tf * 1.2 - align_bonus;
                if best.as_ref().map(|b| cost < b.0).unwrap_or(true) {
                    best = Some((
                        cost,
                        LegalizedComp {
                            x_mm: x,
                            y_mm: y,
                            hw_mm: v_hw,
                            hh_mm: v_hh,
                            rot_deg: v_rot,
                            side: try_side,
                            occupies_both_sides: meta.has_both_copper_sides,
                            edge_flushed: false,
                            in_aligned_strip: true,
                        },
                    ));
                }
            }
        }

        // Stop expanding outer tiers as soon as we have a crisp tight slot!
        if best.is_some() && tier >= 1 {
            break;
        }
    }

    best.map(|(_, lc)| lc)
}

/// Rewards candidate positions that share an exact X or Y centerline (`<= 0.05 mm`) with
/// an already-placed nearby same-side small passive, naturally forming clean SMT arrays!
fn collinear_neighbor_bonus(
    x: f32,
    y: f32,
    side: BoardSide,
    placed: &[Option<LegalizedComp>],
) -> f32 {
    let mut bonus = 0.0f32;
    for other in placed.iter().flatten() {
        if other.side != side {
            continue;
        }
        if (other.hw_mm * other.hh_mm * 4.0) > 8.0 {
            continue;
        }
        let d = (x - other.x_mm).hypot(y - other.y_mm);
        if d < 4.5 && ((x - other.x_mm).abs() <= 0.05 || (y - other.y_mm).abs() <= 0.05) {
            bonus += 1.6;
            if bonus >= 3.2 {
                break;
            }
        }
    }
    bonus
}

/// Post-placement Collinear Alignment Snap pass: gently snaps nearby unaligned small passives
/// (`<= 0.45 mm` off a neighbor's X or Y centerline) onto exact row/column alignment without
/// introducing any courtyard, drill-pin, or polygon-outline collision.
pub fn snap_passives_to_rows_and_cols(
    comps: &mut [LegalizedComp],
    placed_opp: &mut [WorldKeepoutBoxes],
    metas: &[CompPlacementMeta],
    poly: &BoardPolygon,
    keepouts: &[KeepoutBox],
    edge_margin: f32,
    gap_mm: f32,
) {
    let n = comps.len();
    let placed_view = |comps: &[LegalizedComp], skip: usize| -> Vec<Option<LegalizedComp>> {
        comps
            .iter()
            .enumerate()
            .map(|(i, &c)| if i == skip { None } else { Some(c) })
            .collect()
    };

    for ci in 0..n {
        let c = comps[ci];
        let meta = &metas[ci];
        if c.edge_flushed || meta.has_th_pads || (c.hw_mm * c.hh_mm * 4.0) > 6.5 {
            continue;
        }
        // Check if already collinear with a nearby small neighbor
        let mut already_aligned = false;
        let mut snap_x: Option<(f32, f32)> = None;
        let mut snap_y: Option<(f32, f32)> = None;
        for (cj, other) in comps.iter().enumerate() {
            if cj == ci || other.side != c.side || (other.hw_mm * other.hh_mm * 4.0) > 6.5 {
                continue;
            }
            let d = (c.x_mm - other.x_mm).hypot(c.y_mm - other.y_mm);
            if d >= 4.8 {
                continue;
            }
            let dx = (c.x_mm - other.x_mm).abs();
            let dy = (c.y_mm - other.y_mm).abs();
            if dx <= 0.12 || dy <= 0.12 {
                already_aligned = true;
                break;
            }
            if dx <= 0.55 && snap_x.map(|b| dx < b.0).unwrap_or(true) {
                snap_x = Some((dx, other.x_mm));
            }
            if dy <= 0.55 && snap_y.map(|b| dy < b.0).unwrap_or(true) {
                snap_y = Some((dy, other.y_mm));
            }
        }
        if already_aligned {
            continue;
        }
        let view = placed_view(comps, ci);
        let candidates = [
            snap_x.map(|(_, tx)| (tx, c.y_mm)),
            snap_y.map(|(_, ty)| (c.x_mm, ty)),
        ];
        for cand in candidates.into_iter().flatten() {
            let (nx, ny) = cand;
            if poly.box_strictly_inside(nx, ny, c.hw_mm, c.hh_mm, edge_margin)
                && !has_full_collision(
                    ci, nx, ny, c.hw_mm, c.hh_mm, c.rot_deg, c.side, meta, &view, placed_opp,
                    keepouts, gap_mm,
                )
            {
                comps[ci].x_mm = nx;
                comps[ci].y_mm = ny;
                comps[ci].in_aligned_strip = true;
                break;
            }
        }
    }
    let _ = placed_opp;
}
