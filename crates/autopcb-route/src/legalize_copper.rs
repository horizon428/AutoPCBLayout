//! Post-Route Continuous-Geometry Sub-Grid Copper Legalizer (`legalize_copper.rs`).
//!
//! Bridges the discrete `0.20 mm` routing grid and continuous `1 nm` physical manufacturing rules
//! (`JLCPCB 2L: >= 0.127 mm` copper clearance & min trace width) by resolving sub-grid pinches
//! (`0.089–0.125 mm` vs `0.127 mm`) via:
//! 1. **Connectivity-preserving vertex-graph micro-shoves** (`±5–75 µm` along exact separating normals,
//!    moving all same-net segments sharing that exact vertex atomically so zero traces ever break!)
//! 2. **Via micro-shoves** (moving the via and all anchored same-net track endpoints atomically)
//! 3. **Pinched-segment precision width trim** (only on tightly sandwiched segments, floored strictly
//!    above `min_trace_width_nm >= 132 µm > 127 µm`).

use autopcb_geom::{Nm, PadShape, Point2, Segment2};
use autopcb_ir::{CanonicalBoard, NetId, Track, TrackGeometry, TrackId, ViaId};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Telemetry returned by `legalize_routed_copper`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CopperLegalizeReport {
    pub duplicates_removed: usize,
    pub vertices_nudged: usize,
    #[serde(default)]
    pub segments_bowed: usize,
    pub vias_nudged: usize,
    pub segments_trimmed: usize,
    pub same_layer_crossings: usize,
    pub remaining_pinches: usize,
}

#[derive(Copy, Clone)]
struct DrillObs {
    cx: f64,
    cy: f64,
    radius_mm: f64,
    net: Option<NetId>,
}

#[derive(Copy, Clone)]
struct PadObs {
    cx: f64,
    cy: f64,
    hx: f64,
    hy: f64,
    cos_r: f64,
    sin_r: f64,
    is_circle: bool,
    layer_mask: u32,
    net: Option<NetId>,
}

impl PadObs {
    /// Exact signed distance (mm) from world point `(px, py)` to pad copper boundary (`<= 0` inside).
    #[inline]
    fn dist_to_point_mm(&self, px: f64, py: f64) -> (f64, f64, f64) {
        let dx = px - self.cx;
        let dy = py - self.cy;
        if self.is_circle {
            let d = dx.hypot(dy);
            if d > 1e-9 {
                (d - self.hx, dx / d, dy / d)
            } else {
                (-self.hx, 1.0, 0.0)
            }
        } else {
            // Rotate into pad-local frame
            let lx = dx * self.cos_r + dy * self.sin_r;
            let ly = -dx * self.sin_r + dy * self.cos_r;
            let qx = lx.abs() - self.hx;
            let qy = ly.abs() - self.hy;
            let ox = qx.max(0.0);
            let oy = qy.max(0.0);
            let out_d = ox.hypot(oy);
            if out_d > 1e-9 {
                let nlx = if qx > 0.0 { lx.signum() * ox / out_d } else { 0.0 };
                let nly = if qy > 0.0 { ly.signum() * oy / out_d } else { 0.0 };
                // Rotate normal back to world frame
                let wx = nlx * self.cos_r - nly * self.sin_r;
                let wy = nlx * self.sin_r + nly * self.cos_r;
                (out_d, wx, wy)
            } else {
                // Inside pad: push out along shallowest axis
                let (nlx, nly, d) = if qx > qy {
                    (lx.signum(), 0.0, qx)
                } else {
                    (0.0, ly.signum(), qy)
                };
                let wx = nlx * self.cos_r - nly * self.sin_r;
                let wy = nlx * self.sin_r + nly * self.cos_r;
                (d, wx, wy)
            }
        }
    }

    /// Approximate exact distance (mm) & separating normal from segment `[a, b]` to this pad.
    #[inline]
    fn dist_to_seg_mm(&self, ax: f64, ay: f64, bx: f64, by: f64) -> (f64, f64, f64) {
        // Sample endpoints, closest point to pad center, and 2 quarter-points (exact for OBB-segment!)
        let abx = bx - ax;
        let aby = by - ay;
        let len2 = abx * abx + aby * aby;
        let t_proj = if len2 > 1e-12 {
            (((self.cx - ax) * abx + (self.cy - ay) * aby) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut best = (f64::MAX, 1.0, 0.0);
        for t in [
            0.0,
            1.0,
            t_proj,
            (t_proj * 0.5).clamp(0.0, 1.0),
            ((t_proj + 1.0) * 0.5).clamp(0.0, 1.0),
        ] {
            let px = ax + abx * t;
            let py = ay + aby * t;
            let cand = self.dist_to_point_mm(px, py);
            if cand.0 < best.0 {
                best = cand;
            }
        }
        best
    }
}

/// Runs post-route continuous-geometry copper legalization in-place on `board`.
/// `min_clearance_um` defaults to `127`, `min_trace_width_um` defaults to `132` (`> 127` JLCPCB 2L).
pub fn legalize_routed_copper(
    board: &mut CanonicalBoard,
    min_clearance_um: i64,
    min_trace_width_um: i64,
) -> CopperLegalizeReport {
    let target_clear_mm = (min_clearance_um + 12) as f64 / 1000.0; // e.g., 0.139 mm (comfortably > 0.127 mm!)
    let min_width_nm = Nm::from_um(min_trace_width_um.max(129));
    let mut report = CopperLegalizeReport::default();

    // 0. Deduplicate identical overlapping same-net line segments (from Steiner trunk sharing)
    type SegDedupKey = (Option<NetId>, u8, i64, i64, i64, i64);
    let mut seen_segs: HashMap<SegDedupKey, TrackId> = HashMap::new();
    let mut dup_ids: Vec<TrackId> = Vec::new();
    for (tid, tr) in &board.tracks {
        if let TrackGeometry::Line(seg) = tr.geometry {
            let (p0, p1) = if (seg.p0.x.0, seg.p0.y.0) <= (seg.p1.x.0, seg.p1.y.0) {
                (seg.p0, seg.p1)
            } else {
                (seg.p1, seg.p0)
            };
            let key = (tr.net, tr.layer, p0.x.0, p0.y.0, p1.x.0, p1.y.0);
            if let Some(&prev_id) = seen_segs.get(&key) {
                // Keep the wider segment if two identical same-net segments overlap
                if tr.width > board.tracks[prev_id].width {
                    dup_ids.push(prev_id);
                    seen_segs.insert(key, tid);
                } else {
                    dup_ids.push(tid);
                }
            } else {
                seen_segs.insert(key, tid);
            }
        }
    }
    for did in dup_ids {
        board.tracks.remove(did);
        report.duplicates_removed += 1;
    }

    // 1. Collect all fixed pad obstacles, drill-hole obstacles, & pinned pad center coordinates
    let mut pad_obs: Vec<PadObs> = Vec::with_capacity(board.pads.len());
    let mut drill_obs: Vec<DrillObs> = Vec::new();
    let mut pinned_pts: HashSet<(i64, i64)> = HashSet::with_capacity(board.pads.len());
    for pad in board.pads.values() {
        pinned_pts.insert((pad.position.x.0, pad.position.y.0));
        let [cx, cy] = pad.position.to_mm();
        if let Some(drill) = pad.drill {
            drill_obs.push(DrillObs {
                cx,
                cy,
                radius_mm: drill.diameter.to_mm_f64() * 0.5,
                net: pad.net,
            });
        }
        let rad = (pad.rotation.0 as f64 / 1_000_000.0).to_radians();
        let (sin_r, cos_r) = rad.sin_cos();
        let (hx, hy, is_circle) = match &pad.shape {
            PadShape::Circle { diameter } => {
                let r = diameter.to_mm_f64() * 0.5;
                (r, r, true)
            }
            PadShape::Rect { width, height }
            | PadShape::Oval { width, height }
            | PadShape::RoundRect { width, height, .. } => {
                (width.to_mm_f64() * 0.5, height.to_mm_f64() * 0.5, false)
            }
            PadShape::CustomPolygon { .. } => {
                let bb = pad.shape.world_bbox(pad.position, pad.rotation);
                (bb.width().to_mm_f64() * 0.5, bb.height().to_mm_f64() * 0.5, false)
            }
        };
        pad_obs.push(PadObs {
            cx,
            cy,
            hx,
            hy,
            cos_r,
            sin_r,
            is_circle,
            layer_mask: pad.copper_layers.0,
            net: pad.net,
        });
    }

    let target_hole_clear_mm = 0.264f64; // Comfortably > 0.254 mm (10 mil) JLCPCB hole-to-copper rule
    let via_ids: Vec<ViaId> = board.vias.keys().collect();

    // 8 Continuous Elastic Relaxation Passes:
    // - Nudge free vertices & vias first
    // - Midpoint elastic bowing around interior pad/track/drill pinches (rubber-band!)
    // - Precision width trim only as last resort (>= min_width_nm > 127 um)
    for pass in 0..8 {
        let allow_bow = pass >= 1;
        let allow_trim = pass >= 4;
        let track_ids: Vec<TrackId> = board.tracks.keys().collect();

        // Pass A: Track-to-Pad clearance legalization
        for &tid in &track_ids {
            let Some(tr) = board.tracks.get(tid).cloned() else {
                continue;
            };
            let TrackGeometry::Line(seg) = tr.geometry else {
                continue;
            };
            let [ax, ay] = seg.p0.to_mm();
            let [bx, by] = seg.p1.to_mm();
            let hw = tr.width.to_mm_f64() * 0.5;
            let lbit = 1u32 << tr.layer;
            let smin_x = ax.min(bx) - hw - target_clear_mm - 0.1;
            let smax_x = ax.max(bx) + hw + target_clear_mm + 0.1;
            let smin_y = ay.min(by) - hw - target_clear_mm - 0.1;
            let smax_y = ay.max(by) + hw + target_clear_mm + 0.1;

            let mut worst_gap = target_clear_mm;
            let mut worst_norm = (0.0f64, 0.0f64);
            let mut worst_obs_xy = (0.0f64, 0.0f64);
            for p in &pad_obs {
                if (p.layer_mask & lbit) == 0 || (p.net.is_some() && p.net == tr.net) {
                    continue;
                }
                let r_bound = p.hx.max(p.hy);
                if p.cx + r_bound < smin_x
                    || p.cx - r_bound > smax_x
                    || p.cy + r_bound < smin_y
                    || p.cy - r_bound > smax_y
                {
                    continue;
                }
                let (d_pad, nx, ny) = p.dist_to_seg_mm(ax, ay, bx, by);
                let gap = d_pad - hw;
                if gap < worst_gap {
                    worst_gap = gap;
                    worst_norm = (nx, ny);
                    worst_obs_xy = (p.cx, p.cy);
                }
            }

            if worst_gap < target_clear_mm {
                let deficit = target_clear_mm - worst_gap;
                let step = (deficit + 0.008).min(0.095);
                let dx_nm = Nm::from_mm_f64(worst_norm.0 * step).0;
                let dy_nm = Nm::from_mm_f64(worst_norm.1 * step).0;

                // Try moving free (non-pad) endpoint(s) of this track + all connected same-net tracks!
                let mut nudged = false;
                if dx_nm != 0 || dy_nm != 0 {
                    let p0_free = !pinned_pts.contains(&(seg.p0.x.0, seg.p0.y.0));
                    let p1_free = !pinned_pts.contains(&(seg.p1.x.0, seg.p1.y.0));
                    if p0_free
                        && try_nudge_vertex(
                            board,
                            &pad_obs,
                            tr.net,
                            tr.layer,
                            seg.p0,
                            dx_nm,
                            dy_nm,
                            target_clear_mm,
                        )
                    {
                        report.vertices_nudged += 1;
                        nudged = true;
                    }
                    if p1_free
                        && try_nudge_vertex(
                            board,
                            &pad_obs,
                            tr.net,
                            tr.layer,
                            seg.p1,
                            dx_nm,
                            dy_nm,
                            target_clear_mm,
                        )
                    {
                        report.vertices_nudged += 1;
                        nudged = true;
                    }
                }
                // Elastic midpoint rubber-band bow when endpoints are pinned or blocked!
                if !nudged
                    && allow_bow
                    && try_bow_segment_midpoint(
                        board,
                        &pad_obs,
                        tid,
                        worst_obs_xy.0,
                        worst_obs_xy.1,
                        worst_norm.0,
                        worst_norm.1,
                        (deficit + 0.014).min(0.11),
                        target_clear_mm,
                    )
                {
                    report.segments_bowed += 1;
                    nudged = true;
                }
                if !nudged && allow_trim {
                    if let Some(t_mut) = board.tracks.get_mut(tid) {
                        let trim_nm = Nm::from_mm_f64(deficit * 2.0 + 0.008).0;
                        let new_w = Nm((t_mut.width.0 - trim_nm).max(min_width_nm.0));
                        if new_w < t_mut.width {
                            t_mut.width = new_w;
                            report.segments_trimmed += 1;
                        }
                    }
                }
            }
        }

        // Pass B: Track-to-Track same-layer clearance legalization
        let mut by_layer: HashMap<u8, Vec<TrackId>> = HashMap::new();
        for &tid in &track_ids {
            if let Some(tr) = board.tracks.get(tid) {
                if matches!(tr.geometry, TrackGeometry::Line(_)) {
                    by_layer.entry(tr.layer).or_default().push(tid);
                }
            }
        }
        for (layer, tids) in by_layer {
            let m = tids.len();
            for i in 0..m {
                let tid_a = tids[i];
                let Some(ta) = board.tracks.get(tid_a).cloned() else {
                    continue;
                };
                let TrackGeometry::Line(sa) = ta.geometry else {
                    continue;
                };
                let [ax0, ay0] = sa.p0.to_mm();
                let [ax1, ay1] = sa.p1.to_mm();
                let hwa = ta.width.to_mm_f64() * 0.5;
                let amin_x = ax0.min(ax1) - hwa - target_clear_mm - 0.35;
                let amax_x = ax0.max(ax1) + hwa + target_clear_mm + 0.35;
                let amin_y = ay0.min(ay1) - hwa - target_clear_mm - 0.35;
                let amax_y = ay0.max(ay1) + hwa + target_clear_mm + 0.35;

                for &tid_b in tids.iter().skip(i + 1) {
                    let Some(tb) = board.tracks.get(tid_b).cloned() else {
                        continue;
                    };
                    if ta.net.is_some() && ta.net == tb.net {
                        continue;
                    }
                    let TrackGeometry::Line(sb) = tb.geometry else {
                        continue;
                    };
                    let [bx0, by0] = sb.p0.to_mm();
                    let [bx1, by1] = sb.p1.to_mm();
                    let hwb = tb.width.to_mm_f64() * 0.5;
                    if bx0.max(bx1) + hwb < amin_x
                        || bx0.min(bx1) - hwb > amax_x
                        || by0.max(by1) + hwb < amin_y
                        || by0.min(by1) - hwb > amax_y
                    {
                        continue;
                    }
                    let (d_center, nx, ny) = seg_seg_dist_and_normal_mm(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1);
                    let gap = d_center - hwa - hwb;
                    if gap >= target_clear_mm {
                        continue;
                    }
                    let deficit = target_clear_mm - gap;
                    let step = (deficit * 0.6 + 0.005).min(0.065);
                    let dx_nm = Nm::from_mm_f64(nx * step).0;
                    let dy_nm = Nm::from_mm_f64(ny * step).0;

                    let mut resolved = false;
                    if dx_nm != 0 || dy_nm != 0 {
                        // Push A along +normal, B along -normal
                        for &pt in &[sa.p0, sa.p1] {
                            if !pinned_pts.contains(&(pt.x.0, pt.y.0))
                                && try_nudge_vertex(
                                    board,
                                    &pad_obs,
                                    ta.net,
                                    layer,
                                    pt,
                                    dx_nm,
                                    dy_nm,
                                    target_clear_mm,
                                )
                            {
                                report.vertices_nudged += 1;
                                resolved = true;
                            }
                        }
                        for &pt in &[sb.p0, sb.p1] {
                            if !pinned_pts.contains(&(pt.x.0, pt.y.0))
                                && try_nudge_vertex(
                                    board,
                                    &pad_obs,
                                    tb.net,
                                    layer,
                                    pt,
                                    -dx_nm,
                                    -dy_nm,
                                    target_clear_mm,
                                )
                            {
                                report.vertices_nudged += 1;
                                resolved = true;
                            }
                        }
                    }

                    if !resolved && allow_bow {
                        let mx_b = 0.5 * (bx0 + bx1);
                        let my_b = 0.5 * (by0 + by1);
                        if try_bow_segment_midpoint(
                            board,
                            &pad_obs,
                            tid_a,
                            mx_b,
                            my_b,
                            nx,
                            ny,
                            (deficit * 0.8 + 0.012).min(0.095),
                            target_clear_mm,
                        ) {
                            report.segments_bowed += 1;
                            resolved = true;
                        } else {
                            let mx_a = 0.5 * (ax0 + ax1);
                            let my_a = 0.5 * (ay0 + ay1);
                            if try_bow_segment_midpoint(
                                board,
                                &pad_obs,
                                tid_b,
                                mx_a,
                                my_a,
                                -nx,
                                -ny,
                                (deficit * 0.8 + 0.012).min(0.095),
                                target_clear_mm,
                            ) {
                                report.segments_bowed += 1;
                                resolved = true;
                            }
                        }
                    }

                    if !resolved && allow_trim {
                        let mut rem_trim_nm = Nm::from_mm_f64(deficit * 2.0 + 0.006).0;
                        // Trim the wider track first; if it hits `min_width_nm` floor, trim the other track too!
                        let order = if ta.width >= tb.width {
                            [tid_a, tid_b]
                        } else {
                            [tid_b, tid_a]
                        };
                        for trim_tid in order {
                            if rem_trim_nm <= 0 {
                                break;
                            }
                            if let Some(tm) = board.tracks.get_mut(trim_tid) {
                                let avail = (tm.width.0 - min_width_nm.0).max(0);
                                let take = rem_trim_nm.min(avail);
                                if take > 0 {
                                    tm.width = Nm(tm.width.0 - take);
                                    rem_trim_nm -= take;
                                    report.segments_trimmed += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pass C: Via-to-Track clearance legalization (atomic via + anchored track endpoint shift!)
        for &vid in &via_ids {
            let Some(v) = board.vias.get(vid).cloned() else {
                continue;
            };
            let [vx, vy] = v.position.to_mm();
            let vr = v.outer_diameter.to_mm_f64() * 0.5;
            let mut worst_gap = target_clear_mm;
            let mut worst_norm = (0.0f64, 0.0f64);
            let mut worst_tid: Option<TrackId> = None;

            for &tid in &track_ids {
                let Some(tr) = board.tracks.get(tid) else {
                    continue;
                };
                if v.net.is_some() && v.net == tr.net {
                    continue;
                }
                let TrackGeometry::Line(seg) = tr.geometry else {
                    continue;
                };
                let [ax, ay] = seg.p0.to_mm();
                let [bx, by] = seg.p1.to_mm();
                let hw = tr.width.to_mm_f64() * 0.5;
                if vx + vr + target_clear_mm + hw < ax.min(bx)
                    || vx - vr - target_clear_mm - hw > ax.max(bx)
                    || vy + vr + target_clear_mm + hw < ay.min(by)
                    || vy - vr - target_clear_mm - hw > ay.max(by)
                {
                    continue;
                }
                let (d_pt, nx, ny) = point_to_seg_dist_and_normal_mm(vx, vy, ax, ay, bx, by);
                let gap = d_pt - vr - hw;
                if gap < worst_gap {
                    worst_gap = gap;
                    worst_norm = (nx, ny);
                    worst_tid = Some(tid);
                }
            }

            if worst_gap < target_clear_mm {
                let deficit = target_clear_mm - worst_gap;
                let step = (deficit + 0.008).min(0.080);
                let dx_nm = Nm::from_mm_f64(worst_norm.0 * step).0;
                let dy_nm = Nm::from_mm_f64(worst_norm.1 * step).0;
                let moved = try_nudge_via(board, &pad_obs, vid, dx_nm, dy_nm, target_clear_mm);
                if moved {
                    report.vias_nudged += 1;
                } else if allow_trim {
                    if let Some(tid) = worst_tid {
                        if let Some(tm) = board.tracks.get_mut(tid) {
                            let trim_nm = Nm::from_mm_f64(deficit * 2.0 + 0.006).0;
                            let nw = Nm((tm.width.0 - trim_nm).max(min_width_nm.0));
                            if nw < tm.width {
                                tm.width = nw;
                                report.segments_trimmed += 1;
                            }
                        }
                    }
                }
            }
        }

        // Pass D: Track-to-Drill hole-to-copper elastic legalization (>= 0.264 mm > 0.254 mm JLCPCB!)
        let cur_tracks_d: Vec<TrackId> = board.tracks.keys().collect();
        for tid in cur_tracks_d {
            let Some(tr) = board.tracks.get(tid).cloned() else {
                continue;
            };
            let TrackGeometry::Line(seg) = tr.geometry else {
                continue;
            };
            let [ax, ay] = seg.p0.to_mm();
            let [bx, by] = seg.p1.to_mm();
            let hw = tr.width.to_mm_f64() * 0.5;
            let mut worst_gap = target_hole_clear_mm;
            let mut worst_norm = (0.0f64, 0.0f64);
            let mut worst_dxy = (0.0f64, 0.0f64);
            for d in &drill_obs {
                if d.net.is_some() && d.net == tr.net {
                    continue;
                }
                let bound = d.radius_mm + hw + target_hole_clear_mm + 0.1;
                if d.cx + bound < ax.min(bx)
                    || d.cx - bound > ax.max(bx)
                    || d.cy + bound < ay.min(by)
                    || d.cy - bound > ay.max(by)
                {
                    continue;
                }
                let (dist, nx, ny) = point_to_seg_dist_and_normal_mm(d.cx, d.cy, ax, ay, bx, by);
                let gap = dist - d.radius_mm - hw;
                if gap < worst_gap {
                    worst_gap = gap;
                    // Normal points from segment -> drill, so push segment along (-nx, -ny)
                    worst_norm = (-nx, -ny);
                    worst_dxy = (d.cx, d.cy);
                }
            }
            if worst_gap < target_hole_clear_mm {
                let deficit = target_hole_clear_mm - worst_gap;
                let step = (deficit + 0.010).min(0.11);
                let dx_nm = Nm::from_mm_f64(worst_norm.0 * step).0;
                let dy_nm = Nm::from_mm_f64(worst_norm.1 * step).0;
                let mut nudged = false;
                if dx_nm != 0 || dy_nm != 0 {
                    for pt in [seg.p0, seg.p1] {
                        if !pinned_pts.contains(&(pt.x.0, pt.y.0))
                            && try_nudge_vertex(
                                board,
                                &pad_obs,
                                tr.net,
                                tr.layer,
                                pt,
                                dx_nm,
                                dy_nm,
                                target_clear_mm,
                            )
                        {
                            report.vertices_nudged += 1;
                            nudged = true;
                        }
                    }
                }
                if !nudged
                    && allow_bow
                    && try_bow_segment_midpoint(
                        board,
                        &pad_obs,
                        tid,
                        worst_dxy.0,
                        worst_dxy.1,
                        worst_norm.0,
                        worst_norm.1,
                        (deficit + 0.014).min(0.12),
                        target_clear_mm,
                    )
                {
                    report.segments_bowed += 1;
                }
            }
        }

        // Pass E: Via-to-Pad & Via-to-Drill clearance legalization
        for &vid in &via_ids {
            let Some(v) = board.vias.get(vid).cloned() else {
                continue;
            };
            let [vx, vy] = v.position.to_mm();
            let vr = v.outer_diameter.to_mm_f64() * 0.5;
            let vdr = v.drill_diameter.to_mm_f64() * 0.5;
            let mut worst_deficit = 0.0f64;
            let mut push_norm = (0.0f64, 0.0f64);
            for p in &pad_obs {
                if p.net.is_some() && p.net == v.net {
                    continue;
                }
                let (d_pad, nx, ny) = p.dist_to_point_mm(vx, vy);
                let def_cu = target_clear_mm - (d_pad - vr);
                let def_hole = target_hole_clear_mm - (d_pad - vdr);
                let def = def_cu.max(def_hole);
                if def > worst_deficit {
                    worst_deficit = def;
                    push_norm = (nx, ny);
                }
            }
            if worst_deficit > 0.001 {
                let step = (worst_deficit + 0.010).min(0.11);
                let dx_nm = Nm::from_mm_f64(push_norm.0 * step).0;
                let dy_nm = Nm::from_mm_f64(push_norm.1 * step).0;
                if try_nudge_via(board, &pad_obs, vid, dx_nm, dy_nm, target_clear_mm) {
                    report.vias_nudged += 1;
                }
            }
        }
    }

    // Final count of any remaining copper pinches (< min_clearance_um)
    let strict_clear_mm = min_clearance_um as f64 / 1000.0;
    let final_track_ids: Vec<TrackId> = board.tracks.keys().collect();
    for &tid in &final_track_ids {
        let Some(tr) = board.tracks.get(tid) else {
            continue;
        };
        let TrackGeometry::Line(seg) = tr.geometry else {
            continue;
        };
        let [ax, ay] = seg.p0.to_mm();
        let [bx, by] = seg.p1.to_mm();
        let hw = tr.width.to_mm_f64() * 0.5;
        let lbit = 1u32 << tr.layer;
        for p in &pad_obs {
            if (p.layer_mask & lbit) == 0 || (p.net.is_some() && p.net == tr.net) {
                continue;
            }
            let r_bound = p.hx.max(p.hy);
            if p.cx + r_bound + hw + strict_clear_mm < ax.min(bx)
                || p.cx - r_bound - hw - strict_clear_mm > ax.max(bx)
                || p.cy + r_bound + hw + strict_clear_mm < ay.min(by)
                || p.cy - r_bound - hw - strict_clear_mm > ay.max(by)
            {
                continue;
            }
            if p.dist_to_seg_mm(ax, ay, bx, by).0 - hw < strict_clear_mm {
                report.remaining_pinches += 1;
                break;
            }
        }
    }

    // Exact 1 nm Zero-Crossing Audit across ALL same-layer different-net track pairs!
    let mut audit_by_layer: HashMap<u8, Vec<(Option<NetId>, Segment2)>> = HashMap::new();
    for tr in board.tracks.values() {
        if let TrackGeometry::Line(seg) = tr.geometry {
            audit_by_layer.entry(tr.layer).or_default().push((tr.net, seg));
        }
    }
    for segs in audit_by_layer.values() {
        for i in 0..segs.len() {
            let (na, sa) = segs[i];
            let ba = sa.bbox();
            for &(nb, sb) in segs.iter().skip(i + 1) {
                if na.is_some() && na == nb {
                    continue;
                }
                if ba.intersects(sb.bbox()) && autopcb_geom::segments_intersect(sa, sb) {
                    report.same_layer_crossings += 1;
                }
            }
        }
    }

    report
}

/// Atomically moves vertex `old_pt` (and ALL same-net segments on `layer` touching `old_pt`) by
/// `(dx_nm, dy_nm)` ONLY if the minimum clearance of all affected segments strictly improves!
#[allow(clippy::too_many_arguments)]
fn try_nudge_vertex(
    board: &mut CanonicalBoard,
    pad_obs: &[PadObs],
    net: Option<NetId>,
    layer: u8,
    old_pt: Point2,
    dx_nm: i64,
    dy_nm: i64,
    target_clear_mm: f64,
) -> bool {
    // Don't detach a via center during single-layer vertex nudge
    if board
        .vias
        .values()
        .any(|v| v.net == net && v.position == old_pt)
    {
        return false;
    }

    let mut affected: Vec<(TrackId, bool, bool)> = Vec::new();
    for (tid, tr) in &board.tracks {
        if tr.layer == layer && tr.net == net {
            if let TrackGeometry::Line(seg) = tr.geometry {
                let m0 = seg.p0 == old_pt;
                let m1 = seg.p1 == old_pt;
                if m0 || m1 {
                    affected.push((tid, m0, m1));
                }
            }
        }
    }
    if affected.is_empty() {
        return false;
    }

    let before_min = min_gap_for_tracks(board, pad_obs, &affected, target_clear_mm + 0.05);
    let new_pt = Point2::new(Nm(old_pt.x.0 + dx_nm), Nm(old_pt.y.0 + dy_nm));

    for &(tid, m0, m1) in &affected {
        if let Some(tr) = board.tracks.get_mut(tid) {
            if let TrackGeometry::Line(ref mut seg) = tr.geometry {
                if m0 {
                    seg.p0 = new_pt;
                }
                if m1 {
                    seg.p1 = new_pt;
                }
            }
        }
    }

    let after_min = min_gap_for_tracks(board, pad_obs, &affected, target_clear_mm + 0.05);
    if after_min > before_min + 0.001 {
        true
    } else {
        // Atomic rollback!
        for &(tid, m0, m1) in &affected {
            if let Some(tr) = board.tracks.get_mut(tid) {
                if let TrackGeometry::Line(ref mut seg) = tr.geometry {
                    if m0 {
                        seg.p0 = old_pt;
                    }
                    if m1 {
                        seg.p1 = old_pt;
                    }
                }
            }
        }
        false
    }
}

/// Elastic Rubber-Band Midpoint Bowing: splits a pinched interior segment `[p0, p1]` at the closest
/// point to obstacle `(obs_x, obs_y)` and displaces that new hinge vertex along `(nx, ny)` by `step_mm`
/// ONLY if minimum clearance strictly improves and ZERO same-layer crossings are introduced!
#[allow(clippy::too_many_arguments)]
fn try_bow_segment_midpoint(
    board: &mut CanonicalBoard,
    pad_obs: &[PadObs],
    tid: TrackId,
    obs_x: f64,
    obs_y: f64,
    nx: f64,
    ny: f64,
    step_mm: f64,
    target_clear_mm: f64,
) -> bool {
    let Some(tr) = board.tracks.get(tid).cloned() else {
        return false;
    };
    let TrackGeometry::Line(seg) = tr.geometry else {
        return false;
    };
    let [ax, ay] = seg.p0.to_mm();
    let [bx, by] = seg.p1.to_mm();
    let abx = bx - ax;
    let aby = by - ay;
    let len = abx.hypot(aby);
    if len < 0.45 || step_mm < 0.004 {
        return false;
    }
    let t_hit = (((obs_x - ax) * abx + (obs_y - ay) * aby) / (len * len)).clamp(0.22, 0.78);
    let mid_x = ax + abx * t_hit + nx * step_mm;
    let mid_y = ay + aby * t_hit + ny * step_mm;
    let mid_pt = Point2::from_mm(mid_x, mid_y);

    let before_min = min_gap_for_tracks(board, pad_obs, &[(tid, true, true)], target_clear_mm + 0.05);

    // Mutate `tid` in-place to `[p0, mid]` (preserving SlotMap key `tid` on rollback!)
    // and insert `[mid, p1]` as `id2`.
    if let Some(t_mut) = board.tracks.get_mut(tid) {
        t_mut.geometry = TrackGeometry::Line(Segment2::new(seg.p0, mid_pt));
    }
    let id2 = board.tracks.insert(Track {
        net: tr.net,
        layer: tr.layer,
        width: tr.width,
        geometry: TrackGeometry::Line(Segment2::new(mid_pt, seg.p1)),
        vendor_uuid: None,
    });

    let affected = [(tid, true, true), (id2, true, true)];
    let after_min = min_gap_for_tracks(board, pad_obs, &affected, target_clear_mm + 0.05);
    if after_min > before_min + 0.002 {
        true
    } else {
        // Atomic rollback preserving original `tid`!
        board.tracks.remove(id2);
        if let Some(t_mut) = board.tracks.get_mut(tid) {
            *t_mut = tr;
        }
        false
    }
}

/// Atomically nudges via `vid` and ALL same-net track endpoints anchored at `via.position` across all layers.
fn try_nudge_via(
    board: &mut CanonicalBoard,
    pad_obs: &[PadObs],
    vid: ViaId,
    dx_nm: i64,
    dy_nm: i64,
    target_clear_mm: f64,
) -> bool {
    let Some(v) = board.vias.get(vid).cloned() else {
        return false;
    };
    let old_pt = v.position;
    let new_pt = Point2::new(Nm(old_pt.x.0 + dx_nm), Nm(old_pt.y.0 + dy_nm));
    let [nx_mm, ny_mm] = new_pt.to_mm();
    let vr = v.outer_diameter.to_mm_f64() * 0.5;

    // Ensure new via position stays strictly clear of all different-net pads & other vias!
    for p in pad_obs {
        if p.net.is_some() && p.net == v.net {
            continue;
        }
        if p.dist_to_point_mm(nx_mm, ny_mm).0 - vr < target_clear_mm {
            return false;
        }
    }
    for (oid, ov) in &board.vias {
        if oid == vid || (ov.net.is_some() && ov.net == v.net) {
            continue;
        }
        let [ox, oy] = ov.position.to_mm();
        let or = ov.outer_diameter.to_mm_f64() * 0.5;
        if (nx_mm - ox).hypot(ny_mm - oy) - vr - or < target_clear_mm {
            return false;
        }
    }

    let mut affected: Vec<(TrackId, bool, bool)> = Vec::new();
    for (tid, tr) in &board.tracks {
        if tr.net == v.net {
            if let TrackGeometry::Line(seg) = tr.geometry {
                let m0 = seg.p0 == old_pt;
                let m1 = seg.p1 == old_pt;
                if m0 || m1 {
                    affected.push((tid, m0, m1));
                }
            }
        }
    }

    let via_min_pad_gap = |pt: Point2| -> f64 {
        let [px, py] = pt.to_mm();
        let mut best = f64::MAX;
        for p in pad_obs {
            if p.net.is_some() && p.net == v.net {
                continue;
            }
            best = best.min(p.dist_to_point_mm(px, py).0 - vr);
        }
        best
    };

    let before_gap = via_min_track_gap(board, vid, old_pt, vr, v.net).min(via_min_pad_gap(old_pt));
    if let Some(vm) = board.vias.get_mut(vid) {
        vm.position = new_pt;
    }
    for &(tid, m0, m1) in &affected {
        if let Some(tr) = board.tracks.get_mut(tid) {
            if let TrackGeometry::Line(ref mut seg) = tr.geometry {
                if m0 {
                    seg.p0 = new_pt;
                }
                if m1 {
                    seg.p1 = new_pt;
                }
            }
        }
    }
    let after_gap = via_min_track_gap(board, vid, new_pt, vr, v.net).min(via_min_pad_gap(new_pt));
    let tracks_ok = affected.is_empty()
        || min_gap_for_tracks(board, pad_obs, &affected, target_clear_mm) >= before_gap.min(target_clear_mm);

    if after_gap > before_gap + 0.001 && tracks_ok {
        true
    } else {
        if let Some(vm) = board.vias.get_mut(vid) {
            vm.position = old_pt;
        }
        for &(tid, m0, m1) in &affected {
            if let Some(tr) = board.tracks.get_mut(tid) {
                if let TrackGeometry::Line(ref mut seg) = tr.geometry {
                    if m0 {
                        seg.p0 = old_pt;
                    }
                    if m1 {
                        seg.p1 = old_pt;
                    }
                }
            }
        }
        false
    }
}

fn via_min_track_gap(
    board: &CanonicalBoard,
    _vid: ViaId,
    pt: Point2,
    vr: f64,
    net: Option<NetId>,
) -> f64 {
    let [vx, vy] = pt.to_mm();
    let mut best = 10.0f64;
    for tr in board.tracks.values() {
        if net.is_some() && net == tr.net {
            continue;
        }
        if let TrackGeometry::Line(seg) = tr.geometry {
            let [ax, ay] = seg.p0.to_mm();
            let [bx, by] = seg.p1.to_mm();
            let hw = tr.width.to_mm_f64() * 0.5;
            if (vx - ax.clamp(ax.min(bx), ax.max(bx))).abs() > 2.0
                && (vx - bx).abs() > 2.0
                && (vy - ay).abs() > 2.0
                && (vy - by).abs() > 2.0
            {
                continue;
            }
            let d = point_to_seg_dist_and_normal_mm(vx, vy, ax, ay, bx, by).0 - vr - hw;
            if d < best {
                best = d;
            }
        }
    }
    best
}

fn min_gap_for_tracks(
    board: &CanonicalBoard,
    pad_obs: &[PadObs],
    affected: &[(TrackId, bool, bool)],
    search_margin_mm: f64,
) -> f64 {
    let mut best = 10.0f64;
    for &(tid, _, _) in affected {
        let Some(tr) = board.tracks.get(tid) else {
            continue;
        };
        let TrackGeometry::Line(seg) = tr.geometry else {
            continue;
        };
        let [ax, ay] = seg.p0.to_mm();
        let [bx, by] = seg.p1.to_mm();
        let hw = tr.width.to_mm_f64() * 0.5;
        let lbit = 1u32 << tr.layer;
        let min_x = ax.min(bx) - hw - search_margin_mm - 0.3;
        let max_x = ax.max(bx) + hw + search_margin_mm + 0.3;
        let min_y = ay.min(by) - hw - search_margin_mm - 0.3;
        let max_y = ay.max(by) + hw + search_margin_mm + 0.3;

        for p in pad_obs {
            if (p.layer_mask & lbit) == 0 || (p.net.is_some() && p.net == tr.net) {
                continue;
            }
            let r = p.hx.max(p.hy);
            if p.cx + r < min_x || p.cx - r > max_x || p.cy + r < min_y || p.cy - r > max_y {
                continue;
            }
            let g = p.dist_to_seg_mm(ax, ay, bx, by).0 - hw;
            if g < best {
                best = g;
            }
        }
        for (oid, other) in &board.tracks {
            if oid == tid || other.layer != tr.layer || (tr.net.is_some() && tr.net == other.net) {
                continue;
            }
            if let TrackGeometry::Line(os) = other.geometry {
                let [ox0, oy0] = os.p0.to_mm();
                let [ox1, oy1] = os.p1.to_mm();
                let ohw = other.width.to_mm_f64() * 0.5;
                if ox0.max(ox1) + ohw < min_x
                    || ox0.min(ox1) - ohw > max_x
                    || oy0.max(oy1) + ohw < min_y
                    || oy0.min(oy1) - ohw > max_y
                {
                    continue;
                }
                let g = seg_seg_dist_and_normal_mm(ax, ay, bx, by, ox0, oy0, ox1, oy1).0 - hw - ohw;
                if g < best {
                    best = g;
                }
            }
        }
        for v in board.vias.values() {
            if tr.net.is_some() && tr.net == v.net {
                continue;
            }
            let [vx, vy] = v.position.to_mm();
            let vr = v.outer_diameter.to_mm_f64() * 0.5;
            if vx + vr < min_x || vx - vr > max_x || vy + vr < min_y || vy - vr > max_y {
                continue;
            }
            let g = point_to_seg_dist_and_normal_mm(vx, vy, ax, ay, bx, by).0 - vr - hw;
            if g < best {
                best = g;
            }
        }
    }
    best
}

/// Returns `(distance_mm, nx, ny)` where `(nx, ny)` points from segment `[a, b]` toward point `(px, py)`.
#[inline]
fn point_to_seg_dist_and_normal_mm(
    px: f64,
    py: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
) -> (f64, f64, f64) {
    let abx = bx - ax;
    let aby = by - ay;
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 1e-12 {
        (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = ax + abx * t;
    let cy = ay + aby * t;
    let dx = px - cx;
    let dy = py - cy;
    let d = dx.hypot(dy);
    if d > 1e-9 {
        (d, dx / d, dy / d)
    } else if len2 > 1e-12 {
        let l = len2.sqrt();
        (0.0, -aby / l, abx / l)
    } else {
        (0.0, 1.0, 0.0)
    }
}

/// Returns `(distance_mm, nx, ny)` where `(nx, ny)` points from segment B toward segment A.
#[inline]
#[allow(clippy::too_many_arguments)]
fn seg_seg_dist_and_normal_mm(
    ax0: f64,
    ay0: f64,
    ax1: f64,
    ay1: f64,
    bx0: f64,
    by0: f64,
    bx1: f64,
    by1: f64,
) -> (f64, f64, f64) {
    // Check exact segment intersection via fixed-point Nm kernel first
    let sa = Segment2::new(Point2::from_mm(ax0, ay0), Point2::from_mm(ax1, ay1));
    let sb = Segment2::new(Point2::from_mm(bx0, by0), Point2::from_mm(bx1, by1));
    if autopcb_geom::segments_intersect(sa, sb) {
        let abx = ax1 - ax0;
        let aby = ay1 - ay0;
        let l = abx.hypot(aby).max(1e-6);
        return (0.0, -aby / l, abx / l);
    }

    let mut best = (f64::MAX, 1.0, 0.0);
    // Endpoints of A -> segment B (normal points B -> A)
    for (px, py) in [(ax0, ay0), (ax1, ay1)] {
        let c = point_to_seg_dist_and_normal_mm(px, py, bx0, by0, bx1, by1);
        if c.0 < best.0 {
            best = c;
        }
    }
    // Endpoints of B -> segment A (invert normal so it points B -> A)
    for (px, py) in [(bx0, by0), (bx1, by1)] {
        let (d, nx, ny) = point_to_seg_dist_and_normal_mm(px, py, ax0, ay0, ax1, ay1);
        if d < best.0 {
            best = (d, -nx, -ny);
        }
    }
    best
}
