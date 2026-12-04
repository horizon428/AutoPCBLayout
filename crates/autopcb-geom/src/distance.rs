use crate::primitives::{Point2, PolygonWithHoles, Segment2};
use crate::units::Nm;

/// Exact integer square root `floor(sqrt(n))` for `u128`, independent of Rust MSRV.
#[inline]
pub fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Exact 2D orientation cross product `(b - a) x (c - a)` in `i128`.
/// Positive = CCW, Negative = CW, Zero = collinear.
#[inline]
pub fn orient2d(a: Point2, b: Point2, c: Point2) -> i128 {
    let abx = b.x.0 as i128 - a.x.0 as i128;
    let aby = b.y.0 as i128 - a.y.0 as i128;
    let acx = c.x.0 as i128 - a.x.0 as i128;
    let acy = c.y.0 as i128 - a.y.0 as i128;
    abx * acy - aby * acx
}

/// Exact squared Euclidean distance between two points in `nm^2`.
#[inline]
pub fn dist_sq_point_point(a: Point2, b: Point2) -> u128 {
    let dx = (b.x.0 as i128 - a.x.0 as i128).unsigned_abs();
    let dy = (b.y.0 as i128 - a.y.0 as i128).unsigned_abs();
    dx * dx + dy * dy
}

/// Exact squared Euclidean distance from point `p` to closed segment `[a, b]` in `nm^2`.
///
/// Uses exact `i128` arithmetic for all boards up to ~1.8m x 1.8m and safely falls back
/// to `f64` for astronomical coordinates to prevent overflow.
pub fn dist_sq_point_segment(p: Point2, seg: Segment2) -> u128 {
    let abx = seg.p1.x.0 as i128 - seg.p0.x.0 as i128;
    let aby = seg.p1.y.0 as i128 - seg.p0.y.0 as i128;
    let apx = p.x.0 as i128 - seg.p0.x.0 as i128;
    let apy = p.y.0 as i128 - seg.p0.y.0 as i128;

    let ab_len_sq = abx * abx + aby * aby;
    if ab_len_sq == 0 {
        return dist_sq_point_point(p, seg.p0);
    }

    let dot = apx * abx + apy * aby;
    if dot <= 0 {
        return dist_sq_point_point(p, seg.p0);
    }
    if dot >= ab_len_sq {
        return dist_sq_point_point(p, seg.p1);
    }

    // Distance^2 = (ab x ap)^2 / |ab|^2.
    let cross = (abx * apy - aby * apx).unsigned_abs();
    let denom = ab_len_sq as u128;
    if let Some(cross_sq) = cross.checked_mul(cross) {
        cross_sq / denom
    } else {
        // Safe fallback for coordinates exceeding ~1.8 meters.
        let cf = cross as f64;
        let df = denom as f64;
        ((cf * cf) / df).round() as u128
    }
}

/// Returns `true` if point `p` lies on closed segment `seg`.
#[inline]
pub fn point_on_segment(p: Point2, seg: Segment2) -> bool {
    if orient2d(seg.p0, seg.p1, p) != 0 {
        return false;
    }
    let min_x = seg.p0.x.min(seg.p1.x);
    let max_x = seg.p0.x.max(seg.p1.x);
    let min_y = seg.p0.y.min(seg.p1.y);
    let max_y = seg.p0.y.max(seg.p1.y);
    p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y
}

/// Exact closed-segment intersection test (proper crossings, touching endpoints, and collinear overlap).
pub fn segments_intersect(a: Segment2, b: Segment2) -> bool {
    if !a.bbox().intersects(b.bbox()) {
        return false;
    }
    let o1 = orient2d(a.p0, a.p1, b.p0);
    let o2 = orient2d(a.p0, a.p1, b.p1);
    let o3 = orient2d(b.p0, b.p1, a.p0);
    let o4 = orient2d(b.p0, b.p1, a.p1);

    if (o1 > 0 && o2 < 0 || o1 < 0 && o2 > 0) && (o3 > 0 && o4 < 0 || o3 < 0 && o4 > 0) {
        return true;
    }
    (o1 == 0 && point_on_segment(b.p0, a))
        || (o2 == 0 && point_on_segment(b.p1, a))
        || (o3 == 0 && point_on_segment(a.p0, b))
        || (o4 == 0 && point_on_segment(a.p1, b))
}

/// Exact squared Euclidean distance between two closed segments in `nm^2`.
pub fn dist_sq_segment_segment(a: Segment2, b: Segment2) -> u128 {
    if segments_intersect(a, b) {
        return 0;
    }
    let d1 = dist_sq_point_segment(a.p0, b);
    let d2 = dist_sq_point_segment(a.p1, b);
    let d3 = dist_sq_point_segment(b.p0, a);
    let d4 = dist_sq_point_segment(b.p1, a);
    d1.min(d2).min(d3).min(d4)
}

/// Euclidean distance (floored to exact `Nm`) between two segments.
#[inline]
pub fn dist_segment_segment(a: Segment2, b: Segment2) -> Nm {
    Nm(isqrt_u128(dist_sq_segment_segment(a, b)) as i64)
}

/// Copper-edge clearance between two rounded-end tracks (capsules).
/// Negative value indicates overlap depth; `0` means edges touch.
#[inline]
pub fn capsule_clearance(a: Segment2, half_w_a: Nm, b: Segment2, half_w_b: Nm) -> Nm {
    let center_dist = dist_segment_segment(a, b);
    center_dist - half_w_a - half_w_b
}

/// Twice the signed area of a simple polygon ring (positive = CCW, negative = CW).
pub fn signed_area_2x(ring: &[Point2]) -> i128 {
    if ring.len() < 3 {
        return 0;
    }
    let mut sum: i128 = 0;
    for i in 0..ring.len() {
        let p0 = ring[i];
        let p1 = ring[(i + 1) % ring.len()];
        sum += (p0.x.0 as i128) * (p1.y.0 as i128) - (p1.x.0 as i128) * (p0.y.0 as i128);
    }
    sum
}

/// Ensures a polygon ring has counter-clockwise (CCW) winding.
pub fn ensure_ccw(ring: &mut [Point2]) {
    if signed_area_2x(ring) < 0 {
        ring.reverse();
    }
}

/// Ensures a polygon ring has clockwise (CW) winding (for holes).
pub fn ensure_cw(ring: &mut [Point2]) {
    if signed_area_2x(ring) > 0 {
        ring.reverse();
    }
}

/// Exact integer winding-number point-in-polygon test.
/// Returns `true` if `p` is strictly inside OR lies on the boundary of `ring`.
pub fn point_in_ring(p: Point2, ring: &[Point2]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let mut winding: i32 = 0;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        if point_on_segment(p, Segment2::new(a, b)) {
            return true;
        }
        if a.y <= p.y {
            if b.y > p.y && orient2d(a, b, p) > 0 {
                winding += 1;
            }
        } else if b.y <= p.y && orient2d(a, b, p) < 0 {
            winding -= 1;
        }
    }
    winding != 0
}

/// Exact point-in-polygon test accounting for interior holes.
/// Points strictly inside a hole return `false`; points on outer/hole boundary return `true`.
pub fn point_in_polygon_with_holes(p: Point2, poly: &PolygonWithHoles) -> bool {
    if !point_in_ring(p, &poly.outer) {
        return false;
    }
    for hole in &poly.holes {
        if point_in_ring(p, hole) {
            // Check whether point is strictly inside the hole (not on its boundary).
            let on_boundary = (0..hole.len()).any(|i| {
                let a = hole[i];
                let b = hole[(i + 1) % hole.len()];
                point_on_segment(p, Segment2::new(a, b))
            });
            if !on_boundary {
                return false;
            }
        }
    }
    true
}

/// Minimum squared distance from point `p` to the boundary edges of a polygon ring.
pub fn dist_sq_point_ring_boundary(p: Point2, ring: &[Point2]) -> Option<u128> {
    if ring.len() < 2 {
        return None;
    }
    let mut best = u128::MAX;
    for i in 0..ring.len() {
        let seg = Segment2::new(ring[i], ring[(i + 1) % ring.len()]);
        let d = dist_sq_point_segment(p, seg);
        if d < best {
            best = d;
        }
    }
    Some(best)
}
