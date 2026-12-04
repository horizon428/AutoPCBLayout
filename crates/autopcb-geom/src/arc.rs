use crate::error::GeomError;
use crate::primitives::{Arc2, BBox2, Point2};
use crate::units::{MicroDeg, Nm};
use core::f64::consts::PI;

/// Reconstructs an exact `Arc2` from three points `(start, mid, end)` as stored in KiCad 8/9.
pub fn arc_from_three_points(
    start: Point2,
    mid: Point2,
    end: Point2,
) -> Result<Arc2, GeomError> {
    // Shift origin to `start` for maximum f64 precision.
    let bx = (mid.x.0 - start.x.0) as f64;
    let by = (mid.y.0 - start.y.0) as f64;
    let cx = (end.x.0 - start.x.0) as f64;
    let cy = (end.y.0 - start.y.0) as f64;

    let d = 2.0 * (bx * cy - by * cx);
    if d.abs() < 1e-6 {
        return Err(GeomError::CollinearArcPoints);
    }

    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (cy * b2 - by * c2) / d;
    let uy = (bx * c2 - cx * b2) / d;

    let radius = (ux * ux + uy * uy).sqrt();
    if radius < 1.0 {
        return Err(GeomError::CollinearArcPoints);
    }

    let center = Point2::new(
        Nm(start.x.0 + ux.round() as i64),
        Nm(start.y.0 + uy.round() as i64),
    );

    let a_start = (-uy).atan2(-ux);
    let a_mid = (by - uy).atan2(bx - ux);
    let a_end = (cy - uy).atan2(cx - ux);

    // Determine CCW sweeps from start -> mid and start -> end in [0, 2*PI).
    let ccw_mid = (a_mid - a_start).rem_euclid(2.0 * PI);
    let ccw_end = (a_end - a_start).rem_euclid(2.0 * PI);

    let sweep_rad = if ccw_mid <= ccw_end {
        ccw_end
    } else {
        ccw_end - 2.0 * PI
    };

    Ok(Arc2 {
        center,
        radius: Nm(radius.round() as i64),
        start_angle: MicroDeg::from_rad_f64(a_start).normalized(),
        sweep_angle: MicroDeg::from_rad_f64(sweep_rad),
    })
}

/// Discretizes an `Arc2` into a polyline whose maximum chord error does not exceed `max_chord_err`.
///
/// Default recommended tolerance for PCB tracks/outlines is `Nm::from_um(5)` (5 um).
pub fn arc_to_polyline(arc: Arc2, max_chord_err: Nm) -> Result<Vec<Point2>, GeomError> {
    if arc.radius.0 <= 0 {
        return Err(GeomError::InvalidPositiveLength(arc.radius.0));
    }
    if max_chord_err.0 <= 0 {
        return Err(GeomError::InvalidPositiveLength(max_chord_err.0));
    }

    let r = arc.radius.0 as f64;
    let err = (max_chord_err.0 as f64).min(r * 0.5);
    let sweep_rad = arc.sweep_angle.to_rad_f64();
    let abs_sweep = sweep_rad.abs();

    // sagitta = r * (1 - cos(theta/2)) <= err  =>  theta <= 2 * acos(1 - err/r)
    let max_step = 2.0 * (1.0 - err / r).clamp(-1.0, 1.0).acos();
    let num_segments = if max_step <= 1e-9 || abs_sweep <= 1e-12 {
        1usize
    } else {
        (abs_sweep / max_step).ceil().max(1.0) as usize
    };
    let num_segments = num_segments.min(4096);

    let start_rad = arc.start_angle.to_rad_f64();
    let mut pts = Vec::with_capacity(num_segments + 1);
    for i in 0..=num_segments {
        let t = i as f64 / num_segments as f64;
        let theta = start_rad + sweep_rad * t;
        let (s, c) = theta.sin_cos();
        pts.push(Point2::new(
            Nm(arc.center.x.0 + (r * c).round() as i64),
            Nm(arc.center.y.0 + (r * s).round() as i64),
        ));
    }
    Ok(pts)
}

/// Conservative exact bounding box of an `Arc2`.
pub fn arc_bbox(arc: Arc2) -> BBox2 {
    let start_rad = arc.start_angle.to_rad_f64();
    let end_rad = (arc.start_angle + arc.sweep_angle).to_rad_f64();
    let r = arc.radius.0 as f64;

    let pt = |rad: f64| {
        let (s, c) = rad.sin_cos();
        Point2::new(
            Nm(arc.center.x.0 + (r * c).round() as i64),
            Nm(arc.center.y.0 + (r * s).round() as i64),
        )
    };

    let mut bbox = BBox2::from_points(pt(start_rad), pt(end_rad));

    // Include cardinal extrema (0, 90, 180, 270 deg) if swept by the arc.
    let cardinals = [
        (0, Point2::new(arc.center.x + arc.radius, arc.center.y)),
        (
            90_000_000,
            Point2::new(arc.center.x, arc.center.y + arc.radius),
        ),
        (
            180_000_000,
            Point2::new(arc.center.x - arc.radius, arc.center.y),
        ),
        (
            270_000_000,
            Point2::new(arc.center.x, arc.center.y - arc.radius),
        ),
    ];

    let start = arc.start_angle.normalized().0 as i64;
    let sweep = arc.sweep_angle.0 as i64;
    for (ang, cardinal_pt) in cardinals {
        let delta = if sweep >= 0 {
            (ang as i64 - start).rem_euclid(MicroDeg::FULL_CIRCLE as i64)
        } else {
            (start - ang as i64).rem_euclid(MicroDeg::FULL_CIRCLE as i64)
        };
        if delta <= sweep.abs() {
            bbox.include_point(cardinal_pt);
        }
    }
    bbox
}
