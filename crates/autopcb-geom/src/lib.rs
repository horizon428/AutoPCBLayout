//! Deterministic fixed-point (`Nm(i64)`) 2D geometry kernel for AutoPCB Compiler.
//!
//! Coordinate convention:
//! - Unit: 1 `Nm` = 1 nanometer (`1e-6 mm`).
//! - Coordinate system: right-handed Cartesian (origin bottom-left, `+X` right, `+Y` up).
//! - Angles: `MicroDeg(i32)` CCW positive (`1 deg = 1_000_000 MicroDeg`).

pub mod arc;
pub mod distance;
pub mod error;
pub mod primitives;
pub mod units;

pub use arc::{arc_bbox, arc_from_three_points, arc_to_polyline};
pub use distance::{
    capsule_clearance, dist_segment_segment, dist_sq_point_point, dist_sq_point_ring_boundary,
    dist_sq_point_segment, dist_sq_segment_segment, ensure_ccw, ensure_cw, isqrt_u128, orient2d,
    point_in_polygon_with_holes, point_in_ring, point_on_segment, segments_intersect,
    signed_area_2x,
};
pub use error::GeomError;
pub use primitives::{
    Arc2, BBox2, DrillSpec, PadShape, Point2, PolygonWithHoles, Segment2, Transform2D,
};
pub use units::{MicroDeg, Nm};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_conversions_are_exact() {
        assert_eq!(Nm::from_mm(1), Nm(1_000_000));
        assert_eq!(Nm::from_mil(1), Nm(25_400));
        assert_eq!(Nm::from_mil(5), Nm(127_000)); // JLCPCB 5 mil rule
        assert_eq!(Nm::from_mil_tenths(1), Nm(2_540));
        assert_eq!(Nm::from_mm_f64(0.127), Nm(127_000));
        assert_eq!(Nm(127_000).to_tenth_um_i32(), Some(1_270));
    }

    #[test]
    fn orthogonal_rotations_have_zero_rounding_error() {
        let p = Point2::new(Nm::from_mm(10), Nm::from_mm(3));
        assert_eq!(p.rotate(MicroDeg::DEG_90), Point2::new(Nm::from_mm(-3), Nm::from_mm(10)));
        assert_eq!(p.rotate(MicroDeg::DEG_180), Point2::new(Nm::from_mm(-10), Nm::from_mm(-3)));
        assert_eq!(p.rotate(MicroDeg::DEG_270), Point2::new(Nm::from_mm(3), Nm::from_mm(-10)));
    }

    #[test]
    fn drc_submicron_boundary_clearance() {
        // Two parallel tracks 5 mil (127_000 nm) wide; center spacing = 253_900 nm => clearance = 126_900 nm (< 127_000 nm).
        let a = Segment2::new(Point2::from_mm(0.0, 0.0), Point2::from_mm(10.0, 0.0));
        let b_fail = Segment2::new(
            Point2::new(Nm::ZERO, Nm(253_900)),
            Point2::new(Nm::from_mm(10), Nm(253_900)),
        );
        let b_pass = Segment2::new(
            Point2::new(Nm::ZERO, Nm(254_000)),
            Point2::new(Nm::from_mm(10), Nm(254_000)),
        );
        let half_w = Nm(63_500); // 2.5 mil
        assert_eq!(capsule_clearance(a, half_w, b_fail, half_w), Nm(126_900));
        assert_eq!(capsule_clearance(a, half_w, b_pass, half_w), Nm(127_000));
    }

    #[test]
    fn segment_intersection_and_distance() {
        let a = Segment2::new(Point2::from_mm(0.0, 0.0), Point2::from_mm(10.0, 10.0));
        let b = Segment2::new(Point2::from_mm(0.0, 10.0), Point2::from_mm(10.0, 0.0));
        assert!(segments_intersect(a, b));
        assert_eq!(dist_segment_segment(a, b), Nm::ZERO);

        // 3-4-5 right triangle distance = 5 mm
        let p = Point2::from_mm(3.0, 4.0);
        let seg = Segment2::new(Point2::from_mm(0.0, 0.0), Point2::from_mm(-10.0, 0.0));
        assert_eq!(isqrt_u128(dist_sq_point_segment(p, seg)), 5_000_000);
    }

    #[test]
    fn polygon_winding_and_holes() {
        let outer = vec![
            Point2::from_mm(0.0, 0.0),
            Point2::from_mm(10.0, 0.0),
            Point2::from_mm(10.0, 10.0),
            Point2::from_mm(0.0, 10.0),
        ];
        assert!(signed_area_2x(&outer) > 0);
        let hole = vec![
            Point2::from_mm(3.0, 3.0),
            Point2::from_mm(3.0, 7.0),
            Point2::from_mm(7.0, 7.0),
            Point2::from_mm(7.0, 3.0),
        ];
        assert!(signed_area_2x(&hole) < 0);

        let poly = PolygonWithHoles { outer, holes: vec![hole] };
        assert!(point_in_polygon_with_holes(Point2::from_mm(1.0, 1.0), &poly));
        assert!(!point_in_polygon_with_holes(Point2::from_mm(5.0, 5.0), &poly));
        assert!(point_in_polygon_with_holes(Point2::from_mm(3.0, 5.0), &poly)); // on hole boundary
        assert!(!point_in_polygon_with_holes(Point2::from_mm(12.0, 5.0), &poly));
    }

    #[test]
    fn three_point_arc_and_discretization() {
        // Quarter circle of radius 10 mm centered at origin: (10,0) -> (7.071068, 7.071068) -> (0,10)
        let start = Point2::from_mm(10.0, 0.0);
        let mid = Point2::from_mm(7.071068, 7.071068);
        let end = Point2::from_mm(0.0, 10.0);
        let arc = arc_from_three_points(start, mid, end).expect("valid quarter arc");
        assert!((arc.radius.0 - 10_000_000).abs() <= 5);
        assert!((arc.sweep_angle.0 - 90_000_000).abs() <= 1_000);

        let poly = arc_to_polyline(arc, Nm::from_um(5)).expect("valid polyline");
        assert!(poly.len() >= 10);
        // Every vertex stays within 10 nm of radius 10 mm.
        for pt in poly {
            let r = isqrt_u128(dist_sq_point_point(arc.center, pt)) as i64;
            assert!((r - arc.radius.0).abs() <= 10);
        }
    }
}
