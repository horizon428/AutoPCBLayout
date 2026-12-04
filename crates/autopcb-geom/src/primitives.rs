use crate::units::{MicroDeg, Nm};
use core::ops::{Add, Sub};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 2D point in the internal right-handed coordinate system (origin bottom-left, +X right, +Y up).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
    JsonSchema,
)]
pub struct Point2 {
    pub x: Nm,
    pub y: Nm,
}

impl Point2 {
    pub const ORIGIN: Self = Self {
        x: Nm::ZERO,
        y: Nm::ZERO,
    };

    #[inline]
    pub const fn new(x: Nm, y: Nm) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn from_mm(x_mm: f64, y_mm: f64) -> Self {
        Self {
            x: Nm::from_mm_f64(x_mm),
            y: Nm::from_mm_f64(y_mm),
        }
    }

    #[inline]
    pub fn to_mm(self) -> [f64; 2] {
        [self.x.to_mm_f64(), self.y.to_mm_f64()]
    }

    /// Rotates this point CCW around the origin by `angle`.
    /// Orthogonal multiples of 90 degrees are exact with zero trig rounding.
    #[inline]
    pub fn rotate(self, angle: MicroDeg) -> Self {
        match angle.normalized().0 {
            0 => self,
            90_000_000 => Self::new(-self.y, self.x),
            180_000_000 => Self::new(-self.x, -self.y),
            270_000_000 => Self::new(self.y, -self.x),
            _ => {
                let rad = angle.to_rad_f64();
                let (s, c) = rad.sin_cos();
                let xf = self.x.0 as f64;
                let yf = self.y.0 as f64;
                Self {
                    x: Nm((xf * c - yf * s).round() as i64),
                    y: Nm((xf * s + yf * c).round() as i64),
                }
            }
        }
    }

    #[inline]
    pub fn rotate_around(self, pivot: Point2, angle: MicroDeg) -> Self {
        let local = self - pivot;
        pivot + local.rotate(angle)
    }
}

impl Add for Point2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }
}

impl Sub for Point2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }
}

/// Rigid 2D placement transform: rotate around local origin, then translate.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Transform2D {
    pub translation: Point2,
    pub rotation: MicroDeg,
    /// Optional mirror across local X-axis (used for bottom-side footprints if needed).
    pub mirror_x: bool,
}

impl Transform2D {
    #[inline]
    pub fn apply(self, local: Point2) -> Point2 {
        let mirrored = if self.mirror_x {
            Point2::new(-local.x, local.y)
        } else {
            local
        };
        self.translation + mirrored.rotate(self.rotation)
    }
}

/// Axis-aligned 2D bounding box in nanometers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BBox2 {
    pub min: Point2,
    pub max: Point2,
}

impl BBox2 {
    #[inline]
    pub fn from_points(a: Point2, b: Point2) -> Self {
        Self {
            min: Point2::new(a.x.min(b.x), a.y.min(b.y)),
            max: Point2::new(a.x.max(b.x), a.y.max(b.y)),
        }
    }

    pub fn from_points_iter<I: IntoIterator<Item = Point2>>(iter: I) -> Option<Self> {
        let mut it = iter.into_iter();
        let first = it.next()?;
        let mut bbox = Self {
            min: first,
            max: first,
        };
        for p in it {
            bbox.include_point(p);
        }
        Some(bbox)
    }

    #[inline]
    pub fn include_point(&mut self, p: Point2) {
        self.min.x = self.min.x.min(p.x);
        self.min.y = self.min.y.min(p.y);
        self.max.x = self.max.x.max(p.x);
        self.max.y = self.max.y.max(p.y);
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: Point2::new(self.min.x.min(other.min.x), self.min.y.min(other.min.y)),
            max: Point2::new(self.max.x.max(other.max.x), self.max.y.max(other.max.y)),
        }
    }

    #[inline]
    pub fn expand(self, margin: Nm) -> Self {
        Self {
            min: Point2::new(self.min.x - margin, self.min.y - margin),
            max: Point2::new(self.max.x + margin, self.max.y + margin),
        }
    }

    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }

    #[inline]
    pub fn contains_point(self, p: Point2) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }

    #[inline]
    pub fn width(self) -> Nm {
        self.max.x - self.min.x
    }

    #[inline]
    pub fn height(self) -> Nm {
        self.max.y - self.min.y
    }

    #[inline]
    pub fn center(self) -> Point2 {
        Point2::new(
            Nm(self.min.x.0 + (self.max.x.0 - self.min.x.0) / 2),
            Nm(self.min.y.0 + (self.max.y.0 - self.min.y.0) / 2),
        )
    }
}

/// Directed line segment between two exact points.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct Segment2 {
    pub p0: Point2,
    pub p1: Point2,
}

impl Segment2 {
    #[inline]
    pub const fn new(p0: Point2, p1: Point2) -> Self {
        Self { p0, p1 }
    }

    #[inline]
    pub fn bbox(self) -> BBox2 {
        BBox2::from_points(self.p0, self.p1)
    }
}

/// Circular arc defined by center, radius, start angle, and signed CCW sweep angle.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct Arc2 {
    pub center: Point2,
    pub radius: Nm,
    pub start_angle: MicroDeg,
    /// Positive = CCW sweep, Negative = CW sweep.
    pub sweep_angle: MicroDeg,
}

/// First-class PCB pad geometry (no rectangle-only shortcuts).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum PadShape {
    Circle {
        diameter: Nm,
    },
    Rect {
        width: Nm,
        height: Nm,
    },
    RoundRect {
        width: Nm,
        height: Nm,
        corner_radius: Nm,
    },
    Oval {
        width: Nm,
        height: Nm,
    },
    CustomPolygon {
        /// Local coordinates centered at pad origin, CCW winding.
        outline: Vec<Point2>,
    },
}

impl PadShape {
    /// Returns the local-space unrotated bounding box centered at the pad origin.
    pub fn local_bbox(&self) -> BBox2 {
        match self {
            Self::Circle { diameter } => {
                let r = Nm(diameter.0 / 2);
                BBox2::from_points(Point2::new(-r, -r), Point2::new(r, r))
            }
            Self::Rect { width, height }
            | Self::RoundRect { width, height, .. }
            | Self::Oval { width, height } => {
                let hw = Nm(width.0 / 2);
                let hh = Nm(height.0 / 2);
                BBox2::from_points(Point2::new(-hw, -hh), Point2::new(hw, hh))
            }
            Self::CustomPolygon { outline } => BBox2::from_points_iter(outline.iter().copied())
                .unwrap_or_else(|| BBox2::from_points(Point2::ORIGIN, Point2::ORIGIN)),
        }
    }

    /// Computes world-space axis-aligned bounding box after applying pad position and rotation.
    pub fn world_bbox(&self, position: Point2, rotation: MicroDeg) -> BBox2 {
        match self {
            Self::Circle { diameter } => {
                let r = Nm((diameter.0 + 1) / 2);
                BBox2::from_points(
                    Point2::new(position.x - r, position.y - r),
                    Point2::new(position.x + r, position.y + r),
                )
            }
            Self::Rect { width, height }
            | Self::RoundRect { width, height, .. }
            | Self::Oval { width, height } => {
                let hw = Nm((width.0 + 1) / 2);
                let hh = Nm((height.0 + 1) / 2);
                let corners = [
                    Point2::new(-hw, -hh),
                    Point2::new(hw, -hh),
                    Point2::new(hw, hh),
                    Point2::new(-hw, hh),
                ];
                BBox2::from_points_iter(corners.into_iter().map(|c| position + c.rotate(rotation)))
                    .expect("4 corners always produce a bbox")
            }
            Self::CustomPolygon { outline } => {
                BBox2::from_points_iter(outline.iter().map(|&p| position + p.rotate(rotation)))
                    .unwrap_or_else(|| BBox2::from_points(position, position))
            }
        }
    }
}

/// Through-hole drill or oblong slot specification.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DrillSpec {
    pub diameter: Nm,
    /// When `Some(len)` with `len > diameter`, represents an oblong slot along the local X axis.
    pub slot_length: Option<Nm>,
    pub plated: bool,
    pub offset: Point2,
}

/// Simple polygon with zero or more interior holes.
/// Convention: `outer` is CCW, each entry in `holes` is CW.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PolygonWithHoles {
    pub outer: Vec<Point2>,
    pub holes: Vec<Vec<Point2>>,
}

impl PolygonWithHoles {
    pub fn bbox(&self) -> Option<BBox2> {
        BBox2::from_points_iter(self.outer.iter().copied())
    }
}
