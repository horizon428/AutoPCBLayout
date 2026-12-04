use core::fmt;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Exact length / coordinate in nanometers (1 nm = 1e-6 mm).
///
/// Exact integer conversions:
/// - `1 mm` = `1_000_000 nm`
/// - `1 um` = `1_000 nm`
/// - `1 mil` = `25_400 nm`
/// - `0.1 mil` = `2_540 nm`
#[derive(
    Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[repr(transparent)]
pub struct Nm(pub i64);

impl Nm {
    pub const ZERO: Self = Self(0);
    pub const NM_PER_UM: i64 = 1_000;
    pub const NM_PER_MM: i64 = 1_000_000;
    pub const NM_PER_MIL: i64 = 25_400;
    pub const NM_PER_TENTH_MIL: i64 = 2_540;

    #[inline]
    pub const fn from_nm(nm: i64) -> Self {
        Self(nm)
    }

    #[inline]
    pub const fn from_um(um: i64) -> Self {
        Self(um * Self::NM_PER_UM)
    }

    #[inline]
    pub const fn from_mm(mm: i64) -> Self {
        Self(mm * Self::NM_PER_MM)
    }

    #[inline]
    pub const fn from_mil(mil: i64) -> Self {
        Self(mil * Self::NM_PER_MIL)
    }

    #[inline]
    pub const fn from_mil_tenths(tenths: i64) -> Self {
        Self(tenths * Self::NM_PER_TENTH_MIL)
    }

    #[inline]
    pub fn from_mm_f64(mm: f64) -> Self {
        Self((mm * 1_000_000.0).round() as i64)
    }

    #[inline]
    pub fn from_mil_f64(mil: f64) -> Self {
        Self((mil * 25_400.0).round() as i64)
    }

    #[inline]
    pub fn to_mm_f64(self) -> f64 {
        self.0 as f64 / 1_000_000.0
    }

    #[inline]
    pub fn to_mil_f64(self) -> f64 {
        self.0 as f64 / 25_400.0
    }

    /// Converts to GPU local unit (0.1 um = 100 nm), clamping to `i32` bounds if exceeded.
    #[inline]
    pub fn to_tenth_um_i32(self) -> Option<i32> {
        let rounded = if self.0 >= 0 {
            (self.0 + 50) / 100
        } else {
            (self.0 - 50) / 100
        };
        i32::try_from(rounded).ok()
    }

    #[inline]
    pub const fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }
}

impl fmt::Debug for Nm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Nm({} = {:.6}mm)", self.0, self.to_mm_f64())
    }
}

impl fmt::Display for Nm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.4}mm", self.to_mm_f64())
    }
}

impl Add for Nm {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl AddAssign for Nm {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl Sub for Nm {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl SubAssign for Nm {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

impl Neg for Nm {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}

impl Mul<i64> for Nm {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: i64) -> Self::Output {
        Self(self.0 * rhs)
    }
}

impl Div<i64> for Nm {
    type Output = Self;
    #[inline]
    fn div(self, rhs: i64) -> Self::Output {
        Self(self.0 / rhs)
    }
}

/// Angle in micro-degrees (1 degree = 1_000_000 micro-degrees, CCW positive).
#[derive(
    Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[repr(transparent)]
pub struct MicroDeg(pub i32);

impl MicroDeg {
    pub const ZERO: Self = Self(0);
    pub const DEG_90: Self = Self(90_000_000);
    pub const DEG_180: Self = Self(180_000_000);
    pub const DEG_270: Self = Self(270_000_000);
    pub const FULL_CIRCLE: i32 = 360_000_000;

    #[inline]
    pub const fn from_deg(deg: i32) -> Self {
        Self(deg * 1_000_000)
    }

    #[inline]
    pub fn from_deg_f64(deg: f64) -> Self {
        Self((deg * 1_000_000.0).round() as i32)
    }

    #[inline]
    pub fn from_rad_f64(rad: f64) -> Self {
        Self::from_deg_f64(rad.to_degrees())
    }

    #[inline]
    pub fn to_deg_f64(self) -> f64 {
        self.0 as f64 / 1_000_000.0
    }

    #[inline]
    pub fn to_rad_f64(self) -> f64 {
        self.to_deg_f64().to_radians()
    }

    /// Normalizes angle into `[0, 360_000_000)`.
    #[inline]
    pub const fn normalized(self) -> Self {
        Self(self.0.rem_euclid(Self::FULL_CIRCLE))
    }

    /// Returns fixed-point `(cos, sin)` in Q1.15 format (`1.0 == 32767`) for GPU upload.
    #[inline]
    pub fn cos_sin_q15(self) -> (i32, i32) {
        match self.normalized().0 {
            0 => (32_767, 0),
            90_000_000 => (0, 32_767),
            180_000_000 => (-32_767, 0),
            270_000_000 => (0, -32_767),
            _ => {
                let rad = self.to_rad_f64();
                let c = (rad.cos() * 32_767.0).round() as i32;
                let s = (rad.sin() * 32_767.0).round() as i32;
                (c.clamp(-32_767, 32_767), s.clamp(-32_767, 32_767))
            }
        }
    }
}

impl fmt::Debug for MicroDeg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MicroDeg({:.3}deg)", self.to_deg_f64())
    }
}

impl Add for MicroDeg {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl Sub for MicroDeg {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl Neg for MicroDeg {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}
