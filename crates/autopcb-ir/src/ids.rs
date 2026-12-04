use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use slotmap::new_key_type;

new_key_type! {
    /// Generational handle to an electrical net in `CanonicalBoard`.
    pub struct NetId;
    /// Generational handle to a placed component in `CanonicalBoard`.
    pub struct ComponentId;
    /// Generational handle to a physical pad in `CanonicalBoard`.
    pub struct PadId;
    /// Generational handle to a routed copper track in `CanonicalBoard`.
    pub struct TrackId;
    /// Generational handle to a via in `CanonicalBoard`.
    pub struct ViaId;
    /// Generational handle to a copper pour / zone in `CanonicalBoard`.
    pub struct ZoneId;
    /// Generational handle to a keepout / restriction region in `CanonicalBoard`.
    pub struct KeepoutId;
}

/// 32-bit copper layer bitmask (bit 0 = Top / F.Cu, bit N-1 = Bottom / B.Cu).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
    JsonSchema,
)]
#[repr(transparent)]
pub struct CopperLayerMask(pub u32);

impl CopperLayerMask {
    pub const NONE: Self = Self(0);
    pub const TOP: Self = Self(1 << 0);
    pub const ALL_2L: Self = Self(0b11);
    pub const ALL_4L: Self = Self(0b1111);

    #[inline]
    pub const fn single(layer_index: u8) -> Self {
        if layer_index < 32 {
            Self(1u32 << layer_index)
        } else {
            Self::NONE
        }
    }

    #[inline]
    pub const fn range(start_layer: u8, end_layer: u8) -> Self {
        let (lo, hi) = if start_layer <= end_layer {
            (start_layer, end_layer)
        } else {
            (end_layer, start_layer)
        };
        let mut mask = 0u32;
        let mut i = lo;
        while i <= hi && i < 32 {
            mask |= 1u32 << i;
            i += 1;
        }
        Self(mask)
    }

    #[inline]
    pub const fn contains(self, layer_index: u8) -> bool {
        layer_index < 32 && (self.0 & (1u32 << layer_index)) != 0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Mounting side of a board component or silkscreen item.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum BoardSide {
    Top,
    Bottom,
}

/// Physical layer material classification inside a PCB stackup.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum LayerKind {
    Copper,
    Core,
    Prepreg,
    SolderMask,
}
