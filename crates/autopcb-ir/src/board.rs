use crate::ids::{
    BoardSide, ComponentId, CopperLayerMask, KeepoutId, NetId, PadId, TrackId, ViaId, ZoneId,
};
use crate::intent::CircuitIntentIR;
use crate::stackup::Stackup;
use autopcb_geom::{
    arc_bbox, Arc2, BBox2, DrillSpec, MicroDeg, Nm, PadShape, Point2, PolygonWithHoles, Segment2,
};
use serde::{Deserialize, Serialize};
use slotmap::SlotMap;
use std::collections::BTreeMap;

/// Board-level provenance and metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoardMetadata {
    pub title: String,
    pub revision: String,
    pub source_format: Option<String>,
    pub source_path: Option<String>,
    /// Optional component schematic canvas coordinates (`designator -> [x_milli, y_milli]`)
    /// natively extracted from `.epro2` `SCH_PAGE` / `.kicad_sch` to drive functional-block clustering.
    #[serde(default)]
    pub schematic_positions: BTreeMap<String, [i64; 2]>,
}

/// Electrical net record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Net {
    pub name: String,
    pub class_name: Option<String>,
}

/// Placed electronic component / footprint instance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Component {
    pub designator: String,
    pub value: String,
    pub footprint_name: String,
    /// LCSC supplier part number (e.g. `C2040`), natively populated by `.epro` adapter.
    pub lcsc_part: Option<String>,
    pub side: BoardSide,
    pub origin: Point2,
    pub rotation: MicroDeg,
    pub pads: Vec<PadId>,
    pub courtyard: Option<BBox2>,
    pub power_dissipation_mw: Option<f32>,
    pub vendor_uuid: Option<String>,
}

/// Physical copper pad in world coordinates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pad {
    pub component: ComponentId,
    pub number: String,
    pub net: Option<NetId>,
    /// World-space center position (already transformed by component origin & rotation).
    pub position: Point2,
    /// World-space rotation angle (CCW positive).
    pub rotation: MicroDeg,
    pub shape: PadShape,
    pub drill: Option<DrillSpec>,
    pub copper_layers: CopperLayerMask,
    pub solder_mask_margin: Nm,
}

impl Pad {
    pub fn world_bbox(&self) -> BBox2 {
        self.shape.world_bbox(self.position, self.rotation)
    }
}

/// Geometry of a routed copper track.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrackGeometry {
    Line(Segment2),
    Arc(Arc2),
}

impl TrackGeometry {
    pub fn bbox(self, half_width: Nm) -> BBox2 {
        let core = match self {
            Self::Line(seg) => seg.bbox(),
            Self::Arc(arc) => arc_bbox(arc),
        };
        core.expand(half_width)
    }
}

/// Single routed copper track segment or arc.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Track {
    pub net: Option<NetId>,
    pub layer: u8,
    pub width: Nm,
    pub geometry: TrackGeometry,
    pub vendor_uuid: Option<String>,
}

impl Track {
    pub fn bbox(&self) -> BBox2 {
        self.geometry.bbox(Nm((self.width.0 + 1) / 2))
    }
}

/// Plated through-hole or buried/blind via.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Via {
    pub net: Option<NetId>,
    pub position: Point2,
    pub outer_diameter: Nm,
    pub drill_diameter: Nm,
    pub start_layer: u8,
    pub end_layer: u8,
    /// Barrel copper plating thickness (default 25 um = 25_000 nm).
    pub plating_thickness: Nm,
    pub vendor_uuid: Option<String>,
}

impl Via {
    pub const DEFAULT_PLATING_NM: Nm = Nm::from_um(25);

    pub fn copper_layers(&self) -> CopperLayerMask {
        CopperLayerMask::range(self.start_layer, self.end_layer)
    }

    pub fn annular_ring(&self) -> Nm {
        Nm((self.outer_diameter.0 - self.drill_diameter.0) / 2)
    }

    pub fn bbox(&self) -> BBox2 {
        let r = Nm((self.outer_diameter.0 + 1) / 2);
        BBox2::from_points(
            Point2::new(self.position.x - r, self.position.y - r),
            Point2::new(self.position.x + r, self.position.y + r),
        )
    }
}

/// Thermal relief bridge parameters for pads inside a copper pour.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThermalReliefSpec {
    pub gap: Nm,
    pub bridge_width: Nm,
}

/// Copper pour / zone entity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopperZone {
    pub net: Option<NetId>,
    pub layer: u8,
    pub priority: u32,
    pub clearance: Nm,
    pub min_thickness: Nm,
    pub outline: PolygonWithHoles,
    /// Pre-filled copper islands (populated by EDA import or `i_overlay` fill pass).
    pub filled_polygons: Vec<PolygonWithHoles>,
    pub thermal_relief: Option<ThermalReliefSpec>,
    pub vendor_uuid: Option<String>,
}

/// Classification of keepout / restriction areas.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeepoutKind {
    Copper,
    Routing,
    Component,
    RfAntenna,
}

/// Spatial restriction polygon (including RF module antenna keepouts).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeepoutRegion {
    pub name: String,
    pub kind: KeepoutKind,
    pub layers: CopperLayerMask,
    pub polygon: PolygonWithHoles,
}

/// Silkscreen line/text graphic for silkscreen-on-pad DFM checking.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SilkscreenItem {
    pub side: BoardSide,
    pub stroke_width: Nm,
    pub segments: Vec<Segment2>,
}

/// Preserved opaque EDA-specific payloads for lossless Round-Trip export.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VendorExtensionStore {
    pub entries: BTreeMap<String, String>,
}

/// Canonical domain-level PCB representation shared across all adapters and engines.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CanonicalBoard {
    pub metadata: BoardMetadata,
    pub stackup: Stackup,
    pub outline: PolygonWithHoles,
    pub nets: SlotMap<NetId, Net>,
    pub components: SlotMap<ComponentId, Component>,
    pub pads: SlotMap<PadId, Pad>,
    pub tracks: SlotMap<TrackId, Track>,
    pub vias: SlotMap<ViaId, Via>,
    pub zones: SlotMap<ZoneId, CopperZone>,
    pub keepouts: SlotMap<KeepoutId, KeepoutRegion>,
    pub silkscreen: Vec<SilkscreenItem>,
    pub intent: CircuitIntentIR,
    pub vendor_extensions: VendorExtensionStore,
}

impl CanonicalBoard {
    pub fn new(title: impl Into<String>, stackup: Stackup) -> Self {
        Self {
            metadata: BoardMetadata {
                title: title.into(),
                ..BoardMetadata::default()
            },
            stackup,
            outline: PolygonWithHoles::default(),
            nets: SlotMap::with_key(),
            components: SlotMap::with_key(),
            pads: SlotMap::with_key(),
            tracks: SlotMap::with_key(),
            vias: SlotMap::with_key(),
            zones: SlotMap::with_key(),
            keepouts: SlotMap::with_key(),
            silkscreen: Vec::new(),
            intent: CircuitIntentIR::default(),
            vendor_extensions: VendorExtensionStore::default(),
        }
    }

    /// Computes overall board bounding box from outline (or falls back to copper entities).
    pub fn board_bbox(&self) -> Option<BBox2> {
        if let Some(bbox) = self.outline.bbox() {
            return Some(bbox);
        }
        let mut acc: Option<BBox2> = None;
        let mut merge = |b: BBox2| {
            acc = Some(match acc {
                Some(prev) => prev.union(b),
                None => b,
            });
        };
        for pad in self.pads.values() {
            merge(pad.world_bbox());
        }
        for track in self.tracks.values() {
            merge(track.bbox());
        }
        for via in self.vias.values() {
            merge(via.bbox());
        }
        acc
    }

    pub fn net_name(&self, net_id: Option<NetId>) -> &str {
        net_id
            .and_then(|id| self.nets.get(id))
            .map(|n| n.name.as_str())
            .unwrap_or("")
    }

    /// Computes a deterministic BLAKE3 fingerprint over sorted geometry & net topology.
    ///
    /// Independent of `SlotMap` allocation order, making it ideal for Round-Trip regression tests.
    pub fn compute_fingerprint(&self) -> String {
        let mut hasher = blake3::Hasher::new();

        // 1. Outline
        hasher.update(b"OUTLINE");
        for p in &self.outline.outer {
            hasher.update(&p.x.0.to_le_bytes());
            hasher.update(&p.y.0.to_le_bytes());
        }
        for hole in &self.outline.holes {
            hasher.update(b"HOLE");
            for p in hole {
                hasher.update(&p.x.0.to_le_bytes());
                hasher.update(&p.y.0.to_le_bytes());
            }
        }

        // 2. Sorted nets
        hasher.update(b"NETS");
        let mut net_names: Vec<&str> = self.nets.values().map(|n| n.name.as_str()).collect();
        net_names.sort_unstable();
        for name in net_names {
            hasher.update(&(name.len() as u32).to_le_bytes());
            hasher.update(name.as_bytes());
        }

        // 3. Sorted components
        hasher.update(b"COMPONENTS");
        let mut comps: Vec<(&str, &Component)> = self
            .components
            .values()
            .map(|c| (c.designator.as_str(), c))
            .collect();
        comps.sort_unstable_by_key(|(d, _)| *d);
        for (desig, c) in comps {
            hasher.update(desig.as_bytes());
            hasher.update(&c.origin.x.0.to_le_bytes());
            hasher.update(&c.origin.y.0.to_le_bytes());
            hasher.update(&c.rotation.0.to_le_bytes());
        }

        // 4. Sorted pads
        hasher.update(b"PADS");
        let mut pad_records: Vec<(&str, &str, &str, i64, i64, i32, u32)> = self
            .pads
            .values()
            .map(|p| {
                let desig = self
                    .components
                    .get(p.component)
                    .map(|c| c.designator.as_str())
                    .unwrap_or("");
                (
                    desig,
                    p.number.as_str(),
                    self.net_name(p.net),
                    p.position.x.0,
                    p.position.y.0,
                    p.rotation.0,
                    p.copper_layers.0,
                )
            })
            .collect();
        pad_records.sort_unstable();
        for (desig, num, net, x, y, rot, layers) in pad_records {
            hasher.update(desig.as_bytes());
            hasher.update(num.as_bytes());
            hasher.update(net.as_bytes());
            hasher.update(&x.to_le_bytes());
            hasher.update(&y.to_le_bytes());
            hasher.update(&rot.to_le_bytes());
            hasher.update(&layers.to_le_bytes());
        }

        // 5. Sorted tracks
        hasher.update(b"TRACKS");
        type TrackHashKey<'a> = (u8, &'a str, i64, u8, [i64; 4]);
        let mut track_records: Vec<TrackHashKey<'_>> = self
            .tracks
            .values()
            .map(|t| {
                let net = self.net_name(t.net);
                match t.geometry {
                    TrackGeometry::Line(seg) => (
                        t.layer,
                        net,
                        t.width.0,
                        0u8,
                        [seg.p0.x.0, seg.p0.y.0, seg.p1.x.0, seg.p1.y.0],
                    ),
                    TrackGeometry::Arc(arc) => (
                        t.layer,
                        net,
                        t.width.0,
                        1u8,
                        [
                            arc.center.x.0,
                            arc.center.y.0,
                            arc.radius.0,
                            ((arc.start_angle.0 as i64) << 32) | (arc.sweep_angle.0 as u32 as i64),
                        ],
                    ),
                }
            })
            .collect();
        track_records.sort_unstable();
        for (layer, net, w, kind, coords) in track_records {
            hasher.update(&[layer, kind]);
            hasher.update(net.as_bytes());
            hasher.update(&w.to_le_bytes());
            for v in coords {
                hasher.update(&v.to_le_bytes());
            }
        }

        // 6. Sorted vias
        hasher.update(b"VIAS");
        let mut via_records: Vec<(&str, i64, i64, i64, i64, u8, u8)> = self
            .vias
            .values()
            .map(|v| {
                (
                    self.net_name(v.net),
                    v.position.x.0,
                    v.position.y.0,
                    v.outer_diameter.0,
                    v.drill_diameter.0,
                    v.start_layer,
                    v.end_layer,
                )
            })
            .collect();
        via_records.sort_unstable();
        for (net, x, y, od, dd, s, e) in via_records {
            hasher.update(net.as_bytes());
            hasher.update(&x.to_le_bytes());
            hasher.update(&y.to_le_bytes());
            hasher.update(&od.to_le_bytes());
            hasher.update(&dd.to_le_bytes());
            hasher.update(&[s, e]);
        }

        format!("blake3:{}", hasher.finalize().to_hex())
    }
}
