use crate::board::{CanonicalBoard, KeepoutKind, TrackGeometry};
use crate::ids::{CopperLayerMask, KeepoutId, NetId, PadId, TrackId, ViaId};
use autopcb_geom::{arc_to_polyline, BBox2, DrillSpec, GeomError, MicroDeg, Nm, PadShape, Point2, Segment2};
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SoACompileError {
    #[error("board has no outline or geometry to establish a bounding box")]
    EmptyBoard,
    #[error("invalid tile size: {0}")]
    InvalidTileSize(Nm),
    #[error("arc discretization failed: {0}")]
    ArcDiscretization(#[from] GeomError),
}

/// Spatial dirty-tile bitset (default tile size 4 mm x 4 mm) for incremental updates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileDirtyMask {
    pub origin: Point2,
    pub tile_size: Nm,
    pub tiles_x: u32,
    pub tiles_y: u32,
    bits: Vec<u64>,
}

impl TileDirtyMask {
    pub fn new_all_dirty(bbox: BBox2, tile_size: Nm) -> Result<Self, SoACompileError> {
        if tile_size.0 <= 0 {
            return Err(SoACompileError::InvalidTileSize(tile_size));
        }
        let w = bbox.width().0.max(tile_size.0);
        let h = bbox.height().0.max(tile_size.0);
        let tiles_x = ((w + tile_size.0 - 1) / tile_size.0) as u32;
        let tiles_y = ((h + tile_size.0 - 1) / tile_size.0) as u32;
        let total = (tiles_x as usize) * (tiles_y as usize);
        let words = total.div_ceil(64);
        let mut mask = Self {
            origin: bbox.min,
            tile_size,
            tiles_x,
            tiles_y,
            bits: vec![u64::MAX; words],
        };
        // Clear unused tail bits in the final word.
        let rem = total % 64;
        if rem != 0 {
            if let Some(last) = mask.bits.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
        Ok(mask)
    }

    pub fn clear_all(&mut self) {
        self.bits.fill(0);
    }

    pub fn mark_bbox_dirty(&mut self, bbox: BBox2) {
        let min_tx = ((bbox.min.x.0 - self.origin.x.0).div_euclid(self.tile_size.0))
            .clamp(0, self.tiles_x as i64 - 1) as u32;
        let max_tx = ((bbox.max.x.0 - self.origin.x.0).div_euclid(self.tile_size.0))
            .clamp(0, self.tiles_x as i64 - 1) as u32;
        let min_ty = ((bbox.min.y.0 - self.origin.y.0).div_euclid(self.tile_size.0))
            .clamp(0, self.tiles_y as i64 - 1) as u32;
        let max_ty = ((bbox.max.y.0 - self.origin.y.0).div_euclid(self.tile_size.0))
            .clamp(0, self.tiles_y as i64 - 1) as u32;

        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                let idx = (ty as usize) * (self.tiles_x as usize) + (tx as usize);
                self.bits[idx / 64] |= 1u64 << (idx % 64);
            }
        }
    }

    pub fn is_dirty(&self, tx: u32, ty: u32) -> bool {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return false;
        }
        let idx = (ty as usize) * (self.tiles_x as usize) + (tx as usize);
        (self.bits[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    pub fn dirty_tile_count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Flattened, cache-friendly Structure-of-Arrays (SoA) board view for CPU-SIMD & GPU backends.
///
/// Net indices are dense `u32` where `0` means unconnected and `1..=N` maps to `net_ids[idx - 1]`.
#[derive(Clone, Debug)]
pub struct SoABoardView {
    pub board_hash: String,
    pub board_bbox: BBox2,
    pub copper_layer_count: u8,
    pub dirty_tiles: TileDirtyMask,

    /// Reverse map from dense net index (`1..=len`) back to `NetId`.
    pub net_ids: Vec<NetId>,

    // ---- Flattened Track Segments (arcs discretized into segments) ----
    pub track_p0: Vec<Point2>,
    pub track_p1: Vec<Point2>,
    pub track_width: Vec<Nm>,
    pub track_layer: Vec<u8>,
    pub track_net: Vec<u32>,
    pub track_source_id: Vec<TrackId>,

    // ---- Flattened Vias ----
    pub via_pos: Vec<Point2>,
    pub via_outer_diam: Vec<Nm>,
    pub via_drill_diam: Vec<Nm>,
    pub via_layer_mask: Vec<CopperLayerMask>,
    pub via_plating: Vec<Nm>,
    pub via_net: Vec<u32>,
    pub via_source_id: Vec<ViaId>,

    // ---- Flattened Pads ----
    pub pad_pos: Vec<Point2>,
    pub pad_rot: Vec<MicroDeg>,
    pub pad_shape: Vec<PadShape>,
    pub pad_drill: Vec<Option<DrillSpec>>,
    pub pad_layer_mask: Vec<CopperLayerMask>,
    pub pad_solder_mask_margin: Vec<Nm>,
    pub pad_net: Vec<u32>,
    pub pad_source_id: Vec<PadId>,

    // ---- Flattened Keepouts ----
    pub keepout_kind: Vec<KeepoutKind>,
    pub keepout_layers: Vec<CopperLayerMask>,
    pub keepout_bbox: Vec<BBox2>,
    pub keepout_source_id: Vec<KeepoutId>,
}

impl SoABoardView {
    pub fn track_segment_count(&self) -> usize {
        self.track_p0.len()
    }

    pub fn via_count(&self) -> usize {
        self.via_pos.len()
    }

    pub fn pad_count(&self) -> usize {
        self.pad_pos.len()
    }
}

impl CanonicalBoard {
    /// Compiles this `CanonicalBoard` into a dense, GPU/SIMD-ready `SoABoardView`.
    ///
    /// - `tile_size`: dirty tracking tile pitch (recommended `Nm::from_mm(4)`).
    /// - `arc_chord_err`: max chord sagitta error when linearizing arcs (recommended `Nm::from_um(5)`).
    pub fn compile_soa(
        &self,
        tile_size: Nm,
        arc_chord_err: Nm,
    ) -> Result<SoABoardView, SoACompileError> {
        let board_bbox = self.board_bbox().ok_or(SoACompileError::EmptyBoard)?;
        let dirty_tiles = TileDirtyMask::new_all_dirty(board_bbox, tile_size)?;
        let board_hash = self.compute_fingerprint();

        // Build deterministic net index map (sorted by net name so dense IDs are reproducible).
        let mut net_pairs: Vec<(NetId, &str)> = self
            .nets
            .iter()
            .map(|(id, net)| (id, net.name.as_str()))
            .collect();
        net_pairs.sort_unstable_by_key(|(_, name)| *name);

        let mut net_ids = Vec::with_capacity(net_pairs.len());
        let mut net_lookup = HashMap::with_capacity(net_pairs.len());
        for (idx, (id, _)) in net_pairs.into_iter().enumerate() {
            net_ids.push(id);
            net_lookup.insert(id, (idx + 1) as u32);
        }
        let map_net = |n: Option<NetId>| -> u32 {
            n.and_then(|id| net_lookup.get(&id).copied()).unwrap_or(0)
        };

        // Flatten tracks (linearizing arcs into bounded-error segments).
        let mut track_p0 = Vec::with_capacity(self.tracks.len());
        let mut track_p1 = Vec::with_capacity(self.tracks.len());
        let mut track_width = Vec::with_capacity(self.tracks.len());
        let mut track_layer = Vec::with_capacity(self.tracks.len());
        let mut track_net = Vec::with_capacity(self.tracks.len());
        let mut track_source_id = Vec::with_capacity(self.tracks.len());

        for (tid, track) in &self.tracks {
            let dense_net = map_net(track.net);
            match track.geometry {
                TrackGeometry::Line(Segment2 { p0, p1 }) => {
                    track_p0.push(p0);
                    track_p1.push(p1);
                    track_width.push(track.width);
                    track_layer.push(track.layer);
                    track_net.push(dense_net);
                    track_source_id.push(tid);
                }
                TrackGeometry::Arc(arc) => {
                    let pts = arc_to_polyline(arc, arc_chord_err)?;
                    for win in pts.windows(2) {
                        track_p0.push(win[0]);
                        track_p1.push(win[1]);
                        track_width.push(track.width);
                        track_layer.push(track.layer);
                        track_net.push(dense_net);
                        track_source_id.push(tid);
                    }
                }
            }
        }

        // Flatten vias.
        let mut via_pos = Vec::with_capacity(self.vias.len());
        let mut via_outer_diam = Vec::with_capacity(self.vias.len());
        let mut via_drill_diam = Vec::with_capacity(self.vias.len());
        let mut via_layer_mask = Vec::with_capacity(self.vias.len());
        let mut via_plating = Vec::with_capacity(self.vias.len());
        let mut via_net = Vec::with_capacity(self.vias.len());
        let mut via_source_id = Vec::with_capacity(self.vias.len());

        for (vid, via) in &self.vias {
            via_pos.push(via.position);
            via_outer_diam.push(via.outer_diameter);
            via_drill_diam.push(via.drill_diameter);
            via_layer_mask.push(via.copper_layers());
            via_plating.push(via.plating_thickness);
            via_net.push(map_net(via.net));
            via_source_id.push(vid);
        }

        // Flatten pads.
        let mut pad_pos = Vec::with_capacity(self.pads.len());
        let mut pad_rot = Vec::with_capacity(self.pads.len());
        let mut pad_shape = Vec::with_capacity(self.pads.len());
        let mut pad_drill = Vec::with_capacity(self.pads.len());
        let mut pad_layer_mask = Vec::with_capacity(self.pads.len());
        let mut pad_solder_mask_margin = Vec::with_capacity(self.pads.len());
        let mut pad_net = Vec::with_capacity(self.pads.len());
        let mut pad_source_id = Vec::with_capacity(self.pads.len());

        for (pid, pad) in &self.pads {
            pad_pos.push(pad.position);
            pad_rot.push(pad.rotation);
            pad_shape.push(pad.shape.clone());
            pad_drill.push(pad.drill);
            pad_layer_mask.push(pad.copper_layers);
            pad_solder_mask_margin.push(pad.solder_mask_margin);
            pad_net.push(map_net(pad.net));
            pad_source_id.push(pid);
        }

        // Flatten keepouts.
        let mut keepout_kind = Vec::with_capacity(self.keepouts.len());
        let mut keepout_layers = Vec::with_capacity(self.keepouts.len());
        let mut keepout_bbox = Vec::with_capacity(self.keepouts.len());
        let mut keepout_source_id = Vec::with_capacity(self.keepouts.len());

        for (kid, keepout) in &self.keepouts {
            if let Some(bbox) = keepout.polygon.bbox() {
                keepout_kind.push(keepout.kind);
                keepout_layers.push(keepout.layers);
                keepout_bbox.push(bbox);
                keepout_source_id.push(kid);
            }
        }

        Ok(SoABoardView {
            board_hash,
            board_bbox,
            copper_layer_count: self.stackup.copper_layer_count(),
            dirty_tiles,
            net_ids,
            track_p0,
            track_p1,
            track_width,
            track_layer,
            track_net,
            track_source_id,
            via_pos,
            via_outer_diam,
            via_drill_diam,
            via_layer_mask,
            via_plating,
            via_net,
            via_source_id,
            pad_pos,
            pad_rot,
            pad_shape,
            pad_drill,
            pad_layer_mask,
            pad_solder_mask_margin,
            pad_net,
            pad_source_id,
            keepout_kind,
            keepout_layers,
            keepout_bbox,
            keepout_source_id,
        })
    }
}
