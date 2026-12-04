use crate::error::ComputeError;
use autopcb_geom::{BBox2, Nm, PadShape, Point2, PolygonWithHoles};
use autopcb_ir::{KeepoutKind, LayerKind, SoABoardView, Stackup};
use bytemuck::{Pod, Zeroable};

/// Primitive kind tag encoded in `GpuPrimitive::kind_flags & 0xFF`.
pub const PRIM_SEGMENT: u32 = 0;
pub const PRIM_CIRCLE_PAD: u32 = 1;
pub const PRIM_RECT_PAD: u32 = 2;
pub const PRIM_VIA: u32 = 3;
pub const PRIM_DRILL_HOLE: u32 = 4;
pub const PRIM_RF_KEEPOUT: u32 = 5;

/// Optional bit flag indicating a pad has a through-hole drill.
pub const PRIM_FLAG_PLATED_DRILL: u32 = 1 << 8;

/// DRC rule kind identifiers shared between CPU, WGSL, and CUDA kernels.
pub const RULE_COPPER_CLEARANCE: u32 = 0;
pub const RULE_MIN_TRACE_WIDTH: u32 = 1;
pub const RULE_MIN_VIA_DRILL: u32 = 2;
pub const RULE_MIN_VIA_ANNULAR_RING: u32 = 3;
pub const RULE_HOLE_TO_COPPER: u32 = 4;
pub const RULE_EDGE_CLEARANCE: u32 = 5;
pub const RULE_RF_KEEPOUT: u32 = 6;

/// Flat GPU-aligned geometric primitive (exact 48 bytes, strict std430 16-byte alignment).
///
/// All spatial coordinates are relative to `PackedBoardData::origin` in units of `0.1 um` (`100 nm`),
/// allowing `i32` to cover `+/- 214 m` with 100 nm resolution without requiring WGSL `i64`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuPrimitive {
    pub p0_x: i32,
    pub p0_y: i32,
    pub p1_x: i32,
    pub p1_y: i32,

    /// Radius or half-width (for Segment/Circle/Via/Drill: radius; for Rect/Keepout: half-width X).
    pub half_width: i32,
    /// Auxiliary dimension (for Rect/Keepout: half-height Y; for Via: drill radius; for Segment: 0).
    pub extra_param: i32,
    pub layer_mask: u32,
    pub net_id: u32,

    pub kind_flags: u32,
    pub entity_index: u32,
    /// Fixed-point Q1.15 cosine (`1.0 == 32767`) for oriented shapes.
    pub rot_cos_q15: i32,
    /// Fixed-point Q1.15 sine (`1.0 == 32767`) for oriented shapes.
    pub rot_sin_q15: i32,
}

impl GpuPrimitive {
    #[inline]
    pub const fn kind(&self) -> u32 {
        self.kind_flags & 0xFF
    }

    /// Computes conservative axis-aligned bounding box in local `0.1 um` (`du`) coordinates.
    #[inline]
    pub fn local_bbox_du(&self) -> (i32, i32, i32, i32) {
        match self.kind() {
            PRIM_SEGMENT => {
                let r = self.half_width;
                (
                    self.p0_x.min(self.p1_x) - r,
                    self.p0_y.min(self.p1_y) - r,
                    self.p0_x.max(self.p1_x) + r,
                    self.p0_y.max(self.p1_y) + r,
                )
            }
            PRIM_CIRCLE_PAD | PRIM_VIA | PRIM_DRILL_HOLE => {
                let r = self.half_width;
                (self.p0_x - r, self.p0_y - r, self.p0_x + r, self.p0_y + r)
            }
            PRIM_RECT_PAD | PRIM_RF_KEEPOUT => {
                let c = self.rot_cos_q15.abs() as i64;
                let s = self.rot_sin_q15.abs() as i64;
                let hw = self.half_width as i64;
                let hh = self.extra_param as i64;
                let ex = ((hw * c + hh * s + 32_766) / 32_767) as i32;
                let ey = ((hw * s + hh * c + 32_766) / 32_767) as i32;
                (self.p0_x - ex, self.p0_y - ey, self.p0_x + ex, self.p0_y + ey)
            }
            _ => (self.p0_x, self.p0_y, self.p0_x, self.p0_y),
        }
    }
}

/// Flattened board outline edge segment in local `0.1 um` coordinates (16 bytes, std430 aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuOutlineSeg {
    pub p0_x: i32,
    pub p0_y: i32,
    pub p1_x: i32,
    pub p1_y: i32,
}

/// Uniform DRC parameter buffer uploaded to WGSL / CUDA kernels (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuDrcParams {
    pub min_clearance_du: i32,
    pub min_trace_width_du: i32,
    pub min_via_drill_du: i32,
    pub min_via_annular_du: i32,

    pub min_hole_to_copper_du: i32,
    pub min_edge_clearance_du: i32,
    pub grid_cell_du: i32,
    pub prim_count: u32,

    pub grid_nx: u32,
    pub grid_ny: u32,
    pub outline_seg_count: u32,
    pub max_violations: u32,

    pub grid_origin_x_du: i32,
    pub grid_origin_y_du: i32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Raw violation record written atomically by GPU DRC compute shaders (32 bytes, std430 aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuDrcViolation {
    pub rule_kind: u32,
    pub prim_a: u32,
    pub prim_b: u32,
    pub layer_mask: u32,

    pub actual_du: i32,
    pub required_du: i32,
    pub loc_x_du: i32,
    pub loc_y_du: i32,
}

/// Flattened filled copper pour polygon for 2.5D electrical/thermal mesh rasterization.
#[derive(Clone, Debug)]
pub struct PackedZonePoly {
    pub layer: u8,
    pub net_id: u32,
    pub polygon: PolygonWithHoles,
}

/// Canonical GPU-ready packed board snapshot shared identically by CPU, wgpu, and CUDA backends.
#[derive(Clone, Debug)]
pub struct PackedBoardData {
    pub board_hash: String,
    pub origin: Point2,
    pub board_bbox: BBox2,
    pub copper_layer_count: u8,
    /// Thickness of each copper layer in meters (e.g., 1 oz = 35e-6 m).
    pub copper_thickness_m: Vec<f32>,
    /// Dielectric spacing between copper layer `l` and `l + 1` in meters (len = copper_layer_count - 1).
    pub dielectric_thickness_m: Vec<f32>,
    /// Bulk dielectric thermal conductivity in `W/(m·K)` (FR-4 ≈ 0.35).
    pub dielectric_thermal_k: f32,
    /// Copper electrical conductivity at 20 deg C in `S/m` (≈ 5.8e7).
    pub copper_sigma_20c: f32,
    /// Copper thermal conductivity in `W/(m·K)` (≈ 385.0).
    pub copper_thermal_k: f32,
    pub primitives: Vec<GpuPrimitive>,
    pub outline_segments: Vec<GpuOutlineSeg>,
    pub filled_zones: Vec<PackedZonePoly>,
}

#[inline]
fn to_local_du(pt: Point2, origin: Point2) -> Result<(i32, i32), ComputeError> {
    let dx = (pt.x - origin.x)
        .to_tenth_um_i32()
        .ok_or(ComputeError::CoordinateOverflow)?;
    let dy = (pt.y - origin.y)
        .to_tenth_um_i32()
        .ok_or(ComputeError::CoordinateOverflow)?;
    Ok((dx, dy))
}

#[inline]
fn nm_to_du(v: Nm) -> Result<i32, ComputeError> {
    v.to_tenth_um_i32().ok_or(ComputeError::CoordinateOverflow)
}

/// Packs a `SoABoardView` (and optional board outline rings) into `PackedBoardData`
/// using exact deterministic primitive ordering.
pub fn pack_soa_to_gpu(
    soa: &SoABoardView,
    outline_rings: &[&[Point2]],
) -> Result<PackedBoardData, ComputeError> {
    let origin = soa.board_bbox.min;
    let mut primitives = Vec::with_capacity(
        soa.track_segment_count() + soa.via_count() + soa.pad_count() * 2 + soa.keepout_kind.len(),
    );

    // 1. Track segments
    for i in 0..soa.track_segment_count() {
        let (x0, y0) = to_local_du(soa.track_p0[i], origin)?;
        let (x1, y1) = to_local_du(soa.track_p1[i], origin)?;
        let hw = nm_to_du(Nm(soa.track_width[i].0 / 2))?;
        primitives.push(GpuPrimitive {
            p0_x: x0,
            p0_y: y0,
            p1_x: x1,
            p1_y: y1,
            half_width: hw,
            extra_param: nm_to_du(soa.track_width[i])?, // store full exact width for min-width check
            layer_mask: 1u32 << soa.track_layer[i],
            net_id: soa.track_net[i],
            kind_flags: PRIM_SEGMENT,
            entity_index: i as u32,
            rot_cos_q15: 32_767,
            rot_sin_q15: 0,
        });
    }

    // 2. Vias (both copper barrel + drill radius encoded)
    for i in 0..soa.via_count() {
        let (x, y) = to_local_du(soa.via_pos[i], origin)?;
        let outer_r = nm_to_du(Nm(soa.via_outer_diam[i].0 / 2))?;
        let drill_r = nm_to_du(Nm(soa.via_drill_diam[i].0 / 2))?;
        primitives.push(GpuPrimitive {
            p0_x: x,
            p0_y: y,
            p1_x: x,
            p1_y: y,
            half_width: outer_r,
            extra_param: drill_r,
            layer_mask: soa.via_layer_mask[i].raw(),
            net_id: soa.via_net[i],
            kind_flags: PRIM_VIA | PRIM_FLAG_PLATED_DRILL,
            entity_index: i as u32,
            rot_cos_q15: 32_767,
            rot_sin_q15: 0,
        });
    }

    // 3. Pads (copper pad primitive + separate drill hole primitive when drilled)
    for i in 0..soa.pad_count() {
        let (x, y) = to_local_du(soa.pad_pos[i], origin)?;
        let (cos_q15, sin_q15) = soa.pad_rot[i].cos_sin_q15();
        let drill_flag = if soa.pad_drill[i].is_some() {
            PRIM_FLAG_PLATED_DRILL
        } else {
            0
        };

        match &soa.pad_shape[i] {
            PadShape::Circle { diameter } => {
                let r = nm_to_du(Nm(diameter.0 / 2))?;
                primitives.push(GpuPrimitive {
                    p0_x: x,
                    p0_y: y,
                    p1_x: x,
                    p1_y: y,
                    half_width: r,
                    extra_param: r,
                    layer_mask: soa.pad_layer_mask[i].raw(),
                    net_id: soa.pad_net[i],
                    kind_flags: PRIM_CIRCLE_PAD | drill_flag,
                    entity_index: i as u32,
                    rot_cos_q15: 32_767,
                    rot_sin_q15: 0,
                });
            }
            PadShape::Rect { width, height }
            | PadShape::RoundRect { width, height, .. }
            | PadShape::Oval { width, height } => {
                let hw = nm_to_du(Nm(width.0 / 2))?;
                let hh = nm_to_du(Nm(height.0 / 2))?;
                primitives.push(GpuPrimitive {
                    p0_x: x,
                    p0_y: y,
                    p1_x: x,
                    p1_y: y,
                    half_width: hw,
                    extra_param: hh,
                    layer_mask: soa.pad_layer_mask[i].raw(),
                    net_id: soa.pad_net[i],
                    kind_flags: PRIM_RECT_PAD | drill_flag,
                    entity_index: i as u32,
                    rot_cos_q15: cos_q15,
                    rot_sin_q15: sin_q15,
                });
            }
            PadShape::CustomPolygon { .. } => {
                let b = soa.pad_shape[i].local_bbox();
                let hw = nm_to_du(Nm(b.width().0 / 2))?;
                let hh = nm_to_du(Nm(b.height().0 / 2))?;
                primitives.push(GpuPrimitive {
                    p0_x: x,
                    p0_y: y,
                    p1_x: x,
                    p1_y: y,
                    half_width: hw,
                    extra_param: hh,
                    layer_mask: soa.pad_layer_mask[i].raw(),
                    net_id: soa.pad_net[i],
                    kind_flags: PRIM_RECT_PAD | drill_flag,
                    entity_index: i as u32,
                    rot_cos_q15: cos_q15,
                    rot_sin_q15: sin_q15,
                });
            }
        }

        if let Some(drill) = soa.pad_drill[i] {
            let hole_pos = soa.pad_pos[i] + drill.offset.rotate(soa.pad_rot[i]);
            let (hx, hy) = to_local_du(hole_pos, origin)?;
            let r = nm_to_du(Nm(drill.diameter.0 / 2))?;
            let all_layers = (1u32 << soa.copper_layer_count.max(2)) - 1;
            primitives.push(GpuPrimitive {
                p0_x: hx,
                p0_y: hy,
                p1_x: hx,
                p1_y: hy,
                half_width: r,
                extra_param: r,
                layer_mask: all_layers,
                net_id: soa.pad_net[i],
                kind_flags: PRIM_DRILL_HOLE,
                entity_index: i as u32,
                rot_cos_q15: 32_767,
                rot_sin_q15: 0,
            });
        }
    }

    // 4. RF Antenna Keepout regions
    for i in 0..soa.keepout_kind.len() {
        if soa.keepout_kind[i] == KeepoutKind::RfAntenna {
            let b = soa.keepout_bbox[i];
            let center = b.center();
            let (cx, cy) = to_local_du(center, origin)?;
            let hw = nm_to_du(Nm(b.width().0 / 2))?;
            let hh = nm_to_du(Nm(b.height().0 / 2))?;
            primitives.push(GpuPrimitive {
                p0_x: cx,
                p0_y: cy,
                p1_x: cx,
                p1_y: cy,
                half_width: hw,
                extra_param: hh,
                layer_mask: soa.keepout_layers[i].raw(),
                net_id: 0,
                kind_flags: PRIM_RF_KEEPOUT,
                entity_index: i as u32,
                rot_cos_q15: 32_767,
                rot_sin_q15: 0,
            });
        }
    }

    // 5. Board outline & interior cutout edges for edge-clearance checks
    let mut outline_segments = Vec::new();
    for ring in outline_rings {
        if ring.len() < 2 {
            continue;
        }
        for i in 0..ring.len() {
            let (x0, y0) = to_local_du(ring[i], origin)?;
            let (x1, y1) = to_local_du(ring[(i + 1) % ring.len()], origin)?;
            outline_segments.push(GpuOutlineSeg {
                p0_x: x0,
                p0_y: y0,
                p1_x: x1,
                p1_y: y1,
            });
        }
    }

    let default_stackup = if soa.copper_layer_count >= 4 {
        Stackup::jlcpcb_4l_jlc04161h()
    } else {
        Stackup::jlcpcb_2l_1_6mm_1oz()
    };
    let (copper_thickness_m, dielectric_thickness_m, dielectric_thermal_k, copper_sigma_20c, copper_thermal_k) =
        extract_stackup_physics(&default_stackup);

    Ok(PackedBoardData {
        board_hash: soa.board_hash.clone(),
        origin,
        board_bbox: soa.board_bbox,
        copper_layer_count: soa.copper_layer_count,
        copper_thickness_m,
        dielectric_thickness_m,
        dielectric_thermal_k,
        copper_sigma_20c,
        copper_thermal_k,
        primitives,
        outline_segments,
        filled_zones: Vec::new(),
    })
}

/// Extracts per-layer copper thicknesses and inter-layer dielectric spacings in SI meters.
pub fn extract_stackup_physics(stackup: &Stackup) -> (Vec<f32>, Vec<f32>, f32, f32, f32) {
    let mut cu_thick = Vec::new();
    let mut diel_thick = Vec::new();
    let mut accum_diel_m = 0.0f32;
    let mut seen_first_cu = false;
    let mut diel_k = Stackup::FR4_THERMAL_K;
    let mut cu_sigma = Stackup::CU_SIGMA_20C;
    let mut cu_k = Stackup::CU_THERMAL_K;

    for layer in &stackup.layers {
        let t_m = layer.thickness.to_mm_f64() as f32 * 1e-3;
        match layer.kind {
            LayerKind::Copper => {
                if seen_first_cu {
                    diel_thick.push(accum_diel_m.max(1e-5));
                    accum_diel_m = 0.0;
                }
                seen_first_cu = true;
                cu_thick.push(t_m.max(1e-6));
                cu_sigma = layer.electrical_conductivity;
                cu_k = layer.thermal_conductivity;
            }
            LayerKind::Core | LayerKind::Prepreg => {
                if seen_first_cu {
                    accum_diel_m += t_m;
                    diel_k = layer.thermal_conductivity;
                }
            }
            LayerKind::SolderMask => {}
        }
    }
    if cu_thick.is_empty() {
        cu_thick = vec![35e-6, 35e-6];
        diel_thick = vec![1.53e-3];
    }
    (cu_thick, diel_thick, diel_k, cu_sigma, cu_k)
}
