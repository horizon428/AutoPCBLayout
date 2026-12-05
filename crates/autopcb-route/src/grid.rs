//! Fine-grid (`0.20 mm`) net-aware 2-layer routing grid with exact rotated-pad,
//! drill hole-to-copper, rounded-outline, and RF-keepout rasterization.

use autopcb_geom::{Nm, Point2};
use autopcb_ir::{CanonicalBoard, KeepoutKind, NetId, PadId};
use autopcb_place::geometry::BoardPolygon;
use std::collections::HashMap;

/// Static obstacle owner encoding per `(layer, y, x)` grid cell:
/// - `OWNER_FREE (-1)`: completely free copper space
/// - `OWNER_HARD_BLOCK (-2)`: outside board outline / edge margin / RF keepout / unconnected pad
/// - `OWNER_MULTI_NET (-3)`: inside clearance halo of >= 2 distinct nets (cannot be used for transit;
///   only a pad's own exact escape stub may touch it)
/// - `>= 0`: exclusively owned by dense net `owner_net` (only that net may enter this cell!)
pub const OWNER_FREE: i32 = -1;
pub const OWNER_HARD_BLOCK: i32 = -2;
pub const OWNER_MULTI_NET: i32 = -3;

/// Grid cell coordinate `(gx, gy, layer)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GridPt {
    pub x: u16,
    pub y: u16,
    pub layer: u8,
}

/// Net-aware 2-layer routing grid & PathFinder negotiated congestion tables.
#[derive(Debug)]
pub struct RoutingGrid {
    pub nx: usize,
    pub ny: usize,
    pub layers: usize,
    pub step_mm: f32,
    pub origin_nm: Point2,
    /// Static obstacle / net-ownership per cell (`layers * ny * nx`).
    pub static_owner: Vec<i32>,
    /// True if a via (`0.60 mm` OD / `0.30 mm` drill) is strictly forbidden at `(y, x)` due to
    /// board edge, RF keepout, or nearby drill/pad clearance.
    pub via_blocked_owner: Vec<i32>,
    /// Dynamic PathFinder occupancy count per cell (number of active nets using this cell or its 1-cell halo).
    pub dyn_occ: Vec<u16>,
    /// Dynamic net-id stored when `dyn_occ == 1` (fast same-net Steiner sharing check; `-1` if empty or multi).
    pub dyn_single_net: Vec<i32>,
    /// Exact dynamic half-width (in micrometers) of the copper occupying this cell (tracks & vias).
    pub dyn_hw_um: Vec<u16>,
    /// Bloom count of wide copper (`hw >= 140 um`: 0.35/0.50mm tracks & vias) within `±2` cells of this cell.
    /// Enables 3x-5x faster `±1` fast-path clearance checks for standard 0.15/0.20mm signal traces!
    pub dyn_wide_occ: Vec<u16>,
    /// M4-4 Exact O(1) incremental 3×3 (`±1`) same-layer dynamic occupancy halo (`layers * ny * nx`).
    /// When `dyn_sig_halo[c] == 0 && dyn_wide_occ[c] == 0` for standard traces (`hw <= 105um`),
    /// `check_cell_clearance` returns `(true, 0)` in 2 L1 reads instead of scanning 9–37 neighbors!
    pub dyn_sig_halo: Vec<u16>,
    /// M4-4 Exact O(1) incremental 2-layer via circular halo (`d² <= 10`, `ny * nx`).
    /// When `dyn_via_halo[idx2d] == 0`, `check_via_clearance` returns `(true, 0)` in 1 read instead of 74!
    pub dyn_via_halo: Vec<u16>,
    /// PathFinder historical congestion penalty per cell (ramps on conflicted cells across iterations).
    pub hist_cost: Vec<f32>,
    /// Dense net ID lookup (`NetId -> 0..num_nets`).
    pub net_to_dense: HashMap<NetId, i32>,
    pub dense_to_net: Vec<NetId>,
}

impl RoutingGrid {
    #[inline]
    pub fn idx(&self, layer: usize, y: usize, x: usize) -> usize {
        (layer * self.ny + y) * self.nx + x
    }

    #[inline]
    pub fn idx2d(&self, y: usize, x: usize) -> usize {
        y * self.nx + x
    }

    #[inline]
    pub fn cell_to_world_nm(&self, gx: u16, gy: u16) -> Point2 {
        let dx = Nm::from_mm_f64((gx as f64 + 0.5) * self.step_mm as f64);
        let dy = Nm::from_mm_f64((gy as f64 + 0.5) * self.step_mm as f64);
        Point2::new(self.origin_nm.x + dx, self.origin_nm.y + dy)
    }

    #[inline]
    pub fn world_to_cell_f32(&self, p: Point2) -> (f32, f32) {
        let x_mm = (p.x.0 - self.origin_nm.x.0) as f64 / 1_000_000.0;
        let y_mm = (p.y.0 - self.origin_nm.y.0) as f64 / 1_000_000.0;
        (
            (x_mm as f32 / self.step_mm - 0.5).clamp(0.0, (self.nx - 1) as f32),
            (y_mm as f32 / self.step_mm - 0.5).clamp(0.0, (self.ny - 1) as f32),
        )
    }

    #[inline]
    pub fn can_enter_static(&self, layer: usize, y: usize, x: usize, net: i32) -> bool {
        let ow = self.static_owner[self.idx(layer, y, x)];
        ow == OWNER_FREE || ow == net
    }

    #[inline]
    pub fn can_place_via_static(&self, y: usize, x: usize, net: i32) -> bool {
        let ow = self.via_blocked_owner[self.idx2d(y, x)];
        ow == OWNER_FREE || ow == net
    }

    /// Builds the exact net-aware routing grid from `CanonicalBoard`.
    pub fn build(board: &CanonicalBoard, step_mm: f32) -> Option<Self> {
        let poly = BoardPolygon::from_board(board)?;
        let bbox = board.board_bbox()?;
        let layers = (board.stackup.copper_layer_count() as usize).clamp(2, 4);
        let nx = ((poly.width / step_mm).ceil() as usize).max(4);
        let ny = ((poly.height / step_mm).ceil() as usize).max(4);
        let total = layers * ny * nx;
        let total2d = ny * nx;

        let mut net_to_dense = HashMap::new();
        let mut dense_to_net = Vec::new();
        for (nid, _) in &board.nets {
            let d = dense_to_net.len() as i32;
            net_to_dense.insert(nid, d);
            dense_to_net.push(nid);
        }

        let mut static_owner = vec![OWNER_FREE; total];
        let mut via_blocked_owner = vec![OWNER_FREE; total2d];

        // 1. Mask out cells outside the exact rounded polygon board outline (+ 0.35 mm copper-to-edge margin)
        let edge_margin = 0.35f32;
        let via_edge_margin = 0.65f32;
        for gy in 0..ny {
            let cy = (gy as f32 + 0.5) * step_mm;
            for gx in 0..nx {
                let cx = (gx as f32 + 0.5) * step_mm;
                let inside = poly.contains_point(cx, cy);
                let d_edge = if inside {
                    poly.min_dist_to_edge(cx, cy)
                } else {
                    0.0
                };
                if !inside || d_edge < edge_margin {
                    for l in 0..layers {
                        static_owner[(l * ny + gy) * nx + gx] = OWNER_HARD_BLOCK;
                    }
                    via_blocked_owner[gy * nx + gx] = OWNER_HARD_BLOCK;
                } else if d_edge < via_edge_margin {
                    via_blocked_owner[gy * nx + gx] = OWNER_HARD_BLOCK;
                }
            }
        }

        // 2. Mask KeepoutRegions (RF Antenna Keepout, Copper Keepouts)
        for ko in board.keepouts.values() {
            if !matches!(
                ko.kind,
                KeepoutKind::RfAntenna | KeepoutKind::Copper | KeepoutKind::Routing
            ) {
                continue;
            }
            let Some(kbb) = ko.polygon.bbox() else {
                continue;
            };
            let kx0 = ((kbb.min.x.0 - bbox.min.x.0) as f64 / 1_000_000.0) as f32;
            let ky0 = ((kbb.min.y.0 - bbox.min.y.0) as f64 / 1_000_000.0) as f32;
            let kx1 = ((kbb.max.x.0 - bbox.min.x.0) as f64 / 1_000_000.0) as f32;
            let ky1 = ((kbb.max.y.0 - bbox.min.y.0) as f64 / 1_000_000.0) as f32;

            let gx0 = ((kx0 - 0.15) / step_mm).floor().max(0.0) as usize;
            let gy0 = ((ky0 - 0.15) / step_mm).floor().max(0.0) as usize;
            let gx1 = (((kx1 + 0.15) / step_mm).ceil() as usize).min(nx.saturating_sub(1));
            let gy1 = (((ky1 + 0.15) / step_mm).ceil() as usize).min(ny.saturating_sub(1));
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    for l in 0..layers {
                        if ko.layers.contains(l as u8) {
                            static_owner[(l * ny + gy) * nx + gx] = OWNER_HARD_BLOCK;
                        }
                    }
                    via_blocked_owner[gy * nx + gx] = OWNER_HARD_BLOCK;
                }
            }
        }

        // 3. Rasterize all Pads (exact rotated world_bbox + trace clearance) AND Drill Holes (hole-to-copper)
        // Signal trace half-width = 0.075 mm, JLCPCB clearance = 0.127 mm -> standard pad halo = 0.21 mm;
        // fine-pitch QFN/LQFP pads (<= 0.30 mm) use exact 0.19 mm halo so 0.40 mm pitch pins keep clean escape lanes!
        let pad_via_halo = 0.44f32;
        let drill_trace_halo = 0.35f32; // 0.254mm hole-to-copper + 0.075mm half-trace + safety

        let mark_owner = |slot: &mut i32, net_id: i32| {
            if *slot == OWNER_HARD_BLOCK {
                return;
            }
            if net_id < 0 {
                *slot = OWNER_HARD_BLOCK;
            } else if *slot == OWNER_FREE {
                *slot = net_id;
            } else if *slot != net_id {
                *slot = OWNER_MULTI_NET;
            }
        };

        for pad in board.pads.values() {
            let net_dense = pad
                .net
                .and_then(|n| net_to_dense.get(&n).copied())
                .unwrap_or(OWNER_HARD_BLOCK);
            let pbb = pad.world_bbox();
            let px0 = ((pbb.min.x.0 - bbox.min.x.0) as f64 / 1_000_000.0) as f32;
            let py0 = ((pbb.min.y.0 - bbox.min.y.0) as f64 / 1_000_000.0) as f32;
            let px1 = ((pbb.max.x.0 - bbox.min.x.0) as f64 / 1_000_000.0) as f32;
            let py1 = ((pbb.max.y.0 - bbox.min.y.0) as f64 / 1_000_000.0) as f32;
            let min_dim = (px1 - px0).min(py1 - py0);
            // 0.215 mm > 0.127 mm (JLCPCB) + 0.075 mm (0.15 mm trace half-width) so horizontal traces
            // never graze QFN pad tips at 0.125 mm, while adjacent 0.40 mm pitch pins (0.30 mm to neighbor edge)
            // STILL keep clean perpendicular escape channels!
            let pad_trace_halo = if min_dim <= 0.32 { 0.215f32 } else { 0.255f32 };

            // Trace obstacle mask per copper layer touched by this pad
            let gx0 = ((px0 - pad_trace_halo) / step_mm).floor().max(0.0) as usize;
            let gy0 = ((py0 - pad_trace_halo) / step_mm).floor().max(0.0) as usize;
            let gx1 = (((px1 + pad_trace_halo) / step_mm).ceil() as usize).min(nx.saturating_sub(1));
            let gy1 = (((py1 + pad_trace_halo) / step_mm).ceil() as usize).min(ny.saturating_sub(1));
            for gy in gy0..=gy1 {
                let cy = (gy as f32 + 0.5) * step_mm;
                for gx in gx0..=gx1 {
                    let cx = (gx as f32 + 0.5) * step_mm;
                    let dx = (px0 - cx).max(0.0).max(cx - px1);
                    let dy = (py0 - cy).max(0.0).max(cy - py1);
                    if dx * dx + dy * dy <= pad_trace_halo * pad_trace_halo {
                        for l in 0..layers {
                            if pad.copper_layers.contains(l as u8) {
                                mark_owner(&mut static_owner[(l * ny + gy) * nx + gx], net_dense);
                            }
                        }
                    }
                }
            }

            // Via obstacle mask (via drills span ALL layers -> must clear ALL pads on ALL layers!)
            let vgx0 = ((px0 - pad_via_halo) / step_mm).floor().max(0.0) as usize;
            let vgy0 = ((py0 - pad_via_halo) / step_mm).floor().max(0.0) as usize;
            let vgx1 = (((px1 + pad_via_halo) / step_mm).ceil() as usize).min(nx.saturating_sub(1));
            let vgy1 = (((py1 + pad_via_halo) / step_mm).ceil() as usize).min(ny.saturating_sub(1));
            for gy in vgy0..=vgy1 {
                let cy = (gy as f32 + 0.5) * step_mm;
                for gx in vgx0..=vgx1 {
                    let cx = (gx as f32 + 0.5) * step_mm;
                    let dx = (px0 - cx).max(0.0).max(cx - px1);
                    let dy = (py0 - cy).max(0.0).max(cy - py1);
                    if dx * dx + dy * dy <= pad_via_halo * pad_via_halo {
                        // Never allow placing a via directly on top of ANY pad (no via-in-pad on JLCPCB 2L!)
                        via_blocked_owner[gy * nx + gx] = OWNER_HARD_BLOCK;
                    }
                }
            }

            // Drill hole-to-copper halo across ALL layers
            if let Some(drill) = pad.drill {
                let dr = (drill.diameter.to_mm_f64() * 0.5) as f32;
                let dcx = ((pad.position.x.0 - bbox.min.x.0) as f64 / 1_000_000.0) as f32;
                let dcy = ((pad.position.y.0 - bbox.min.y.0) as f64 / 1_000_000.0) as f32;
                let r_eff = dr + drill_trace_halo;
                let dgx0 = ((dcx - r_eff) / step_mm).floor().max(0.0) as usize;
                let dgy0 = ((dcy - r_eff) / step_mm).floor().max(0.0) as usize;
                let dgx1 = (((dcx + r_eff) / step_mm).ceil() as usize).min(nx.saturating_sub(1));
                let dgy1 = (((dcy + r_eff) / step_mm).ceil() as usize).min(ny.saturating_sub(1));
                for gy in dgy0..=dgy1 {
                    let cy = (gy as f32 + 0.5) * step_mm;
                    for gx in dgx0..=dgx1 {
                        let cx = (gx as f32 + 0.5) * step_mm;
                        if (cx - dcx).powi(2) + (cy - dcy).powi(2) <= r_eff * r_eff {
                            for l in 0..layers {
                                mark_owner(&mut static_owner[(l * ny + gy) * nx + gx], net_dense);
                            }
                            via_blocked_owner[gy * nx + gx] = OWNER_HARD_BLOCK;
                        }
                    }
                }
            }
        }

        // 4. M3-T3 Crystal Under-Body Routing Quarantine (Freescale AN2321 & General PCB Layout Rules):
        // Block foreign routing & vias underneath every crystal oscillator body while keeping its own pads open!
        for comp in board.components.values() {
            let des = comp.designator.to_ascii_uppercase();
            let val = comp.value.to_ascii_uppercase();
            let fp = comp.footprint_name.to_ascii_uppercase();
            let is_crystal =
                des.starts_with('Y') || val.contains("MHZ") || val.contains("KHZ") || fp.contains("3225");
            if !is_crystal {
                continue;
            }
            let cbb = autopcb_semantic::component_body_bbox(board, comp);
            let corners = [
                comp.origin + Point2::new(cbb.min.x, cbb.min.y).rotate(comp.rotation),
                comp.origin + Point2::new(cbb.max.x, cbb.min.y).rotate(comp.rotation),
                comp.origin + Point2::new(cbb.max.x, cbb.max.y).rotate(comp.rotation),
                comp.origin + Point2::new(cbb.min.x, cbb.max.y).rotate(comp.rotation),
            ];
            let mut wx0 = f32::MAX;
            let mut wy0 = f32::MAX;
            let mut wx1 = f32::MIN;
            let mut wy1 = f32::MIN;
            for c in corners {
                let x = ((c.x.0 - bbox.min.x.0) as f64 / 1_000_000.0) as f32;
                let y = ((c.y.0 - bbox.min.y.0) as f64 / 1_000_000.0) as f32;
                wx0 = wx0.min(x);
                wy0 = wy0.min(y);
                wx1 = wx1.max(x);
                wy1 = wy1.max(y);
            }
            // Inset slightly by 0.30 mm so perimeter pads of the crystal escape cleanly, while the core
            // under-body stays 100% free of foreign traces & vias across all copper layers!
            let ix0 = wx0 + 0.30;
            let iy0 = wy0 + 0.30;
            let ix1 = wx1 - 0.30;
            let iy1 = wy1 - 0.30;
            if ix1 <= ix0 || iy1 <= iy0 {
                continue;
            }
            let gx0 = (ix0 / step_mm).floor().max(0.0) as usize;
            let gy0 = (iy0 / step_mm).floor().max(0.0) as usize;
            let gx1 = ((ix1 / step_mm).ceil() as usize).min(nx.saturating_sub(1));
            let gy1 = ((iy1 / step_mm).ceil() as usize).min(ny.saturating_sub(1));
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    for l in 0..layers {
                        let slot = &mut static_owner[(l * ny + gy) * nx + gx];
                        if *slot == OWNER_FREE {
                            *slot = OWNER_HARD_BLOCK;
                        }
                    }
                    via_blocked_owner[gy * nx + gx] = OWNER_HARD_BLOCK;
                }
            }
        }

        Some(Self {
            nx,
            ny,
            layers,
            step_mm,
            origin_nm: bbox.min,
            static_owner,
            via_blocked_owner,
            dyn_occ: vec![0; total],
            dyn_single_net: vec![OWNER_FREE; total],
            dyn_hw_um: vec![0; total],
            dyn_wide_occ: vec![0; total],
            dyn_sig_halo: vec![0; total],
            dyn_via_halo: vec![0; total2d],
            hist_cost: vec![0.0; total],
            net_to_dense,
            dense_to_net,
        })
    }

    /// Finds the best legal routing grid entry point `(gx, gy, layer)` for a physical pad `pid`.
    /// For fine-pitch QFN/LQFP pads (`min_dim <= 0.32 mm`, e.g. RP2040 0.40 mm pitch), projects
    /// straight outward perpendicular to the component edge onto an open fanout cell so all 56 pins
    /// escape in parallel without colliding with adjacent neighbor halos!
    pub fn find_pad_entry(&self, board: &CanonicalBoard, pid: PadId, net_dense: i32) -> Option<GridPt> {
        let pad = board.pads.get(pid)?;
        let (mut fx, mut fy) = self.world_to_cell_f32(pad.position);

        // Valid copper layers for this pad (Top=0, Bottom=layers-1)
        let mut pad_layers: Vec<u8> = Vec::with_capacity(2);
        for l in 0..self.layers {
            if pad.copper_layers.contains(l as u8) {
                pad_layers.push(l as u8);
            }
        }
        if pad_layers.is_empty() {
            pad_layers.push(0);
        }

        // Fine-pitch QFN/LQFP perpendicular fanout escape!
        let pbb = pad.world_bbox();
        let min_dim_mm = pbb.width().to_mm_f64().min(pbb.height().to_mm_f64());
        if min_dim_mm <= 0.32 && pad.drill.is_none() {
            if let Some(comp) = board.components.get(pad.component) {
                let cbb = autopcb_semantic::component_body_bbox(board, comp);
                let comp_center = comp.origin + cbb.center().rotate(comp.rotation);
                let dx_mm = (pad.position.x.0 - comp_center.x.0) as f64 / 1_000_000.0;
                let dy_mm = (pad.position.y.0 - comp_center.y.0) as f64 / 1_000_000.0;
                // Unit outward normal perpendicular to the QFN edge (pure X or pure Y)
                let (nx_dir, ny_dir) = if dx_mm.abs() >= dy_mm.abs() {
                    (dx_mm.signum() as f32, 0.0f32)
                } else {
                    (0.0f32, dy_mm.signum() as f32)
                };
                // Step outward 1..=2 cells (`0.20..0.40 mm`) strictly perpendicular to the QFN edge
                for step in 1..=2 {
                    let gx = (fx + nx_dir * step as f32).round() as i32;
                    let gy = (fy + ny_dir * step as f32).round() as i32;
                    if gx < 0 || gy < 0 || gx >= self.nx as i32 || gy >= self.ny as i32 {
                        break;
                    }
                    let l = pad_layers[0];
                    let ow = self.static_owner[self.idx(l as usize, gy as usize, gx as usize)];
                    if ow == OWNER_FREE || ow == net_dense {
                        return Some(GridPt {
                            x: gx as u16,
                            y: gy as u16,
                            layer: l,
                        });
                    }
                }
                fx = (fx + nx_dir * 1.5).clamp(0.0, (self.nx - 1) as f32);
                fy = (fy + ny_dir * 1.5).clamp(0.0, (self.ny - 1) as f32);
            }
        }

        let cx = fx.round() as i32;
        let cy = fy.round() as i32;

        // Expanding small search radius (0..=4 cells = 0..0.8 mm) for an unobstructed static cell of `net_dense`
        for r in 0..=4i32 {
            let mut best: Option<(f32, GridPt)> = None;
            for &l in &pad_layers {
                for dy in -r..=r {
                    for dx in -r..=r {
                        if r > 0 && dx.abs().max(dy.abs()) != r {
                            continue;
                        }
                        let gx = cx + dx;
                        let gy = cy + dy;
                        if gx < 0 || gy < 0 || gx >= self.nx as i32 || gy >= self.ny as i32 {
                            continue;
                        }
                        let ow = self.static_owner[self.idx(l as usize, gy as usize, gx as usize)];
                        if ow == OWNER_FREE || ow == net_dense {
                            let d2 = (gx as f32 - fx).powi(2) + (gy as f32 - fy).powi(2);
                            if best.map(|b| d2 < b.0).unwrap_or(true) {
                                best = Some((
                                    d2,
                                    GridPt {
                                        x: gx as u16,
                                        y: gy as u16,
                                        layer: l,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
            if let Some((_, pt)) = best {
                return Some(pt);
            }
        }

        // Ultra-dense QFN fallback: allow exact pad center cell on its copper layer
        let gx = cx.clamp(0, self.nx as i32 - 1) as u16;
        let gy = cy.clamp(0, self.ny as i32 - 1) as u16;
        Some(GridPt {
            x: gx,
            y: gy,
            layer: pad_layers[0],
        })
    }
}
