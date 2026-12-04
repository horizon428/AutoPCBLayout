//! Exact rounded-polygon board outline containment, safe corner anchor solver,
//! and RF antenna keepout zone geometry in local board mm coordinates.

use autopcb_ir::CanonicalBoard;

/// Board outline polygon stored in local mm relative to `board.board_bbox().min`.
#[derive(Clone, Debug)]
pub struct BoardPolygon {
    pub width: f32,
    pub height: f32,
    pub verts: Vec<(f32, f32)>,
}

/// Axis-aligned keepout box in local board mm (blocks BOTH Top and Bottom placement).
#[derive(Clone, Debug)]
pub struct KeepoutBox {
    pub name: String,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    /// Optional component index allowed inside this keepout (e.g., the Antenna `E1` itself!).
    pub owner_comp_idx: Option<usize>,
}

impl KeepoutBox {
    #[inline]
    pub fn overlaps_box(&self, x: f32, y: f32, hw: f32, hh: f32, comp_idx: usize) -> bool {
        if self.owner_comp_idx == Some(comp_idx) {
            return false;
        }
        (x + hw) > self.min_x + 1e-4
            && (x - hw) < self.max_x - 1e-4
            && (y + hh) > self.min_y + 1e-4
            && (y - hh) < self.max_y - 1e-4
    }
}

impl BoardPolygon {
    pub fn from_board(board: &CanonicalBoard) -> Option<Self> {
        let bbox = board.board_bbox()?;
        let bx0 = bbox.min.x.to_mm_f64();
        let by0 = bbox.min.y.to_mm_f64();
        let width = bbox.width().to_mm_f64() as f32;
        let height = bbox.height().to_mm_f64() as f32;

        let mut verts: Vec<(f32, f32)> = board
            .outline
            .outer
            .iter()
            .map(|p| ((p.x.to_mm_f64() - bx0) as f32, (p.y.to_mm_f64() - by0) as f32))
            .collect();

        if verts.len() < 3 {
            verts = vec![(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)];
        }
        Some(Self {
            width,
            height,
            verts,
        })
    }

    /// Standard even-odd ray-casting point-in-polygon test.
    #[inline]
    pub fn contains_point(&self, x: f32, y: f32) -> bool {
        let n = self.verts.len();
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let (xi, yi) = self.verts[i];
            let (xj, yj) = self.verts[j];
            if ((yi > y) != (yj > y))
                && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    /// Minimum Euclidean distance from `(x, y)` to any polygon boundary segment.
    #[inline]
    pub fn min_dist_to_edge(&self, x: f32, y: f32) -> f32 {
        let n = self.verts.len();
        let mut best_d2 = f32::MAX;
        for i in 0..n {
            let (ax, ay) = self.verts[i];
            let (bx, by) = self.verts[(i + 1) % n];
            let dx = bx - ax;
            let dy = by - ay;
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 1e-9 {
                (((x - ax) * dx + (y - ay) * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = ax + t * dx;
            let py = ay + t * dy;
            let d2 = (x - px) * (x - px) + (y - py) * (y - py);
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        best_d2.sqrt()
    }

    /// Returns true iff all 4 corners + 4 edge midpoints of box `[x±hw, y±hh]` lie strictly inside
    /// the real polygon outline with at least `margin_mm` clearance to every edge (including rounded fillets).
    pub fn box_strictly_inside(&self, x: f32, y: f32, hw: f32, hh: f32, margin_mm: f32) -> bool {
        let eps = margin_mm - 1e-3;
        if x - hw < eps || x + hw > self.width - eps || y - hh < eps || y + hh > self.height - eps {
            return false;
        }
        let samples = [
            (x - hw, y - hh),
            (x + hw, y - hh),
            (x + hw, y + hh),
            (x - hw, y + hh),
            (x, y - hh),
            (x, y + hh),
            (x - hw, y),
            (x + hw, y),
        ];
        for (px, py) in samples {
            if !self.contains_point(px, py) {
                return false;
            }
            if margin_mm > 0.01 && self.min_dist_to_edge(px, py) < eps {
                return false;
            }
        }
        true
    }

    /// Computes exact corner mounting-hole anchor coordinates by marching inward from all 4
    /// bounding corners along the 45-degree diagonal until the hole courtyard fits cleanly inside
    /// any corner fillet radius with `margin_mm` board-edge clearance.
    pub fn safe_corner_anchors(&self, hole_hw: f32, hole_hh: f32, margin_mm: f32) -> [(f32, f32); 4] {
        let base_dirs = [
            (0.0f32, 0.0f32, 1.0f32, 1.0f32),
            (self.width, 0.0, -1.0, 1.0),
            (self.width, self.height, -1.0, -1.0),
            (0.0, self.height, 1.0, -1.0),
        ];
        let mut out = [(0.0, 0.0); 4];
        for (idx, (ox, oy, sx, sy)) in base_dirs.into_iter().enumerate() {
            let mut chosen = (
                ox + sx * (hole_hw + margin_mm + 1.0),
                oy + sy * (hole_hh + margin_mm + 1.0),
            );
            // Sweep inward in 0.1 mm increments along diagonal from minimum legal corner offset
            for step in 0..120 {
                let extra = step as f32 * 0.1;
                let cx = ((ox + sx * (hole_hw + margin_mm + extra)) * 10.0).round() * 0.1;
                let cy = ((oy + sy * (hole_hh + margin_mm + extra)) * 10.0).round() * 0.1;
                if self.box_strictly_inside(cx, cy, hole_hw, hole_hh, margin_mm) {
                    chosen = (cx, cy);
                    break;
                }
            }
            out[idx] = chosen;
        }
        out
    }
}
