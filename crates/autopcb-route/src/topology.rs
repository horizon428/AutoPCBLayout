//! M3-T2 High-Speed Signal Topology Synthesizer (`topology.rs`).
//!
//! Replaces one-size-fits-all Minimum Spanning Trees (MST) with physics-appropriate multi-load
//! interconnect topologies derived from Howard Johnson Ch. 12 (§12.9–12.10) & Hall/Hall/McCall Ch. 4.8:
//! - **PointToPoint**: 2-pin direct transmission line.
//! - **FlyByDaisyChain**: Source-anchored open Hamiltonian path (Nearest-Neighbor + exact 2-Opt)
//!   for high-speed multi-drop buses (QSPI/SPI/SDIO/I2C/UART), eliminating resonant T-branch stubs!
//! - **BalancedTree**: Hub/source-rooted balanced tree for multi-load clock distributions,
//!   minimizing leaf-to-leaf arrival skew rather than forming asymmetric "hairball" tees.
//! - **SteinerMst**: Classic Prim MST for power trunks and slow P3 digital nets.

use crate::grid::GridPt;
use autopcb_ir::{CanonicalBoard, NetId, PadId};
use autopcb_semantic::{ComponentRole, PriorityTier, SemanticAnalysis};
use serde::{Deserialize, Serialize};

/// Synthesized interconnect topology class for a signal net.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalTopologyKind {
    PointToPoint,
    FlyByDaisyChain,
    BalancedTree,
    SteinerMst,
}

/// Classifies the ideal physical topology for a net and returns ordered `(src_idx, dst_idx)`
/// routing connection pairs indexing `entries` / `pad_ids`.
pub fn synthesize_net_topology(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    net_id: NetId,
    net_name: &str,
    tier: PriorityTier,
    pad_ids: &[PadId],
    entries: &[GridPt],
) -> (SignalTopologyKind, Vec<(usize, usize)>) {
    let m = entries.len();
    if m < 2 {
        return (SignalTopologyKind::PointToPoint, Vec::new());
    }
    if m == 2 {
        return (SignalTopologyKind::PointToPoint, vec![(0, 1)]);
    }

    let u = net_name.to_ascii_uppercase();
    let is_pwr = semantics.power_nets.contains(&net_id);
    let is_clk = u.contains("CLK")
        || u.contains("SCLK")
        || u.contains("XIN")
        || u.contains("XOUT")
        || u.contains("XTAL");
    let is_highspeed_bus = !is_pwr
        && (tier == PriorityTier::P0CriticalSiRf
            || tier == PriorityTier::P2BusInterface
            || u.contains("QSPI")
            || u.contains("SPI")
            || u.contains("SDIO")
            || u.contains("SCL")
            || u.contains("SDA")
            || u.contains("SWD")
            || u.contains("USIM"));

    let root = select_driver_root_index(board, semantics, pad_ids, is_clk);

    if is_clk && m <= 8 {
        // Howard Johnson §12.9 & Hall §4.8: balanced source-rooted clock tree (avoid asymmetric daisy/hairball)
        let pairs = build_balanced_clock_tree(entries, root);
        (SignalTopologyKind::BalancedTree, pairs)
    } else if is_highspeed_bus && m <= 12 {
        // Howard Johnson §12.10: source-anchored Fly-By Daisy-Chain (Hamiltonian path, zero T-stubs!)
        let pairs = build_flyby_daisy_chain(entries, root);
        (SignalTopologyKind::FlyByDaisyChain, pairs)
    } else {
        let pairs = build_prim_mst(entries);
        (SignalTopologyKind::SteinerMst, pairs)
    }
}

/// Identifies the most likely driving source pin index among `pad_ids` (Crystal > MCU > RF > Active IC).
fn select_driver_root_index(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    pad_ids: &[PadId],
    prefer_crystal: bool,
) -> usize {
    let mut best_idx = 0usize;
    let mut best_score = -1i32;
    for (idx, &pid) in pad_ids.iter().enumerate() {
        let Some(pad) = board.pads.get(pid) else {
            continue;
        };
        let role = semantics
            .components
            .get(&pad.component)
            .map(|c| c.role)
            .unwrap_or(ComponentRole::Passive);
        let is_hub = semantics.hub_component == Some(pad.component);
        let score = match role {
            ComponentRole::Crystal if prefer_crystal => 100,
            ComponentRole::Mcu if is_hub => 95,
            ComponentRole::Mcu => 90,
            ComponentRole::RfModule => 80,
            ComponentRole::PowerIc => 70,
            ComponentRole::GeneralIc | ComponentRole::Memory => 60,
            ComponentRole::EdgeConnector => 50,
            _ => 10,
        };
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    best_idx
}

#[inline]
fn octilinear_dist(a: GridPt, b: GridPt) -> f64 {
    let dx = (a.x as i32 - b.x as i32).abs() as f64;
    let dy = (a.y as i32 - b.y as i32).abs() as f64;
    dx.max(dy) + 0.414_213_56 * dx.min(dy)
}

/// Source-anchored Fly-By Daisy-Chain via Nearest-Neighbor + full open-path 2-Opt refinement.
/// Produces a single stub-free chain `order[0] -> order[1] -> ... -> order[m-1]` rooted at `root`.
pub fn build_flyby_daisy_chain(entries: &[GridPt], root: usize) -> Vec<(usize, usize)> {
    let m = entries.len();
    if m < 2 {
        return Vec::new();
    }
    let mut visited = vec![false; m];
    let mut order = Vec::with_capacity(m);
    let mut cur = root.min(m - 1);
    visited[cur] = true;
    order.push(cur);

    for _ in 1..m {
        let mut best_next = None;
        let mut best_d = f64::MAX;
        for (j, &vis) in visited.iter().enumerate() {
            if vis {
                continue;
            }
            let d = octilinear_dist(entries[cur], entries[j]);
            if d < best_d {
                best_d = d;
                best_next = Some(j);
            }
        }
        if let Some(nxt) = best_next {
            visited[nxt] = true;
            order.push(nxt);
            cur = nxt;
        }
    }

    // Exact open-path 2-Opt keeping `order[0] == root` fixed: eliminates any crossing/backtracking!
    let mut improved = true;
    let mut passes = 0u32;
    while improved && passes < 24 {
        improved = false;
        passes += 1;
        for i in 1..(m.saturating_sub(1)) {
            for j in (i + 1)..m {
                let before = octilinear_dist(entries[order[i - 1]], entries[order[i]])
                    + if j + 1 < m {
                        octilinear_dist(entries[order[j]], entries[order[j + 1]])
                    } else {
                        0.0
                    };
                let after = octilinear_dist(entries[order[i - 1]], entries[order[j]])
                    + if j + 1 < m {
                        octilinear_dist(entries[order[i]], entries[order[j + 1]])
                    } else {
                        0.0
                    };
                if after + 1e-6 < before {
                    order[i..=j].reverse();
                    improved = true;
                }
            }
        }
    }

    order.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Source-rooted Balanced Clock Tree (Howard Johnson §12.9 / Hall §4.8):
/// - For 3 pins (`root + 2 loads`): symmetric star from `root` to both loads (eliminates long stub
///   on the closer load and allows Balanced-T matching).
/// - For 4..8 pins: partitions loads around `root` into balanced angular halves and connects
///   each sub-cluster cleanly so max-to-min root path skew is minimized!
pub fn build_balanced_clock_tree(entries: &[GridPt], root: usize) -> Vec<(usize, usize)> {
    let m = entries.len();
    if m < 2 {
        return Vec::new();
    }
    let root = root.min(m - 1);
    if m <= 4 {
        // Direct balanced star from clock driver to 2..3 receivers (each branch easily length-matched!)
        return (0..m).filter(|&i| i != root).map(|i| (root, i)).collect();
    }

    // For 5..8 pins: split loads into 2 balanced angular sectors around `root` and build a shallow
    // 2-branch balanced tree (root -> closest load in each sector -> remaining loads in sector).
    let rx = entries[root].x as f64;
    let ry = entries[root].y as f64;
    let mut loads: Vec<(usize, f64)> = (0..m)
        .filter(|&i| i != root)
        .map(|i| {
            let ang = (entries[i].y as f64 - ry).atan2(entries[i].x as f64 - rx);
            (i, ang)
        })
        .collect();
    loads.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mid = loads.len() / 2;
    let mut pairs = Vec::with_capacity(m - 1);
    for half in [&loads[..mid], &loads[mid..]] {
        if half.is_empty() {
            continue;
        }
        // Pick closest load to root as sub-branch pivot
        let pivot = half
            .iter()
            .min_by(|a, b| {
                octilinear_dist(entries[root], entries[a.0])
                    .total_cmp(&octilinear_dist(entries[root], entries[b.0]))
            })
            .unwrap()
            .0;
        pairs.push((root, pivot));
        for &(leaf, _) in half {
            if leaf != pivot {
                pairs.push((pivot, leaf));
            }
        }
    }
    pairs
}

/// Classic Prim Minimum Spanning Tree (for power trunks & slow P3 standard nets).
pub fn build_prim_mst(entries: &[GridPt]) -> Vec<(usize, usize)> {
    let m = entries.len();
    if m < 2 {
        return Vec::new();
    }
    let mut in_tree = vec![false; m];
    in_tree[0] = true;
    let mut pairs = Vec::with_capacity(m - 1);
    for _ in 1..m {
        let mut best = (0usize, 0usize, i32::MAX);
        for i in 0..m {
            if !in_tree[i] {
                continue;
            }
            for j in 0..m {
                if in_tree[j] {
                    continue;
                }
                let d = (entries[i].x as i32 - entries[j].x as i32).abs()
                    + (entries[i].y as i32 - entries[j].y as i32).abs();
                if d < best.2 {
                    best = (i, j, d);
                }
            }
        }
        in_tree[best.1] = true;
        pairs.push((best.0, best.1));
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flyby_2opt_produces_stub_free_monotonic_chain() {
        // Root at x=0, loads scrambled at x=30, 10, 20 -> Fly-By 2-Opt MUST visit 0 -> 10 -> 20 -> 30!
        let pts = vec![
            GridPt { x: 0, y: 0, layer: 0 },
            GridPt { x: 30, y: 0, layer: 0 },
            GridPt { x: 10, y: 0, layer: 0 },
            GridPt { x: 20, y: 0, layer: 0 },
        ];
        let pairs = build_flyby_daisy_chain(&pts, 0);
        assert_eq!(pairs, vec![(0, 2), (2, 3), (3, 1)]);
    }

    #[test]
    fn balanced_clock_tree_roots_at_driver_without_long_chain() {
        let pts = vec![
            GridPt { x: 10, y: 10, layer: 0 }, // driver
            GridPt { x: 20, y: 10, layer: 0 }, // load A
            GridPt { x: 0, y: 10, layer: 0 },  // load B
        ];
        let pairs = build_balanced_clock_tree(&pts, 0);
        assert_eq!(pairs, vec![(0, 1), (0, 2)]);
    }
}
