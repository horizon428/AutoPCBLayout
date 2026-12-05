//! Quality-Diversity (MAP-Elites) + Many-Objective NSGA-III Pareto Archive Engine (`qd_archive.rs`).
//!
//! Pure-Rust, zero-dependency, deterministic implementation of:
//! 1. **Fast Non-Dominated Sorting** (Deb et al., 2002) partitioning candidate objective vectors
//!    into exact Pareto fronts `F_0, F_1, ...`.
//! 2. **Das-Dennis Uniform Simplex Reference Directions** (Deb & Jain, 2014) generating all
//!    `C(H + M - 1, M - 1)` unit-simplex rays on the `(M - 1)`-hyperplane.
//! 3. **NSGA-III Adaptive Normalization & Perpendicular-Distance Niching**:
//!    - Ideal point subtraction (`z_min`)
//!    - Achievement Scalarizing Function (ASF) extreme-point hyperplane intercepts (with
//!      pivoted Gaussian elimination and degenerate-case nadir fallback)
//!    - Exact perpendicular Euclidean distance association `d_perp(f', w)`
//!    - Niche-count-minimum preservation across the critical front `F_l`
//! 4. **MAP-Elites Behavioral Niche Grid Archive** (Mouret & Clune, 2015):
//!    - Quantizes multi-dimensional behavioral descriptors into a fixed grid of niches
//!    - Keeps the strictly highest-fitness elite per behavioral niche
//!    - Tracks Coverage %, QD-Score, and curiosity-weighted stepping-stone parent selection
//!      so closed-loop optimization never collapses prematurely into a single local basin.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Exact Pareto dominance test for minimization across `M` objectives.
/// Returns `true` iff `a[m] <= b[m]` for all `m` and `a[m] < b[m]` for at least one `m`.
#[inline]
pub fn dominates<const M: usize>(a: &[f64; M], b: &[f64; M]) -> bool {
    let mut strictly_better = false;
    for m in 0..M {
        if a[m] > b[m] + 1e-12 {
            return false;
        }
        if a[m] + 1e-12 < b[m] {
            strictly_better = true;
        }
    }
    strictly_better
}

/// Exact Deb et al. (2002) Fast Non-Dominated Sorting for minimization objectives.
/// Returns Pareto fronts `[F_0, F_1, ...]` where `F_0` is the exact non-dominated frontier.
pub fn fast_non_dominated_sort<const M: usize>(objectives: &[[f64; M]]) -> Vec<Vec<usize>> {
    let n = objectives.len();
    if n == 0 {
        return Vec::new();
    }

    let mut dominated_by: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut domination_count: Vec<usize> = vec![0; n];
    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut first_front: Vec<usize> = Vec::new();

    for p in 0..n {
        for q in (p + 1)..n {
            if dominates(&objectives[p], &objectives[q]) {
                dominated_by[p].push(q);
                domination_count[q] += 1;
            } else if dominates(&objectives[q], &objectives[p]) {
                dominated_by[q].push(p);
                domination_count[p] += 1;
            }
        }
    }

    for (p, &cnt) in domination_count.iter().enumerate() {
        if cnt == 0 {
            first_front.push(p);
        }
    }
    if first_front.is_empty() {
        first_front.extend(0..n);
    }
    fronts.push(first_front);

    let mut current = 0usize;
    while current < fronts.len() {
        let mut next_front: Vec<usize> = Vec::new();
        for &p in &fronts[current] {
            for &q in &dominated_by[p] {
                if domination_count[q] > 0 {
                    domination_count[q] -= 1;
                    if domination_count[q] == 0 {
                        next_front.push(q);
                    }
                }
            }
        }
        if next_front.is_empty() {
            break;
        }
        next_front.sort_unstable();
        fronts.push(next_front);
        current += 1;
    }

    fronts
}

/// Generates all Das-Dennis (1998) uniform simplex reference directions in `M` objectives
/// with `divisions = H` subdivisions along each axis (`C(H + M - 1, M - 1)` points).
pub fn das_dennis_reference_directions<const M: usize>(divisions: usize) -> Vec<[f64; M]> {
    if M == 0 {
        return Vec::new();
    }
    let h = divisions.max(1);
    let mut out = Vec::new();
    let mut cur = [0usize; M];
    das_dennis_recurse::<M>(0, h, h, &mut cur, &mut out);
    out
}

fn das_dennis_recurse<const M: usize>(
    axis: usize,
    remaining: usize,
    total_h: usize,
    cur: &mut [usize; M],
    out: &mut Vec<[f64; M]>,
) {
    if axis + 1 == M {
        cur[axis] = remaining;
        let mut dir = [0.0f64; M];
        let inv = 1.0 / (total_h as f64);
        for m in 0..M {
            dir[m] = (cur[m] as f64) * inv;
        }
        out.push(dir);
        return;
    }
    for v in 0..=remaining {
        cur[axis] = v;
        das_dennis_recurse::<M>(axis + 1, remaining - v, total_h, cur, out);
    }
}

/// Result of NSGA-III many-objective sorting, adaptive normalization, and reference-point niching.
#[derive(Clone, Debug)]
pub struct Nsga3Selection<const M: usize> {
    /// All indices on the exact non-dominated Pareto front `F_0`.
    pub pareto_front: Vec<usize>,
    /// Up to `k` selected indices in NSGA-III priority order (front rank + niche diversity).
    pub selected: Vec<usize>,
    /// Pareto knee point index on `F_0` (closest normalized point to utopian ideal `0`).
    pub knee_index: Option<usize>,
    /// Best index on `F_0` for each individual objective axis `m in 0..M`.
    pub axis_extremes: [Option<usize>; M],
    /// Reference-point index associated with every input candidate `0..N`.
    pub associated_ref: Vec<usize>,
    /// Perpendicular distance `d_perp` to the associated reference ray for every input candidate.
    pub perp_distance: Vec<f64>,
    /// Ideal point `z_min` across all candidates.
    pub ideal_point: [f64; M],
    /// Normalization intercepts `a_m` used to map objectives to `[0, 1]^M`.
    pub intercepts: [f64; M],
}

/// Executes exact NSGA-III selection (Deb & Jain, 2014) on `objectives` (all minimized),
/// returning up to `k` maximally diverse Pareto-optimal indices plus knee & axis extremes.
pub fn nsga3_select<const M: usize>(
    objectives: &[[f64; M]],
    k: usize,
    divisions: usize,
) -> Nsga3Selection<M> {
    let n = objectives.len();
    if n == 0 || M == 0 {
        return Nsga3Selection {
            pareto_front: Vec::new(),
            selected: Vec::new(),
            knee_index: None,
            axis_extremes: [None; M],
            associated_ref: Vec::new(),
            perp_distance: Vec::new(),
            ideal_point: [0.0; M],
            intercepts: [1.0; M],
        };
    }

    let fronts = fast_non_dominated_sort(objectives);
    let pareto_front = fronts.first().cloned().unwrap_or_default();
    let ref_dirs = das_dennis_reference_directions::<M>(divisions);

    // 1. Ideal point z_min across all candidates
    let mut ideal = [f64::INFINITY; M];
    let mut max_vals = [f64::NEG_INFINITY; M];
    for obj in objectives {
        for m in 0..M {
            if obj[m] < ideal[m] {
                ideal[m] = obj[m];
            }
            if obj[m] > max_vals[m] {
                max_vals[m] = obj[m];
            }
        }
    }

    // Translated objectives f'_i = f_i - z_min
    let translated: Vec<[f64; M]> = objectives
        .iter()
        .map(|obj| {
            let mut t = [0.0f64; M];
            for m in 0..M {
                t[m] = (obj[m] - ideal[m]).max(0.0);
            }
            t
        })
        .collect();

    // 2. Adaptive hyperplane intercepts via ASF extreme points (Deb & Jain, Section IV-B)
    let intercepts = compute_nsga3_intercepts(&translated, &pareto_front, &ideal, &max_vals);

    // Normalized objectives f^n_{i,m} = (f_{i,m} - z_min_m) / a_m
    let normalized: Vec<[f64; M]> = translated
        .iter()
        .map(|t| {
            let mut u = [0.0f64; M];
            for m in 0..M {
                u[m] = t[m] / intercepts[m].max(1e-9);
            }
            u
        })
        .collect();

    // 3. Associate every candidate with its closest Das-Dennis reference ray via perpendicular distance
    let mut associated_ref = vec![0usize; n];
    let mut perp_distance = vec![f64::INFINITY; n];
    for i in 0..n {
        let mut best_r = 0usize;
        let mut best_d = f64::INFINITY;
        for (ri, w) in ref_dirs.iter().enumerate() {
            let d = perpendicular_distance(&normalized[i], w);
            if d < best_d {
                best_d = d;
                best_r = ri;
            }
        }
        associated_ref[i] = best_r;
        perp_distance[i] = best_d;
    }

    // 4. Identify Pareto knee point & per-axis extremes on F_0
    let knee_index = pareto_front.iter().copied().min_by(|&a, &b| {
        let da: f64 = normalized[a].iter().map(|v| v * v).sum();
        let db: f64 = normalized[b].iter().map(|v| v * v).sum();
        da.total_cmp(&db).then_with(|| a.cmp(&b))
    });

    let mut axis_extremes = [None; M];
    for (m, slot) in axis_extremes.iter_mut().enumerate() {
        *slot = pareto_front.iter().copied().min_by(|&a, &b| {
            objectives[a][m]
                .total_cmp(&objectives[b][m])
                .then_with(|| {
                    let na: f64 = normalized[a].iter().sum();
                    let nb: f64 = normalized[b].iter().sum();
                    na.total_cmp(&nb)
                })
                .then_with(|| a.cmp(&b))
        });
    }

    // 5. Fill selected set up to `target_k` front-by-front, applying NSGA-III niching on the split front
    let target_k = k.min(n);
    let mut selected: Vec<usize> = Vec::with_capacity(target_k);
    let mut niche_counts: Vec<usize> = vec![0; ref_dirs.len()];

    for front in &fronts {
        if selected.len() >= target_k {
            break;
        }
        if selected.len() + front.len() <= target_k {
            // Take the entire front, ordered deterministically by normalized distance to ideal
            let mut sorted_front = front.clone();
            sorted_front.sort_by(|&a, &b| {
                let da: f64 = normalized[a].iter().map(|v| v * v).sum();
                let db: f64 = normalized[b].iter().map(|v| v * v).sum();
                da.total_cmp(&db).then_with(|| a.cmp(&b))
            });
            for idx in sorted_front {
                selected.push(idx);
                niche_counts[associated_ref[idx]] += 1;
            }
        } else {
            // Critical front F_l: Deb & Jain Algorithm 4 (Niche-Preservation Operation)
            let needed = target_k - selected.len();
            let mut remaining: Vec<usize> = front.clone();
            let mut excluded_refs = vec![false; ref_dirs.len()];

            for _ in 0..needed {
                if remaining.is_empty() {
                    break;
                }
                // Find minimum niche count among active reference directions
                let mut min_rho = usize::MAX;
                let mut chosen_ref = None;
                for r in 0..ref_dirs.len() {
                    if excluded_refs[r] {
                        continue;
                    }
                    if niche_counts[r] < min_rho {
                        min_rho = niche_counts[r];
                        chosen_ref = Some(r);
                    }
                }
                let Some(r) = chosen_ref else {
                    // Fallback: all reference rays exhausted -> pick closest remaining point to ideal
                    if let Some((pos, &idx)) = remaining.iter().enumerate().min_by(|(_, &a), (_, &b)| {
                        let da: f64 = normalized[a].iter().map(|v| v * v).sum();
                        let db: f64 = normalized[b].iter().map(|v| v * v).sum();
                        da.total_cmp(&db)
                    }) {
                        remaining.swap_remove(pos);
                        selected.push(idx);
                    }
                    continue;
                };

                // Candidates in F_l associated with reference ray `r`
                let mut best_pos: Option<usize> = None;
                let mut best_key: (f64, f64, usize) = (f64::INFINITY, f64::INFINITY, usize::MAX);
                for (pos, &idx) in remaining.iter().enumerate() {
                    if associated_ref[idx] == r {
                        let norm_l2: f64 = normalized[idx].iter().map(|v| v * v).sum();
                        let key = (perp_distance[idx], norm_l2, idx);
                        if key.0 < best_key.0
                            || ((key.0 - best_key.0).abs() <= 1e-12 && key.1 < best_key.1)
                            || ((key.0 - best_key.0).abs() <= 1e-12
                                && (key.1 - best_key.1).abs() <= 1e-12
                                && key.2 < best_key.2)
                        {
                            best_key = key;
                            best_pos = Some(pos);
                        }
                    }
                }

                if let Some(pos) = best_pos {
                    let idx = remaining.swap_remove(pos);
                    selected.push(idx);
                    niche_counts[r] += 1;
                } else {
                    // No candidate in F_l associated with ray `r` -> exclude `r` for this critical front
                    excluded_refs[r] = true;
                    // Re-attempt this pick without consuming `needed`
                    // (Do a bounded loop by checking if any un-excluded ref exists)
                    let mut picked = false;
                    while !picked {
                        let mut next_rho = usize::MAX;
                        let mut next_ref = None;
                        for rr in 0..ref_dirs.len() {
                            if !excluded_refs[rr] && niche_counts[rr] < next_rho {
                                next_rho = niche_counts[rr];
                                next_ref = Some(rr);
                            }
                        }
                        let Some(rr) = next_ref else {
                            if let Some((pos, &idx)) =
                                remaining.iter().enumerate().min_by(|(_, &a), (_, &b)| {
                                    perp_distance[a].total_cmp(&perp_distance[b])
                                })
                            {
                                remaining.swap_remove(pos);
                                selected.push(idx);
                            }
                            break;
                        };
                        let mut bpos = None;
                        let mut bd = f64::INFINITY;
                        for (pos, &idx) in remaining.iter().enumerate() {
                            if associated_ref[idx] == rr && perp_distance[idx] < bd {
                                bd = perp_distance[idx];
                                bpos = Some(pos);
                            }
                        }
                        if let Some(pos) = bpos {
                            let idx = remaining.swap_remove(pos);
                            selected.push(idx);
                            niche_counts[rr] += 1;
                            picked = true;
                        } else {
                            excluded_refs[rr] = true;
                        }
                    }
                }
            }
            break;
        }
    }

    Nsga3Selection {
        pareto_front,
        selected,
        knee_index,
        axis_extremes,
        associated_ref,
        perp_distance,
        ideal_point: ideal,
        intercepts,
    }
}

/// Computes perpendicular Euclidean distance from point `p` to ray `w` through the origin.
#[inline]
fn perpendicular_distance<const M: usize>(p: &[f64; M], w: &[f64; M]) -> f64 {
    let mut dot_pw = 0.0f64;
    let mut dot_ww = 0.0f64;
    for m in 0..M {
        dot_pw += p[m] * w[m];
        dot_ww += w[m] * w[m];
    }
    if dot_ww <= 1e-18 {
        return f64::INFINITY;
    }
    let proj = dot_pw / dot_ww;
    let mut dist2 = 0.0f64;
    for m in 0..M {
        let diff = p[m] - proj * w[m];
        dist2 += diff * diff;
    }
    dist2.sqrt()
}

/// Computes NSGA-III adaptive normalization intercepts `a_m` using ASF extreme points and
/// `M x M` Gaussian elimination, falling back smoothly to the observed range when degenerate.
fn compute_nsga3_intercepts<const M: usize>(
    translated: &[[f64; M]],
    pareto_front: &[usize],
    ideal: &[f64; M],
    max_vals: &[f64; M],
) -> [f64; M] {
    let mut fallback = [1.0f64; M];
    for m in 0..M {
        let span = max_vals[m] - ideal[m];
        fallback[m] = if span > 1e-9 { span } else { 1.0 };
    }

    let pool: Vec<usize> = if pareto_front.len() >= M {
        pareto_front.to_vec()
    } else {
        (0..translated.len()).collect()
    };
    if pool.len() < M {
        return fallback;
    }

    // Find ASF extreme point z^e_j for each axis j in 0..M
    let mut extreme_mat = [[0.0f64; M]; M];
    let mut extreme_indices = [0usize; M];
    for j in 0..M {
        let mut best_i = pool[0];
        let mut best_asf = f64::INFINITY;
        for &i in &pool {
            let mut asf = f64::NEG_INFINITY;
            for (m, &val) in translated[i].iter().enumerate() {
                let w = if m == j { 1.0 } else { 1e-6 };
                let ratio = val / w;
                if ratio > asf {
                    asf = ratio;
                }
            }
            if asf < best_asf {
                best_asf = asf;
                best_i = i;
            }
        }
        extreme_indices[j] = best_i;
        extreme_mat[j] = translated[best_i];
    }

    // Check that extreme points are distinct
    for a in 0..M {
        for b in (a + 1)..M {
            if extreme_indices[a] == extreme_indices[b] {
                return fallback;
            }
        }
    }

    // Solve E * u = 1 -> intercepts a_m = 1 / u_m
    if let Some(u) = solve_linear_system::<M>(extreme_mat, [1.0; M]) {
        let mut intercepts = [0.0f64; M];
        for m in 0..M {
            if !u[m].is_finite() || u[m] <= 1e-9 {
                return fallback;
            }
            let intercept = 1.0 / u[m];
            if !intercept.is_finite() || intercept <= 1e-9 || intercept > fallback[m] * 20.0 {
                return fallback;
            }
            intercepts[m] = intercept;
        }
        intercepts
    } else {
        fallback
    }
}

/// Pure-Rust `M x M` Gaussian elimination with partial pivoting.
fn solve_linear_system<const M: usize>(
    mut a: [[f64; M]; M],
    mut b: [f64; M],
) -> Option<[f64; M]> {
    for col in 0..M {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if max_abs < 1e-12 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let pivot = a[col][col];
        for row in (col + 1)..M {
            let factor = a[row][col] / pivot;
            if factor.abs() <= 1e-15 {
                continue;
            }
            a[row][col] = 0.0;
            for k in (col + 1)..M {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; M];
    for i in (0..M).rev() {
        let mut sum = b[i];
        for j in (i + 1)..M {
            sum -= a[i][j] * x[j];
        }
        let diag = a[i][i];
        if diag.abs() < 1e-12 {
            return None;
        }
        x[i] = sum / diag;
    }
    Some(x)
}

/// Outcome of inserting a candidate into a `MapElitesArchive`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MapElitesInsertOutcome {
    /// Opened a previously empty behavioral niche!
    NewNiche { cell_id: usize },
    /// Strictly improved the elite inside an already-occupied behavioral niche!
    ImprovedNiche { cell_id: usize },
    /// Did not beat the incumbent elite in its behavioral niche.
    Rejected { cell_id: usize },
}

/// Single occupied cell in the MAP-Elites behavioral archive.
#[derive(Clone, Debug)]
pub struct MapElitesCell<T, const D: usize> {
    pub cell_id: usize,
    pub coords: [usize; D],
    pub descriptor: [f64; D],
    /// Higher-is-better scalar quality used for intra-niche competition & QD-Score.
    pub fitness: f64,
    pub item: T,
    pub visits: u32,
    pub selections: u32,
}

/// Generic D-dimensional MAP-Elites Behavioral Niche Archive (Mouret & Clune, 2015).
#[derive(Clone, Debug)]
pub struct MapElitesArchive<T, const D: usize> {
    dims: [usize; D],
    min_bd: [f64; D],
    max_bd: [f64; D],
    cells: HashMap<usize, MapElitesCell<T, D>>,
    total_insertions: usize,
    total_improvements: usize,
}

impl<T, const D: usize> MapElitesArchive<T, D> {
    /// Creates a new MAP-Elites grid archive with `dims` bins per descriptor axis
    /// spanning `[min_bd[d], max_bd[d]]`.
    pub fn new(dims: [usize; D], min_bd: [f64; D], max_bd: [f64; D]) -> Self {
        let mut safe_dims = dims;
        for d in &mut safe_dims {
            if *d == 0 {
                *d = 1;
            }
        }
        Self {
            dims: safe_dims,
            min_bd,
            max_bd,
            cells: HashMap::new(),
            total_insertions: 0,
            total_improvements: 0,
        }
    }

    /// Total number of discrete behavioral niches in the grid.
    pub fn total_cells(&self) -> usize {
        self.dims.iter().product::<usize>().max(1)
    }

    /// Number of currently occupied behavioral niches.
    pub fn occupied_cells(&self) -> usize {
        self.cells.len()
    }

    /// Behavioral space coverage percentage in `[0.0, 100.0]`.
    pub fn coverage_pct(&self) -> f64 {
        (self.cells.len() as f64) * 100.0 / (self.total_cells() as f64)
    }

    /// Sum of positive elite fitness across all occupied niches (standard QD-Score).
    pub fn qd_score(&self) -> f64 {
        self.cells
            .values()
            .map(|c| c.fitness.max(0.0))
            .sum::<f64>()
    }

    pub fn total_insertions(&self) -> usize {
        self.total_insertions
    }

    pub fn total_improvements(&self) -> usize {
        self.total_improvements
    }

    /// Maps a continuous behavioral descriptor vector into grid coordinates and flat `cell_id`.
    pub fn descriptor_to_cell(&self, bd: &[f64; D]) -> ([usize; D], usize) {
        let mut coords = [0usize; D];
        let mut flat = 0usize;
        let mut stride = 1usize;
        for d in 0..D {
            let span = (self.max_bd[d] - self.min_bd[d]).max(1e-9);
            let t = ((bd[d] - self.min_bd[d]) / span).clamp(0.0, 0.999_999_9);
            let idx = (t * (self.dims[d] as f64)).floor() as usize;
            coords[d] = idx.min(self.dims[d] - 1);
            flat += coords[d] * stride;
            stride *= self.dims[d];
        }
        (coords, flat)
    }

    /// Inserts a candidate into its behavioral niche if the niche is empty or `fitness` strictly improves.
    pub fn insert(&mut self, descriptor: [f64; D], fitness: f64, item: T) -> MapElitesInsertOutcome {
        self.total_insertions += 1;
        let (coords, cell_id) = self.descriptor_to_cell(&descriptor);
        if let Some(existing) = self.cells.get_mut(&cell_id) {
            existing.visits = existing.visits.saturating_add(1);
            if fitness > existing.fitness + 1e-9 {
                existing.descriptor = descriptor;
                existing.fitness = fitness;
                existing.item = item;
                // Reset selections on fresh breakthrough so the new elite gets explored!
                existing.selections = 0;
                self.total_improvements += 1;
                MapElitesInsertOutcome::ImprovedNiche { cell_id }
            } else {
                MapElitesInsertOutcome::Rejected { cell_id }
            }
        } else {
            self.cells.insert(
                cell_id,
                MapElitesCell {
                    cell_id,
                    coords,
                    descriptor,
                    fitness,
                    item,
                    visits: 1,
                    selections: 0,
                },
            );
            self.total_improvements += 1;
            MapElitesInsertOutcome::NewNiche { cell_id }
        }
    }

    /// Returns the single highest-fitness elite across the entire archive.
    pub fn best_cell(&self) -> Option<&MapElitesCell<T, D>> {
        self.cells.values().max_by(|a, b| {
            a.fitness
                .total_cmp(&b.fitness)
                .then_with(|| b.cell_id.cmp(&a.cell_id))
        })
    }

    /// Deterministically selects a stepping-stone parent from an occupied behavioral niche,
    /// favoring high-quality yet under-explored niches (`fitness / (1 + 0.35 * selections)`)
    /// and avoiding `exclude_cell` whenever >= 2 niches are occupied.
    pub fn select_stepping_stone(
        &mut self,
        step_nonce: u64,
        exclude_cell: Option<usize>,
    ) -> Option<(usize, &T)> {
        if self.cells.is_empty() {
            return None;
        }
        let mut keys: Vec<usize> = self.cells.keys().copied().collect();
        keys.sort_unstable();

        let filtered: Vec<usize> = if keys.len() > 1 {
            if let Some(ex) = exclude_cell {
                keys.iter().copied().filter(|&k| k != ex).collect()
            } else {
                keys.clone()
            }
        } else {
            keys.clone()
        };

        let min_fit = filtered
            .iter()
            .map(|k| self.cells[k].fitness)
            .fold(f64::INFINITY, f64::min);
        let max_fit = filtered
            .iter()
            .map(|k| self.cells[k].fitness)
            .fold(f64::NEG_INFINITY, f64::max);
        let span = (max_fit - min_fit).max(1e-6);

        let chosen_id = filtered
            .into_iter()
            .max_by(|&a, &b| {
                let ca = &self.cells[&a];
                let cb = &self.cells[&b];
                // Normalized quality + UCB-style curiosity bonus for less-selected stepping stones
                let qa = (ca.fitness - min_fit) / span;
                let qb = (cb.fitness - min_fit) / span;
                let hash_a = ((a as u64).wrapping_mul(6364136223846793005).wrapping_add(step_nonce) % 17) as f64
                    * 0.008;
                let hash_b = ((b as u64).wrapping_mul(6364136223846793005).wrapping_add(step_nonce) % 17) as f64
                    * 0.008;
                let score_a = (1.0 + 0.35 * qa) / (1.0 + 0.85 * (ca.selections as f64)) + hash_a;
                let score_b = (1.0 + 0.35 * qb) / (1.0 + 0.85 * (cb.selections as f64)) + hash_b;
                score_a.total_cmp(&score_b).then_with(|| a.cmp(&b))
            })?;

        let cell = self.cells.get_mut(&chosen_id)?;
        cell.selections = cell.selections.saturating_add(1);
        Some((chosen_id, &cell.item))
    }

    /// Iterates over all occupied cells sorted deterministically by descending fitness.
    pub fn sorted_cells(&self) -> Vec<&MapElitesCell<T, D>> {
        let mut out: Vec<&MapElitesCell<T, D>> = self.cells.values().collect();
        out.sort_by(|a, b| {
            b.fitness
                .total_cmp(&a.fitness)
                .then_with(|| a.cell_id.cmp(&b.cell_id))
        });
        out
    }
}

/// Serializable telemetry summary of a Placement MAP-Elites + NSGA-III Pareto Archive.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlacementQdSummary {
    pub pareto_front_size: usize,
    pub nsga3_selected_count: usize,
    pub map_elites_occupied: usize,
    pub map_elites_total: usize,
    pub map_elites_coverage_pct: f64,
    pub qd_score: f64,
    pub pareto_frontier: Vec<ParetoPlacementEntry>,
}

/// Single non-dominated placement archetype on the NSGA-III Pareto frontier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParetoPlacementEntry {
    pub archetype: String,
    pub pop_index: usize,
    pub pin_hpwl_mm: f64,
    pub weighted_hpwl_mm: f64,
    pub rudy_overflow_mm2: f64,
    pub rudy_peak_ratio: f64,
    pub peak_temp_c: f64,
    pub crystal_temp_c: f64,
    pub passive_alignment_pct: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn das_dennis_simplex_count_and_unit_sum_are_exact() {
        let dirs_3d = das_dennis_reference_directions::<3>(4);
        // C(4 + 3 - 1, 3 - 1) = C(6, 2) = 15
        assert_eq!(dirs_3d.len(), 15);
        for d in &dirs_3d {
            let sum: f64 = d.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "unit simplex violated: {d:?}");
            assert!(d.iter().all(|v| (-1e-12..=1.0 + 1e-12).contains(v)));
        }

        let dirs_4d = das_dennis_reference_directions::<4>(3);
        // C(3 + 4 - 1, 4 - 1) = C(6, 3) = 20
        assert_eq!(dirs_4d.len(), 20);
        for d in &dirs_4d {
            let sum: f64 = d.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn nsga3_fast_nondominated_sort_and_niche_selection_preserve_spread() {
        // Construct a 3-objective unit sphere Pareto front (F_0) plus dominated shells (F_1, F_2),
        // with dense clustering near axis 0 to prove NSGA-III spreads selection across ALL axes!
        // 3 axis extremes + 1 balanced knee + 6 clustered near (0.05, 0.70, 0.71)
        let mut objs: Vec<[f64; 3]> = vec![
            [0.0, 1.0, 1.0],    // 0: min obj0
            [1.0, 0.0, 1.0],    // 1: min obj1
            [1.0, 1.0, 0.0],    // 2: min obj2
            [0.42, 0.42, 0.42], // 3: balanced knee on F_0
        ];
        for c in 0..6 {
            let eps = (c as f64) * 0.015;
            objs.push([0.05 + eps, 0.72 - eps * 0.5, 0.72 - eps * 0.4]); // 4..9: dense cluster
        }
        // Dominated points (F_1 and F_2)
        objs.push([0.8, 0.8, 0.8]); // 10: dominated by 3
        objs.push([1.2, 1.2, 1.2]); // 11: dominated by 10

        let fronts = fast_non_dominated_sort(&objs);
        assert_eq!(fronts.len(), 3, "expected 3 fronts F0/F1/F2, got {fronts:?}");
        assert!(fronts[0].contains(&0));
        assert!(fronts[0].contains(&1));
        assert!(fronts[0].contains(&2));
        assert!(fronts[0].contains(&3));
        assert_eq!(fronts[1], vec![10]);
        assert_eq!(fronts[2], vec![11]);

        let sel = nsga3_select(&objs, 4, 3);
        assert_eq!(sel.selected.len(), 4);
        assert_eq!(sel.knee_index, Some(3));
        assert_eq!(sel.axis_extremes[0], Some(0));
        assert_eq!(sel.axis_extremes[1], Some(1));
        assert_eq!(sel.axis_extremes[2], Some(2));
        // NSGA-III MUST pick distinct niches rather than 4 clustered points from 4..9!
        let distinct_refs: std::collections::HashSet<usize> = sel
            .selected
            .iter()
            .map(|&i| sel.associated_ref[i])
            .collect();
        assert_eq!(
            distinct_refs.len(),
            4,
            "NSGA-III should select 4 distinct reference niches, got {:?}",
            sel.selected
        );
        // Never pick dominated points when F_0 has >= 4 members
        assert!(!sel.selected.contains(&10));
        assert!(!sel.selected.contains(&11));
    }

    #[test]
    fn map_elites_archive_tracks_coverage_qd_score_and_diverse_stepping_stones() {
        let mut archive = MapElitesArchive::<String, 2>::new([4, 4], [0.0, 0.0], [100.0, 100.0]);
        assert_eq!(archive.total_cells(), 16);
        assert_eq!(archive.occupied_cells(), 0);

        let r1 = archive.insert([10.0, 10.0], 50.0, "low_a".into());
        assert!(matches!(r1, MapElitesInsertOutcome::NewNiche { .. }));
        let r2 = archive.insert([12.0, 12.0], 40.0, "worse_a".into());
        assert!(matches!(r2, MapElitesInsertOutcome::Rejected { .. }));
        let r3 = archive.insert([14.0, 14.0], 75.0, "better_a".into());
        assert!(matches!(r3, MapElitesInsertOutcome::ImprovedNiche { .. }));
        let r4 = archive.insert([85.0, 85.0], 68.0, "niche_b".into());
        assert!(matches!(r4, MapElitesInsertOutcome::NewNiche { .. }));
        let r5 = archive.insert([10.0, 85.0], 62.0, "niche_c".into());
        assert!(matches!(r5, MapElitesInsertOutcome::NewNiche { .. }));

        assert_eq!(archive.occupied_cells(), 3);
        assert!((archive.coverage_pct() - 18.75).abs() < 1e-6);
        assert!((archive.qd_score() - (75.0 + 68.0 + 62.0)).abs() < 1e-6);

        let best_cell_id = archive.best_cell().unwrap().cell_id;
        assert_eq!(archive.best_cell().unwrap().item, "better_a");

        // Stepping-stone selection excluding best_cell must return a different occupied niche!
        let (s1_id, s1_item) = archive.select_stepping_stone(1, Some(best_cell_id)).unwrap();
        assert_ne!(s1_id, best_cell_id);
        let s1_name = s1_item.clone();
        // Second call should favor the OTHER under-explored niche thanks to curiosity decay!
        let (s2_id, s2_item) = archive.select_stepping_stone(2, Some(best_cell_id)).unwrap();
        assert_ne!(s2_id, best_cell_id);
        assert_ne!(
            s2_id, s1_id,
            "curiosity-weighted stepping stone should rotate across niches: got {} then {}",
            s1_name, s2_item
        );
    }
}
