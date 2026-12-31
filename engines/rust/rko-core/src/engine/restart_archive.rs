//! Bounded search memory for diversity-guided portfolio restarts (#271).
//!
//! Objective:
//! - Retain a per-run, entry- and byte-bounded archive of previously evaluated random-key
//!   vectors across `#247` restart cycles, and select exact historical seeds for subsequent
//!   cycle initializations without hidden objective evaluations or cross-run leakage.
//!
//! Technical approach:
//! - Disabled by default (`enabled = false`); the disabled path allocates no archive.
//! - Reuses read-only [`KeyMetric`] views from `#269` without modifying search keys.
//! - Caps both entry count and total memory footprint (including bounded snapshot copies)
//!   using checked arithmetic; overflow or insufficient byte budget disables admission cleanly.
//! - Supports `TopK` and `QualityDiversity` retention (protecting the best half by cost while
//!   managing a diversity segment by exact nearest-neighbor novelty), plus `QualitySparsity`,
//!   `TopQuality`, and `Uniform` retrieval with a bounded recent-ID ring and explicit seeded
//!   exploration fallback (`exploration_prob`).
//!
//! Flow (pseudocode):
//! 1. At the end of each cycle (lock-free after workers join), admit finite pool and search
//!    records into the bounded archive without calling the objective.
//! 2. At the start of each later cycle, draw an exploration coin on a separate RNG stream;
//!    otherwise score top-half candidates by normalized quality and k-NN median sparsity rank.
//! 3. Return exact archival key vectors to `Seeding`, which evaluates them freshly within the
//!    existing cycle initialization contract.
//!
//! Important criteria:
//! - Equal cost with different keys is never treated as a duplicate.
//! - Exact key equality with a mismatched cost is not assumed cacheable and is kept separately.
//! - No pool lock is held during distance computation; no cross-run state persists.
//!
//! Inputs/Outputs:
//! - Input: `RestartArchiveOptions`, dimension `n`, evaluated records, and a private `Rng`.
//! - Output: bounded `ArchiveStats` and exact restart seed vectors `Vec<Vec<f64>>`.

use crate::mh::ipr::KeyMetric;
use crate::rng::Rng;

#[path = "restart_archive_types.rs"]
mod types;

pub use types::{
    ArchiveRecord, ArchiveRetention, ArchiveRetrieval, ArchiveStats, DEFAULT_ARCHIVE_CAPACITY,
    DEFAULT_ARCHIVE_MAX_BYTES, DEFAULT_EXPLORATION_PROB, DEFAULT_MAX_CANDIDATES,
    DEFAULT_NOVELTY_THRESHOLD, DEFAULT_QUALITY_WEIGHT, DEFAULT_RECENT_WINDOW, RecordMeta,
    RestartArchiveOptions,
};

const TIE_EPSILON: f64 = 1e-15;
const SPARSITY_K: usize = 5;

/// Per-run entry- and byte-bounded archive of evaluated random-key vectors.
#[derive(Clone, Debug)]
pub struct RestartArchive {
    dimension: usize,
    options: RestartArchiveOptions,
    bytes_per_entry: usize,
    effective_capacity: usize,
    next_id: u64,
    entries: Vec<ArchiveRecord>,
    recent_ids: Vec<u64>,
    stats: ArchiveStats,
}

impl RestartArchive {
    /// Creates a bounded archive for key vectors of length `dimension`.
    ///
    /// Computes the exact per-entry byte footprint (including one bounded snapshot copy) with
    /// checked arithmetic. When `dimension == 0`, `capacity == 0`, arithmetic overflows, or
    /// `max_bytes` cannot fit one entry, effective capacity becomes zero with zero allocation.
    #[must_use]
    pub fn new(dimension: usize, options: RestartArchiveOptions) -> Self {
        let bytes_per_entry = entry_footprint_bytes(dimension);
        let effective_capacity = match bytes_per_entry {
            Some(footprint) if dimension > 0 && footprint > 0 => {
                (options.max_bytes / footprint).min(options.capacity)
            }
            _ => 0,
        };
        let disabled_by_budget = options.capacity > 0 && effective_capacity == 0;
        let stats = ArchiveStats {
            effective_capacity,
            disabled_by_budget,
            ..ArchiveStats::default()
        };
        Self {
            dimension,
            options,
            bytes_per_entry: bytes_per_entry.unwrap_or(0),
            effective_capacity,
            next_id: 1,
            entries: Vec::new(),
            recent_ids: Vec::new(),
            stats,
        }
    }

    /// Returns the retained archive entries sorted by ascending `(cost, id)`.
    #[must_use]
    pub fn entries(&self) -> &[ArchiveRecord] {
        &self.entries
    }

    /// Returns current archive accounting statistics.
    #[must_use]
    pub fn stats(&self) -> ArchiveStats {
        let mut out = self.stats;
        out.entries = self.entries.len();
        out.bytes_used = self.entries.len().saturating_mul(self.bytes_per_entry);
        out
    }

    /// Offers an already evaluated vector for bounded admission without calling any objective.
    ///
    /// Returns `true` when the record is retained and `false` when rejected.
    pub fn admit(&mut self, keys: &[f64], cost: f64, meta: RecordMeta) -> bool {
        if self.effective_capacity == 0 || !is_valid_record(keys, cost, self.dimension, meta) {
            self.stats.rejected_invalid += 1;
            return false;
        }
        if self.is_exact_duplicate(keys, cost) {
            self.stats.rejected_duplicate += 1;
            return false;
        }
        if self.entries.len() < self.effective_capacity {
            let record = self.make_record(keys, cost, meta);
            self.entries.push(record);
            self.sort_entries();
            self.stats.admitted += 1;
            return true;
        }
        self.admit_when_full(keys, cost, meta)
    }

    /// Selects up to `options.seed_count` exact archival key vectors for a restart cycle.
    ///
    /// Uses `rng` exclusively for exploration draws and uniform retrieval, leaving search RNGs
    /// untouched. Returns an empty vector on exploration draw, empty archive, or zero budget.
    pub fn select_restart_seeds(&mut self, rng: &mut Rng) -> Vec<Vec<f64>> {
        if self.entries.is_empty() || self.options.seed_count == 0 {
            self.stats.restarts_fallback += 1;
            return Vec::new();
        }
        if rng.f64() < self.options.exploration_prob {
            self.stats.restarts_exploration += 1;
            return Vec::new();
        }
        let target = self.options.seed_count.min(self.entries.len());
        let mut chosen_ids = Vec::with_capacity(target);
        let mut seeds = Vec::with_capacity(target);
        for _ in 0..target {
            let Some(idx) = self.pick_one_candidate(&chosen_ids, rng) else {
                break;
            };
            let id = self.entries[idx].id;
            chosen_ids.push(id);
            seeds.push(self.entries[idx].keys.clone());
            self.record_recent(id);
        }
        if seeds.is_empty() {
            self.stats.restarts_fallback += 1;
        } else {
            self.stats.restarts_seeded += 1;
        }
        seeds
    }

    /// Builds a new immutable `ArchiveRecord` with the next monotonic stable ID.
    fn make_record(&mut self, keys: &[f64], cost: f64, meta: RecordMeta) -> ArchiveRecord {
        let id = self.next_id;
        self.next_id += 1;
        ArchiveRecord {
            id,
            keys: keys.to_vec(),
            cost,
            source: meta.source,
            cycle: meta.cycle,
            evaluation: meta.evaluation,
            feasible: meta.feasible,
        }
    }

    /// Checks whether an identical `(keys, cost)` witness is already stored.
    fn is_exact_duplicate(&self, keys: &[f64], cost: f64) -> bool {
        let bits = cost.to_bits();
        self.entries
            .iter()
            .any(|e| e.cost.to_bits() == bits && e.keys == keys)
    }

    /// Keeps entries ordered by ascending cost with stable ascending ID tie-breaking.
    fn sort_entries(&mut self) {
        self.entries
            .sort_by(|a, b| a.cost.total_cmp(&b.cost).then_with(|| a.id.cmp(&b.id)));
    }

    /// Handles admission at full capacity according to `options.retention`.
    fn admit_when_full(&mut self, keys: &[f64], cost: f64, meta: RecordMeta) -> bool {
        let victim = match self.options.retention {
            ArchiveRetention::TopK => self.top_k_victim(cost),
            ArchiveRetention::QualityDiversity => self.qd_victim(keys, cost),
        };
        let Some(slot) = victim else {
            return false;
        };
        self.entries[slot] = self.make_record(keys, cost, meta);
        self.sort_entries();
        self.stats.evictions += 1;
        self.stats.admitted += 1;
        true
    }

    /// Returns the worst entry slot if `cost` strictly improves it.
    fn top_k_victim(&self, cost: f64) -> Option<usize> {
        let last = self.entries.len().checked_sub(1)?;
        (cost < self.entries[last].cost).then_some(last)
    }

    /// Chooses an eviction slot under `QualityDiversity`, never evicting the protected best half.
    fn qd_victim(&self, keys: &[f64], cost: f64) -> Option<usize> {
        let protected = (self.effective_capacity / 2).max(1);
        if protected >= self.entries.len() {
            return self.top_k_victim(cost);
        }
        if cost < self.entries[protected - 1].cost {
            return Some(self.worst_diversity_slot(protected));
        }
        self.diversity_victim(keys, cost, protected)
    }

    /// Evaluates diversity-segment admission for a candidate that does not enter the protected half.
    fn diversity_victim(&self, keys: &[f64], cost: f64, protected: usize) -> Option<usize> {
        let Some((nn_idx, d_nn)) = nearest_neighbor(&self.entries, keys, self.options.metric)
        else {
            return self.top_k_victim(cost).filter(|&idx| idx >= protected);
        };
        if d_nn >= self.options.novelty_threshold {
            return Some(self.worst_diversity_slot(protected));
        }
        (nn_idx >= protected && cost < self.entries[nn_idx].cost).then_some(nn_idx)
    }

    /// Selects the diversity-segment victim: highest cost, breaking ties by lowest separation then ID.
    fn worst_diversity_slot(&self, protected: usize) -> usize {
        let mut best_slot = self.entries.len() - 1;
        let mut best_sep = self.min_distance_excluding(best_slot);
        for slot in protected..(self.entries.len() - 1) {
            let cmp_cost = self.entries[slot]
                .cost
                .total_cmp(&self.entries[best_slot].cost);
            if cmp_cost.is_gt() {
                best_slot = slot;
                best_sep = self.min_distance_excluding(slot);
            } else if cmp_cost.is_eq() {
                let sep = self.min_distance_excluding(slot);
                let more_redundant = sep < best_sep - TIE_EPSILON;
                let same_sep = (sep - best_sep).abs() <= TIE_EPSILON
                    && self.entries[slot].id > self.entries[best_slot].id;
                if more_redundant || same_sep {
                    best_slot = slot;
                    best_sep = sep;
                }
            }
        }
        best_slot
    }

    /// Computes nearest-neighbor distance of `entries[slot]` to all other archive entries.
    fn min_distance_excluding(&self, slot: usize) -> f64 {
        let mut best = f64::INFINITY;
        for (other, entry) in self.entries.iter().enumerate() {
            if other == slot {
                continue;
            }
            if let Some(d) = self
                .options
                .metric
                .distance(&self.entries[slot].keys, &entry.keys)
                && d.is_finite()
                && d < best
            {
                best = d;
            }
        }
        best
    }

    /// Picks one eligible top-quantile archive index according to `options.retrieval`.
    fn pick_one_candidate(&self, already_picked: &[u64], rng: &mut Rng) -> Option<usize> {
        let pool = self.top_quantile_indices(already_picked);
        if pool.is_empty() {
            return None;
        }
        let fresh: Vec<usize> = pool
            .iter()
            .copied()
            .filter(|&i| !self.recent_ids.contains(&self.entries[i].id))
            .collect();
        let candidates = if fresh.is_empty() { pool } else { fresh };
        match self.options.retrieval {
            ArchiveRetrieval::Uniform => Some(candidates[rng.below(candidates.len())]),
            ArchiveRetrieval::TopQuality => candidates.first().copied(),
            ArchiveRetrieval::QualitySparsity => self.pick_quality_sparsity(&candidates),
        }
    }

    /// Returns up to `max_candidates` indices from the top quality half (including cutoff ties).
    fn top_quantile_indices(&self, exclude_ids: &[u64]) -> Vec<usize> {
        let half = (self.entries.len() / 2).max(1);
        let cutoff = self.entries[half - 1].cost;
        let limit = self.options.max_candidates.max(1);
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.cost <= cutoff && !exclude_ids.contains(&e.id))
            .take(limit)
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Scores `candidates` by `w * quality_rank + (1 - w) * sparsity_rank` and picks the best.
    fn pick_quality_sparsity(&self, candidates: &[usize]) -> Option<usize> {
        if candidates.len() <= 1 || self.entries.len() <= 1 {
            return candidates.first().copied();
        }
        let q_ranks = normalized_ranks(
            &candidates
                .iter()
                .map(|&i| -self.entries[i].cost)
                .collect::<Vec<_>>(),
        );
        let sparsities: Vec<f64> = candidates
            .iter()
            .map(|&i| median_knn_distance(&self.entries, i, self.options.metric))
            .collect();
        let s_ranks = normalized_ranks(&sparsities);
        let w = self.options.quality_weight;
        let mut best_pos = 0usize;
        let mut best_score = w * q_ranks[0] + (1.0 - w) * s_ranks[0];
        for pos in 1..candidates.len() {
            let score = w * q_ranks[pos] + (1.0 - w) * s_ranks[pos];
            if score > best_score + TIE_EPSILON {
                best_score = score;
                best_pos = pos;
            }
        }
        Some(candidates[best_pos])
    }

    /// Appends `id` to the bounded ring of recently reused seed IDs.
    fn record_recent(&mut self, id: u64) {
        if self.options.recent_window == 0 {
            return;
        }
        if self.recent_ids.len() >= self.options.recent_window {
            self.recent_ids.remove(0);
        }
        self.recent_ids.push(id);
    }
}

/// Computes the per-entry byte footprint (storage plus one bounded snapshot copy) safely.
fn entry_footprint_bytes(dimension: usize) -> Option<usize> {
    let key_bytes = dimension.checked_mul(std::mem::size_of::<f64>())?;
    let single = std::mem::size_of::<ArchiveRecord>().checked_add(key_bytes)?;
    single.checked_mul(2)
}

/// Validates key length, finite `[0, 1)` key values, finite cost, and feasibility flag.
fn is_valid_record(keys: &[f64], cost: f64, dimension: usize, meta: RecordMeta) -> bool {
    meta.feasible
        && keys.len() == dimension
        && cost.is_finite()
        && keys.iter().all(|k| k.is_finite() && (0.0..1.0).contains(k))
}

/// Finds the nearest existing archive entry to `keys` under `metric`.
fn nearest_neighbor(
    entries: &[ArchiveRecord],
    keys: &[f64],
    metric: KeyMetric,
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (idx, entry) in entries.iter().enumerate() {
        let Some(d) = metric.distance(keys, &entry.keys).filter(|d| d.is_finite()) else {
            continue;
        };
        if best.is_none_or(|(_, prev)| d < prev - TIE_EPSILON) {
            best = Some((idx, d));
        }
    }
    best
}

/// Computes the median distance from `entries[target]` to its `k = min(5, M - 1)` nearest peers.
fn median_knn_distance(entries: &[ArchiveRecord], target: usize, metric: KeyMetric) -> f64 {
    let mut dists: Vec<f64> = entries
        .iter()
        .enumerate()
        .filter(|&(j, _)| j != target)
        .filter_map(|(_, e)| metric.distance(&entries[target].keys, &e.keys))
        .filter(|d| d.is_finite())
        .collect();
    if dists.is_empty() {
        return 0.0;
    }
    dists.sort_by(f64::total_cmp);
    let k = SPARSITY_K.min(dists.len());
    let slice = &dists[..k];
    if k % 2 == 1 {
        slice[k / 2]
    } else {
        0.5 * (slice[k / 2 - 1] + slice[k / 2])
    }
}

/// Maps values to `[0, 1]` where larger values receive higher rank; all-equal maps to `0.0`.
fn normalized_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    if n <= 1 {
        return vec![1.0; n];
    }
    if !has_value_spread(values) {
        return vec![0.0; n];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    assign_tie_ranks(values, &order)
}

/// Returns whether `values` are all finite and have strictly positive spread above `TIE_EPSILON`.
fn has_value_spread(values: &[f64]) -> bool {
    let min_v = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    min_v.is_finite() && max_v.is_finite() && (max_v - min_v) > TIE_EPSILON
}

/// Assigns average `[0, 1]` ranks along `order`, giving tied values the mean rank of their group.
fn assign_tie_ranks(values: &[f64], order: &[usize]) -> Vec<f64> {
    let n = order.len();
    let denom = (n - 1) as f64;
    let mut ranks = vec![0.0; n];
    let mut start = 0;
    while start < n {
        let end = tie_group_end(values, order, start);
        let avg_rank = 0.5 * ((start + end - 1) as f64) / denom;
        for &idx in &order[start..end] {
            ranks[idx] = avg_rank;
        }
        start = end;
    }
    ranks
}

/// Finds the exclusive end index of the tie group starting at `start` in `order`.
fn tie_group_end(values: &[f64], order: &[usize], start: usize) -> usize {
    let base = values[order[start]];
    let mut end = start + 1;
    while end < order.len() && (values[order[end]] - base).abs() <= TIE_EPSILON {
        end += 1;
    }
    end
}

#[cfg(test)]
#[path = "restart_archive_tests.rs"]
mod tests;
