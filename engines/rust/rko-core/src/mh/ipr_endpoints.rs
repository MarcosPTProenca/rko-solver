//! Vector-guided elite endpoint selection for Implicit Path Relinking (#269).
//!
//! Objective:
//! - Select starting and guide elite pool endpoints for IPR using bounded, read-only key-space
//!   distance metrics while keeping path traversal, acceptance and budgets unchanged.
//!
//! Technical approach:
//! - `IprEndpointSelector::Random` (default) delegates directly to `Pool::sample_pair` with zero
//!   extra overhead and bit-for-bit baseline parity.
//! - Guided modes take one bounded snapshot via `Pool::top`, release the pool lock immediately,
//!   pick starting endpoint `a` uniformly with the search's private `Rng`, exclude exact-key
//!   duplicates (not equal-cost distinct keys), and score eligible candidates read-only.
//! - Never normalizes or mutates search keys; degenerate inputs (`n < 2`, zero-norm cosine,
//!   all-zero distances, or no eligible better candidate) fall back explicitly to a seeded
//!   uniform distinct guide.
//!
//! Flow (pseudocode):
//! 1. Snapshot bounded pool entries via `Pool::top(pool.capacity())` (lock released).
//! 2. Filter to finite-cost entries matching dimension `n`; return `None` if fewer than 2.
//! 3. Pick `a` uniformly; filter `eligible` excluding `a` and exact-key duplicates.
//! 4. Filter to `NearestBetter` (strictly lower cost) or `FarthestBetterHalf` (better half of
//!    cost ranks, including ties at the cutoff).
//! 5. Score read-only distances; break extreme ties uniformly with `rng`, or fall back to a
//!    uniform distinct `b` from `eligible`.
//!
//! Important criteria:
//! - No pool lock is ever held during distance computation.
//! - Exact scan complexity is `O(P * n)` for L2/cosine/Hamming and `O(P * n^2)` / `O(n log n)`
//!   for Kendall rank over small pools (`P <= 20`).
//! - Equal cost with different keys is never treated as a duplicate.
//!
//! Inputs/Outputs:
//! - Input: `Pool` (or snapshot slice), private `Rng`, problem dimension `n`, and selector.
//! - Output: `Option<(f64, f64)>` with copied endpoint keys in caller buffers.

use crate::pool::{Entry, Pool};
use crate::rng::Rng;
use std::str::FromStr;

const TIE_EPSILON: f64 = 1e-15;

/// Read-only key-space distance metric for vector-guided IPR endpoint selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeyMetric {
    /// Dimension-normalized Euclidean distance `sqrt(sum((a_i - b_i)^2) / n)`.
    #[default]
    NormL2,
    /// Raw cosine dissimilarity `1 - dot(a, b) / (||a|| ||b||)`; `None` when either norm is zero.
    RawCosine,
    /// Normalized Kendall rank inversion distance over stable `(key, index)` sort orders.
    KendallRank,
    /// Fraction of positions where `(a_i >= 0.5) != (b_i >= 0.5)`.
    ThresholdHamming,
}

impl KeyMetric {
    /// Computes the read-only distance between equal-length key vectors without mutating them.
    ///
    /// # Arguments
    ///
    /// * `a` - First key vector.
    /// * `b` - Second key vector of the same length.
    ///
    /// # Returns
    ///
    /// `Some(distance)` when defined, or `None` for degenerate inputs (e.g. zero norm in cosine
    /// or `n < 2` in Kendall rank).
    #[must_use]
    pub fn distance(self, a: &[f64], b: &[f64]) -> Option<f64> {
        if a.len() != b.len() || a.is_empty() {
            return None;
        }
        match self {
            Self::NormL2 => Some(norm_l2(a, b)),
            Self::RawCosine => raw_cosine_dissimilarity(a, b),
            Self::KendallRank => kendall_rank_distance(a, b),
            Self::ThresholdHamming => Some(threshold_hamming(a, b)),
        }
    }
}

/// Opt-in elite endpoint selection policy for IPR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IprEndpointSelector {
    /// Baseline: sample two distinct pool elites uniformly via `Pool::sample_pair`.
    #[default]
    Random,
    /// Intensification: uniform start `a`, then nearest strictly better `b` under the metric.
    NearestBetter(KeyMetric),
    /// Diversification: uniform start `a`, then farthest `b` within the better half of cost ranks.
    FarthestBetterHalf(KeyMetric),
}

const SELECTOR_NAMES: [(&str, IprEndpointSelector); 9] = [
    ("random", IprEndpointSelector::Random),
    (
        "nearest_better_l2",
        IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
    ),
    (
        "nearest_better_cosine",
        IprEndpointSelector::NearestBetter(KeyMetric::RawCosine),
    ),
    (
        "nearest_better_kendall",
        IprEndpointSelector::NearestBetter(KeyMetric::KendallRank),
    ),
    (
        "nearest_better_hamming",
        IprEndpointSelector::NearestBetter(KeyMetric::ThresholdHamming),
    ),
    (
        "farthest_better_half_l2",
        IprEndpointSelector::FarthestBetterHalf(KeyMetric::NormL2),
    ),
    (
        "farthest_better_half_cosine",
        IprEndpointSelector::FarthestBetterHalf(KeyMetric::RawCosine),
    ),
    (
        "farthest_better_half_kendall",
        IprEndpointSelector::FarthestBetterHalf(KeyMetric::KendallRank),
    ),
    (
        "farthest_better_half_hamming",
        IprEndpointSelector::FarthestBetterHalf(KeyMetric::ThresholdHamming),
    ),
];

impl FromStr for IprEndpointSelector {
    type Err = String;

    /// Parses an IPR endpoint selector name from the configuration vocabulary.
    ///
    /// # Arguments
    ///
    /// * `name` - One of `random`, `nearest_better_{l2,cosine,kendall,hamming}`, or
    ///   `farthest_better_half_{l2,cosine,kendall,hamming}`.
    ///
    /// # Returns
    ///
    /// The matching [`IprEndpointSelector`].
    ///
    /// # Errors
    ///
    /// Returns a message naming the unknown value and accepted selector names.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        SELECTOR_NAMES
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, selector)| *selector)
            .ok_or_else(|| {
                let accepted: Vec<&str> = SELECTOR_NAMES.iter().map(|(known, _)| *known).collect();
                format!(
                    "unknown ipr_endpoint_selector '{name}'; expected one of {}",
                    accepted.join(", ")
                )
            })
    }
}

/// Dimension-normalized Euclidean distance `sqrt(sum((a_i - b_i)^2) / n)`.
fn norm_l2(a: &[f64], b: &[f64]) -> f64 {
    let sq: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    (sq / a.len() as f64).sqrt()
}

/// Raw cosine dissimilarity `1 - dot(a, b) / (||a|| ||b||)`, or `None` when either norm is zero.
fn raw_cosine_dissimilarity(a: &[f64], b: &[f64]) -> Option<f64> {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    Some(1.0 - (dot / denom).clamp(-1.0, 1.0))
}

/// Inverts the stable ascending `(key, index)` sort order into per-item ranks.
fn stable_ranks(keys: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&i, &j| keys[i].total_cmp(&keys[j]).then_with(|| i.cmp(&j)));
    let mut ranks = vec![0; keys.len()];
    for (pos, &item) in order.iter().enumerate() {
        ranks[item] = pos;
    }
    ranks
}

/// Normalized Kendall rank inversion distance, or `None` when `n < 2`.
fn kendall_rank_distance(a: &[f64], b: &[f64]) -> Option<f64> {
    let n = a.len();
    if n < 2 {
        return None;
    }
    let ra = stable_ranks(a);
    let rb = stable_ranks(b);
    let mut inversions = 0_u64;
    for i in 0..n {
        for j in (i + 1)..n {
            if (ra[i] < ra[j]) != (rb[i] < rb[j]) {
                inversions += 1;
            }
        }
    }
    let total_pairs = (n * (n - 1) / 2) as f64;
    Some(inversions as f64 / total_pairs)
}

/// Fraction of keys disagreeing on the `0.5` binary threshold.
fn threshold_hamming(a: &[f64], b: &[f64]) -> f64 {
    let diffs = a
        .iter()
        .zip(b)
        .filter(|&(&x, &y)| (x >= 0.5) != (y >= 0.5))
        .count();
    diffs as f64 / a.len() as f64
}

/// Selects two distinct pool elites using `selector` and copies them into caller buffers.
///
/// For `IprEndpointSelector::Random`, delegates directly to `Pool::sample_pair`. For guided
/// modes, snapshots the pool via `Pool::top` and computes all distances after releasing the lock.
///
/// # Arguments
///
/// * `pool` - Shared elite pool.
/// * `rng` - Private random stream of the IPR search.
/// * `n` - Expected problem key dimension.
/// * `selector` - Active endpoint selection policy.
/// * `first` - Caller buffer receiving the starting endpoint keys.
/// * `second` - Caller buffer receiving the guide endpoint keys.
///
/// # Returns
///
/// `Some((cost_a, cost_b))` when two distinct valid elites exist, or `None` otherwise.
pub(crate) fn select_pair(
    pool: &Pool,
    rng: &mut Rng,
    n: usize,
    selector: IprEndpointSelector,
    first: &mut Vec<f64>,
    second: &mut Vec<f64>,
) -> Option<(f64, f64)> {
    if selector == IprEndpointSelector::Random {
        return pool.sample_pair(rng, first, second);
    }
    let snapshot = pool.top(pool.capacity());
    let (a, b) = select_from_snapshot(&snapshot, rng, n, selector)?;
    first.clear();
    first.extend_from_slice(&a.keys);
    second.clear();
    second.extend_from_slice(&b.keys);
    Some((a.cost, b.cost))
}

/// Selects starting and guide entries from an owned, lock-free snapshot.
///
/// # Arguments
///
/// * `snapshot` - Cloned pool entries.
/// * `rng` - Private random stream used for uniform start selection and tie-breaking.
/// * `n` - Expected key dimension; entries with mismatched length or non-finite cost are ignored.
/// * `selector` - Endpoint selection policy.
///
/// # Returns
///
/// References `(a, b)` into `snapshot`, or `None` when fewer than two distinct valid keys exist.
pub(crate) fn select_from_snapshot<'a>(
    snapshot: &'a [Entry],
    rng: &mut Rng,
    n: usize,
    selector: IprEndpointSelector,
) -> Option<(&'a Entry, &'a Entry)> {
    let mut valid: Vec<&Entry> = snapshot
        .iter()
        .filter(|entry| entry.keys.len() == n && entry.cost.is_finite())
        .collect();
    if valid.len() < 2 {
        return None;
    }
    valid.sort_by(|left, right| left.cost.total_cmp(&right.cost));
    let a_idx = rng.below(valid.len());
    let chosen_b = select_guide_index(&valid, a_idx, rng, n, selector)?;
    Some((valid[a_idx], valid[chosen_b]))
}

/// Picks the guide index in `valid` for a fixed starting index `a_idx`.
///
/// # Arguments
///
/// * `valid` - Cost-sorted valid snapshot entries.
/// * `a_idx` - Index of the starting endpoint in `valid`.
/// * `rng` - Private random stream for uniform fallbacks and tie-breaking.
/// * `n` - Key dimension.
/// * `selector` - Endpoint selection policy.
///
/// # Returns
///
/// Index of the chosen distinct guide in `valid`, or `None` if all entries share `a`'s keys.
pub(crate) fn select_guide_index(
    valid: &[&Entry],
    a_idx: usize,
    rng: &mut Rng,
    n: usize,
    selector: IprEndpointSelector,
) -> Option<usize> {
    let a = valid[a_idx];
    let eligible: Vec<usize> = (0..valid.len())
        .filter(|&idx| idx != a_idx && valid[idx].keys != a.keys)
        .collect();
    if eligible.is_empty() {
        return None;
    }
    if n < 2 || selector == IprEndpointSelector::Random {
        return Some(eligible[rng.below(eligible.len())]);
    }
    let (metric, pick_min, candidates) = filter_candidates(valid, a, &eligible, selector);
    pick_by_metric(valid, a, &candidates, metric, pick_min, rng)
        .or_else(|| Some(eligible[rng.below(eligible.len())]))
}

/// Filters eligible indices according to the intensification or diversification rule.
fn filter_candidates(
    valid: &[&Entry],
    a: &Entry,
    eligible: &[usize],
    selector: IprEndpointSelector,
) -> (KeyMetric, bool, Vec<usize>) {
    match selector {
        IprEndpointSelector::NearestBetter(metric) => {
            let better = eligible
                .iter()
                .copied()
                .filter(|&idx| valid[idx].cost < a.cost)
                .collect();
            (metric, true, better)
        }
        IprEndpointSelector::FarthestBetterHalf(metric) => {
            let half = (valid.len() / 2).max(1);
            let cutoff = valid[half - 1].cost;
            let better_half = eligible
                .iter()
                .copied()
                .filter(|&idx| valid[idx].cost <= cutoff)
                .collect();
            (metric, false, better_half)
        }
        IprEndpointSelector::Random => (KeyMetric::NormL2, true, Vec::new()),
    }
}

/// Scores `candidates` under `metric` and picks an extreme index, breaking ties with `rng`.
fn pick_by_metric(
    valid: &[&Entry],
    a: &Entry,
    candidates: &[usize],
    metric: KeyMetric,
    pick_min: bool,
    rng: &mut Rng,
) -> Option<usize> {
    let scored: Vec<(usize, f64)> = candidates
        .iter()
        .filter_map(|&idx| {
            metric
                .distance(&a.keys, &valid[idx].keys)
                .filter(|d| d.is_finite())
                .map(|d| (idx, d))
        })
        .collect();
    if scored.is_empty() {
        return None;
    }
    let max_d = scored
        .iter()
        .fold(f64::NEG_INFINITY, |acc, &(_, d)| acc.max(d));
    if max_d <= TIE_EPSILON {
        return None;
    }
    let target = if pick_min {
        scored.iter().fold(f64::INFINITY, |acc, &(_, d)| acc.min(d))
    } else {
        max_d
    };
    let tied: Vec<usize> = scored
        .iter()
        .filter(|&&(_, d)| (d - target).abs() <= TIE_EPSILON)
        .map(|&(idx, _)| idx)
        .collect();
    Some(tied[rng.below(tied.len())])
}

#[cfg(test)]
#[path = "ipr_endpoints_tests.rs"]
mod tests;
