//! Vector-guided elite pair selection for Nelder-Mead simplex initialization (#270).
//!
//! Objective:
//! - Select two distinct elite pool vertices `(a, b)` for Nelder-Mead blending initialization
//!   using bounded, read-only key-space distance metrics while keeping the blending, reflection,
//!   expansion, contraction, shrink, budget, and exchange-gating mechanics unchanged.
//!
//! Technical approach:
//! - `NmPairSelector::Default` (default) delegates directly to the configured `PoolPolicy`
//!   (`Pool::best_pair` for `Elite`, `Pool::sample_pair` for `Random`) with zero extra overhead
//!   and bit-for-bit baseline parity.
//! - Guided modes snapshot at most `P = pool.capacity()` entries via `Pool::top`, releasing the
//!   pool lock immediately before any distance calculation, and reuse `KeyMetric` from the IPR
//!   slice without introducing a plugin framework.
//! - `Complementary(metric)` selects `a` as the nearest strictly better elite under `d(x, a)`,
//!   then selects `b != a, x` from the better half by objective rank maximizing
//!   `min(d(x, b), d(a, b))`. `NearestBetterPair(metric)` selects the two nearest distinct
//!   strictly better elites. Ties break deterministically by lower cost, then stable snapshot
//!   index.
//!
//! Flow (pseudocode):
//! 1. If `Default`, delegate to baseline `PoolPolicy` and return a fallback trace.
//! 2. Snapshot bounded pool entries via `Pool::top(pool.capacity())` (lock released).
//! 3. Filter to finite-cost entries of length `n >= 2` excluding exact-key matches to `x`.
//! 4. Select `a` (nearest strictly better) and `b` (complementary better-half or second nearest).
//! 5. On any degenerate input or empty candidate set, fall back to the baseline `PoolPolicy`.
//!
//! Important criteria:
//! - No pool lock is ever held during distance computation.
//! - Guided modes allocate one bounded snapshot per Nelder-Mead call, never per evaluation.
//! - At most `3 * P` distances per call; each is linear in the dimension except
//!   `KeyMetric::KendallRank`, which is quadratic.
//! - Never normalizes or mutates search keys; never manufactures evaluated vertices.
//! - Equal cost with different keys is never treated as a duplicate.
//!
//! Inputs/Outputs:
//! - Input: `Pool` (or snapshot slice), `PairQuery`, private `Rng`, and caller buffers.
//! - Output: `(Option<(f64, f64)>, NmSelectionTrace)` with selected vertex keys copied in place.

use crate::mh::ipr::KeyMetric;
use crate::operators::PoolPolicy;
use crate::pool::{Entry, Pool};
use crate::rng::Rng;
use std::str::FromStr;

const TIE_EPSILON: f64 = 1e-15;

/// Opt-in elite pair selection policy for Nelder-Mead simplex initialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NmPairSelector {
    /// Baseline: follow the searcher's `PoolPolicy` (`Random` or `Elite`) unchanged.
    #[default]
    Default,
    /// Nearest strictly better elite `a` plus complementary better-half elite `b`.
    Complementary(KeyMetric),
    /// Two distinct nearest strictly better elites `(a, b)` under the metric.
    NearestBetterPair(KeyMetric),
}

const METRIC_SUFFIXES: [(&str, KeyMetric); 4] = [
    ("l2", KeyMetric::NormL2),
    ("cosine", KeyMetric::RawCosine),
    ("kendall", KeyMetric::KendallRank),
    ("hamming", KeyMetric::ThresholdHamming),
];

/// Parses one metric suffix into a `KeyMetric`.
fn parse_metric_suffix(suffix: &str) -> Option<KeyMetric> {
    METRIC_SUFFIXES
        .iter()
        .find(|&&(tag, _)| tag == suffix)
        .map(|&(_, metric)| metric)
}

impl FromStr for NmPairSelector {
    type Err = String;

    /// Parses a Nelder-Mead pair selector name from the configuration vocabulary.
    ///
    /// # Arguments
    ///
    /// * `name` - One of `default`, `complementary_{l2,cosine,kendall,hamming}`, or
    ///   `nearest_better_pair_{l2,cosine,kendall,hamming}`.
    ///
    /// # Returns
    ///
    /// The matching [`NmPairSelector`].
    ///
    /// # Errors
    ///
    /// Returns a message naming the unknown value and accepted selector families.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        if name == "default" {
            return Ok(Self::Default);
        }
        if let Some(metric) = name
            .strip_prefix("complementary_")
            .and_then(parse_metric_suffix)
        {
            return Ok(Self::Complementary(metric));
        }
        if let Some(metric) = name
            .strip_prefix("nearest_better_pair_")
            .and_then(parse_metric_suffix)
        {
            return Ok(Self::NearestBetterPair(metric));
        }
        Err(format!(
            "unknown nm_pair_selector '{name}'; expected default, complementary_{{l2,cosine,kendall,hamming}}, or nearest_better_pair_{{l2,cosine,kendall,hamming}}"
        ))
    }
}

/// Diagnostic trace of one Nelder-Mead elite pair selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NmSelectionTrace {
    /// Distance `d(x, a)` from current point to the first guide, or `NaN` on fallback.
    pub d_x_a: f64,
    /// Distance `d(x, b)` from current point to the second guide, or `NaN` on fallback.
    pub d_x_b: f64,
    /// Separation `d(a, b)` between the two chosen guides, or `NaN` on fallback.
    pub d_a_b: f64,
    /// Zero-based cost rank of `a` in the valid pool snapshot (`0` on fallback).
    pub rank_a: usize,
    /// Zero-based cost rank of `b` in the valid pool snapshot (`0` on fallback).
    pub rank_b: usize,
    /// Whether selection used the baseline `PoolPolicy` instead of a guided pair.
    pub fallback: bool,
}

impl NmSelectionTrace {
    /// Returns the trace recorded when baseline selection or fallback is used.
    #[must_use]
    pub const fn fallback() -> Self {
        Self {
            d_x_a: f64::NAN,
            d_x_b: f64::NAN,
            d_a_b: f64::NAN,
            rank_a: 0,
            rank_b: 0,
            fallback: true,
        }
    }

    /// Builds a guided selection trace for ranks `(rank_a, rank_b)` and pairwise distances.
    #[must_use]
    const fn guided(ranks: (usize, usize), distances: (f64, f64, f64)) -> Self {
        Self {
            d_x_a: distances.0,
            d_x_b: distances.1,
            d_a_b: distances.2,
            rank_a: ranks.0,
            rank_b: ranks.1,
            fallback: false,
        }
    }
}

/// Per-call diagnostics captured by `NelderMead` after each bounded invocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NmCallStats {
    /// Candidate cost before Nelder-Mead refinement.
    pub cost_before: f64,
    /// Candidate cost after Nelder-Mead refinement.
    pub cost_after: f64,
    /// Completed search evaluations charged during this Nelder-Mead call.
    pub evaluations: u64,
    /// Whether this call strictly improved `cost_before`.
    pub improved: bool,
    /// Pair selection trace recorded when seeding the simplex.
    pub selection: NmSelectionTrace,
}

/// Inputs describing the local point and policies for a Nelder-Mead pair query.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairQuery<'a> {
    pub x_keys: &'a [f64],
    pub x_cost: f64,
    pub policy: PoolPolicy,
    pub selector: NmPairSelector,
}

/// Selects two pool vertices for Nelder-Mead and copies them into `second` and `third`.
///
/// # Arguments
///
/// * `pool` - Shared elite pool.
/// * `query` - Current point, cost, baseline `PoolPolicy`, and opt-in `NmPairSelector`.
/// * `rng` - Private random stream used only by baseline `PoolPolicy::Random` fallback.
/// * `second` - Caller buffer receiving vertex `a` keys.
/// * `third` - Caller buffer receiving vertex `b` keys.
///
/// # Returns
///
/// `(Option<(cost_a, cost_b)>, NmSelectionTrace)`. Returns `None` in the pair slot only when the
/// pool has fewer than two entries even after baseline fallback.
pub(crate) fn select_pair(
    pool: &Pool,
    query: PairQuery<'_>,
    rng: &mut Rng,
    second: &mut Vec<f64>,
    third: &mut Vec<f64>,
) -> (Option<(f64, f64)>, NmSelectionTrace) {
    if query.selector == NmPairSelector::Default {
        let pair = baseline_pair(pool, query.policy, rng, second, third);
        return (pair, NmSelectionTrace::fallback());
    }
    let snapshot = pool.top(pool.capacity());
    if let Some((a, b, trace)) =
        select_from_snapshot(&snapshot, query.x_keys, query.x_cost, query.selector)
    {
        second.clear();
        second.extend_from_slice(&a.keys);
        third.clear();
        third.extend_from_slice(&b.keys);
        return (Some((a.cost, b.cost)), trace);
    }
    let pair = baseline_pair(pool, query.policy, rng, second, third);
    (pair, NmSelectionTrace::fallback())
}

/// Invokes the existing baseline `PoolPolicy` pair primitive.
fn baseline_pair(
    pool: &Pool,
    policy: PoolPolicy,
    rng: &mut Rng,
    second: &mut Vec<f64>,
    third: &mut Vec<f64>,
) -> Option<(f64, f64)> {
    if policy == PoolPolicy::Elite {
        pool.best_pair(second, third)
    } else {
        pool.sample_pair(rng, second, third)
    }
}

/// Cost-sorted snapshot view alongside indices excluding exact-key matches to `x`.
struct RankedPool<'a> {
    valid: Vec<&'a Entry>,
    eligible: Vec<usize>,
}

/// Filters `snapshot` to finite entries of dimension `x_keys.len()` and sorts by ascending cost.
fn prepare_ranked<'a>(snapshot: &'a [Entry], x_keys: &[f64]) -> Option<RankedPool<'a>> {
    let mut valid: Vec<&Entry> = snapshot
        .iter()
        .filter(|e| e.cost.is_finite() && e.keys.len() == x_keys.len())
        .collect();
    valid.sort_by(|left, right| left.cost.total_cmp(&right.cost));
    let eligible: Vec<usize> = (0..valid.len())
        .filter(|&idx| valid[idx].keys.as_slice() != x_keys)
        .collect();
    (eligible.len() >= 2).then_some(RankedPool { valid, eligible })
}

/// Selects guided vertices `(a, b)` from a lock-free owned pool snapshot.
///
/// # Arguments
///
/// * `snapshot` - Cloned elite pool entries.
/// * `x_keys` - Current local point keys.
/// * `x_cost` - Exact finite objective value of `x_keys`.
/// * `selector` - Active guided pair selector.
///
/// # Returns
///
/// `Some((a, b, trace))` referencing entries in `snapshot`, or `None` when fallback is required.
pub(crate) fn select_from_snapshot<'a>(
    snapshot: &'a [Entry],
    x_keys: &[f64],
    x_cost: f64,
    selector: NmPairSelector,
) -> Option<(&'a Entry, &'a Entry, NmSelectionTrace)> {
    if x_keys.len() < 2 || !x_cost.is_finite() {
        return None;
    }
    let ranked = prepare_ranked(snapshot, x_keys)?;
    let better: Vec<usize> = ranked
        .eligible
        .iter()
        .copied()
        .filter(|&idx| ranked.valid[idx].cost < x_cost)
        .collect();
    match selector {
        NmPairSelector::Complementary(metric) => {
            select_complementary(&ranked, x_keys, &better, metric)
        }
        NmPairSelector::NearestBetterPair(metric) => {
            select_nearest_pair(&ranked.valid, x_keys, &better, metric)
        }
        NmPairSelector::Default => None,
    }
}

/// Picks the nearest candidate in `candidates` to `x_keys`, breaking ties by cost then index.
fn pick_nearest(
    valid: &[&Entry],
    x_keys: &[f64],
    candidates: &[usize],
    metric: KeyMetric,
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    let mut max_d = f64::NEG_INFINITY;
    for &idx in candidates {
        let Some(d) = metric
            .distance(x_keys, &valid[idx].keys)
            .filter(|v| v.is_finite())
        else {
            continue;
        };
        max_d = max_d.max(d);
        if best.is_none_or(|(_, best_d)| d < best_d - TIE_EPSILON) {
            best = Some((idx, d));
        }
    }
    best.filter(|_| max_d > TIE_EPSILON)
}

/// Picks the complementary `b` maximizing `min(d(x, b), d(a, b))` over `candidates`.
fn pick_complementary_b(
    valid: &[&Entry],
    x_keys: &[f64],
    a_keys: &[f64],
    candidates: &[usize],
    metric: KeyMetric,
) -> Option<(usize, f64, f64)> {
    let mut best: Option<(usize, f64, f64, f64)> = None;
    for &idx in candidates {
        let Some((d_x_b, d_a_b)) = pair_distances(x_keys, a_keys, &valid[idx].keys, metric) else {
            continue;
        };
        let score = d_x_b.min(d_a_b);
        if best.is_none_or(|(_, best_s, _, _)| score > best_s + TIE_EPSILON) {
            best = Some((idx, score, d_x_b, d_a_b));
        }
    }
    best.filter(|&(_, s, _, _)| s > TIE_EPSILON)
        .map(|(idx, _, d_x_b, d_a_b)| (idx, d_x_b, d_a_b))
}

/// Selects nearest strictly better `a` and complementary better-half `b`.
fn select_complementary<'a>(
    ranked: &RankedPool<'a>,
    x_keys: &[f64],
    better: &[usize],
    metric: KeyMetric,
) -> Option<(&'a Entry, &'a Entry, NmSelectionTrace)> {
    let (a_idx, d_x_a) = pick_nearest(&ranked.valid, x_keys, better, metric)?;
    let half = (ranked.valid.len() / 2).max(1);
    let cutoff = ranked.valid[half - 1].cost;
    let a_keys = &ranked.valid[a_idx].keys;
    let b_candidates: Vec<usize> = ranked
        .eligible
        .iter()
        .copied()
        .filter(|&idx| {
            idx != a_idx && ranked.valid[idx].keys != *a_keys && ranked.valid[idx].cost <= cutoff
        })
        .collect();
    let (b_idx, d_x_b, d_a_b) =
        pick_complementary_b(&ranked.valid, x_keys, a_keys, &b_candidates, metric)?;
    let trace = NmSelectionTrace::guided((a_idx, b_idx), (d_x_a, d_x_b, d_a_b));
    Some((ranked.valid[a_idx], ranked.valid[b_idx], trace))
}

/// Selects the two nearest distinct strictly better elites `(a, b)`.
fn select_nearest_pair<'a>(
    valid: &[&'a Entry],
    x_keys: &[f64],
    better: &[usize],
    metric: KeyMetric,
) -> Option<(&'a Entry, &'a Entry, NmSelectionTrace)> {
    let (a_idx, d_x_a) = pick_nearest(valid, x_keys, better, metric)?;
    let remaining: Vec<usize> = better
        .iter()
        .copied()
        .filter(|&idx| idx != a_idx && valid[idx].keys != valid[a_idx].keys)
        .collect();
    let (b_idx, d_x_b) = pick_nearest(valid, x_keys, &remaining, metric)?;
    let d_a_b = metric
        .distance(&valid[a_idx].keys, &valid[b_idx].keys)
        .filter(|v| v.is_finite())?;
    let trace = NmSelectionTrace::guided((a_idx, b_idx), (d_x_a, d_x_b, d_a_b));
    Some((valid[a_idx], valid[b_idx], trace))
}

/// Computes finite `(d(x, b), d(a, b))` under `metric`, or `None` if either is undefined.
fn pair_distances(x: &[f64], a: &[f64], b: &[f64], metric: KeyMetric) -> Option<(f64, f64)> {
    let d_x_b = metric.distance(x, b).filter(|v| v.is_finite())?;
    let d_a_b = metric.distance(a, b).filter(|v| v.is_finite())?;
    Some((d_x_b, d_a_b))
}

#[cfg(test)]
#[path = "nm_pairs_tests.rs"]
mod tests;
