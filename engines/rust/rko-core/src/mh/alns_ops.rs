//! Destroy, repair, and adaptive roulette-wheel operator weights for ALNS.
//!
//! Objective:
//! - Implement the four destroy families, three repair families, reusable scratch buffers, and
//!   segment-based roulette-wheel weight adaptation of RKO 3.0 ALNS (`Program/src/mh/ALNS.h`,
//!   MIT License, Chaves and Resende; Ropke and Pisinger, 2006).
//!
//! Technical approach:
//! - `AlnsScratch` owns reusable index, removed, elite, and Farey interval buffers so hot loops
//!   perform zero per-evaluation heap allocations.
//! - `DestroyOp` (`Random`, `Related`, `Segment`, `Pool`) populates `scratch.removed` with up to
//!   `k` distinct key indices, falling back to `Random` when the elite pool is empty or identical.
//! - `RepairOp` (`Greedy`, `Random`, `Pool`) updates `candidate` in place and returns its exact
//!   evaluated cost without stale values.
//! - `OperatorWeights<N>` performs roulette selection and updates weights with reaction `0.1`
//!   and floor `0.05` at the end of each 50-iteration segment.
//!
//! Flow (pseudocode):
//! 1. Select destroy and repair operators via `OperatorWeights::select`.
//! 2. Call `destroy` to fill `scratch.removed`, then `repair` to evaluate the candidate.
//! 3. Record operator scores (`33 / 9 / 13 / 0`) and call `update_segment` every 50 steps.
//!
//! Important criteria:
//! - Zero heap allocations per evaluation after buffer warm-up.
//! - Every candidate evaluation passes through `Search::eval`; never reads the clock.
//!
//! Inputs/Outputs:
//! - Input: `AlnsScratch`, operator choice, key slices, `Pool`, `Search`, and `Rng`.
//! - Output: mutated `removed` / `candidate` buffers, exact cost, or `Err(Stop)`.

use crate::local_search::FAREY;
use crate::pool::Pool;
use crate::rng::Rng;
use crate::search::{Search, Stop};

/// Number of destroy operator families (`ALNS_NUM_DESTROY`).
pub const NUM_DESTROY: usize = 4;

/// Number of repair operator families (`ALNS_NUM_REPAIR`).
pub const NUM_REPAIR: usize = 3;

/// Number of order-7 Farey intervals sampled per key in greedy repair (`ALNS_REPAIR_SAMPLE`).
pub const REPAIR_SAMPLE: usize = 6;

/// Iterations per adaptive weight update segment (`ALNS_SEGMENT`).
pub const SEGMENT: usize = 50;

/// Reaction factor of the adaptive weight update (`ALNS_REACTION`).
pub const REACTION: f64 = 0.1;

/// Minimum floor weight of any operator (`ALNS_MIN_WEIGHT`).
pub const MIN_WEIGHT: f64 = 0.05;

/// Score awarded for a new global best (`ALNS_SCORE_BEST`).
pub const SCORE_BEST: f64 = 33.0;

/// Score awarded for improving the current solution (`ALNS_SCORE_BETTER`).
pub const SCORE_BETTER: f64 = 9.0;

/// Score awarded for accepting a worsening solution (`ALNS_SCORE_ACCEPTED`).
pub const SCORE_ACCEPTED: f64 = 13.0;

/// Destroy operator families of ALNS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DestroyOp {
    /// Uniformly random subset of `k` keys.
    Random = 0,
    /// `k` keys whose values are closest to a randomly chosen seed key.
    Related = 1,
    /// Circular contiguous block of `k` key indices.
    Segment = 2,
    /// Up to `k` keys where the current solution differs from a sampled elite solution.
    Pool = 3,
}

impl DestroyOp {
    /// Converts a zero-based index into a destroy operator.
    #[must_use]
    pub fn from_index(index: usize) -> Self {
        match index {
            0 => Self::Random,
            1 => Self::Related,
            2 => Self::Segment,
            _ => Self::Pool,
        }
    }
}

/// Repair operator families of ALNS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepairOp {
    /// Key-by-key best of current value and `REPAIR_SAMPLE` random Farey intervals.
    Greedy = 0,
    /// Fresh uniform random values in `[0, 1)`.
    Random = 1,
    /// Values copied from a sampled elite pool solution (or random fallback if empty).
    Pool = 2,
}

impl RepairOp {
    /// Converts a zero-based index into a repair operator.
    #[must_use]
    pub fn from_index(index: usize) -> Self {
        match index {
            0 => Self::Greedy,
            1 => Self::Random,
            _ => Self::Pool,
        }
    }
}

/// Reusable scratch buffers shared across ALNS destroy, repair, and diversification steps.
#[derive(Clone, Debug)]
pub struct AlnsScratch {
    /// Reusable index permutation buffer.
    pub idx: Vec<usize>,
    /// Key indices selected by the last destroy call.
    pub removed: Vec<usize>,
    /// Buffer receiving sampled elite pool keys.
    pub elite: Vec<f64>,
    /// Reusable Farey interval index buffer.
    pub intervals: Vec<usize>,
}

impl AlnsScratch {
    /// Allocates reusable scratch buffers sized for dimension `n`.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            idx: Vec::with_capacity(n),
            removed: Vec::with_capacity(n),
            elite: vec![0.0; n],
            intervals: Vec::with_capacity(FAREY.len()),
        }
    }
}

/// Adaptive roulette-wheel operator weight tracker for `N` operators.
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorWeights<const N: usize> {
    weights: [f64; N],
    scores: [f64; N],
    uses: [usize; N],
}

impl<const N: usize> Default for OperatorWeights<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> OperatorWeights<N> {
    /// Creates uniform operator weights initialized to `1.0`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            weights: [1.0; N],
            scores: [0.0; N],
            uses: [0; N],
        }
    }

    /// Returns the current weight slice.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64; N] {
        &self.weights
    }

    /// Selects an operator index by roulette wheel and increments its usage count.
    pub fn select(&mut self, rng: &mut Rng) -> usize {
        let total: f64 = self.weights.iter().sum();
        let draw = rng.f64() * total;
        let mut acc = 0.0;
        let mut chosen = N.saturating_sub(1);
        for (idx, &w) in self.weights.iter().enumerate() {
            acc += w;
            if draw <= acc {
                chosen = idx;
                break;
            }
        }
        self.uses[chosen] += 1;
        chosen
    }

    /// Adds `score` to operator `idx` for the current segment.
    #[inline]
    pub fn record(&mut self, idx: usize, score: f64) {
        self.scores[idx] += score;
    }

    /// Updates every operator weight using `REACTION` and `MIN_WEIGHT`, resetting segment totals.
    pub fn update_segment(&mut self) {
        for idx in 0..N {
            if self.uses[idx] > 0 {
                let avg = self.scores[idx] / self.uses[idx] as f64;
                self.weights[idx] = (1.0 - REACTION) * self.weights[idx] + REACTION * avg;
            }
            if self.weights[idx] < MIN_WEIGHT {
                self.weights[idx] = MIN_WEIGHT;
            }
            self.scores[idx] = 0.0;
            self.uses[idx] = 0;
        }
    }
}

/// Selects up to `k` distinct key indices into `scratch.removed`.
///
/// Falls back to `DestroyOp::Random` if `DestroyOp::Pool` finds no differing keys or an empty pool.
pub fn destroy(
    scratch: &mut AlnsScratch,
    op: DestroyOp,
    keys: &[f64],
    k: usize,
    pool: &Pool,
    rng: &mut Rng,
) {
    let n = keys.len();
    scratch.removed.clear();
    if n == 0 || k == 0 {
        return;
    }
    let count = k.min(n);
    match op {
        DestroyOp::Related => destroy_related(scratch, keys, count, rng),
        DestroyOp::Segment => destroy_segment(scratch, n, count, rng),
        DestroyOp::Pool => destroy_pool(scratch, keys, count, pool, rng),
        DestroyOp::Random => {}
    }
    if scratch.removed.is_empty() {
        destroy_random(scratch, n, count, rng);
    }
}

/// Selects `count` keys closest in value to a randomly chosen anchor key.
fn destroy_related(scratch: &mut AlnsScratch, keys: &[f64], count: usize, rng: &mut Rng) {
    let n = keys.len();
    let anchor = keys[rng.below(n)];
    scratch.idx.clear();
    scratch.idx.extend(0..n);
    scratch.idx.select_nth_unstable_by(count - 1, |&a, &b| {
        (keys[a] - anchor)
            .abs()
            .total_cmp(&(keys[b] - anchor).abs())
            .then_with(|| a.cmp(&b))
    });
    scratch.removed.extend_from_slice(&scratch.idx[..count]);
}

/// Selects a circular contiguous block of `count` key indices.
fn destroy_segment(scratch: &mut AlnsScratch, n: usize, count: usize, rng: &mut Rng) {
    let start = rng.below(n);
    for offset in 0..count {
        scratch.removed.push((start + offset) % n);
    }
}

/// Selects up to `count` keys differing from a sampled elite pool solution.
fn destroy_pool(scratch: &mut AlnsScratch, keys: &[f64], count: usize, pool: &Pool, rng: &mut Rng) {
    if pool.sample_one(rng, &mut scratch.elite).is_none() {
        return;
    }
    for (j, (&key, &elite_key)) in keys.iter().zip(scratch.elite.iter()).enumerate() {
        if (key - elite_key).abs() > 1e-12 {
            scratch.removed.push(j);
        }
    }
    rng.shuffle(&mut scratch.removed);
    scratch.removed.truncate(count);
}

/// Selects `count` uniformly random distinct key indices.
fn destroy_random(scratch: &mut AlnsScratch, n: usize, count: usize, rng: &mut Rng) {
    scratch.idx.clear();
    scratch.idx.extend(0..n);
    rng.shuffle(&mut scratch.idx);
    scratch.removed.extend_from_slice(&scratch.idx[..count]);
}

/// Repairs the `scratch.removed` positions of `candidate` and returns its exact evaluated cost.
///
/// # Errors
///
/// Returns `Stop` when the evaluation budget, deadline or cancellation halts the run.
pub fn repair(
    scratch: &mut AlnsScratch,
    op: RepairOp,
    candidate: &mut [f64],
    current_cost: f64,
    env: (&Pool, &mut Search<'_>, &mut Rng),
) -> Result<f64, Stop> {
    let (pool, search, rng) = env;
    match op {
        RepairOp::Random => {
            for &pos in &scratch.removed {
                candidate[pos] = rng.f64();
            }
            search.eval(candidate)
        }
        RepairOp::Pool => {
            if pool.sample_one(rng, &mut scratch.elite).is_some() {
                for &pos in &scratch.removed {
                    candidate[pos] = scratch.elite[pos];
                }
            } else {
                for &pos in &scratch.removed {
                    candidate[pos] = rng.f64();
                }
            }
            search.eval(candidate)
        }
        RepairOp::Greedy => repair_greedy(scratch, candidate, current_cost, search, rng),
    }
}

/// Greedily repairs each removed key over `REPAIR_SAMPLE` random order-7 Farey intervals.
fn repair_greedy(
    scratch: &mut AlnsScratch,
    candidate: &mut [f64],
    current_cost: f64,
    search: &mut Search<'_>,
    rng: &mut Rng,
) -> Result<f64, Stop> {
    let num_intervals = FAREY.len() - 1;
    let q = REPAIR_SAMPLE.min(num_intervals);
    let mut best_cost = current_cost;
    for &pos in &scratch.removed {
        search.check()?;
        let mut best_val = candidate[pos];
        scratch.intervals.clear();
        scratch.intervals.extend(0..num_intervals);
        rng.shuffle(&mut scratch.intervals);
        for &iv in &scratch.intervals[..q] {
            let trial_val = rng
                .uniform(FAREY[iv], FAREY[iv + 1])
                .min(1.0 - f64::EPSILON);
            candidate[pos] = trial_val;
            let trial_cost = search.eval(candidate)?;
            if trial_cost < best_cost {
                best_cost = trial_cost;
                best_val = trial_val;
            }
        }
        candidate[pos] = best_val;
    }
    Ok(best_cost)
}
