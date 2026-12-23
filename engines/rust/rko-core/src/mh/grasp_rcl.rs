//! Sampled restricted-candidate-list (RCL) construction for RKO 3.0 GRASP.
//!
//! Objective:
//! - Implement the RKO 3.0 `ConstrutiveGreedyRandomized` procedure from `Program/src/mh/GRASP.h`
//!   as an opt-in, allocation-free-in-hot-loop alternative to legacy GRASP construction.
//!
//! Technical approach:
//! - Resamples a random subset of `min(n, ceil(U(0.3, 0.7) * n))` coordinates to fresh uniform
//!   keys in `[0, 1)`, keeping all remaining coordinates unchanged, and evaluates the resampled
//!   vector once through `Search::eval`.
//! - Repeatedly samples `min(unfixed.len(), max(2, ceil(log2(max(2, n)))))` unfixed coordinates,
//!   runs the existing logarithmic lattice line search on each, computes
//!   `threshold = min + alpha * (max - min)` over finite scores, builds the RCL, and commits
//!   a uniformly chosen RCL member.
//! - Enforces a construction time subbudget (`CONSTRUCTION_CAP_SHARE = 0.10` of the search
//!   budget) measured strictly through `Search::elapsed()`, and checks the grid endpoint with
//!   relative tolerance `GRID_ENDPOINT_TOLERANCE = 1e-6`.
//!
//! Flow (pseudocode):
//! 1. Choose `unfixed` of size `min(n, ceil(U(0.3, 0.7) * n))`, resample those keys, evaluate.
//! 2. While `unfixed` is non-empty and elapsed construction time is below the subbudget:
//!    a. Sample `k_max = min(unfixed.len(), keys_per_step(n))` unfixed coordinates.
//!    b. Run lattice line search on each sampled coordinate; collect `(position, value, cost)`.
//!    c. Populate `rcl` with all finite candidates having `cost <= min + alpha * (max - min)`.
//!    d. Pick one RCL member uniformly at random, commit its key, remove it from `unfixed`.
//! 3. Return the final evaluated cost of `candidate`.
//!
//! Important criteria:
//! - Never reads the wall clock directly; uses `Search::elapsed()` and `Search::budget()`.
//! - Reuses caller-owned `RclScratch` buffers so the inner loop performs no heap allocations.
//! - Stops immediately when `Search::eval` or `Search::probe` returns `Err(Stop)`.
//!
//! Inputs/Outputs:
//! - Input: `GraspConstruction`, candidate keys, step size `h`, `alpha`, `Context` and scratch.
//! - Output: `Result<f64, Stop>` with the evaluated cost of the constructed candidate.

use crate::rng::Rng;
use crate::search::{Search, Stop};
use std::str::FromStr;

/// Maximum share of a search's time budget spent in one v3 GRASP construction pass,
/// matching `GRASP_CONSTRUCTION_CAP` in RKO 3.0 `Program/src/mh/GRASP.h`.
pub const CONSTRUCTION_CAP_SHARE: f64 = 0.10;

/// Relative tolerance for the finest grid level `h >= he * (1 - 1e-6)`,
/// matching `Program/src/mh/GRASP.h`.
pub const GRID_ENDPOINT_TOLERANCE: f64 = 1e-6;

/// Construction policy for GRASP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraspConstruction {
    /// Legacy construction: greedy selection from a 10% unfixed sample without resampling.
    #[default]
    Legacy,
    /// RKO 3.0 construction: partial randomization, log-sized unfixed sample, alpha-RCL
    /// selection, relative grid endpoint tolerance, and 10% construction subbudget.
    V3Rcl,
}

impl FromStr for GraspConstruction {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "legacy" => Ok(Self::Legacy),
            "v3_rcl" => Ok(Self::V3Rcl),
            other => Err(format!("unknown GRASP construction policy: {other}")),
        }
    }
}

/// Reusable scratch buffers for v3 GRASP RCL construction.
#[derive(Default)]
pub struct RclScratch {
    /// Unfixed coordinate indices remaining to be committed.
    pub unfixed: Vec<usize>,
    /// Candidate `(position, key_value, cost)` triples for the current step.
    pub candidates: Vec<(usize, f64, f64)>,
    /// Indices into `candidates` that satisfy the RCL threshold.
    pub rcl: Vec<usize>,
}

/// Returns `max(2, ceil(log2(max(2, dimension))))`, matching `keysPerStep` in `GRASP.h`.
#[must_use]
pub fn keys_per_step(dimension: usize) -> usize {
    let base = dimension.max(2) as f64;
    (base.log2().ceil() as usize).max(2)
}

/// Returns whether `step` is still within the finest grid level `end` using `GRASP.h` tolerance.
#[must_use]
pub fn within_grid_end(step: f64, end: f64) -> bool {
    step >= end * (1.0 - GRID_ENDPOINT_TOLERANCE)
}

/// Resamples a random subset of `min(n, ceil(U(0.3, 0.7) * n))` keys in place and stores their
/// indices in `unfixed`. Coordinates outside `unfixed` are untouched.
pub fn resample_subset(keys: &mut [f64], unfixed: &mut Vec<usize>, rng: &mut Rng) -> usize {
    let n = keys.len();
    unfixed.clear();
    unfixed.extend(0..n);
    if n == 0 {
        return 0;
    }
    let intensity = rng.uniform(0.3, 0.7);
    let count = ((n as f64 * intensity).ceil() as usize).clamp(1, n);
    for index in 0..count {
        let other = index + rng.below(n - index);
        unfixed.swap(index, other);
    }
    unfixed.truncate(count);
    for &position in unfixed.iter() {
        keys[position] = rng.f64();
    }
    count
}

/// Returns `(min_cost, max_cost)` over finite entries of `costs`, or `None` if none are finite.
fn finite_bounds(costs: &[f64]) -> Option<(f64, f64)> {
    let mut min_cost = f64::INFINITY;
    let mut max_cost = f64::NEG_INFINITY;
    for &cost in costs {
        if cost.is_finite() {
            min_cost = min_cost.min(cost);
            max_cost = max_cost.max(cost);
        }
    }
    min_cost.is_finite().then_some((min_cost, max_cost))
}

/// Populates `out` with indices of finite `costs` satisfying `cost <= min + alpha * (max - min)`.
pub fn rcl_indices(costs: &[f64], alpha: f64, out: &mut Vec<usize>) {
    out.clear();
    let Some((min_cost, max_cost)) = finite_bounds(costs) else {
        return;
    };
    let threshold = min_cost + alpha.clamp(0.0, 1.0) * (max_cost - min_cost);
    for (index, &cost) in costs.iter().enumerate() {
        if cost.is_finite() && cost <= threshold {
            out.push(index);
        }
    }
}

/// Returns `(min_cost, max_cost)` over finite candidate costs, or `None` when none are finite.
fn candidate_bounds(candidates: &[(usize, f64, f64)]) -> Option<(f64, f64)> {
    let mut min_cost = f64::INFINITY;
    let mut max_cost = f64::NEG_INFINITY;
    for &(_, _, cost) in candidates {
        if cost.is_finite() {
            min_cost = min_cost.min(cost);
            max_cost = max_cost.max(cost);
        }
    }
    min_cost.is_finite().then_some((min_cost, max_cost))
}

/// Picks one candidate from `candidates` using the RCL threshold.
fn select_rcl_candidate(
    candidates: &[(usize, f64, f64)],
    alpha: f64,
    rcl: &mut Vec<usize>,
    rng: &mut Rng,
) -> Option<(usize, f64, f64)> {
    rcl.clear();
    let (min_cost, max_cost) = candidate_bounds(candidates)?;
    let threshold = min_cost + alpha.clamp(0.0, 1.0) * (max_cost - min_cost);
    for (index, &(_, _, cost)) in candidates.iter().enumerate() {
        if cost.is_finite() && cost <= threshold {
            rcl.push(index);
        }
    }
    let chosen = *rcl.get(rng.below(rcl.len().max(1)))?;
    Some(candidates[chosen])
}

/// Commits the chosen coordinate to `candidate` and removes it from `unfixed`.
fn commit_choice(
    candidate: &mut [f64],
    unfixed: &mut Vec<usize>,
    search: &mut Search<'_>,
    chosen_pos: usize,
    chosen_val: f64,
) {
    search.commit(candidate, &[(chosen_pos, chosen_val)]);
    if let Some(index) = unfixed.iter().position(|&pos| pos == chosen_pos) {
        unfixed.swap_remove(index);
    }
}

/// Samples up to `step_limit` unfixed coordinates and evaluates each with `probe_position`.
fn score_sample<F>(
    candidate: &mut [f64],
    step_limit: usize,
    scratch: &mut RclScratch,
    context: &mut super::Context<'_, '_>,
    probe_position: &mut F,
) -> Result<(), Stop>
where
    F: FnMut(usize, &mut [f64], &mut Search<'_>, &mut Rng) -> Result<(f64, f64), Stop>,
{
    let sample_size = step_limit.min(scratch.unfixed.len());
    for index in 0..sample_size {
        let other = index + context.rng.below(scratch.unfixed.len() - index);
        scratch.unfixed.swap(index, other);
    }
    scratch.candidates.clear();
    for &position in &scratch.unfixed[..sample_size] {
        let (value, cost) = probe_position(position, candidate, context.search, context.rng)?;
        scratch.candidates.push((position, value, cost));
    }
    Ok(())
}

/// Returns whether the construction subbudget has been exhausted.
fn subbudget_exhausted(start_elapsed: f64, cap_seconds: f64, search: &Search<'_>) -> bool {
    cap_seconds > 0.0 && search.elapsed() - start_elapsed >= cap_seconds
}

/// Runs one bounded v3 RCL construction pass on `candidate`, returning its evaluated cost.
pub(crate) fn construct_v3<F>(
    candidate: &mut [f64],
    alpha: f64,
    scratch: &mut RclScratch,
    context: &mut super::Context<'_, '_>,
    mut probe_position: F,
) -> Result<f64, Stop>
where
    F: FnMut(usize, &mut [f64], &mut Search<'_>, &mut Rng) -> Result<(f64, f64), Stop>,
{
    let start_elapsed = context.search.elapsed();
    let cap_seconds = CONSTRUCTION_CAP_SHARE * context.search.budget();
    resample_subset(candidate, &mut scratch.unfixed, context.rng);
    let mut current_cost = context.search.eval(candidate)?;
    context.search.sync(candidate);
    let step_limit = keys_per_step(candidate.len());
    while !scratch.unfixed.is_empty()
        && !subbudget_exhausted(start_elapsed, cap_seconds, context.search)
    {
        score_sample(candidate, step_limit, scratch, context, &mut probe_position)?;
        let Some((pos, val, cost)) =
            select_rcl_candidate(&scratch.candidates, alpha, &mut scratch.rcl, context.rng)
        else {
            break;
        };
        commit_choice(candidate, &mut scratch.unfixed, context.search, pos, val);
        current_cost = cost;
    }
    Ok(current_cost)
}
