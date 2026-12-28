//! Continuous Ant Colony Optimization over random keys (ACOR).
//!
//! Objective:
//! - Evolve a ranked archive of `k` random-key solutions by constructing `m` new ants per
//!   generation from a Gaussian kernel mixture centered on archive members, refining the best ant
//!   with RVND and retaining the top `k` solutions, following RKO 3.0 `Program/src/mh/ACO.h`
//!   (MIT License, Chaves and Resende) and Socha and Dorigo (2008).
//!
//! Technical approach:
//! - Rank weights follow `w_r = (1 / (q k sqrt(2 pi))) exp(-r^2 / (2 q^2 k^2))` for 0-based rank
//!   `r = 0..k`, normalized into selection probabilities once per generation.
//! - Each ant selects one archive rank by roulette wheel and samples every coordinate independently
//!   from a Gaussian centered at that solution with standard deviation
//!   `max(SIGMA_MIN, xi * mean_{e != l} |s_e^d - s_l^d|)`.
//! - Truncated sampling into `[0, 1)` caps rejection retries at `MAX_SAMPLE_RETRIES` (falling back
//!   to a uniform draw in `[0, 1)`) so extreme dispersion never loops unboundedly.
//! - All `m` ants are scored in one `Search::eval_rows` block, the best ant is refined with
//!   `LocalSearch::rvnd`, the archive keeps the best `k` of `k + m` candidates in reusable
//!   buffers, and optional interval-gated Nelder-Mead exchange refines the archive leader.
//! - Optional Q-learning adapts `(k, m, q, xi)`; shrinking compacts the archive to its best `k`
//!   solutions and growing evaluates fresh uniform random keys.
//!
//! Flow (pseudocode):
//! 1. Initialize `k` random solutions, evaluate them, rank the archive and publish the leader.
//! 2. Per generation: adapt `(k, m, q, xi)` and resize the archive when `k` changes.
//! 3. Compute rank probabilities, construct and evaluate `m` ants in one block.
//! 4. Run RVND on the best ant, merge `m` ants into the archive and keep the best `k`.
//! 5. Run gated Nelder-Mead exchange on the archive leader when enabled, then reward Q-learning.
//!
//! Important criteria:
//! - Requires integer `k >= 2`, integer `m >= 1`, finite `q > 0` and finite `xi > 0`.
//! - Per-generation hot loops reuse owned buffers without allocating per evaluation.
//! - Every candidate goes through `Search::eval` / `Search::eval_rows`; no clock is read directly.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[k, m, q, xi]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and shared pool hold the result.
//!
//! References:
//! - `docs/references.md, section continuous-ant-colony-optimization-acor`.

use super::population::Population;
use super::{Adapter, Context, Spec};
use crate::{local_search::LocalSearch, operators::random_keys, rng::Rng, search::Stop};
use std::f64::consts::PI;

/// Smallest valid solution archive size so pairwise coordinate dispersion is defined.
pub const MIN_ARCHIVE_SIZE: usize = 2;

/// Smallest valid number of ants constructed per generation.
pub const MIN_ANTS: usize = 1;

/// Positive floor on per-coordinate Gaussian standard deviation, matching `ACO_SIGMA_MIN`.
pub const SIGMA_MIN: f64 = 1e-3;

/// Maximum rejection-sampling attempts per coordinate before falling back to uniform `[0, 1)`.
pub const MAX_SAMPLE_RETRIES: usize = 64;

/// Checks one ACOR parameter vector `[k, m, q, xi]` against its discrete and positive domains.
///
/// # Arguments
///
/// * `values` - Offline or online values in axis order `[k, m, q, xi]`.
///
/// # Returns
///
/// `true` when `k` is an integer of at least `MIN_ARCHIVE_SIZE`, `m` is an integer of at least
/// `MIN_ANTS`, and `q` and `xi` are strictly positive.
#[must_use]
pub fn values_ok(values: &[f64]) -> bool {
    values[0] >= MIN_ARCHIVE_SIZE as f64
        && values[0].fract() == 0.0
        && values[1] >= MIN_ANTS as f64
        && values[1].fract() == 0.0
        && values[2] > 0.0
        && values[3] > 0.0
}

/// Computes the unnormalized Gaussian rank weight `w_l` for 0-based `rank` (`l = rank + 1`).
///
/// # Arguments
///
/// * `archive_size` - Number of solutions `k` currently in the archive.
/// * `q` - Positive intensification parameter controlling weight decay across ranks.
/// * `rank` - Zero-based rank in `0..archive_size`, where `0` is the best solution.
///
/// # Returns
///
/// The non-negative weight from Equation (7) of Socha and Dorigo (2008) / `ACO.h`.
#[must_use]
pub fn rank_weight(archive_size: usize, q: f64, rank: usize) -> f64 {
    let qk = q * (archive_size as f64);
    if qk < f64::EPSILON {
        return if rank == 0 { 1.0 } else { 0.0 };
    }
    let offset = rank as f64;
    let denom = qk * (2.0 * PI).sqrt();
    let exponent = -(offset * offset) / (2.0 * qk * qk);
    (1.0 / denom) * exponent.exp()
}

/// Fills `out` with normalized rank selection probabilities for an archive of `archive_size`.
///
/// # Arguments
///
/// * `archive_size` - Number of solutions `k` in the archive.
/// * `q` - Positive intensification parameter.
/// * `out` - Reusable buffer overwritten with `archive_size` probabilities summing to one.
pub fn fill_probabilities(archive_size: usize, q: f64, out: &mut Vec<f64>) {
    out.clear();
    let mut total = 0.0;
    for rank in 0..archive_size {
        let weight = rank_weight(archive_size, q, rank);
        out.push(weight);
        total += weight;
    }
    if total > 0.0 && total.is_finite() {
        for prob in out.iter_mut() {
            *prob /= total;
        }
    } else if archive_size > 0 {
        let uniform = 1.0 / (archive_size as f64);
        for prob in out.iter_mut() {
            *prob = uniform;
        }
    }
}

/// Selects a 0-based archive rank from `probabilities` using a uniform draw in `[0, 1)`.
///
/// # Arguments
///
/// * `probabilities` - Non-empty slice of non-negative probabilities summing to one.
/// * `draw` - Uniform draw in `[0, 1)` (or `[0, 1]`).
///
/// # Returns
///
/// The chosen 0-based rank in `0..probabilities.len()`.
#[must_use]
pub fn select_rank(probabilities: &[f64], draw: f64) -> usize {
    let mut cumulative = 0.0;
    for (rank, &prob) in probabilities.iter().enumerate() {
        cumulative += prob;
        if draw <= cumulative {
            return rank;
        }
    }
    probabilities.len().saturating_sub(1)
}

/// Computes the floored per-coordinate standard deviation for `chosen_slot` at `coord`.
///
/// # Arguments
///
/// * `xi` - Positive convergence-speed multiplier.
/// * `keys` - Flat row-major archive keys of length `archive_size * n`.
/// * `n` - Random-key dimension.
/// * `chosen_slot` - Row index of the selected archive solution inside `keys`.
/// * `coord` - Coordinate index in `0..n`.
///
/// # Returns
///
/// `max(SIGMA_MIN, xi * sum_{e != chosen_slot} |s_e^coord - s_chosen^coord| / (k - 1))`.
#[must_use]
pub fn coordinate_sigma(xi: f64, keys: &[f64], n: usize, chosen_slot: usize, coord: usize) -> f64 {
    let archive_size = keys.len() / n;
    if archive_size <= 1 {
        return SIGMA_MIN;
    }
    let center = keys[chosen_slot * n + coord];
    let mut sum_distances = 0.0;
    for slot in 0..archive_size {
        if slot != chosen_slot {
            sum_distances += (keys[slot * n + coord] - center).abs();
        }
    }
    let raw = xi * (sum_distances / ((archive_size - 1) as f64));
    raw.max(SIGMA_MIN)
}

/// Evaluates `ln(x)` for positive finite `x` using pure IEEE-754 arithmetic so key generation is
/// bit-identical across operating systems.
#[inline]
fn portable_ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut exponent = ((bits >> 52) as i32) - 1023;
    let mut mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if mantissa > std::f64::consts::SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    let t = (mantissa - 1.0) / (mantissa + 1.0);
    let t2 = t * t;
    let mut poly = 1.0 / 21.0;
    for denom in [19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0] {
        poly = 1.0 / denom + t2 * poly;
    }
    (exponent as f64) * std::f64::consts::LN_2 + 2.0 * t * poly
}

/// Draws one `N(0, 1)` variate via the Marsaglia polar method using portable IEEE-754 math.
#[inline]
fn standard_normal(rng: &mut Rng) -> f64 {
    loop {
        let u = 2.0 * rng.f64() - 1.0;
        let v = 2.0 * rng.f64() - 1.0;
        let s = u * u + v * v;
        if (f64::MIN_POSITIVE..1.0).contains(&s) {
            return u * (-2.0 * portable_ln(s) / s).sqrt();
        }
    }
}

/// Samples a truncated Gaussian in `[0, 1)` with bounded retries, returning `(sample, attempts)`.
///
/// # Arguments
///
/// * `mu` - Center of the Gaussian kernel.
/// * `sigma` - Positive standard deviation.
/// * `rng` - Private random stream of the search.
///
/// # Returns
///
/// `(value, attempts)` where `value` lies in `[0, 1)` and `1 <= attempts <= MAX_SAMPLE_RETRIES`.
pub fn sample_truncated_normal_attempts(mu: f64, sigma: f64, rng: &mut Rng) -> (f64, usize) {
    for attempt in 1..=MAX_SAMPLE_RETRIES {
        let candidate = mu + sigma * standard_normal(rng);
        if (0.0..1.0).contains(&candidate) {
            return (candidate, attempt);
        }
    }
    (rng.f64(), MAX_SAMPLE_RETRIES)
}

/// Samples a truncated Gaussian in `[0, 1)` with at most `MAX_SAMPLE_RETRIES` draws.
///
/// # Arguments
///
/// * `mu` - Center of the Gaussian kernel.
/// * `sigma` - Positive standard deviation.
/// * `rng` - Private random stream of the search.
///
/// # Returns
///
/// A finite key strictly in `[0, 1)`.
pub fn sample_truncated_normal(mu: f64, sigma: f64, rng: &mut Rng) -> f64 {
    sample_truncated_normal_attempts(mu, sigma, rng).0
}

#[derive(Clone, Copy)]
struct Parameters {
    k: usize,
    m: usize,
    q: f64,
    xi: f64,
}

impl Parameters {
    fn from(values: &[f64]) -> Self {
        Self {
            k: values[0] as usize,
            m: values[1] as usize,
            q: values[2],
            xi: values[3],
        }
    }
}

/// Reusable per-run buffers so ACOR performs no per-generation heap allocations in steady state.
struct Buffers {
    probabilities: Vec<f64>,
    ants: Vec<f64>,
    ant_costs: Vec<f64>,
    scratch_keys: Vec<f64>,
    scratch_costs: Vec<f64>,
    leader_keys: Vec<f64>,
}

impl Buffers {
    fn new(n: usize, k: usize, m: usize) -> Self {
        Self {
            probabilities: Vec::with_capacity(k),
            ants: vec![0.0; n * m],
            ant_costs: vec![0.0; m],
            scratch_keys: Vec::with_capacity(n * k),
            scratch_costs: Vec::with_capacity(k),
            leader_keys: vec![0.0; n],
        }
    }

    fn fit(&mut self, n: usize, m: usize) {
        self.ants.resize(n * m, 0.0);
        self.ant_costs.resize(m, 0.0);
    }
}

/// Compacts `archive` to its top `keep` ranked solutions using reusable scratch buffers.
///
/// # Arguments
///
/// * `archive` - Ranked archive whose `order` indexes slots in non-decreasing cost order.
/// * `keep` - Number of best solutions to retain.
/// * `buffers` - Reusable scratch key and cost buffers swapped into `archive`.
fn compact_archive(archive: &mut Population, keep: usize, buffers: &mut Buffers) {
    let retained = keep.min(archive.order.len());
    buffers.scratch_keys.clear();
    buffers.scratch_costs.clear();
    for rank in 0..retained {
        let slot = archive.order[rank];
        buffers.scratch_keys.extend_from_slice(archive.slot(slot));
        buffers.scratch_costs.push(archive.costs[slot]);
    }
    std::mem::swap(&mut archive.keys, &mut buffers.scratch_keys);
    std::mem::swap(&mut archive.costs, &mut buffers.scratch_costs);
    archive.order.clear();
    archive.order.extend(0..retained);
}

/// Resizes the solution archive to `target_k`, keeping top solutions on shrink or sampling on grow.
///
/// # Arguments
///
/// * `archive` - Ranked solution archive.
/// * `target_k` - New archive size, at least `MIN_ARCHIVE_SIZE`.
/// * `buffers` - Reusable compaction buffers.
/// * `context` - Search context supplying evaluation and randomness.
///
/// # Errors
///
/// Propagates `Stop` when evaluating newly added solutions hits the search budget or cancellation.
fn resize_archive(
    archive: &mut Population,
    target_k: usize,
    buffers: &mut Buffers,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let old = archive.costs.len();
    if target_k < old {
        compact_archive(archive, target_k, buffers);
    } else if target_k > old {
        let n = archive.n;
        archive.resize(target_k);
        random_keys(&mut archive.keys[old * n..target_k * n], context.rng);
        context.search.eval_rows(
            &archive.keys[old * n..target_k * n],
            &mut archive.costs[old..target_k],
        )?;
        archive.rank(target_k);
    }
    Ok(())
}

/// Constructs one ant key vector into `out` by sampling the Gaussian archive kernel.
///
/// # Arguments
///
/// * `archive` - Ranked archive of size `k`.
/// * `probabilities` - Normalized rank probabilities of length `k`.
/// * `xi` - Positive convergence-speed multiplier.
/// * `rng` - Private random stream.
/// * `out` - Destination key slice of length `n`.
fn construct_ant(
    archive: &Population,
    probabilities: &[f64],
    xi: f64,
    rng: &mut Rng,
    out: &mut [f64],
) {
    let n = archive.n;
    let rank = select_rank(probabilities, rng.f64());
    let chosen_slot = archive.order[rank];
    let center = archive.slot(chosen_slot);
    for (coord, gene) in out.iter_mut().enumerate() {
        let sigma = coordinate_sigma(xi, &archive.keys, n, chosen_slot, coord);
        *gene = sample_truncated_normal(center[coord], sigma, rng);
    }
}

/// Merges `count` evaluated ants from `buffers` into `archive` and retains the `keep` best.
///
/// # Arguments
///
/// * `archive` - Current archive of `k` solutions.
/// * `count` - Number of newly evaluated ants in `buffers`.
/// * `keep` - Archive size `k` to retain after sorting.
/// * `buffers` - Reusable ant and compaction buffers.
fn merge_archive(archive: &mut Population, count: usize, keep: usize, buffers: &mut Buffers) {
    let old = archive.costs.len();
    archive
        .keys
        .extend_from_slice(&buffers.ants[..count * archive.n]);
    archive.costs.extend_from_slice(&buffers.ant_costs[..count]);
    archive.rank(old + count);
    compact_archive(archive, keep, buffers);
}

/// Evaluates `m` constructed ants, refines the best ant with RVND and returns `(best_idx, cost)`.
///
/// # Arguments
///
/// * `archive` - Ranked archive used to construct ants.
/// * `params` - Current `(k, m, q, xi)` settings.
/// * `buffers` - Reusable probability and ant buffers.
/// * `local` - Reusable RVND local searcher.
/// * `context` - Search context supplying evaluation, pool and random stream.
///
/// # Returns
///
/// `(best_ant_index, refined_cost)` after RVND refinement on the best ant of the generation.
///
/// # Errors
///
/// Propagates `Stop` when ant evaluation or RVND hits the budget or cancellation.
fn run_generation(
    archive: &Population,
    params: Parameters,
    buffers: &mut Buffers,
    local: &mut LocalSearch,
    context: &mut Context<'_, '_>,
) -> Result<(usize, f64), Stop> {
    let n = archive.n;
    fill_probabilities(archive.costs.len(), params.q, &mut buffers.probabilities);
    for ant in 0..params.m {
        construct_ant(
            archive,
            &buffers.probabilities,
            params.xi,
            context.rng,
            &mut buffers.ants[ant * n..(ant + 1) * n],
        );
    }
    context.search.eval_rows(
        &buffers.ants[..params.m * n],
        &mut buffers.ant_costs[..params.m],
    )?;
    let mut best_ant = 0;
    for index in 1..params.m {
        if buffers.ant_costs[index] < buffers.ant_costs[best_ant] {
            best_ant = index;
        }
    }
    let refined_cost = local.rvnd(
        &mut buffers.ants[best_ant * n..(best_ant + 1) * n],
        buffers.ant_costs[best_ant],
        context.strategy,
        context.search,
        context.pool,
        context.rng,
    )?;
    buffers.ant_costs[best_ant] = refined_cost;
    Ok((best_ant, refined_cost))
}

/// Runs gated Nelder-Mead exchange on the archive leader when enabled.
///
/// # Arguments
///
/// * `archive` - Ranked archive whose leader `order[0]` is refined.
/// * `best_cost` - Incumbent best cost, updated in place on strict improvement.
/// * `improved` - Whether the current generation already improved the incumbent.
/// * `buffers` - Reusable leader key buffer.
/// * `local` - Local searcher owning the Nelder-Mead instance.
/// * `context` - Search context supplying the exchange gate and pool.
///
/// # Errors
///
/// Propagates `Stop` when Nelder-Mead evaluation hits the budget or cancellation.
fn exchange_leader(
    archive: &mut Population,
    best_cost: &mut f64,
    improved: bool,
    buffers: &mut Buffers,
    local: &mut LocalSearch,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let leader_slot = archive.order[0];
    let mut leader_cost = archive.costs[leader_slot];
    let original_cost = leader_cost;
    buffers
        .leader_keys
        .copy_from_slice(archive.slot(leader_slot));
    context.exchange_incumbent(
        local.nelder_mead_mut(),
        &mut buffers.leader_keys,
        (&mut leader_cost, best_cost),
        improved,
    )?;
    if leader_cost < original_cost {
        archive
            .slot_mut(leader_slot)
            .copy_from_slice(&buffers.leader_keys);
        archive.costs[leader_slot] = leader_cost;
        archive.rank(archive.costs.len());
    }
    Ok(())
}

/// Resizes `archive` to `target_k` when `k` changed, updating `best_cost` on strict improvement.
///
/// # Errors
///
/// Propagates `Stop` when evaluating new archive members hits the budget or cancellation.
fn sync_archive_size(
    archive: &mut Population,
    target_k: usize,
    best_cost: &mut f64,
    buffers: &mut Buffers,
    context: &mut Context<'_, '_>,
) -> Result<bool, Stop> {
    if target_k == archive.costs.len() {
        return Ok(false);
    }
    resize_archive(archive, target_k, buffers, context)?;
    let leader_cost = archive.costs[archive.order[0]];
    if leader_cost < *best_cost {
        *best_cost = leader_cost;
        context.publish(*best_cost, archive.ranked(0));
        return Ok(true);
    }
    Ok(false)
}

/// Runs ACOR until the search budget, deadline or cancellation ends it.
///
/// # Arguments
///
/// * `spec` - Algorithm specification whose offline or online values are `[k, m, q, xi]`.
/// * `context` - Search context supplying the budgeted evaluator, pool and random stream.
///
/// # Returns
///
/// `Ok(())` never occurs on a normal run; the search ends with `Err(Stop)`.
///
/// # Errors
///
/// Returns `Stop` when evaluation, RVND, resizing or exchange is halted by the search.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut adapter = Adapter::new(spec, context)?;
    let mut params = Parameters::from(adapter.params());
    let mut archive = Population::new(n, params.k);
    random_keys(&mut archive.keys, context.rng);
    context
        .search
        .eval_rows(&archive.keys, &mut archive.costs)?;
    archive.rank(params.k);
    let mut best_cost = archive.costs[archive.order[0]];
    context.publish(best_cost, archive.ranked(0));
    let mut buffers = Buffers::new(n, params.k, params.m);
    let mut local = LocalSearch::new();
    loop {
        adapter.begin(context);
        params = Parameters::from(adapter.params());
        let previous_best = best_cost;
        let mut improved = sync_archive_size(
            &mut archive,
            params.k,
            &mut best_cost,
            &mut buffers,
            context,
        )?;
        buffers.fit(n, params.m);
        let (best_ant, refined_cost) =
            run_generation(&archive, params, &mut buffers, &mut local, context)?;
        if refined_cost < best_cost {
            best_cost = refined_cost;
            context.publish(best_cost, &buffers.ants[best_ant * n..(best_ant + 1) * n]);
            improved = true;
        }
        merge_archive(&mut archive, params.m, params.k, &mut buffers);
        exchange_leader(
            &mut archive,
            &mut best_cost,
            improved,
            &mut buffers,
            &mut local,
            context,
        )?;
        adapter.finish_epoch(previous_best, best_cost, refined_cost);
    }
}
