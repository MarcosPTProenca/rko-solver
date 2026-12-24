//! Differential Evolution over random keys.
//!
//! Objective:
//! - Evolve a population of random-key vectors by differential mutation, binomial
//!   crossover and greedy or Metropolis selection, following the RKO 3.0 `DE` method
//!   (`Program/src/mh/DE.h`, MIT License, Chaves and Resende).
//!
//! Technical approach:
//! - Each generation builds all `p` trial vectors from the population at the start of the
//!   generation (synchronous update), so the trials are scored in one `Search::eval_rows`
//!   block and selection never reads a partially replaced population.
//! - Target `i` draws three distinct donors `r1, r2, r3` different from `i` and one mutation
//!   strategy per generation vector with probability 0.5: DE/rand/1
//!   `x_r1 + F (x_r2 - x_r3)` or DE/current-to-best/1 `x_i + F (best - x_r1) + F (x_r2 - x_r3)`,
//!   where `best` is the incumbent at the start of the generation.
//! - Binomial crossover takes each gene from the mutant with probability `Cr` and always
//!   takes coordinate `j_rand` from the mutant; keys leaving `[0, 1)` are reflected back into
//!   the interval with period 2.
//! - Selection replaces a target when its trial is not worse. `DeOptions::metropolis` also
//!   accepts a worse trial with probability `exp(-(f_t - f_i) / T)` where
//!   `T = std(costs) (1 - progress)`; a zero spread or a finished budget gives `T = 0`.
//! - `DeOptions::best_refinement` runs `LocalSearch::rvnd` on the best trial of the generation
//!   and writes it back when it is not worse than its position; the RVND sweep cap of the
//!   context bounds the work.
//! - Optional Q-learning adapts `(p, Cr, F)`; a larger `p` appends random vectors and a
//!   smaller `p` keeps the best ranked vectors, so the incumbent is never discarded.
//!
//! Flow (pseudocode):
//! 1. Initialize `p` random keys, evaluate them, rank and publish the best.
//! 2. Per generation: adapt `(p, Cr, F)` and resize the population when `p` changed.
//! 3. Compute the spread temperature and build `p` trials synchronously.
//! 4. Score all trials in one block, select per target and optionally refine the best trial.
//! 5. Rank, publish a strict incumbent improvement and reward the Q-learning epoch.
//!
//! Important criteria:
//! - Requires `p >= 4` so that `i`, `r1`, `r2` and `r3` are distinct.
//! - Complexity per generation is `O(p n)` for construction and selection, plus the scoring
//!   budget and the optional RVND call; the trial buffers are reused across generations.
//! - The module never reads the clock; progress comes from `Search::progress`.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[p, Cr, F]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.

use super::population::Population;
use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::rng::Rng;
use crate::search::Stop;

/// Smallest population for which DE keeps the target and three distinct donors.
pub const MIN_POPULATION: usize = 4;

/// Largest repair value strictly below one, used when reflection lands exactly on one.
const JUST_BELOW_ONE: f64 = 0.999_999;

/// Checks one DE parameter vector `[p, Cr, F]` against the population floor and rate domains.
///
/// # Arguments
///
/// * `values` - Offline or online values in axis order `[p, Cr, F]`.
///
/// # Returns
///
/// `true` when `p` is an integer of at least `MIN_POPULATION`, `Cr` lies in `[0, 1]` and `F`
/// is positive.
#[must_use]
pub fn values_ok(values: &[f64]) -> bool {
    values[0] >= MIN_POPULATION as f64
        && values[0].fract() == 0.0
        && (0.0..=1.0).contains(&values[1])
        && values[2] > 0.0
}

/// Opt-in RKO 3.0 DE selection and best-trial refinement settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeOptions {
    /// Accept worse trials with the spread-scaled Metropolis probability.
    pub metropolis: bool,
    /// Refine the best trial of each generation with RVND.
    pub best_refinement: bool,
}

#[derive(Clone, Copy)]
struct Parameters {
    p: usize,
    cr: f64,
    f: f64,
}

impl Parameters {
    fn from(values: &[f64]) -> Self {
        Self {
            p: values[0] as usize,
            cr: values[1],
            f: values[2],
        }
    }
}

/// Brings a key back into `[0, 1)` by reflection with period 2 (RKO 3.0 `DERepairKey`).
///
/// # Arguments
///
/// * `value` - Finite key produced by the mutation, possibly outside `[0, 1)`.
///
/// # Returns
///
/// The reflected key, in `[0, 1)`.
#[must_use]
pub fn reflect_key(value: f64) -> f64 {
    let folded = value.rem_euclid(2.0);
    let reflected = if folded >= 1.0 { 2.0 - folded } else { folded };
    if reflected >= 1.0 {
        JUST_BELOW_ONE
    } else {
        reflected
    }
}

/// Mutant value of one gene under the selected DE strategy.
///
/// # Arguments
///
/// * `rand_one` - `true` for DE/rand/1, `false` for DE/current-to-best/1.
/// * `target` - Gene of the target vector `x_i`.
/// * `best` - Gene of the incumbent best vector.
/// * `r1` - Gene of donor `r1`.
/// * `r2` - Gene of donor `r2`.
/// * `r3` - Gene of donor `r3`.
/// * `scale` - Differential weight `F`.
///
/// # Returns
///
/// The unrepaired mutant gene.
#[inline]
#[must_use]
pub fn mutant_gene(rand_one: bool, target: f64, best: f64, donors: [f64; 3], scale: f64) -> f64 {
    let [r1, r2, r3] = donors;
    if rand_one {
        r1 + scale * (r2 - r3)
    } else {
        target + scale * (best - r1) + scale * (r2 - r3)
    }
}

/// Draws one index in `[0, size)` that is not in `taken`.
///
/// # Arguments
///
/// * `size` - Number of candidate indices; must exceed `taken.len()`.
/// * `taken` - Indices that must not be returned.
/// * `rng` - Random source.
///
/// # Returns
///
/// A uniformly drawn index outside `taken`.
fn draw_excluding(size: usize, taken: &[usize], rng: &mut Rng) -> usize {
    loop {
        let candidate = rng.below(size);
        if !taken.contains(&candidate) {
            return candidate;
        }
    }
}

/// Draws donors `r1`, `r2`, `r3` pairwise distinct and different from `target`.
///
/// # Arguments
///
/// * `target` - Index of the target vector.
/// * `size` - Population size, at least `MIN_POPULATION`.
/// * `rng` - Random source.
///
/// # Returns
///
/// The three donor indices in draw order.
fn distinct_donors(target: usize, size: usize, rng: &mut Rng) -> [usize; 3] {
    let r1 = draw_excluding(size, &[target], rng);
    let r2 = draw_excluding(size, &[target, r1], rng);
    let r3 = draw_excluding(size, &[target, r1, r2], rng);
    [r1, r2, r3]
}

/// Builds the binomial-crossover trial of one target into `out`.
///
/// # Arguments
///
/// * `population` - Population of the generation start; its slots are read only.
/// * `best` - Incumbent best vector used by DE/current-to-best/1.
/// * `target` - Index of the target vector.
/// * `params` - Current `(p, Cr, F)`; `F` scales the mutant and `Cr` sets the crossover rate.
/// * `rng` - Random source for donors, strategy, forced coordinate and gene draws.
/// * `out` - Destination trial of length `n`.
fn build_trial(
    population: &Population,
    best: &[f64],
    target: usize,
    params: Parameters,
    rng: &mut Rng,
    out: &mut [f64],
) {
    let (scale, crossover) = (params.f, params.cr);
    let [r1, r2, r3] = distinct_donors(target, population.costs.len(), rng);
    let rand_one = rng.f64() < 0.5;
    let forced = rng.below(out.len());
    let current = population.slot(target);
    let (first, second, third) = (
        population.slot(r1),
        population.slot(r2),
        population.slot(r3),
    );
    for (j, gene) in out.iter_mut().enumerate() {
        if rng.f64() <= crossover || j == forced {
            let mutant = mutant_gene(
                rand_one,
                current[j],
                best[j],
                [first[j], second[j], third[j]],
                scale,
            );
            *gene = reflect_key(mutant);
        } else {
            *gene = current[j];
        }
    }
}

/// Population standard deviation of the costs, used as the Metropolis temperature scale.
///
/// # Arguments
///
/// * `costs` - Finite costs of the current population.
///
/// # Returns
///
/// The population standard deviation, zero when all costs are equal.
fn spread(costs: &[f64]) -> f64 {
    let count = costs.len() as f64;
    let mean = costs.iter().sum::<f64>() / count;
    let variance = costs.iter().map(|cost| (cost - mean).powi(2)).sum::<f64>() / count;
    variance.sqrt()
}

/// Decides whether a trial replaces its target.
///
/// A trial that is not worse is always accepted and draws no random number. A worse trial is
/// accepted only when `temperature` is positive, with probability `exp(-(trial - parent) / T)`.
///
/// # Arguments
///
/// * `trial` - Cost of the trial.
/// * `parent` - Cost of the target.
/// * `temperature` - Metropolis temperature; zero disables worse-trial acceptance.
/// * `rng` - Random source, consulted only for worse trials at positive temperature.
///
/// # Returns
///
/// `true` when the trial replaces the target.
fn accepts(trial: f64, parent: f64, temperature: f64, rng: &mut Rng) -> bool {
    if trial <= parent {
        return true;
    }
    temperature > 0.0 && rng.f64() < (-(trial - parent) / temperature).exp()
}

/// Resizes the population to `size`, keeping the best ranked vectors when it shrinks.
///
/// Growth appends uniform random keys and evaluates only the new slots through the budgeted
/// search. The population must be ranked on entry, and it is ranked again on exit.
///
/// # Arguments
///
/// * `current` - Population to resize.
/// * `size` - Requested population size, at least `MIN_POPULATION`.
/// * `scratch` - Reusable buffer for compaction.
/// * `context` - Search context supplying evaluation and the random stream.
///
/// # Errors
///
/// Propagates `Stop` when the search budget or cancellation ends during growth.
fn resize_population(
    current: &mut Population,
    size: usize,
    scratch: &mut Vec<f64>,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let old = current.costs.len();
    if size < old {
        current.compact(size, scratch);
    } else {
        current.resize(size);
        let n = current.n;
        random_keys(&mut current.keys[old * n..size * n], context.rng);
        context.search.eval_rows(
            &current.keys[old * n..size * n],
            &mut current.costs[old..size],
        )?;
    }
    current.rank(size);
    Ok(())
}

/// Reusable per-run buffers holding the trial vectors, their costs and the refined best trial.
struct Buffers {
    trials: Vec<f64>,
    trial_costs: Vec<f64>,
    refined: Vec<f64>,
}

impl Buffers {
    /// Allocates buffers for `size` trials of `n` keys each.
    ///
    /// # Arguments
    ///
    /// * `n` - Number of random keys per vector.
    /// * `size` - Population size.
    ///
    /// # Returns
    ///
    /// Zero-filled buffers sized for one generation.
    fn new(n: usize, size: usize) -> Self {
        Self {
            trials: vec![0.0; n * size],
            trial_costs: vec![0.0; size],
            refined: vec![0.0; n],
        }
    }

    /// Resizes the trial buffers to a population of `size` vectors.
    ///
    /// # Arguments
    ///
    /// * `n` - Number of random keys per vector.
    /// * `size` - New population size.
    fn fit(&mut self, n: usize, size: usize) {
        self.trials.resize(n * size, 0.0);
        self.trial_costs.resize(size, 0.0);
    }
}

/// Builds all trials of a generation, scores them in one block and applies selection.
///
/// # Arguments
///
/// * `current` - Population of the generation start, replaced in place by the selected vectors.
/// * `best` - Incumbent best vector at the start of the generation.
/// * `buffers` - Reusable trial vectors and costs sized for `params.p`.
/// * `params` - Current `(p, Cr, F)`.
/// * `temperature` - Metropolis temperature for this generation.
/// * `context` - Search context supplying the budgeted evaluator and random stream.
///
/// # Returns
///
/// `Ok((best_trial, cost))`, the index and cost of the lowest-cost trial.
///
/// # Errors
///
/// Propagates `Stop` when scoring hits the budget or cancellation; no selection is applied then.
fn generation(
    current: &mut Population,
    best: &[f64],
    buffers: &mut Buffers,
    params: Parameters,
    temperature: f64,
    context: &mut Context<'_, '_>,
) -> Result<(usize, f64), Stop> {
    let n = current.n;
    let size = params.p;
    for target in 0..size {
        build_trial(
            current,
            best,
            target,
            params,
            context.rng,
            &mut buffers.trials[target * n..(target + 1) * n],
        );
    }
    context.search.eval_rows(
        &buffers.trials[..size * n],
        &mut buffers.trial_costs[..size],
    )?;
    let costs = &buffers.trial_costs[..size];
    let mut best_trial = 0;
    for (index, cost) in costs.iter().enumerate() {
        if *cost < costs[best_trial] {
            best_trial = index;
        }
    }
    for (target, &cost) in costs.iter().enumerate() {
        if accepts(cost, current.costs[target], temperature, context.rng) {
            current
                .slot_mut(target)
                .copy_from_slice(&buffers.trials[target * n..(target + 1) * n]);
            current.costs[target] = cost;
        }
    }
    Ok((best_trial, costs[best_trial]))
}

/// Metropolis temperature of a generation: population spread scaled by the remaining budget.
///
/// # Arguments
///
/// * `costs` - Costs of the current population.
/// * `metropolis` - Whether Metropolis selection is enabled; disabled gives zero.
/// * `progress` - Fraction of the search budget used, in `[0, 1]`.
///
/// # Returns
///
/// `std(costs) * (1 - progress)` when Metropolis is enabled, otherwise zero.
fn temperature(costs: &[f64], metropolis: bool, progress: f64) -> f64 {
    if metropolis {
        spread(costs) * (1.0 - progress)
    } else {
        0.0
    }
}

/// Runs RVND on the best trial of a generation and writes it back when not worse.
///
/// # Arguments
///
/// * `current` - Population whose slot `best_trial` may receive the refined vector.
/// * `buffers` - Trial buffers; the best trial is copied into `buffers.refined` first.
/// * `best_trial` - Index of the best trial of the generation.
/// * `best_offspring` - Cost of that trial, the starting point of the descent.
/// * `searcher` - Reusable local-search engine.
/// * `context` - Search context supplying the RVND options, pool and random stream.
///
/// # Errors
///
/// Propagates `Stop` when the descent hits the budget or cancellation.
fn refine_best(
    current: &mut Population,
    buffers: &mut Buffers,
    best_trial: usize,
    best_offspring: f64,
    searcher: &mut LocalSearch,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let n = current.n;
    buffers
        .refined
        .copy_from_slice(&buffers.trials[best_trial * n..(best_trial + 1) * n]);
    let refined_cost = searcher.rvnd(
        &mut buffers.refined,
        best_offspring,
        context.strategy,
        context.search,
        context.pool,
        context.rng,
    )?;
    if refined_cost <= current.costs[best_trial] {
        current
            .slot_mut(best_trial)
            .copy_from_slice(&buffers.refined);
        current.costs[best_trial] = refined_cost;
    }
    Ok(())
}

/// Ranks the population and publishes its leader when it strictly improves the incumbent.
///
/// # Arguments
///
/// * `current` - Population to rank; its leader is copied into `best` on improvement.
/// * `best` - Incumbent key vector, overwritten on improvement.
/// * `best_cost` - Incumbent cost before this generation.
/// * `context` - Search context supplying the pool for publication.
///
/// # Returns
///
/// The incumbent cost after the generation.
fn record_leader(
    current: &mut Population,
    best: &mut [f64],
    best_cost: f64,
    context: &Context<'_, '_>,
) -> f64 {
    let size = current.costs.len();
    current.rank(size);
    let leader = current.order[0];
    if current.costs[leader] < best_cost {
        best.copy_from_slice(current.slot(leader));
        context.publish(current.costs[leader], best);
        current.costs[leader]
    } else {
        best_cost
    }
}

/// Runs DE until the search budget ends.
///
/// # Arguments
///
/// * `spec` - Algorithm specification whose offline or online values are `[p, Cr, F]`.
/// * `context` - Search context supplying the budgeted evaluator, pool, random stream and DE options.
///
/// # Returns
///
/// `Ok(())` never occurs on a normal run; the search ends with `Err(Stop)` when the budget,
/// deadline or cancellation is reached.
///
/// # Errors
///
/// Returns `Stop` when evaluation, refinement or adaptive resizing is halted by the search.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let options = context.de_options;
    let mut adapter = Adapter::new(spec, context)?;
    let mut params = Parameters::from(adapter.params());
    let mut current = Population::new(n, params.p);
    let mut scratch: Vec<f64> = Vec::new();
    random_keys(&mut current.keys, context.rng);
    context
        .search
        .eval_rows(&current.keys, &mut current.costs)?;
    current.rank(params.p);
    let mut best = current.ranked(0).to_vec();
    let mut best_cost = current.costs[current.order[0]];
    context.publish(best_cost, &best);
    let mut buffers = Buffers::new(n, params.p);
    let mut searcher = LocalSearch::new();
    loop {
        adapter.begin(context);
        let next = Parameters::from(adapter.params());
        if next.p != current.costs.len() {
            resize_population(&mut current, next.p, &mut scratch, context)?;
        }
        params = next;
        buffers.fit(n, params.p);
        let previous_best = best_cost;
        let temperature = temperature(
            &current.costs,
            options.metropolis,
            context.search.progress(),
        );
        let (best_trial, best_offspring) = generation(
            &mut current,
            &best,
            &mut buffers,
            params,
            temperature,
            context,
        )?;
        if options.best_refinement {
            refine_best(
                &mut current,
                &mut buffers,
                best_trial,
                best_offspring,
                &mut searcher,
                context,
            )?;
        }
        best_cost = record_leader(&mut current, &mut best, best_cost, context);
        adapter.finish_epoch(previous_best, best_cost, best_offspring);
    }
}

#[cfg(test)]
#[path = "de_tests.rs"]
mod tests;
