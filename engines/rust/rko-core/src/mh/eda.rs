//! Sparse Edge-Histogram Estimation of Distribution Algorithm (EDA — Sparse EHBSA/WT).
//!
//! Objective:
//! - Evolve a population of random-key vectors by learning a sparse, exponentially smoothed
//!   circular edge histogram over elite sorted-key permutations and sampling offspring with
//!   template preservation (Tsutsui EHBSA/WT adapted to random keys, following RKO 3.0
//!   `Program/src/mh/EDA.h`, MIT License, Chaves and Resende).
//!
//! Technical approach:
//! - Delegates the sparse edge histogram (`MAX_ADJ = 32`, directed `1.0`, reverse `0.5`, EMA
//!   decay and `< 0.02` pruning) and `O(n)` template sampler to `mh::eda_model`.
//! - Pool injection is an explicit separate policy controlled by `offline[4]` (`pool_injection`,
//!   default `0` disabled). When positive, every `POOL_PERIOD` (`3`) generations starting at
//!   generation 1, up to `pool_injection` top pool elites join the training set and are chosen
//!   as templates with probability `POOL_TEMPLATE_PROB` (`0.25`).
//! - The best sampled offspring of each generation is intensified with `LocalSearch::rvnd`,
//!   survivors replace the non-elite slots, and optional Q-learning adapts `(p, cut, alpha, epsilon)`.
//!
//! Flow (pseudocode):
//! 1. Initialize `p` random keys, evaluate them in one block, rank and publish the best.
//! 2. Per generation: adapt `(p, cut, alpha, epsilon)` and resize the population if `p` changed.
//! 3. Select top `max(3, round(0.40 * p))` elites plus optional pool elites every 3rd gen.
//! 4. Update the sparse edge histogram, sample `p - elite_count` offspring, score them and
//!    intensify the best offspring with RVND.
//! 5. Replace non-elites, rank, publish improvements, run gated NM exchange if enabled, and
//!    update Q-learning on the completed generation.
//!
//! Important criteria:
//! - Requires `p >= 6` (integer), `0 < cut <= 1`, `0 < alpha < 1`, `epsilon >= 0`, and integer
//!   `pool_injection >= 0` when supplied.
//! - Domain-neutral: operates purely on random-key vectors without problem-specific logic.
//! - Never reads the clock directly; every evaluation routes through `Search`.
//! - Hot loops reuse caller-owned buffers without per-evaluation heap allocations.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[p, cut, alpha, epsilon]` (optional offline slot 4 `pool_injection`,
//!   default `0`) and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and shared pool carry the result.
//!
//! References:
//! - `docs/references.md, section estimation-of-distribution-algorithm-eda`.

use super::eda_model::HistogramUpdate;
pub use super::eda_model::{
    EdgeHistogram, EdgeWeight, MAX_ADJ, PRUNE_THRESHOLD, SampleParams, Sampler, build_permutation,
};
use super::population::Population;
use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::search::Stop;

/// Fraction of the EDA population used to train the edge histogram (`EDA_ELITE_FRAC`).
pub const ELITE_FRAC: f64 = 0.40;

/// Generation period for optional shared-pool elite injection (`EDA_POOL_PERIOD`).
pub const POOL_PERIOD: usize = 3;

/// Probability of drawing a template from the injected pool sample when non-empty.
pub const POOL_TEMPLATE_PROB: f64 = 0.25;

/// Smallest valid EDA population size (`popSize >= 6`).
pub const MIN_POPULATION: usize = 6;

#[derive(Clone, Copy)]
struct Parameters {
    p: usize,
    cut: f64,
    alpha: f64,
    epsilon: f64,
}

impl Parameters {
    fn from(values: &[f64]) -> Self {
        Self {
            p: values[0] as usize,
            cut: values[1],
            alpha: values[2],
            epsilon: values[3],
        }
    }
}

/// Checks whether a scalar is an integral number at or above `minimum`.
fn is_int_at_least(value: f64, minimum: f64) -> bool {
    value >= minimum && value.fract() == 0.0
}

/// Checks `(cut, alpha, epsilon)` against their valid domains.
fn rates_ok(cut: f64, alpha: f64, epsilon: f64) -> bool {
    (0.0 < cut && cut <= 1.0) && (0.0 < alpha && alpha < 1.0) && epsilon >= 0.0
}

/// Checks one EDA parameter vector `[p, cut, alpha, epsilon]` or
/// `[p, cut, alpha, epsilon, pool_injection]`.
///
/// # Arguments
///
/// * `values` - Offline (length 4 or 5) or online (length 4) parameter vector.
///
/// # Returns
///
/// `true` when every entry is finite and within its valid domain.
#[must_use]
pub fn values_ok(values: &[f64]) -> bool {
    if !matches!(values.len(), 4 | 5) || !values.iter().all(|v| v.is_finite()) {
        return false;
    }
    is_int_at_least(values[0], MIN_POPULATION as f64)
        && rates_ok(values[1], values[2], values[3])
        && values
            .get(4)
            .is_none_or(|&count| is_int_at_least(count, 0.0))
}

/// Reads the explicit pool-injection elite count from `spec.offline[4]`, defaulting to `0`.
///
/// # Arguments
///
/// * `spec` - Validated EDA specification.
///
/// # Returns
///
/// Maximum number of pool elites injected every `POOL_PERIOD` generations (`0` disables sharing).
#[must_use]
pub fn pool_injection_of(spec: &Spec) -> usize {
    spec.offline.get(4).map_or(0, |&value| value as usize)
}

/// Reusable per-run buffers holding offspring, pool elite keys and compaction scratch.
struct Buffers {
    offspring: Vec<f64>,
    offspring_costs: Vec<f64>,
    pool_keys: Vec<f64>,
    scratch: Vec<f64>,
}

impl Buffers {
    fn new(n: usize, size: usize, pool_injection: usize) -> Self {
        Self {
            offspring: vec![0.0; n * size],
            offspring_costs: vec![0.0; size],
            pool_keys: Vec::with_capacity(n * pool_injection),
            scratch: Vec::new(),
        }
    }

    fn fit_offspring(&mut self, n: usize, count: usize) {
        if self.offspring.len() < n * count {
            self.offspring.resize(n * count, 0.0);
        }
        if self.offspring_costs.len() < count {
            self.offspring_costs.resize(count, 0.0);
        }
    }
}

/// Computes the number of elite solutions kept and used for training in a population of `size`.
fn elite_count_of(size: usize) -> usize {
    ((ELITE_FRAC * size as f64).round() as usize)
        .max(3)
        .min(size)
}

#[derive(Clone, Copy)]
struct OffspringStep {
    elite_count: usize,
    num_off: usize,
    pool_count: usize,
    sample: SampleParams,
}

/// Draws `num_off` offspring into `buffers.offspring` and scores them in one batch.
fn sample_and_score_offspring(
    current: &Population,
    histogram: &EdgeHistogram,
    sampler: &mut Sampler,
    buffers: &mut Buffers,
    step: OffspringStep,
    context: &mut Context<'_, '_>,
) -> Result<usize, Stop> {
    let n = current.n;
    buffers.fit_offspring(n, step.num_off);
    for index in 0..step.num_off {
        let from_pool = step.pool_count > 0 && context.rng.f64() < POOL_TEMPLATE_PROB;
        let templ = if from_pool {
            let pick = context.rng.below(step.pool_count);
            &buffers.pool_keys[pick * n..(pick + 1) * n]
        } else {
            let pick = context.rng.below(step.elite_count);
            current.ranked(pick)
        };
        sampler.sample(
            templ,
            histogram,
            step.sample,
            context.rng,
            &mut buffers.offspring[index * n..(index + 1) * n],
        );
    }
    context.search.eval_rows(
        &buffers.offspring[..step.num_off * n],
        &mut buffers.offspring_costs[..step.num_off],
    )?;
    let mut best_off = 0;
    for index in 1..step.num_off {
        if buffers.offspring_costs[index] < buffers.offspring_costs[best_off] {
            best_off = index;
        }
    }
    Ok(best_off)
}

/// Replaces non-elite slots with the newly generated offspring and re-ranks the population.
fn replace_non_elites(current: &mut Population, buffers: &Buffers, elite_count: usize) {
    let n = current.n;
    let size = current.costs.len();
    for offset in 0..(size - elite_count) {
        let slot = current.order[elite_count + offset];
        current
            .slot_mut(slot)
            .copy_from_slice(&buffers.offspring[offset * n..(offset + 1) * n]);
        current.costs[slot] = buffers.offspring_costs[offset];
    }
    current.rank(size);
}

/// Updates the incumbent best and publishes strict improvements to the shared pool.
fn sync_incumbent(
    current: &Population,
    best: &mut [f64],
    best_cost: &mut f64,
    context: &Context<'_, '_>,
) -> bool {
    let leader = current.order[0];
    let leader_cost = current.costs[leader];
    if leader_cost < *best_cost {
        best.copy_from_slice(current.slot(leader));
        *best_cost = leader_cost;
        context.publish(*best_cost, best);
        return true;
    }
    false
}

/// Mutable state held across EDA generations without per-evaluation allocations.
struct State {
    current: Population,
    best: Vec<f64>,
    best_cost: f64,
    histogram: EdgeHistogram,
    sampler: Sampler,
    buffers: Buffers,
    local: LocalSearch,
    pool_injection: usize,
    first_gen: bool,
    generation: u64,
}

impl State {
    fn initialize(
        n: usize,
        p: usize,
        pool_injection: usize,
        context: &mut Context<'_, '_>,
    ) -> Result<Self, Stop> {
        let mut current = Population::new(n, p);
        random_keys(&mut current.keys, context.rng);
        context
            .search
            .eval_rows(&current.keys, &mut current.costs)?;
        current.rank(p);
        let best = current.ranked(0).to_vec();
        let best_cost = current.costs[current.order[0]];
        context.publish(best_cost, &best);
        Ok(Self {
            current,
            best,
            best_cost,
            histogram: EdgeHistogram::new(n),
            sampler: Sampler::new(n),
            buffers: Buffers::new(n, p, pool_injection),
            local: LocalSearch::new(),
            pool_injection,
            first_gen: true,
            generation: 0,
        })
    }

    fn step(&mut self, params: Parameters, context: &mut Context<'_, '_>) -> Result<f64, Stop> {
        let n = self.current.n;
        self.generation += 1;
        let mut improved = false;
        if params.p != self.current.costs.len() {
            self.current
                .resize_and_rank(params.p, &mut self.buffers.scratch, context)?;
            improved |= sync_incumbent(&self.current, &mut self.best, &mut self.best_cost, context);
        }
        let elite_count = elite_count_of(params.p);
        let pool_count = self.load_pool_sample(n, context);
        self.histogram.update_from_sources(
            &self.current,
            &self.buffers.pool_keys,
            HistogramUpdate {
                elite_count,
                pool_count,
                alpha: params.alpha,
                first_gen: self.first_gen,
            },
        );
        self.first_gen = false;
        let step = OffspringStep {
            elite_count,
            num_off: params.p - elite_count,
            pool_count,
            sample: SampleParams {
                cut_ratio: params.cut,
                eps_smooth: params.epsilon,
            },
        };
        let best_off = sample_and_score_offspring(
            &self.current,
            &self.histogram,
            &mut self.sampler,
            &mut self.buffers,
            step,
            context,
        )?;
        let best_off_cost = self.local.rvnd(
            &mut self.buffers.offspring[best_off * n..(best_off + 1) * n],
            self.buffers.offspring_costs[best_off],
            context.strategy,
            context.search,
            context.pool,
            context.rng,
        )?;
        self.buffers.offspring_costs[best_off] = best_off_cost;
        replace_non_elites(&mut self.current, &self.buffers, elite_count);
        improved |= sync_incumbent(&self.current, &mut self.best, &mut self.best_cost, context);
        self.maybe_exchange(params.p, improved, context)?;
        Ok(best_off_cost)
    }

    fn load_pool_sample(&mut self, n: usize, context: &Context<'_, '_>) -> usize {
        if self.pool_injection > 0 && self.generation % POOL_PERIOD as u64 == 1 {
            context
                .pool
                .copy_top_keys(self.pool_injection, n, &mut self.buffers.pool_keys)
        } else {
            self.buffers.pool_keys.clear();
            0
        }
    }

    fn maybe_exchange(
        &mut self,
        p: usize,
        improved: bool,
        context: &mut Context<'_, '_>,
    ) -> Result<(), Stop> {
        if !context.nm_exchange_enabled() {
            return Ok(());
        }
        let leader = self.current.order[0];
        let mut leader_cost = self.current.costs[leader];
        if context.exchange_incumbent(
            self.local.nelder_mead_mut(),
            self.current.slot_mut(leader),
            (&mut leader_cost, &mut self.best_cost),
            improved,
        )? {
            self.best.copy_from_slice(self.current.slot(leader));
        }
        self.current.costs[leader] = leader_cost;
        self.current.rank(p);
        Ok(())
    }
}

/// Runs sparse edge-histogram EDA until the search budget ends.
///
/// # Arguments
///
/// * `spec` - Algorithm specification whose offline or online values are `[p, cut, alpha, epsilon]`
///   with optional offline slot 4 holding `pool_injection` (default `0`).
/// * `context` - Search context supplying the budgeted evaluator, pool and random stream.
///
/// # Returns
///
/// `Ok(())` never occurs on a normal run; the search ends with `Err(Stop)` when the budget,
/// deadline or cancellation is reached.
///
/// # Errors
///
/// Returns `Stop` when evaluation, RVND refinement or adaptive resizing is halted by the search.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let pool_injection = pool_injection_of(spec);
    let mut adapter = Adapter::new(spec, context)?;
    let initial = Parameters::from(adapter.params());
    let mut state = State::initialize(n, initial.p, pool_injection, context)?;
    loop {
        adapter.begin(context);
        let params = Parameters::from(adapter.params());
        let previous_best = state.best_cost;
        let best_off_cost = state.step(params, context)?;
        adapter.finish_epoch(previous_best, state.best_cost, best_off_cost);
    }
}
