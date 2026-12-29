//! Genetic Algorithm with tournament selection and uniform crossover.
//!
//! Objective:
//! - Evolve a population by tournament selection, pairwise uniform crossover with
//!   per-gene mutation and a Nelder-Mead refinement of one individual.
//!
//! Technical approach:
//! - Three distinct random individuals compete per selection; selected parents are
//!   duplicated into a working generation.
//! - Each consecutive pair crosses with probability `prob_cros`, swapping genes with
//!   probability 0.5 and mutating each child gene with probability `prob_mut`;
//!   only crossed children are re-evaluated.
//! - Optional Q-learning adapts `(size_pop, prob_cros, prob_mut)`.
//! - Opt-in `Intensification::Rvnd` replaces the random-individual Nelder-Mead refinement by one
//!   RVND call on the best re-evaluated (modified) offspring; only a strict improvement overwrites
//!   that slot, and unchanged offspring keep their inherited cost without re-evaluation.
//! - Opt-in, experimental and unqualified `GaGeneration::V3` follows the mutation and elitism of
//!   RKO C++ 3.0: every offspring, including the unpaired last one of an odd population, redraws
//!   each gene with probability strictly below `prob_mut` independently of crossover; an offspring
//!   counts as modified when it crossed or redrew a gene; the best individual of the previous
//!   population replaces the worst offspring when strictly cheaper; an adaptive shrink keeps the
//!   cheapest individuals.
//! - Deviations of `V3` from RKO C++ 3.0: crossover keeps this engine's two independent exchange
//!   draws per gene (C++ swaps both genes on one draw), and the refinement follows
//!   `Intensification`, the Nelder-Mead exchange gate and the Q-learning reward of this engine.
//!
//! Flow (pseudocode):
//! 1. Score a random population and publish the best.
//! 2. Select, cross/mutate, refine one individual (or the best modified offspring under RVND),
//!    restore the previous elite under `V3`, replace the generation.
//! 3. Publish a better best, apply the Q-learning reward and check the budget.
//!
//! Important criteria:
//! - Population size must be at least three for tournament selection.
//! - `Legacy` mutates only crossed pairs and keeps its seeded trajectory.
//! - Every generation ends with `Search::check`, so the deadline and cancellation are honoured
//!   even when it evaluates nothing (no modified offspring and no refinement).
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[size_pop, prob_cros, prob_mut]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section genetic-algorithm-ga`.

pub use super::ga_generation::GaGeneration;
use super::ga_generation::{Individuals, cheapest_slot};
use super::{Adapter, Context, Spec};
use crate::local_search::{Intensification, LocalSearch};
use crate::operators::{PoolPolicy, random_keys};
use crate::rng::Rng;
use crate::search::Stop;

/// Applies the configured GA intensification to the generation's offspring.
///
/// # Arguments
///
/// * `offspring` - Flat keys of the generation, `refined.len()` genes per slot.
/// * `offspring_costs` - Cost of every offspring slot; the refined slot is updated in place.
/// * `modified` - Ascending slots that were re-evaluated this generation.
/// * `local` - Local-search engine with its Elite-policy Nelder-Mead arena.
/// * `refined` - Reusable scratch buffer of length `n`.
/// * `context` - Search context supplying the intensification policy, budget, pool and RNG.
///
/// # Returns
///
/// The cost of the refined offspring, or `f64::INFINITY` when RVND has no modified offspring.
///
/// # Errors
///
/// Propagates `Stop` if the refinement hits cancellation or the search budget.
fn intensify_offspring(
    offspring: &mut [f64],
    offspring_costs: &mut [f64],
    modified: &[usize],
    local: &mut LocalSearch,
    refined: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    match context.candidate_intensification.ga {
        Intensification::NelderMead => {
            refine_random_individual(offspring, offspring_costs, local, refined, context)
        }
        Intensification::Rvnd => refine_best_modified(
            offspring,
            offspring_costs,
            modified,
            local,
            refined,
            context,
        ),
        Intensification::Both => {
            let nm_cost =
                refine_random_individual(offspring, offspring_costs, local, refined, context)?;
            let rvnd_cost = refine_best_modified(
                offspring,
                offspring_costs,
                modified,
                local,
                refined,
                context,
            )?;
            Ok(nm_cost.min(rvnd_cost))
        }
    }
}

/// Runs legacy Nelder-Mead on one uniformly chosen offspring and writes the result back.
///
/// # Arguments
///
/// * `offspring` - Flat keys of the generation, `refined.len()` genes per slot.
/// * `offspring_costs` - Cost of every offspring slot; the chosen slot is updated in place.
/// * `local` - Local-search engine with its Elite-policy Nelder-Mead arena.
/// * `refined` - Reusable scratch buffer of length `n` receiving the refined keys.
/// * `context` - Search context supplying the budget, pool and RNG.
///
/// # Returns
///
/// The cost of the refined offspring, which is always written back to its slot.
///
/// # Errors
///
/// Propagates `Stop` if Nelder-Mead hits cancellation or the search budget.
fn refine_random_individual(
    offspring: &mut [f64],
    offspring_costs: &mut [f64],
    local: &mut LocalSearch,
    refined: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    if context.nm_exchange_enabled() {
        return Ok(f64::INFINITY);
    }
    let n = refined.len();
    let chosen = context.rng.below(offspring_costs.len());
    refined.copy_from_slice(&offspring[chosen * n..(chosen + 1) * n]);
    let refined_cost = local.nelder_mead(
        refined,
        offspring_costs[chosen],
        context.search,
        context.pool,
        context.rng,
    )?;
    offspring[chosen * n..(chosen + 1) * n].copy_from_slice(refined);
    offspring_costs[chosen] = refined_cost;
    Ok(refined_cost)
}

/// Runs one RVND call on the best modified offspring and reinserts it only when it improves.
///
/// # Arguments
///
/// * `offspring` - Flat keys of the generation, `refined.len()` genes per slot.
/// * `offspring_costs` - Cost of every offspring slot; updated in place on improvement.
/// * `modified` - Ascending slots that were re-evaluated this generation.
/// * `local` - Local-search engine with its Elite-policy Nelder-Mead arena.
/// * `refined` - Reusable scratch buffer of length `n` receiving the candidate keys.
/// * `context` - Search context supplying the RVND strategy, budget, pool and RNG.
///
/// # Returns
///
/// The cost of the best modified offspring after refinement, or `f64::INFINITY` when no
/// offspring changed this generation.
///
/// # Errors
///
/// Propagates `Stop` if RVND hits cancellation or the search budget.
fn refine_best_modified(
    offspring: &mut [f64],
    offspring_costs: &mut [f64],
    modified: &[usize],
    local: &mut LocalSearch,
    refined: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    let n = refined.len();
    let Some(slot) = cheapest_slot(modified.iter().copied(), offspring_costs) else {
        return Ok(f64::INFINITY);
    };
    let cost = offspring_costs[slot];
    refined.copy_from_slice(&offspring[slot * n..(slot + 1) * n]);
    let value = local.rvnd(
        refined,
        cost,
        context.strategy,
        context.search,
        context.pool,
        context.rng,
    )?;
    if value < cost {
        offspring[slot * n..(slot + 1) * n].copy_from_slice(refined);
        offspring_costs[slot] = value;
    }
    Ok(offspring_costs[slot])
}

/// Returns the index of the first lowest cost.
///
/// # Arguments
///
/// * `costs` - Non-empty finite costs of the population.
///
/// # Returns
///
/// The slot of the cheapest chromosome, the earliest one on ties.
fn leader_slot(costs: &[f64]) -> usize {
    let mut leader = 0;
    for index in 1..costs.len() {
        if costs[index] < costs[leader] {
            leader = index;
        }
    }
    leader
}

/// Fills `selected` with the winners of one three-way tournament per slot.
///
/// # Arguments
///
/// * `population` - Current generation, at least three individuals.
/// * `selected` - Receives one winner per slot.
/// * `rng` - Private random stream of the search.
fn select_parents(population: &Individuals, selected: &mut Individuals, rng: &mut Rng) {
    let size = population.costs.len();
    let n = population.keys.len() / size;
    selected.keys.resize(n * size, 0.0);
    selected.costs.resize(size, 0.0);
    for slot in 0..size {
        let first = rng.below(size);
        let mut second = rng.below(size - 1);
        if second >= first {
            second += 1;
        }
        let mut third = rng.below(size - 2);
        let (low, high) = if first < second {
            (first, second)
        } else {
            (second, first)
        };
        if third >= low {
            third += 1;
        }
        if third >= high {
            third += 1;
        }
        let mut winner = first;
        for rival in [second, third] {
            if population.costs[rival] < population.costs[winner] {
                winner = rival;
            }
        }
        selected.keys[slot * n..(slot + 1) * n]
            .copy_from_slice(&population.keys[winner * n..(winner + 1) * n]);
        selected.costs[slot] = population.costs[winner];
    }
}

/// Reusable buffers that replace one generation with the next.
///
/// Responsibilities:
/// - Select, vary, score and refine the offspring, apply the policy's elitism and swap them in.
///
/// Attributes:
///     selected (Individuals): Tournament winners.
///     offspring (Individuals): Generation being built.
///     gathered (Vec<f64>): Flat keys of the modified slots.
///     gathered_costs (Vec<f64>): Costs of the modified slots.
///     local (LocalSearch): Local search used for refinement and pool exchange.
///     refined (Vec<f64>): Scratch keys of the refined individual.
struct Breeder {
    selected: Individuals,
    offspring: Individuals,
    gathered: Vec<f64>,
    gathered_costs: Vec<f64>,
    local: LocalSearch,
    refined: Vec<f64>,
}

impl Breeder {
    /// Creates empty buffers for `n` genes per individual.
    fn new(n: usize) -> Self {
        Self {
            selected: Individuals::default(),
            offspring: Individuals::default(),
            gathered: Vec::new(),
            gathered_costs: Vec::new(),
            local: LocalSearch::with_policy(PoolPolicy::Elite),
            refined: vec![0.0; n],
        }
    }

    /// Replaces `population` with its offspring.
    ///
    /// # Arguments
    ///
    /// * `population` - Current generation, replaced in place.
    /// * `rates` - Crossover probability per pair and mutation probability per gene.
    /// * `context` - Search context supplying the policies, budget, pool and RNG.
    ///
    /// # Returns
    ///
    /// The best offspring cost after refinement; `Legacy` ignores an unpaired last slot.
    ///
    /// # Errors
    ///
    /// Propagates `Stop` if scoring or refinement hits cancellation or the search budget.
    fn breed(
        &mut self,
        population: &mut Individuals,
        rates: (f64, f64),
        context: &mut Context<'_, '_>,
    ) -> Result<f64, Stop> {
        let size = population.costs.len();
        let n = self.refined.len();
        let policy = context.ga_generation;
        select_parents(population, &mut self.selected, context.rng);
        let offspring = &mut self.offspring;
        offspring.keys.clone_from(&self.selected.keys);
        offspring.costs.clone_from(&self.selected.costs);
        policy.vary(&self.selected, offspring, rates, context.rng);
        self.gathered.clear();
        for &slot in &offspring.modified {
            self.gathered
                .extend_from_slice(&offspring.keys[slot * n..(slot + 1) * n]);
        }
        self.gathered_costs.resize(offspring.modified.len(), 0.0);
        context
            .search
            .eval_rows(&self.gathered, &mut self.gathered_costs)?;
        for (&slot, &cost) in offspring.modified.iter().zip(&self.gathered_costs) {
            offspring.costs[slot] = cost;
        }
        let ranked = match policy {
            GaGeneration::Legacy => size - size % 2,
            GaGeneration::V3 => size,
        };
        let best_offspring = offspring.costs[..ranked]
            .iter()
            .fold(f64::INFINITY, |best, &cost| best.min(cost));
        let refined_cost = intensify_offspring(
            &mut offspring.keys,
            &mut offspring.costs,
            &offspring.modified,
            &mut self.local,
            &mut self.refined,
            context,
        )?;
        if policy == GaGeneration::V3 {
            offspring.keep_elite(population);
        }
        std::mem::swap(population, offspring);
        Ok(best_offspring.min(refined_cost))
    }
}

/// Applies an adaptive population-size change, scoring new random individuals.
///
/// # Arguments
///
/// * `population` - Current generation, resized in place.
/// * `size` - Requested number of individuals.
/// * `context` - Search context supplying the generation policy, budget and RNG.
///
/// # Errors
///
/// Propagates `Stop` if scoring new individuals hits cancellation or the search budget.
fn resize_population(
    population: &mut Individuals,
    size: usize,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let n = context.search.dimension();
    let current = population.costs.len();
    if current < size {
        population.keys.resize(n * size, 0.0);
        population.costs.resize(size, 0.0);
        random_keys(&mut population.keys[current * n..], context.rng);
        context.search.eval_rows(
            &population.keys[current * n..],
            &mut population.costs[current..],
        )?;
    } else if current > size && context.ga_generation == GaGeneration::V3 {
        population.keep_cheapest(size);
    } else if current > size {
        population.keys.truncate(n * size);
        population.costs.truncate(size);
    }
    Ok(())
}

/// Runs the genetic algorithm until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut adapter = Adapter::new(spec, context)?;
    let size = adapter.params()[0] as usize;
    let mut population = Individuals {
        keys: vec![0.0; n * size],
        costs: vec![0.0; size],
        ..Individuals::default()
    };
    random_keys(&mut population.keys, context.rng);
    context
        .search
        .eval_rows(&population.keys, &mut population.costs)?;
    let leader = leader_slot(&population.costs);
    let mut best_cost = population.costs[leader];
    context.publish(best_cost, &population.keys[leader * n..(leader + 1) * n]);
    let mut breeder = Breeder::new(n);

    loop {
        adapter.begin(context);
        let (size_pop, crossover, mutation) = {
            let params = adapter.params();
            (params[0] as usize, params[1], params[2])
        };
        if adapter.adaptive() {
            resize_population(&mut population, size_pop, context)?;
        }
        let mut best_offspring = breeder.breed(&mut population, (crossover, mutation), context)?;

        let leader = leader_slot(&population.costs);
        let epoch_best = best_cost;
        let improved = population.costs[leader] < best_cost;
        if improved {
            best_cost = population.costs[leader];
            context.publish(best_cost, &population.keys[leader * n..(leader + 1) * n]);
        }
        let leader_keys = &mut population.keys[leader * n..(leader + 1) * n];
        context.exchange_incumbent(
            breeder.local.nelder_mead_mut(),
            leader_keys,
            (&mut population.costs[leader], &mut best_cost),
            improved,
        )?;
        best_offspring = best_offspring.min(population.costs[leader]);
        adapter.finish_epoch(epoch_best, best_cost, best_offspring);
        context.search.check()?;
    }
}

#[cfg(test)]
#[path = "ga_tests.rs"]
mod tests;
