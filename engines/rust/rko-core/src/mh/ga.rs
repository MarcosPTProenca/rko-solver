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
use crate::search::{Stop, first_lowest};

/// Runs legacy Nelder-Mead on one uniformly chosen offspring and writes the result back.
///
/// # Arguments
///
/// * `offspring` - Generation being built; the chosen slot is updated in place.
/// * `local` - Local-search engine with its Elite-policy Nelder-Mead arena.
/// * `refined` - Reusable scratch buffer of length `n` receiving the refined keys.
/// * `context` - Search context supplying the budget, pool and RNG.
///
/// # Returns
///
/// The cost of the refined offspring, or `f64::INFINITY` when the exchange gate replaces it.
///
/// # Errors
///
/// Propagates `Stop` if Nelder-Mead hits cancellation or the search budget.
fn refine_random_individual(
    offspring: &mut Individuals,
    local: &mut LocalSearch,
    refined: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    if context.nm_exchange_enabled() {
        return Ok(f64::INFINITY);
    }
    let n = refined.len();
    let chosen = context.rng.below(offspring.costs.len());
    let keys = &mut offspring.keys[chosen * n..(chosen + 1) * n];
    refined.copy_from_slice(keys);
    let refined_cost = context.nelder_mead(local, refined, offspring.costs[chosen])?;
    keys.copy_from_slice(refined);
    offspring.costs[chosen] = refined_cost;
    Ok(refined_cost)
}

/// Runs one RVND call on the best modified offspring and reinserts it only when it improves.
///
/// Returns the final cost of that offspring, or `f64::INFINITY` when the generation changed
/// none; `Stop` is propagated as in `refine_random_individual`.
fn refine_best_modified(
    offspring: &mut Individuals,
    local: &mut LocalSearch,
    refined: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    let n = refined.len();
    let Some(slot) = cheapest_slot(offspring.modified.iter().copied(), &offspring.costs) else {
        return Ok(f64::INFINITY);
    };
    let keys = &mut offspring.keys[slot * n..(slot + 1) * n];
    refined.copy_from_slice(keys);
    let value = context.rvnd(local, refined, offspring.costs[slot])?;
    if value < offspring.costs[slot] {
        keys.copy_from_slice(refined);
        offspring.costs[slot] = value;
    }
    Ok(offspring.costs[slot])
}

/// Returns the winner of a tournament between three distinct uniform rivals; the first drawn
/// wins ties.
fn tournament(costs: &[f64], rng: &mut Rng) -> usize {
    let size = costs.len();
    let first = rng.below(size);
    let mut second = rng.below(size - 1);
    if second >= first {
        second += 1;
    }
    let mut third = rng.below(size - 2);
    for taken in [first.min(second), first.max(second)] {
        if third >= taken {
            third += 1;
        }
    }
    let rivals = [first, second, third];
    rivals[first_lowest(&rivals.map(|rival| costs[rival]))]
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
        let winner = tournament(&population.costs, rng);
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
        let refined_cost = self.intensify(context)?;
        let offspring = &mut self.offspring;
        if policy == GaGeneration::V3 {
            offspring.keep_elite(population);
        }
        std::mem::swap(population, offspring);
        Ok(best_offspring.min(refined_cost))
    }

    /// Applies the configured intensification to the scored offspring and returns the lowest
    /// refined cost, `f64::INFINITY` when nothing was refined.
    ///
    /// # Errors
    ///
    /// Propagates `Stop` if a refinement hits cancellation or the search budget.
    fn intensify(&mut self, context: &mut Context<'_, '_>) -> Result<f64, Stop> {
        let policy = context.candidate_intensification.ga;
        let (local, refined) = (&mut self.local, &mut self.refined);
        let mut cost = f64::INFINITY;
        if matches!(policy, Intensification::NelderMead | Intensification::Both) {
            cost = refine_random_individual(&mut self.offspring, local, refined, context)?;
        }
        if matches!(policy, Intensification::Rvnd | Intensification::Both) {
            cost = cost.min(refine_best_modified(
                &mut self.offspring,
                local,
                refined,
                context,
            )?);
        }
        Ok(cost)
    }

    /// Publishes the cheapest individual when it beats `best_cost`, runs the gated pool
    /// exchange on it and returns its final cost.
    ///
    /// # Arguments
    ///
    /// * `population` - Current generation; the leader is refined in place.
    /// * `best_cost` - Lowest cost found so far, updated on improvement.
    /// * `context` - Search context supplying the pool and the exchange gate.
    ///
    /// # Errors
    ///
    /// Propagates `Stop` if the exchange hits cancellation or the search budget.
    fn promote_leader(
        &mut self,
        population: &mut Individuals,
        best_cost: &mut f64,
        context: &mut Context<'_, '_>,
    ) -> Result<f64, Stop> {
        let n = self.refined.len();
        let leader = first_lowest(&population.costs);
        let keys = &mut population.keys[leader * n..(leader + 1) * n];
        let cost = &mut population.costs[leader];
        let improved = *cost < *best_cost;
        if improved {
            *best_cost = *cost;
            context.publish(*cost, keys);
        }
        context.exchange_incumbent(
            self.local.nelder_mead_mut(),
            keys,
            (&mut *cost, best_cost),
            improved,
        )?;
        Ok(*cost)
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
    let leader = first_lowest(&population.costs);
    let mut best_cost = population.costs[leader];
    context.publish(best_cost, &population.keys[leader * n..(leader + 1) * n]);
    let mut breeder = Breeder::new(n);

    loop {
        adapter.begin(context);
        let params = adapter.params();
        let rates = (params[1], params[2]);
        resize_population(&mut population, params[0] as usize, context)?;
        let best_offspring = breeder.breed(&mut population, rates, context)?;
        let epoch_best = best_cost;
        let leader_cost = breeder.promote_leader(&mut population, &mut best_cost, context)?;
        adapter.finish_epoch(epoch_best, best_cost, best_offspring.min(leader_cost));
        context.search.check()?;
    }
}

#[cfg(test)]
#[path = "ga_tests.rs"]
mod tests;
