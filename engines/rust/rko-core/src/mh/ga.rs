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
//!   RVND call on the best re-evaluated (crossed) offspring; only a strict improvement overwrites
//!   that slot, and unchanged offspring keep their inherited cost without re-evaluation.
//!
//! Flow (pseudocode):
//! 1. Score a random population and publish the best.
//! 2. Select, cross/mutate, refine one individual (or the best crossed offspring under RVND),
//!    replace the generation.
//! 3. Publish a better best, apply the Q-learning reward and check the budget.
//!
//! Important criteria:
//! - Population size must be at least three for tournament selection.
//! - Every generation ends with `Search::check`, so the deadline and cancellation are honoured
//!   even when it evaluates nothing (no crossed pair and no refinement).
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[size_pop, prob_cros, prob_mut]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.

use super::{Adapter, Context, Spec};
use crate::local_search::{Intensification, LocalSearch};
use crate::operators::{PoolPolicy, random_keys};
use crate::search::Stop;

/// Returns the crossed offspring slot with the lowest cost, or `None` when no pair crossed.
///
/// # Arguments
///
/// * `crossed` - Indices of the pairs that were crossed and re-evaluated this generation.
/// * `costs` - Cost of every offspring slot of the generation.
///
/// # Returns
///
/// The slot index of the best re-evaluated offspring, or `None` when `crossed` is empty.
fn best_crossed_slot(crossed: &[usize], costs: &[f64]) -> Option<usize> {
    crossed
        .iter()
        .flat_map(|&pair| [pair, pair + 1])
        .min_by(|&left, &right| costs[left].total_cmp(&costs[right]))
}

/// Applies the configured GA intensification to the generation's offspring.
///
/// # Arguments
///
/// * `offspring` - Flat keys of the generation, `refined.len()` genes per slot.
/// * `offspring_costs` - Cost of every offspring slot; the refined slot is updated in place.
/// * `crossed` - Indices of the pairs that were crossed and re-evaluated this generation.
/// * `local` - Local-search engine with its Elite-policy Nelder-Mead arena.
/// * `refined` - Reusable scratch buffer of length `n`.
/// * `context` - Search context supplying the intensification policy, budget, pool and RNG.
///
/// # Returns
///
/// The cost of the refined offspring, or `f64::INFINITY` when RVND has no crossed offspring.
///
/// # Errors
///
/// Propagates `Stop` if the refinement hits cancellation or the search budget.
fn intensify_offspring(
    offspring: &mut [f64],
    offspring_costs: &mut [f64],
    crossed: &[usize],
    local: &mut LocalSearch,
    refined: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    match context.candidate_intensification.ga {
        Intensification::NelderMead => {
            refine_random_individual(offspring, offspring_costs, local, refined, context)
        }
        Intensification::Rvnd => {
            refine_best_crossed(offspring, offspring_costs, crossed, local, refined, context)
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

/// Runs one RVND call on the best crossed offspring and reinserts it only when it improves.
///
/// # Arguments
///
/// * `offspring` - Flat keys of the generation, `refined.len()` genes per slot.
/// * `offspring_costs` - Cost of every offspring slot; updated in place on improvement.
/// * `crossed` - Indices of the pairs that were crossed and re-evaluated this generation.
/// * `local` - Local-search engine with its Elite-policy Nelder-Mead arena.
/// * `refined` - Reusable scratch buffer of length `n` receiving the candidate keys.
/// * `context` - Search context supplying the RVND strategy, budget, pool and RNG.
///
/// # Returns
///
/// The cost of the best crossed offspring after refinement, or `f64::INFINITY` when no pair
/// crossed this generation.
///
/// # Errors
///
/// Propagates `Stop` if RVND hits cancellation or the search budget.
fn refine_best_crossed(
    offspring: &mut [f64],
    offspring_costs: &mut [f64],
    crossed: &[usize],
    local: &mut LocalSearch,
    refined: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    let n = refined.len();
    let Some(slot) = best_crossed_slot(crossed, offspring_costs) else {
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

/// Runs the genetic algorithm until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut adapter = Adapter::new(spec, context)?;
    let mut local = LocalSearch::with_policy(PoolPolicy::Elite);
    let size = adapter.params()[0] as usize;
    let mut population = vec![0.0; n * size];
    let mut costs = vec![0.0; size];
    random_keys(&mut population, context.rng);
    context.search.eval_rows(&population, &mut costs)?;
    let leader = leader_slot(&costs);
    let mut best_cost = costs[leader];
    context.publish(best_cost, &population[leader * n..(leader + 1) * n]);
    let mut selected = vec![0.0; n * size];
    let mut selected_costs = vec![0.0; size];
    let mut offspring = vec![0.0; n * size];
    let mut offspring_costs = vec![0.0; size];
    let mut refined = vec![0.0; n];
    let mut crossed: Vec<usize> = Vec::new();
    let mut gathered: Vec<f64> = Vec::new();
    let mut gathered_costs: Vec<f64> = Vec::new();

    loop {
        adapter.begin(context);
        let (size_pop, crossover, mutation) = {
            let params = adapter.params();
            (params[0] as usize, params[1], params[2])
        };
        if adapter.adaptive() {
            let current = costs.len();
            if current < size_pop {
                population.resize(n * size_pop, 0.0);
                costs.resize(size_pop, 0.0);
                random_keys(&mut population[current * n..size_pop * n], context.rng);
                context.search.eval_rows(
                    &population[current * n..size_pop * n],
                    &mut costs[current..size_pop],
                )?;
            } else if current > size_pop {
                population.truncate(n * size_pop);
                costs.truncate(size_pop);
            }
        }
        let size = costs.len();
        selected.resize(n * size, 0.0);
        selected_costs.resize(size, 0.0);
        offspring.resize(n * size, 0.0);
        offspring_costs.resize(size, 0.0);

        for slot in 0..size {
            let first = context.rng.below(size);
            let mut second = context.rng.below(size - 1);
            if second >= first {
                second += 1;
            }
            let mut third = context.rng.below(size - 2);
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
                if costs[rival] < costs[winner] {
                    winner = rival;
                }
            }
            selected[slot * n..(slot + 1) * n]
                .copy_from_slice(&population[winner * n..(winner + 1) * n]);
            selected_costs[slot] = costs[winner];
        }
        offspring.copy_from_slice(&selected);
        offspring_costs.copy_from_slice(&selected_costs);

        crossed.clear();
        let mut pair = 0;
        while pair + 1 < size {
            if context.rng.f64() < crossover {
                let (head, tail) = offspring.split_at_mut((pair + 1) * n);
                let first = &mut head[pair * n..];
                let second = &mut tail[..n];
                let parent_a = &selected[pair * n..(pair + 1) * n];
                let parent_b = &selected[(pair + 1) * n..(pair + 2) * n];
                for gene in 0..n {
                    if context.rng.f64() < 0.5 {
                        first[gene] = parent_b[gene];
                    }
                    if context.rng.f64() < 0.5 {
                        second[gene] = parent_a[gene];
                    }
                    if context.rng.f64() <= mutation {
                        first[gene] = context.rng.f64();
                    }
                    if context.rng.f64() <= mutation {
                        second[gene] = context.rng.f64();
                    }
                }
                crossed.push(pair);
            }
            pair += 2;
        }
        gathered.clear();
        for &pair in &crossed {
            gathered.extend_from_slice(&offspring[pair * n..(pair + 2) * n]);
        }
        gathered_costs.resize(crossed.len() * 2, 0.0);
        context.search.eval_rows(&gathered, &mut gathered_costs)?;
        for (slot, &pair) in crossed.iter().enumerate() {
            offspring_costs[pair] = gathered_costs[2 * slot];
            offspring_costs[pair + 1] = gathered_costs[2 * slot + 1];
        }
        let mut best_offspring = f64::INFINITY;
        let mut pair = 0;
        while pair + 1 < size {
            best_offspring = best_offspring
                .min(offspring_costs[pair])
                .min(offspring_costs[pair + 1]);
            pair += 2;
        }

        let refined_cost = intensify_offspring(
            &mut offspring,
            &mut offspring_costs,
            &crossed,
            &mut local,
            &mut refined,
            context,
        )?;
        best_offspring = best_offspring.min(refined_cost);

        std::mem::swap(&mut population, &mut offspring);
        std::mem::swap(&mut costs, &mut offspring_costs);
        let leader = leader_slot(&costs);
        let epoch_best = best_cost;
        let improved = costs[leader] < best_cost;
        if improved {
            best_cost = costs[leader];
            context.publish(best_cost, &population[leader * n..(leader + 1) * n]);
        }
        let leader_keys = &mut population[leader * n..(leader + 1) * n];
        context.exchange_incumbent(
            local.nelder_mead_mut(),
            leader_keys,
            (&mut costs[leader], &mut best_cost),
            improved,
        )?;
        best_offspring = best_offspring.min(costs[leader]);
        adapter.finish_epoch(epoch_best, best_cost, best_offspring);
        context.search.check()?;
    }
}

#[cfg(test)]
mod tests {
    use super::best_crossed_slot;

    #[test]
    fn selects_the_cheapest_crossed_slot_and_ignores_unchanged_offspring() {
        let costs = [9.0, 4.0, 1.0, 0.5, 7.0, 8.0];
        assert_eq!(best_crossed_slot(&[0], &costs), Some(1));
        assert_eq!(best_crossed_slot(&[0, 2], &costs), Some(3));
        assert_eq!(best_crossed_slot(&[2], &costs), Some(3));
        assert_eq!(best_crossed_slot(&[], &costs), None);
    }

    #[test]
    fn prefers_the_first_slot_on_equal_costs() {
        let costs = [2.0, 2.0, 3.0, 2.0];
        assert_eq!(best_crossed_slot(&[0, 2], &costs), Some(0));
    }
}
