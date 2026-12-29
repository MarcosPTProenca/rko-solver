//! Biased Random-Key Genetic Algorithm.
//!
//! Objective:
//! - Evolve a population of random-key chromosomes with elite-biased crossover.
//!
//! Technical approach:
//! - The population lives in two flat key buffers that swap each generation; ranks
//!   are an index permutation, so parents are read in place and only elites are
//!   copied between generations.
//! - Offspring combine two parents gene by gene (parametric uniform crossover);
//!   `BrkgaParentSelection::NonElite` (default) pairs one elite and one strictly
//!   non-elite parent, while `Mixed` draws the second parent from the non-elite
//!   set half the time and from any distinct parent otherwise, assigning `rhoe`
//!   to the lower-cost parent.
//! - Mutants are fresh random chromosomes; one elite per generation is refined
//!   with Nelder-Mead and its result may enter the shared pool.
//! - Opt-in `Intensification::Rvnd` replaces that elite refinement by one RVND call on the
//!   best crossover offspring of the generation; only a strict improvement overwrites its slot.
//! - Optional Q-learning adapts `(p, pe, pm, rhoe)` per generation; when `p`
//!   grows, `BrkgaPopulationGrowth::Random` (default) initializes new slots with
//!   random keys, whereas `Offspring` fills them by crossover from the current
//!   population.
//!
//! Flow (pseudocode):
//! 1. Initialize and rank `p` random chromosomes; publish the best.
//! 2. When adaptive, select the next state and resize the population if `p` changed.
//! 3. Each generation: copy elites, cross `p - elite - mutants` offspring, add mutants.
//! 4. Refine one random elite (or the best crossover offspring under RVND), rerank, publish
//!    improvements, update Q-values.
//!
//! Important criteria:
//! - Complexity per generation is `O(p * n)` plus the local search.
//! - Hot loops reuse caller-owned buffers and never allocate per candidate.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[p, pe, pm, rhoe]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section biased-random-key-genetic-algorithm-brkga`.

use super::population::Population;
use super::{Context, Spec};
use crate::local_search::{Intensification, LocalSearch};
use crate::operators::random_keys;
use crate::qlearning::ExportedController;
use crate::rng::Rng;
use crate::search::Stop;
use std::str::FromStr;

/// Policy for selecting the second crossover parent in BRKGA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BrkgaParentSelection {
    /// Legacy policy: one elite parent and one strictly non-elite parent.
    #[default]
    NonElite,
    /// RKO 3.0 policy: non-elite with probability 0.5, otherwise any distinct parent;
    /// the lower-cost parent receives the elite inheritance probability `rhoe`.
    Mixed,
}

impl FromStr for BrkgaParentSelection {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "non_elite" => Ok(Self::NonElite),
            "mixed" => Ok(Self::Mixed),
            other => Err(format!(
                "unknown brkga_parent_selection '{other}'; expected 'non_elite' or 'mixed'"
            )),
        }
    }
}

/// Policy for filling new chromosomes when adaptive BRKGA grows the population size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BrkgaPopulationGrowth {
    /// Legacy policy: initialize new chromosomes with uniform random keys.
    #[default]
    Random,
    /// RKO 3.0 policy: generate new chromosomes by crossover from the existing population.
    Offspring,
}

impl FromStr for BrkgaPopulationGrowth {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "random" => Ok(Self::Random),
            "offspring" => Ok(Self::Offspring),
            other => Err(format!(
                "unknown brkga_population_growth '{other}'; expected 'random' or 'offspring'"
            )),
        }
    }
}

/// Opt-in RKO 3.0 BRKGA parent-selection and adaptive population-growth settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BrkgaOptions {
    /// Policy for selecting the second crossover parent.
    pub parent_selection: BrkgaParentSelection,
    /// Policy for populating new slots when adaptive resize grows `p`.
    pub population_growth: BrkgaPopulationGrowth,
}

#[derive(Clone, Copy)]
struct Parameters {
    p: usize,
    pe: f64,
    pm: f64,
    rhoe: f64,
}

impl Parameters {
    fn from(values: &[f64]) -> Self {
        Self {
            p: values[0] as usize,
            pe: values[1],
            pm: values[2],
            rhoe: values[3],
        }
    }
}

#[inline]
fn crossover(elite: &[f64], other: &[f64], rhoe: f64, out: &mut [f64], rng: &mut Rng) {
    for ((slot, &from_elite), &from_other) in out.iter_mut().zip(elite).zip(other) {
        *slot = if rng.f64() < rhoe {
            from_elite
        } else {
            from_other
        };
    }
}

#[inline]
fn select_mixed_parents(
    mut first: usize,
    elite: usize,
    pop_size: usize,
    costs: &[f64],
    order: &[usize],
    rng: &mut Rng,
) -> (usize, usize) {
    let mut second = if pop_size > elite && rng.f64() < 0.5 {
        rng.range_inclusive(elite, pop_size - 1)
    } else {
        rng.below(pop_size)
    };
    while second == first && pop_size > 1 {
        second = rng.below(pop_size);
    }
    if costs[order[first]] > costs[order[second]] {
        std::mem::swap(&mut first, &mut second);
    }
    (first, second)
}

#[inline]
fn select_parents(
    elite: usize,
    pop_size: usize,
    costs: &[f64],
    order: &[usize],
    policy: BrkgaParentSelection,
    rng: &mut Rng,
) -> (usize, usize) {
    let first = rng.below(elite);
    match policy {
        BrkgaParentSelection::NonElite => {
            let second = if pop_size > elite {
                rng.range_inclusive(elite, pop_size - 1)
            } else {
                rng.below(pop_size)
            };
            (first, second)
        }
        BrkgaParentSelection::Mixed => {
            select_mixed_parents(first, elite, pop_size, costs, order, rng)
        }
    }
}

fn refine_best_offspring(
    next: &mut Population,
    offspring: std::ops::Range<usize>,
    local: &mut LocalSearch,
    candidate: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    let n = next.n;
    let Some(best) = offspring
        .clone()
        .min_by(|&left, &right| next.costs[left].total_cmp(&next.costs[right]))
    else {
        return Ok(f64::INFINITY);
    };
    let cost = next.costs[best];
    candidate.copy_from_slice(&next.keys[best * n..(best + 1) * n]);
    let refined = local.rvnd(
        candidate,
        cost,
        context.strategy,
        context.search,
        context.pool,
        context.rng,
    )?;
    if refined < cost {
        next.keys[best * n..(best + 1) * n].copy_from_slice(candidate);
        next.costs[best] = refined;
    }
    Ok(next.costs[best])
}

fn grow_population(
    current: &mut Population,
    old_size: usize,
    params: Parameters,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let n = current.n;
    current.resize(params.p);
    match context.brkga_options.population_growth {
        BrkgaPopulationGrowth::Random => {
            random_keys(&mut current.keys[old_size * n..params.p * n], context.rng);
        }
        BrkgaPopulationGrowth::Offspring => {
            let old_elite = ((old_size as f64 * params.pe) as usize)
                .max(1)
                .min(old_size.saturating_sub(1).max(1));
            let (existing_keys, new_keys) = current.keys.split_at_mut(old_size * n);
            let policy = context.brkga_options.parent_selection;
            for child in new_keys.chunks_exact_mut(n) {
                let (first, second) = select_parents(
                    old_elite,
                    old_size,
                    &current.costs,
                    &current.order,
                    policy,
                    context.rng,
                );
                let first_slot = current.order[first];
                let second_slot = current.order[second];
                crossover(
                    &existing_keys[first_slot * n..(first_slot + 1) * n],
                    &existing_keys[second_slot * n..(second_slot + 1) * n],
                    params.rhoe,
                    child,
                    context.rng,
                );
            }
        }
    }
    context.search.eval_rows(
        &current.keys[old_size * n..params.p * n],
        &mut current.costs[old_size..params.p],
    )?;
    current.rank(params.p);
    Ok(())
}

fn resize_population(
    current: &mut Population,
    next: &mut Population,
    params: Parameters,
    scratch: &mut Vec<f64>,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let size = current.order.len();
    if size == params.p {
        return Ok(());
    }
    if size > params.p {
        current.compact(params.p, scratch);
    } else {
        grow_population(current, size, params, context)?;
    }
    next.resize(params.p);
    Ok(())
}

/// Runs BRKGA until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut controller = if spec.adaptive {
        Some(ExportedController::for_search(spec, context)?)
    } else {
        None
    };
    let mut state = 0;
    let mut params = Parameters::from(&spec.offline);
    if let Some(controller) = &controller {
        state = context.rng.below(controller.len());
        params = Parameters::from(&controller.state(state).parameters);
    }

    let mut current = Population::new(n, params.p);
    let mut next = Population::new(n, params.p);
    let mut scratch: Vec<f64> = Vec::new();
    random_keys(&mut current.keys[..params.p * n], context.rng);
    context.search.eval_rows(
        &current.keys[..params.p * n],
        &mut current.costs[..params.p],
    )?;
    current.rank(params.p);
    let mut best_cost = current.costs[current.order[0]];
    context.publish(best_cost, current.ranked(0));

    let mut local = LocalSearch::new();
    let mut candidate = vec![0.0; n];
    let mut action = 0;
    let mut schedule = None;
    let parent_policy = context.brkga_options.parent_selection;
    loop {
        if let Some(controller) = controller.as_mut() {
            let timing = controller.schedule(context.search);
            action = controller.choose_action(state, timing.epsilon, context.rng);
            let target = controller.state(state).actions[action];
            params = Parameters::from(&controller.state(target).parameters);
            schedule = Some(timing);
            resize_population(&mut current, &mut next, params, &mut scratch, context)?;
        }

        let p = params.p;
        let elite = ((p as f64 * params.pe) as usize).max(1);
        let mutants = (p as f64 * params.pm) as usize;
        let crossovers = p.saturating_sub(elite + mutants);

        for rank in 0..elite {
            let source = current.order[rank];
            let (head, tail) = (
                &current.keys[source * n..(source + 1) * n],
                &mut next.keys[rank * n..(rank + 1) * n],
            );
            tail.copy_from_slice(head);
            next.costs[rank] = current.costs[source];
        }

        for index in 0..crossovers {
            let (first, second) = select_parents(
                elite,
                p,
                &current.costs,
                &current.order,
                parent_policy,
                context.rng,
            );
            let slot = elite + index;
            let child = &mut next.keys[slot * n..(slot + 1) * n];
            crossover(
                current.ranked(first),
                current.ranked(second),
                params.rhoe,
                child,
                context.rng,
            );
        }
        random_keys(
            &mut next.keys[(elite + crossovers) * n..(elite + crossovers + mutants) * n],
            context.rng,
        );
        let fresh = elite + crossovers + mutants;
        context.search.eval_rows(
            &next.keys[elite * n..fresh * n],
            &mut next.costs[elite..fresh],
        )?;
        let best_offspring = intensify_brkga_generation(
            &mut next,
            elite,
            crossovers,
            &mut local,
            &mut candidate,
            context,
        )?;

        std::mem::swap(&mut current, &mut next);
        current.rank(p);
        let leader = current.order[0];
        let leader_cost = current.costs[leader];
        let epoch_best = best_cost;
        let improved = leader_cost < best_cost;
        if improved {
            best_cost = leader_cost;
            context.publish(best_cost, current.slot(leader));
        }
        let target_keys = &mut current.keys[leader * n..(leader + 1) * n];
        context.exchange_incumbent(
            local.nelder_mead_mut(),
            target_keys,
            (&mut current.costs[leader], &mut best_cost),
            improved,
        )?;

        if let (Some(controller), Some(timing)) = (controller.as_mut(), schedule) {
            controller.observe_epoch(epoch_best, best_cost);
            let reward = controller.epoch_reward(epoch_best, best_cost, best_offspring);
            let following = controller.state(state).actions[action];
            controller.update(state, action, reward, timing);
            state = following;
        }
    }
}

/// Applies the configured BRKGA per-generation intensification (legacy NM or RVND).
fn intensify_brkga_generation(
    next: &mut Population,
    elite: usize,
    crossovers: usize,
    local: &mut LocalSearch,
    candidate: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    let offspring = elite..elite + crossovers;
    match context.candidate_intensification.brkga {
        Intensification::NelderMead => {
            let best = next.costs[offspring]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            legacy_nm_refine(local, next, elite, candidate.len(), context)?;
            Ok(best)
        }
        Intensification::Rvnd => refine_best_offspring(next, offspring, local, candidate, context),
        Intensification::Both => {
            legacy_nm_refine(local, next, elite, candidate.len(), context)?;
            refine_best_offspring(next, offspring, local, candidate, context)
        }
    }
}

/// Runs legacy ungated Nelder-Mead on a random elite slot when exchange gating is disabled.
fn legacy_nm_refine(
    local: &mut LocalSearch,
    next: &mut Population,
    elite: usize,
    n: usize,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    if context.nm_exchange_enabled() {
        return Ok(());
    }
    let refined = context.rng.below(elite);
    let refined_cost = next.costs[refined];
    let refined_keys = &mut next.keys[refined * n..(refined + 1) * n];
    next.costs[refined] = local.nelder_mead(
        refined_keys,
        refined_cost,
        context.search,
        context.pool,
        context.rng,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_selection_always_picks_distinct_parents_and_orders_by_cost() {
        let costs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let order = [0, 1, 2, 3, 4, 5];
        let mut rng = Rng::new(42);
        let mut elite_elite_pairs = 0usize;
        let mut elite_non_elite_pairs = 0usize;
        for _ in 0..2_000 {
            let (first, second) =
                select_parents(3, 6, &costs, &order, BrkgaParentSelection::Mixed, &mut rng);
            assert_ne!(first, second);
            assert!(costs[order[first]] <= costs[order[second]]);
            assert!(first < 3);
            if second < 3 {
                elite_elite_pairs += 1;
            } else {
                elite_non_elite_pairs += 1;
            }
        }
        assert!(elite_elite_pairs > 200);
        assert!(elite_non_elite_pairs > 1_000);
    }

    #[test]
    fn mixed_selection_swaps_when_second_elite_is_strictly_better() {
        let costs = [0.5, 1.0, 2.0, 3.0];
        let order = [0, 1, 2, 3];
        let mut rng = Rng::new(7);
        for _ in 0..500 {
            let (first, second) =
                select_parents(2, 4, &costs, &order, BrkgaParentSelection::Mixed, &mut rng);
            assert_ne!(first, second);
            assert!(costs[order[first]] <= costs[order[second]]);
        }
    }

    #[test]
    fn mixed_selection_handles_single_elite_and_two_chromosomes() {
        let costs = [1.0, 2.0];
        let order = [0, 1];
        let mut rng = Rng::new(9);
        for _ in 0..200 {
            let (first, second) =
                select_parents(1, 2, &costs, &order, BrkgaParentSelection::Mixed, &mut rng);
            assert_eq!((first, second), (0, 1));
        }
    }

    #[test]
    fn parsers_accept_valid_names_and_reject_unknown_values() {
        assert_eq!(
            "non_elite".parse::<BrkgaParentSelection>().unwrap(),
            BrkgaParentSelection::NonElite
        );
        assert_eq!(
            "mixed".parse::<BrkgaParentSelection>().unwrap(),
            BrkgaParentSelection::Mixed
        );
        assert!("random".parse::<BrkgaParentSelection>().is_err());
        assert_eq!(
            "random".parse::<BrkgaPopulationGrowth>().unwrap(),
            BrkgaPopulationGrowth::Random
        );
        assert_eq!(
            "offspring".parse::<BrkgaPopulationGrowth>().unwrap(),
            BrkgaPopulationGrowth::Offspring
        );
        assert!("mixed".parse::<BrkgaPopulationGrowth>().is_err());
    }
}
