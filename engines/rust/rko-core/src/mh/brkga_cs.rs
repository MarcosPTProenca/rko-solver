//! BRKGA with community-structure elite refinement (BRKGA-CS).
//!
//! Objective:
//! - Extend BRKGA by clustering elite chromosomes into correlation communities and
//!   intensifying only one representative per community.
//!
//! Technical approach:
//! - Offspring use a crossover with per-gene mutation probability `pm`, otherwise
//!   inheriting from the elite parent with probability `rhoe`.
//! - Legacy trigger (default): every tenth stagnant generation, elites form a graph whose
//!   edges are Pearson correlations at least `sigma` in magnitude; weighted label propagation
//!   yields communities, one random representative each. The first representative is refined
//!   with RVND, the others with Nelder-Mead; non-representatives are randomized with
//!   probability `1 - rhoe` per gene.
//! - Opt-in `CommunityRule::V3` (`brkga_cs_community.rs`) runs the same graph and label
//!   propagation after each improvement or after more than ten stagnant generations, keeps the
//!   best-ranked member of each community and refines only the first five representatives.
//! - Optional Q-learning adapts `(p, pe, pm, rhoe)`.
//!
//! Flow (pseudocode):
//! 1. Score and rank a random population; publish the best.
//! 2. Copy elites, cross offspring, add mutants; under the legacy rule refine communities
//!    when due (before ranking).
//! 3. Rank, publish improvements; under the V3 rule refine communities when due.
//! 4. Update Q-values.
//!
//! Important criteria:
//! - Constant chromosomes and undefined correlations contribute no edge.
//! - Legacy behavior and its random stream are unchanged by the V3 option.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[p, pe, pm, rhoe]` (offline slot 4 may hold `sigma`,
//!   default 0.6) and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section brkga-with-community-structure-brkga-cs`.

use super::brkga_cs_community::{self, CommunityRule};
use super::community_clock::CommunityClock;
use super::community_graph::communities;
use super::population::Population;
use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::rng::Rng;
use crate::search::Stop;

/// Shape of one generation: population size, elite fraction and mutation/inheritance rates.
#[derive(Clone, Copy)]
struct Shape {
    p: usize,
    pe: f64,
    pm: f64,
    rhoe: f64,
}

/// Double-buffered population pair with the scratch buffer used when a population shrinks.
struct Generation {
    current: Population,
    next: Population,
    scratch: Vec<f64>,
}

impl Generation {
    /// Allocates two populations of `p` chromosomes of dimension `n`.
    ///
    /// # Arguments
    ///
    /// * `n` - Key dimension.
    /// * `p` - Population size.
    ///
    /// # Returns
    ///
    /// A generation pair whose buffers are zeroed.
    fn new(n: usize, p: usize) -> Self {
        Self {
            current: Population::new(n, p),
            next: Population::new(n, p),
            scratch: Vec::new(),
        }
    }

    /// Resizes both populations to `wanted` chromosomes, creating and evaluating new random
    /// chromosomes when growing or keeping the best ones when shrinking.
    ///
    /// # Arguments
    ///
    /// * `wanted` - Population size requested by the parameter vector.
    /// * `context` - Search context supplying the evaluator and random stream.
    ///
    /// # Returns
    ///
    /// `Ok(())` once both populations have `wanted` slots.
    ///
    /// # Errors
    ///
    /// Returns the `Stop` raised by the evaluator when a new chromosome cannot be scored.
    fn resize(&mut self, wanted: usize, context: &mut Context<'_, '_>) -> Result<(), Stop> {
        let n = self.current.n;
        let size = self.current.order.len();
        if size != wanted {
            if size > wanted {
                self.current.compact(wanted, &mut self.scratch);
            } else {
                self.current.resize(wanted);
                random_keys(&mut self.current.keys[size * n..wanted * n], context.rng);
                context.search.eval_rows(
                    &self.current.keys[size * n..wanted * n],
                    &mut self.current.costs[size..wanted],
                )?;
                self.current.rank(wanted);
            }
            self.next.resize(wanted);
        }
        Ok(())
    }

    /// Fills `next` with the elite copies, parametric uniform crossovers and mutants of
    /// `current`, then evaluates every fresh chromosome.
    ///
    /// # Arguments
    ///
    /// * `shape` - Population size, elite fraction, mutation and inheritance rates.
    /// * `context` - Search context supplying the evaluator and random stream.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the `shape.p` slots of `next` are scored.
    ///
    /// # Errors
    ///
    /// Returns the `Stop` raised by the evaluator when a candidate cannot be scored.
    fn breed(&mut self, shape: Shape, context: &mut Context<'_, '_>) -> Result<(), Stop> {
        let n = self.next.n;
        let elite = elite_size(shape.p, shape.pe);
        let mutants = (shape.p as f64 * (1.0 - shape.pe) * 0.1) as usize;
        let crossovers = shape.p.saturating_sub(elite + mutants);
        for rank in 0..elite {
            let source = self.current.order[rank];
            self.next.keys[rank * n..(rank + 1) * n]
                .copy_from_slice(&self.current.keys[source * n..(source + 1) * n]);
            self.next.costs[rank] = self.current.costs[source];
        }
        for index in 0..crossovers {
            let elite_parent = context.rng.below(elite);
            let other_parent = context.rng.range_inclusive(elite, shape.p - 1);
            let slot = elite + index;
            let child = &mut self.next.keys[slot * n..(slot + 1) * n];
            let (parent_a, parent_b) = (
                self.current.ranked(elite_parent),
                self.current.ranked(other_parent),
            );
            for gene in 0..n {
                child[gene] = if context.rng.f64() < shape.pm {
                    context.rng.f64()
                } else if context.rng.f64() < shape.rhoe {
                    parent_a[gene]
                } else {
                    parent_b[gene]
                };
            }
        }
        let fresh = elite + crossovers + mutants;
        random_keys(
            &mut self.next.keys[(elite + crossovers) * n..fresh * n],
            context.rng,
        );
        context.search.eval_rows(
            &self.next.keys[elite * n..fresh * n],
            &mut self.next.costs[elite..fresh],
        )
    }

    /// Makes `next` the current population and ranks its first `p` chromosomes.
    ///
    /// # Arguments
    ///
    /// * `p` - Population size to rank.
    fn advance(&mut self, p: usize) {
        std::mem::swap(&mut self.current, &mut self.next);
        self.current.rank(p);
    }
}

/// Number of elite chromosomes of a population of size `p`, at least one.
///
/// # Arguments
///
/// * `p` - Population size.
/// * `pe` - Elite fraction.
///
/// # Returns
///
/// `floor(p * pe)` clamped to at least one.
fn elite_size(p: usize, pe: f64) -> usize {
    ((p as f64 * pe) as usize).max(1)
}

/// Best cost of the offspring of one generation, or `best_cost` when there are none.
///
/// # Arguments
///
/// * `population` - Ranked population after the generation.
/// * `elite` - Number of elite slots.
/// * `p` - Population size.
/// * `best_cost` - Incumbent cost, returned when no offspring exist.
///
/// # Returns
///
/// The minimum cost among slots `elite..p`, or `best_cost`.
fn offspring_best(population: &Population, elite: usize, p: usize, best_cost: f64) -> f64 {
    if p > elite {
        population.costs[elite..p]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    } else {
        best_cost
    }
}

/// Publishes the leader of a ranked population when it beats `best_cost`.
///
/// # Arguments
///
/// * `population` - Ranked population whose first entry is the leader.
/// * `best_cost` - Incumbent cost, updated in place on improvement.
/// * `context` - Search context whose pool receives the leader.
///
/// # Returns
///
/// `true` when the leader strictly improved the incumbent.
fn publish(population: &Population, best_cost: &mut f64, context: &Context<'_, '_>) -> bool {
    let leader = population.order[0];
    let cost = population.costs[leader];
    if cost < *best_cost {
        *best_cost = cost;
        context.publish(cost, population.slot(leader));
        true
    } else {
        false
    }
}

/// Legacy representative choice: one uniformly random member per elite community.
///
/// # Arguments
///
/// * `next` - Population whose first `elite` slots are the elite candidates.
/// * `elite` - Number of elite slots.
/// * `sigma` - Minimum absolute Pearson correlation for an edge.
/// * `rng` - Random stream for label propagation and the representative draw.
///
/// # Returns
///
/// The representative slot of each community.
fn representatives(next: &Population, elite: usize, sigma: f64, rng: &mut Rng) -> Vec<usize> {
    let slots: Vec<usize> = (0..elite).collect();
    let groups = communities(next, &slots, CommunityRule::Legacy, sigma, elite * 10, rng);
    groups
        .iter()
        .map(|members| members[rng.below(members.len())])
        .collect()
}

/// Legacy community refinement: RVND on the first representative, Nelder-Mead on the others,
/// and randomization of every non-representative elite.
///
/// # Arguments
///
/// * `next` - Population whose first `elite` slots are refined in place.
/// * `elite` - Number of elite slots.
/// * `sigma` - Minimum absolute Pearson correlation for an edge.
/// * `rhoe` - Probability that a non-representative keeps each gene.
/// * `local` - Local-search state reused across calls.
/// * `context` - Search context supplying the evaluator, pool and random stream.
///
/// # Returns
///
/// `Ok(())` after every elite slot has been refined or randomized and re-scored.
///
/// # Errors
///
/// Returns the `Stop` raised by a local search or evaluation when the budget ends.
fn legacy_refine(
    next: &mut Population,
    elite: usize,
    sigma: f64,
    rhoe: f64,
    local: &mut LocalSearch,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let promising = representatives(next, elite, sigma, context.rng);
    refine_representatives(next, &promising, local, context)?;
    randomize_others(next, &promising, elite, rhoe, context)
}

/// Refines the representatives in rank order: RVND for the first, Nelder-Mead for the rest.
///
/// # Arguments
///
/// * `next` - Ranked population whose representative slots are updated in place.
/// * `promising` - Slots of the representatives, best first.
/// * `local` - Local-search state reused across calls.
/// * `context` - Search context supplying the evaluator, pool, random stream and strategy.
///
/// # Returns
///
/// `Ok(())` once every representative has been refined.
///
/// # Errors
///
/// Returns the `Stop` raised by the evaluator or local search when the search must end.
fn refine_representatives(
    next: &mut Population,
    promising: &[usize],
    local: &mut LocalSearch,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let mut refined = vec![0.0; next.n];
    for (rank, &slot) in promising.iter().enumerate() {
        refined.copy_from_slice(next.slot(slot));
        let cost = if rank == 0 {
            local.rvnd(
                &mut refined,
                next.costs[slot],
                context.strategy,
                context.search,
                context.pool,
                context.rng,
            )?
        } else {
            local.nelder_mead(
                &mut refined,
                next.costs[slot],
                context.search,
                context.pool,
                context.rng,
            )?
        };
        next.slot_mut(slot).copy_from_slice(&refined);
        next.costs[slot] = cost;
    }
    Ok(())
}

/// Randomizes the non-representative elites gene by gene and re-evaluates them.
///
/// # Arguments
///
/// * `next` - Ranked population whose non-representative elite slots are updated in place.
/// * `promising` - Slots of the representatives, which are skipped.
/// * `elite` - Number of elite slots to visit.
/// * `rhoe` - Probability that each gene is kept from the parent.
/// * `context` - Search context supplying the evaluator and random stream.
///
/// # Returns
///
/// `Ok(())` once every non-representative elite has been re-evaluated.
///
/// # Errors
///
/// Returns the `Stop` raised by the evaluator when the search must end.
fn randomize_others(
    next: &mut Population,
    promising: &[usize],
    elite: usize,
    rhoe: f64,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    for slot in 0..elite {
        if promising.contains(&slot) {
            continue;
        }
        for value in next.slot_mut(slot) {
            if context.rng.f64() > rhoe {
                *value = context.rng.f64();
            }
        }
        next.costs[slot] = context.search.eval(next.slot(slot))?;
    }
    Ok(())
}

/// Runs BRKGA-CS until the search budget ends.
///
/// # Arguments
///
/// * `spec` - BRKGA-CS specification with offline or online `[p, pe, pm, rhoe]` (and sigma).
/// * `context` - Search context supplying the evaluator, pool, random stream and options.
///
/// # Returns
///
/// `Err(Stop)` when the budget, cancellation or a validation error ends the search.
///
/// # Errors
///
/// Returns the `Stop` raised by the evaluator or by the adapter when the search must end.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let sigma = spec.offline.get(4).copied().unwrap_or(0.6);
    let mut adapter = Adapter::new(spec, context)?;
    let mut local = LocalSearch::new();
    let mut p = adapter.params()[0] as usize;
    let mut generation = Generation::new(n, p);
    random_keys(&mut generation.current.keys[..p * n], context.rng);
    context.search.eval_rows(
        &generation.current.keys[..p * n],
        &mut generation.current.costs[..p],
    )?;
    generation.current.rank(p);
    let mut best_cost = generation.current.costs[generation.current.order[0]];
    context
        .pool
        .insert(best_cost, generation.current.ranked(0), context.source);

    let mut clock = CommunityClock::new(context.brkga_cs_community);
    loop {
        adapter.begin(context);
        let epoch_best = best_cost;
        let params = adapter.params();
        let shape = Shape {
            p: params[0] as usize,
            pe: params[1],
            pm: params[2],
            rhoe: params[3],
        };
        generation.resize(shape.p, context)?;
        p = shape.p;
        let elite = elite_size(p, shape.pe);
        generation.breed(shape, context)?;

        if clock.legacy_due(elite) {
            legacy_refine(
                &mut generation.next,
                elite,
                sigma,
                shape.rhoe,
                &mut local,
                context,
            )?;
        }

        generation.advance(p);
        let improved = publish(&generation.current, &mut best_cost, context);
        clock.observe(improved);
        let candidate = offspring_best(&generation.current, elite, p, best_cost);
        if clock.v3_due() {
            brkga_cs_community::refine(
                &mut generation.current,
                elite,
                sigma,
                shape.rhoe,
                &mut local,
                context,
            )?;
            generation.current.rank(p);
            publish(&generation.current, &mut best_cost, context);
            clock.reset();
        }
        let leader = generation.current.order[0];
        let target = &mut generation.current.keys[leader * n..(leader + 1) * n];
        context.exchange_incumbent(
            local.nelder_mead_mut(),
            target,
            (&mut generation.current.costs[leader], &mut best_cost),
            improved,
        )?;
        adapter.finish_epoch(epoch_best, best_cost, candidate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offspring_best_ignores_elite_slots() {
        let mut population = Population::new(1, 5);
        population.costs = vec![1.0, 2.0, 5.0, 4.0, 9.0];
        assert_eq!(offspring_best(&population, 2, 5, 100.0), 4.0);
        assert_eq!(offspring_best(&population, 5, 5, 100.0), 100.0);
    }

    #[test]
    fn elite_size_rounds_down_and_keeps_one() {
        assert_eq!(elite_size(10, 0.25), 2);
        assert_eq!(elite_size(3, 0.1), 1);
    }
}
