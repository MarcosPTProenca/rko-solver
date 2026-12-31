//! A minimal NSGA-II over the same random keys and decoder.
//!
//! Objective:
//! - Give the decomposition arms a Pareto-aware reference that shares their decoder and budget.
//!
//! Technical approach:
//! - Fast non-dominated ranking and crowding distance, binary tournament, biased uniform
//!   crossover, per-key random-reset mutation and elitist survival of parents plus offspring.
//!
//! Flow (pseudocode):
//! 1. Evaluate a random population.
//! 2. Breed offspring until the population size or the budget is reached.
//! 3. Keep the best members by rank, then crowding, and repeat.
//!
//! Important criteria:
//! - Independent of the engine except for its seeded random generator.
//! - Not validated against a published implementation; unfit for qualification as it stands.
//!
//! Inputs/Outputs:
//! - Input: instance and budget plan.
//! - Output: the nondominated vectors among all decoded solutions and the decoder calls.

use crate::decomposition::Plan;
use crate::decomposition::verify_archive;
use crate::evaluator::Evaluator;
use crate::evaluator::Observation;
use crate::instance::Instance;
use crate::instance::Objectives;
use rko_core::rng::Rng;
use std::error::Error;

/// Members of one generation.
pub const POPULATION: usize = 100;

/// Probability that a child key comes from the first parent.
const CROSSOVER_BIAS: f64 = 0.5;

/// One evaluated key vector.
#[derive(Clone, Debug)]
struct Member {
    /// Random keys.
    keys: Vec<f64>,
    /// Decoded objectives.
    objectives: Objectives,
    /// Front number, zero is nondominated.
    rank: usize,
    /// Crowding distance inside the front.
    crowding: f64,
}

/// Whether `a` is at least as good as `b` everywhere and differs from it.
#[must_use]
pub fn dominates(a: Objectives, b: Objectives) -> bool {
    a != b && a[0] >= b[0] && a[1] >= b[1]
}

/// Front number of every point.
#[must_use]
pub fn ranks(points: &[Objectives]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by(|&a, &b| points[b].cmp(&points[a]));
    let mut tails: Vec<Objectives> = Vec::new();
    let mut ranks = vec![0; points.len()];
    for index in order {
        let point = points[index];
        let front = tails.partition_point(|&tail| dominates(tail, point));
        match tails.get_mut(front) {
            Some(tail) => *tail = point,
            None => tails.push(point),
        }
        ranks[index] = front;
    }
    ranks
}

/// Crowding distance of every point inside its front.
#[must_use]
pub fn crowding(points: &[Objectives], ranks: &[usize]) -> Vec<f64> {
    let mut distance = vec![0.0; points.len()];
    for front in 0..=ranks.iter().copied().max().unwrap_or(0) {
        let mut members: Vec<usize> = (0..points.len()).filter(|&i| ranks[i] == front).collect();
        for axis in [0, 1] {
            members.sort_by_key(|&i| (points[i][axis], i));
            let (Some(&low), Some(&high)) = (members.first(), members.last()) else {
                continue;
            };
            let span = (points[high][axis] - points[low][axis]).max(1) as f64;
            distance[low] = f64::INFINITY;
            distance[high] = f64::INFINITY;
            for window in members.windows(3) {
                distance[window[1]] +=
                    (points[window[2]][axis] - points[window[0]][axis]) as f64 / span;
            }
        }
    }
    distance
}

/// Keeps the `POPULATION` best members by rank, then crowding.
fn survive(mut members: Vec<Member>) -> Vec<Member> {
    let points: Vec<Objectives> = members.iter().map(|member| member.objectives).collect();
    let ranks = ranks(&points);
    let crowding = crowding(&points, &ranks);
    for (member, (rank, distance)) in members.iter_mut().zip(ranks.into_iter().zip(crowding)) {
        member.rank = rank;
        member.crowding = distance;
    }
    members.sort_by(|a, b| a.rank.cmp(&b.rank).then(b.crowding.total_cmp(&a.crowding)));
    members.truncate(POPULATION);
    members
}

/// Picks the better of two random members of a sorted population.
fn tournament<'a>(members: &'a [Member], rng: &mut Rng) -> &'a Member {
    let first = rng.below(members.len());
    &members[first.min(rng.below(members.len()))]
}

/// Crosses two parents and resets each key with probability `1 / n`.
fn breed(first: &Member, second: &Member, rng: &mut Rng) -> Vec<f64> {
    let rate = 1.0 / first.keys.len() as f64;
    first
        .keys
        .iter()
        .zip(&second.keys)
        .map(|(&a, &b)| {
            if rng.f64() < rate {
                rng.f64()
            } else if rng.f64() < CROSSOVER_BIAS {
                a
            } else {
                b
            }
        })
        .collect()
}

/// Evaluates one key vector into a member.
fn member(evaluator: &Evaluator<'_>, keys: Vec<f64>) -> Member {
    let objectives = evaluator.evaluate(&keys);
    Member {
        keys,
        objectives,
        rank: 0,
        crowding: 0.0,
    }
}

/// Runs NSGA-II for exactly `plan.budget` decoder calls.
///
/// # Errors
///
/// Fails for an empty budget or a rejected witness.
pub fn evolve(instance: &Instance, plan: Plan) -> Result<Observation, Box<dyn Error>> {
    if plan.budget == 0 {
        return Err("the budget must be positive".into());
    }
    let evaluator = Evaluator::new(instance, plan.capacity);
    let mut rng = Rng::new(plan.seed);
    let mut remaining = plan.budget;
    let initial = remaining.min(POPULATION as u64);
    let mut population: Vec<Member> = (0..initial)
        .map(|_| {
            let keys = (0..instance.items.len()).map(|_| rng.f64()).collect();
            member(&evaluator, keys)
        })
        .collect();
    remaining -= initial;
    population = survive(population);
    while remaining > 0 {
        let offspring = remaining.min(POPULATION as u64);
        let children: Vec<Member> = (0..offspring)
            .map(|_| {
                let first = tournament(&population, &mut rng);
                let second = tournament(&population, &mut rng);
                let keys = breed(first, second, &mut rng);
                member(&evaluator, keys)
            })
            .collect();
        remaining -= offspring;
        population.extend(children);
        population = survive(population);
    }
    let observed = evaluator.finish();
    verify_archive(instance, &observed.archive)?;
    Ok(observed)
}
