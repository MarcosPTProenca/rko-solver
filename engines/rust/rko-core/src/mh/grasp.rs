//! Greedy Randomized Adaptive Search Procedure with lattice line search.
//!
//! Objective:
//! - Alternate a constructive phase that commits coordinates one at a time with an
//!   RVND improvement phase, shrinking the line-search step after failures.
//!
//! Technical approach:
//! - Construction fixes `ceil(U(0.3, 0.7) * n)` coordinates; each pass samples
//!   `floor(0.1 * remaining)` candidates (all when fewer than two) and scores each by
//!   a line search over the lattice `z + tau * h` inside `[0, 1)`.
//! - A line search draws `bit_length(floor(1/h) - 1) + 1` lattice points without
//!   replacement using sparse swap-removal, so cost is logarithmic in `1/h`.
//! - The step `h` starts at `hs` and halves after a construction that does not improve
//!   the global best, until it drops below `he`; acceptance of worse solutions follows
//!   a time-decaying Metropolis rule.
//!
//! Flow (pseudocode):
//! 1. Score a random start and publish it.
//! 2. For `h = hs` down to `he`: construct, run RVND, publish and accept.
//! 3. Reward by global-best improvement over the whole `h` sweep.
//!
//! Important criteria:
//! - Lattice arithmetic uses `f64`; boundary decisions may differ from exact
//!   rational arithmetic in the last ulp, which does not affect search statistics.
//!
//! Inputs/Outputs:
//! - Input: `Spec` (offline `[hs, he]`, online `[alpha, hs, he]`) and a `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section grasp`.

use super::grasp_rcl::{GraspConstruction, RclScratch, construct_v3, within_grid_end};
use super::sa_temperature::{GRASP_SCALE_MEMORY, RelativeScale};
use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::rng::Rng;
use crate::search::{Search, Stop};

fn bit_length(value: u64) -> u32 {
    u64::BITS - value.leading_zeros()
}

#[derive(Default)]
struct Scratch {
    values: Vec<f64>,
    rows: Vec<f64>,
    costs: Vec<f64>,
}

fn line_search(
    position: usize,
    step: f64,
    keys: &mut [f64],
    search: &mut Search<'_>,
    rng: &mut Rng,
    scratch: &mut Scratch,
) -> Result<(f64, f64), Stop> {
    let origin = keys[position];
    let divisions = ((1.0 / step) as u64).max(1);
    let max_shift = divisions / 2 + 1;
    let positive = ((((1.0 - origin) / step).ceil() as i64) - 1)
        .max(0)
        .min(max_shift as i64) as u64;
    let negative = ((origin / step).floor() as i64)
        .max(0)
        .min(max_shift as i64) as u64;
    let paired = positive.min(negative);
    let mut remaining = 1 + positive + negative;
    let samples = remaining.min(u64::from(bit_length(divisions - 1)) + 1);
    let mut swaps: Vec<(u64, u64)> = Vec::with_capacity(samples as usize + 1);
    let (mut best_value, mut best_cost) = (origin, f64::INFINITY);
    let ceiling = 1.0_f64.next_down();
    scratch.values.clear();
    for _ in 0..samples {
        let index = rng.below(remaining as usize) as u64;
        let rank = swaps
            .iter()
            .find(|entry| entry.0 == index)
            .map_or(index, |entry| entry.1);
        remaining -= 1;
        let tail = swaps
            .iter()
            .find(|entry| entry.0 == remaining)
            .map_or(remaining, |entry| entry.1);
        match swaps.iter_mut().find(|entry| entry.0 == index) {
            Some(entry) => entry.1 = tail,
            None => swaps.push((index, tail)),
        }
        let mut value = origin;
        if rank != 0 {
            let (tau, direction) = if rank <= 2 * paired {
                (rank.div_ceil(2), if rank % 2 == 1 { 1.0 } else { -1.0 })
            } else {
                (rank - paired, if positive > negative { 1.0 } else { -1.0 })
            };
            value = (origin + direction * tau as f64 * step).clamp(0.0, ceiling);
        }
        scratch.values.push(value);
    }
    if search.batch_size() > 1 {
        scratch.rows.clear();
        for &value in &scratch.values {
            let offset = scratch.rows.len();
            scratch.rows.extend_from_slice(keys);
            scratch.rows[offset + position] = value;
        }
        scratch.costs.resize(scratch.values.len(), 0.0);
        search.eval_rows(&scratch.rows, &mut scratch.costs)?;
        for (&value, &cost) in scratch.values.iter().zip(&scratch.costs) {
            if cost < best_cost {
                best_cost = cost;
                best_value = value;
            }
        }
    } else {
        for &value in &scratch.values {
            let cost = search.probe(keys, &[(position, value)])?;
            if cost < best_cost {
                best_cost = cost;
                best_value = value;
            }
        }
    }
    Ok((best_value, best_cost))
}

/// Runs the legacy greedy 10%-sample GRASP construction without partial resampling.
fn construct_legacy(
    candidate: &mut [f64],
    step: f64,
    unfixed: &mut Vec<usize>,
    scratch: &mut Scratch,
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    let n = candidate.len();
    unfixed.clear();
    unfixed.extend(0..n);
    context.search.sync(candidate);
    let intensity = (context.rng.uniform(0.3, 0.7) * n as f64).ceil() as usize;
    for _ in 0..intensity.min(n) {
        let mut subset = (unfixed.len() as f64 * 0.1) as usize;
        if subset < 2 {
            subset = unfixed.len();
        }
        for index in 0..subset {
            let other = index + context.rng.below(unfixed.len() - index);
            unfixed.swap(index, other);
        }
        let mut chosen = unfixed[0];
        let mut chosen_cost = f64::INFINITY;
        let mut chosen_value = candidate[chosen];
        for &position in &unfixed[..subset] {
            let (value, cost) = line_search(
                position,
                step,
                candidate,
                context.search,
                context.rng,
                scratch,
            )?;
            if cost < chosen_cost {
                chosen_cost = cost;
                chosen = position;
                chosen_value = value;
            }
        }
        context.search.commit(candidate, &[(chosen, chosen_value)]);
        let index = unfixed
            .iter()
            .position(|&value| value == chosen)
            .unwrap_or(0);
        unfixed.swap_remove(index);
    }
    context.search.eval(candidate)
}

/// Runs GRASP until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut adapter = Adapter::new(spec, context)?;
    let mut local = LocalSearch::new();
    let mut current = vec![0.0; n];
    random_keys(&mut current, context.rng);
    let mut current_cost = context.search.eval(&current)?;
    let mut best_cost = current_cost;
    context.publish(best_cost, &current);
    let mut candidate = vec![0.0; n];
    let mut unfixed: Vec<usize> = Vec::with_capacity(n);
    let mut scratch = Scratch::default();
    let mut rcl_scratch = RclScratch::default();
    let budget = context.search.budget();
    let construction = context.grasp_construction;
    let relative = context.relative_temperature;
    let mut scale = RelativeScale::new(GRASP_SCALE_MEMORY);

    loop {
        let previous_best = best_cost;
        adapter.begin(context);
        let (start, end) = if adapter.adaptive() {
            (adapter.params()[1], adapter.params()[2])
        } else {
            (adapter.params()[0], adapter.params()[1])
        };
        let mut step = start;
        while match construction {
            GraspConstruction::Legacy => step >= end,
            GraspConstruction::V3Rcl => within_grid_end(step, end),
        } {
            let mut improved = false;
            candidate.copy_from_slice(&current);
            let constructed = match construction {
                GraspConstruction::Legacy => {
                    construct_legacy(&mut candidate, step, &mut unfixed, &mut scratch, context)?
                }
                GraspConstruction::V3Rcl => {
                    let alpha = if adapter.adaptive() {
                        adapter.params()[0]
                    } else {
                        context.rng.uniform(0.1, 0.9)
                    };
                    construct_v3(
                        &mut candidate,
                        alpha,
                        &mut rcl_scratch,
                        context,
                        |position, keys, search, rng| {
                            line_search(position, step, keys, search, rng, &mut scratch)
                        },
                    )?
                }
            };
            let refined_cost = local.rvnd(
                &mut candidate,
                constructed,
                context.strategy,
                context.search,
                context.pool,
                context.rng,
            )?;
            if refined_cost < best_cost {
                best_cost = refined_cost;
                improved = true;
                context.publish(best_cost, &candidate);
            }
            if accept_grasp_candidate(
                refined_cost,
                current_cost,
                budget,
                relative,
                &mut scale,
                context,
            ) {
                current.copy_from_slice(&candidate);
                current_cost = refined_cost;
            }
            if !improved {
                step /= 2.0;
            }
            context.exchange_incumbent(
                local.nelder_mead_mut(),
                &mut current,
                (&mut current_cost, &mut best_cost),
                improved,
            )?;
        }
        adapter.finish_epoch(previous_best, best_cost, current_cost);
    }
}

/// Evaluates the GRASP Metropolis acceptance rule (legacy absolute or relative-temperature EMA).
fn accept_grasp_candidate(
    refined_cost: f64,
    current_cost: f64,
    budget: f64,
    relative: bool,
    scale: &mut RelativeScale,
    context: &mut Context<'_, '_>,
) -> bool {
    if refined_cost < current_cost {
        return true;
    }
    let delta = refined_cost - current_cost;
    if relative {
        scale.observe(delta);
        let temperature = (1.0 - context.search.elapsed() / budget).max(0.0);
        temperature > 0.0 && context.rng.f64() < scale.acceptance_probability(delta, temperature)
    } else {
        let temperature = (100.0 - 100.0 * (context.search.elapsed() / budget)).max(1e-9);
        context.rng.f64() < (-delta / temperature).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{Knapsack, Problem};
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    #[test]
    fn line_search_samples_lattice_inside_unit_interval_and_restores_keys() {
        let problem = Knapsack::new(&[3, 5, 7, 2], &[2, 3, 4, 1], 6);
        let cancel = AtomicBool::new(false);
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(5), 0);
        let mut rng = Rng::new(6);
        for origin in [0.0, 0.3, 0.999, 0.5] {
            for step in [0.5, 0.125, 0.0625, 0.001] {
                let mut keys = vec![origin, 0.2, 0.9, 0.1];
                let snapshot = keys.clone();
                let (value, cost) = line_search(
                    0,
                    step,
                    &mut keys,
                    &mut search,
                    &mut rng,
                    &mut Scratch::default(),
                )
                .unwrap();
                assert_eq!(keys, snapshot, "line search must restore the coordinate");
                assert!((0.0..1.0).contains(&value), "value {value}");
                let mut check = snapshot.clone();
                check[0] = value;
                assert_eq!(problem.evaluate(&check), cost);
            }
        }
    }

    #[test]
    fn bit_length_matches_integer_logarithm() {
        assert_eq!(bit_length(0), 0);
        assert_eq!(bit_length(1), 1);
        assert_eq!(bit_length(7), 3);
        assert_eq!(bit_length(1019), 10);
    }
}
