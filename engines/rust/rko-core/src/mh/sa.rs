//! Simulated Annealing over random keys.
//!
//! Objective:
//! - Minimize by accepting worse neighbors with Metropolis probability while the
//!   temperature cools, restarting at a lower temperature after each schedule.
//!
//! Technical approach:
//! - Neighbors are shaken copies of the current keys scored through `Search::eval`.
//! - After each temperature level a Nelder-Mead pass may produce a new incumbent.
//! - Optional Q-learning chooses `(sa_max, t0, alpha, beta_min, beta_max)` per level
//!   and is rewarded by incumbent improvement or relative level quality.
//!
//! Flow (pseudocode):
//! 1. Score a random start and publish it.
//! 2. For each temperature: `sa_max` shake/evaluate/accept steps, then cool.
//! 3. Refine with Nelder-Mead, update Q-values, reanneal from `0.3 * t0`.
//!
//! Important criteria:
//! - A schedule ends when `T <= 0.0001`; the next one starts at `0.3 * t0`.
//! - A selected `t0` applies from the next schedule.
//! - Repository-only offline calibration samples 32 budgeted shakes from the fixed start.
//!   Success replaces both `t0` and the cutoff with `t0 * 1e-7`; failure keeps the legacy
//!   values after sampling. This is a composite experiment, not an isolated `t0` effect.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[sa_max, t0, alpha, beta_min, beta_max]` and a `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.

use super::sa_temperature::{
    RelativeScale, SA_RELATIVE_REHEAT, SA_RELATIVE_T_MIN, SA_SCALE_MEMORY, SaTemperature,
    TARGET_ACCEPTANCE,
};
use super::{Context, Spec};
use crate::operators::{NelderMead, PoolPolicy, random_keys};
use crate::qlearning::ExportedController;
use crate::search::Stop;

/// Temperature multiplier of the first annealing pass and of every later reannealing pass.
const RESTART_SCALE: [f64; 2] = [1.0, 0.3];

/// Decides whether to accept a neighbor move under either legacy or relative-temperature SA.
fn accept_neighbor(
    delta: f64,
    temperature: f64,
    relative: bool,
    scale: &mut RelativeScale,
    rng: &mut crate::rng::Rng,
) -> bool {
    if relative {
        scale.observe(delta.abs());
        if delta <= 0.0 {
            return true;
        }
        return rng.f64() < scale.acceptance_probability(delta, temperature);
    }
    delta < 0.0 || rng.f64() < (-delta / temperature).exp()
}

#[derive(Clone, Copy)]
struct Parameters {
    sa_max: usize,
    t0: f64,
    alpha: f64,
    beta_min: f64,
    beta_max: f64,
}

impl Parameters {
    /// Score and publish the random start, optionally calibrating the offline experiment.
    ///
    /// # Errors
    ///
    /// Propagates the search stop reason if calibration exhausts its budget.
    fn initialize(
        &mut self,
        start: &mut [f64],
        context: &mut Context,
        scratch: &mut [f64],
    ) -> Result<(f64, f64), Stop> {
        random_keys(start, context.rng);
        let cost = context.search.eval(start)?;
        context.publish(cost, start);
        if context.sa_t0_auto
            && let Some(temperature) = SaTemperature::new(TARGET_ACCEPTANCE).calibrate(
                start,
                cost,
                [self.beta_min, self.beta_max],
                context,
                scratch,
            )?
        {
            self.t0 = temperature;
            return Ok((cost, temperature * 1e-7));
        }
        Ok((cost, 0.0001))
    }

    fn from(values: &[f64]) -> Self {
        Self {
            sa_max: values[0] as usize,
            t0: values[1],
            alpha: values[2],
            beta_min: values[3],
            beta_max: values[4],
        }
    }
}

/// Returns the annealing cycle cutoff temperature for legacy or relative mode.
fn effective_cutoff(base_cutoff: f64, relative: bool) -> f64 {
    if relative {
        SA_RELATIVE_T_MIN
    } else {
        base_cutoff
    }
}

/// Computes the starting temperature of one SA annealing cycle.
fn cycle_start_temperature(t0: f64, cutoff: f64, reannealing: bool, relative: bool) -> f64 {
    if relative {
        let start_t = t0 * if reannealing { SA_RELATIVE_REHEAT } else { 1.0 };
        if start_t <= cutoff { 1.0 } else { start_t }
    } else {
        t0 * RESTART_SCALE[usize::from(reannealing)]
    }
}

/// Runs simulated annealing until the search budget ends.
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

    let mut keys = vec![0.0; n];
    let mut neighbor = vec![0.0; n];
    let mut refined = vec![0.0; n];
    let capacity = context.search.batch_size();
    let mut block = capacity.min(4);
    let mut rows: Vec<f64> = Vec::new();
    let mut row_costs: Vec<f64> = Vec::new();
    let fixed_t0 = params.t0;
    let relative = context.relative_temperature;
    let (mut current_cost, base_cutoff) = params.initialize(&mut keys, context, &mut neighbor)?;
    let cutoff = effective_cutoff(base_cutoff, relative);
    context
        .search
        .begin_annealing(params.t0, cutoff, params.t0 != fixed_t0);
    let mut best_cost = current_cost;
    let mut searcher = NelderMead::new(PoolPolicy::Elite);
    let mut reannealing = false;
    let mut scale = RelativeScale::new(SA_SCALE_MEMORY);
    loop {
        context.search.check()?;
        let mut temperature = cycle_start_temperature(params.t0, cutoff, reannealing, relative);
        while temperature > cutoff {
            context.search.count_annealing_level();
            let previous_best = best_cost;
            let mut action = 0;
            let mut next_state = state;
            let mut schedule = None;
            if let Some(controller) = controller.as_mut() {
                let timing = controller.schedule(context.search);
                action = controller.choose_action(state, timing.epsilon, context.rng);
                next_state = controller.state(state).actions[action];
                params = Parameters::from(&controller.state(next_state).parameters);
                schedule = Some(timing);
            }
            let betas = (params.beta_min, params.beta_max);
            let mut level_best = f64::INFINITY;
            let mut steps = 0;
            if capacity <= 1 {
                while steps < params.sa_max {
                    steps += 1;
                    context.shake_from(&keys, &mut neighbor, betas);
                    let cost = context.search.eval(&neighbor)?;
                    level_best = level_best.min(cost);
                    let delta = cost - current_cost;
                    if accept_neighbor(delta, temperature, relative, &mut scale, context.rng) {
                        keys.copy_from_slice(&neighbor);
                        current_cost = cost;
                        if current_cost < best_cost {
                            best_cost = current_cost;
                            context.publish(best_cost, &keys);
                        }
                    }
                }
            } else {
                while steps < params.sa_max {
                    let count = block.min(params.sa_max - steps).min(capacity);
                    rows.resize(count * n, 0.0);
                    context.shake_rows(&keys, &mut rows, betas);
                    row_costs.resize(count, 0.0);
                    context.search.eval_rows(&rows, &mut row_costs)?;
                    let mut accepted = None;
                    for (row, &cost) in row_costs.iter().enumerate() {
                        steps += 1;
                        level_best = level_best.min(cost);
                        let delta = cost - current_cost;
                        if accept_neighbor(delta, temperature, relative, &mut scale, context.rng) {
                            accepted = Some(row);
                            break;
                        }
                    }
                    match accepted {
                        Some(row) => {
                            keys.copy_from_slice(&rows[row * n..(row + 1) * n]);
                            current_cost = row_costs[row];
                            if current_cost < best_cost {
                                best_cost = current_cost;
                                context.publish(best_cost, &keys);
                            }
                            block = (block / 2).max(2);
                        }
                        None => block = (block * 2).min(capacity),
                    }
                }
            }
            temperature *= params.alpha;
            refined.copy_from_slice(&keys);
            let refined_cost = refine_level(
                &mut searcher,
                &mut refined,
                current_cost,
                best_cost < previous_best,
                context,
            )?;
            if refined_cost < best_cost {
                best_cost = refined_cost;
                keys.copy_from_slice(&refined);
                current_cost = refined_cost;
                context.publish(best_cost, &keys);
            }
            if let (Some(controller), Some(timing)) = (controller.as_mut(), schedule)
                && steps > 0
            {
                controller.observe_epoch(previous_best, best_cost);
                let reward = if best_cost < previous_best {
                    1.0
                } else {
                    controller.reward(best_cost, level_best)
                };
                controller.update(state, action, reward, timing);
                state = next_state;
            }
        }
        reannealing = true;
    }
}

/// Runs legacy or interval-gated Nelder-Mead refinement at the end of an SA temperature level.
fn refine_level(
    searcher: &mut NelderMead,
    refined: &mut [f64],
    current_cost: f64,
    improved: bool,
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    if context.nm_exchange_enabled() {
        Ok(context
            .try_nm_exchange(searcher, refined, current_cost, improved)?
            .map_or(current_cost, |(cost, _)| cost))
    } else {
        searcher.run(
            refined,
            current_cost,
            context.search,
            context.pool,
            context.rng,
        )
    }
}
