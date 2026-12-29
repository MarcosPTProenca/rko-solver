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
//!
//! References:
//! - `docs/references.md, section simulated-annealing-sa`.

use super::sa_cycle::{SaCycleDriver, SaTrajectory};
use super::sa_temperature::{
    RelativeScale, SA_RELATIVE_REHEAT, SA_RELATIVE_T_MIN, SA_SCALE_MEMORY, SaTemperature,
    TARGET_ACCEPTANCE,
};
use super::{Context, Spec};
use crate::local_search::{Intensification, LocalSearch};
use crate::operators::{PoolPolicy, random_keys};
use crate::qlearning::{ExportedController, Schedule};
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
    let cycle_options = context.sa_cycle;
    let (mut current_cost, base_cutoff) = params.initialize(&mut keys, context, &mut neighbor)?;
    let cutoff = effective_cutoff(base_cutoff, relative);
    context
        .search
        .begin_annealing(params.t0, cutoff, params.t0 != fixed_t0);
    let mut best_keys = keys.clone();
    let mut best_cost = current_cost;
    let mut local = LocalSearch::with_policy(PoolPolicy::Elite);
    let mut cycle_driver = SaCycleDriver::new(cycle_options);
    let mut reannealing = false;
    let mut scale = RelativeScale::new(SA_SCALE_MEMORY);
    loop {
        context.search.check()?;
        if let Some(chosen) =
            cycle_driver.begin_cycle(controller.as_mut(), state, best_cost, context)
        {
            params = Parameters::from(chosen);
        }
        let mut cycle_improved = false;
        let mut temperature = cycle_start_temperature(params.t0, cutoff, reannealing, relative);
        while temperature > cutoff {
            context.search.count_annealing_level();
            let previous_best = best_cost;
            let level_q = begin_level_q(
                cycle_options.cycle_qlearning,
                controller.as_mut(),
                state,
                &mut params,
                context,
            );
            let mut trajectory = SaTrajectory {
                current: &mut keys,
                current_cost: &mut current_cost,
                best: &mut best_keys,
                best_cost: &mut best_cost,
            };
            let (steps, level_best) = if capacity <= 1 {
                run_scalar_level(
                    params,
                    temperature,
                    &mut scale,
                    &mut neighbor,
                    &mut trajectory,
                    context,
                )?
            } else {
                let mut scratch = BatchScratch {
                    capacity,
                    block: &mut block,
                    rows: &mut rows,
                    row_costs: &mut row_costs,
                };
                run_batched_level(
                    params,
                    temperature,
                    &mut scale,
                    &mut scratch,
                    &mut trajectory,
                    context,
                )?
            };
            temperature *= params.alpha;
            cycle_improved |= refine_after_level(
                &mut cycle_driver,
                &mut local,
                &mut refined,
                &mut trajectory,
                previous_best,
                context,
            )?;
            finish_level_q(
                level_q,
                LevelSummary {
                    steps,
                    previous_best,
                    best_cost,
                    level_best,
                },
                controller.as_mut(),
                &mut state,
            );
        }
        let mut trajectory = SaTrajectory {
            current: &mut keys,
            current_cost: &mut current_cost,
            best: &mut best_keys,
            best_cost: &mut best_cost,
        };
        cycle_driver.finish_cycle(
            cycle_improved,
            controller.as_mut(),
            &mut state,
            &mut trajectory,
            context,
        )?;
        reannealing = true;
    }
}

/// Selected legacy per-level Q-learning transition held until the level finishes.
#[derive(Clone, Copy)]
struct LevelDecision {
    action: usize,
    next_state: usize,
    timing: Schedule,
}

/// Summary of one SA temperature level used by legacy per-level Q-learning updates.
#[derive(Clone, Copy)]
struct LevelSummary {
    steps: usize,
    previous_best: f64,
    best_cost: f64,
    level_best: f64,
}

/// Reusable row buffers and adaptive block size for batched SA temperature levels.
struct BatchScratch<'a> {
    capacity: usize,
    block: &'a mut usize,
    rows: &'a mut Vec<f64>,
    row_costs: &'a mut Vec<f64>,
}

/// Executes one batched SA temperature level and returns `(steps, level_best)`.
fn run_batched_level(
    params: Parameters,
    temperature: f64,
    scale: &mut RelativeScale,
    scratch: &mut BatchScratch<'_>,
    trajectory: &mut SaTrajectory<'_>,
    context: &mut Context<'_, '_>,
) -> Result<(usize, f64), Stop> {
    let n = trajectory.current.len();
    let betas = (params.beta_min, params.beta_max);
    let relative = context.relative_temperature;
    let mut level_best = f64::INFINITY;
    let mut steps = 0;
    while steps < params.sa_max {
        let count = (*scratch.block)
            .min(params.sa_max - steps)
            .min(scratch.capacity);
        scratch.rows.resize(count * n, 0.0);
        context.shake_rows(trajectory.current, scratch.rows, betas);
        scratch.row_costs.resize(count, 0.0);
        context.search.eval_rows(scratch.rows, scratch.row_costs)?;
        let mut accepted = None;
        for (row, &cost) in scratch.row_costs.iter().enumerate() {
            steps += 1;
            level_best = level_best.min(cost);
            let delta = cost - *trajectory.current_cost;
            if accept_neighbor(delta, temperature, relative, scale, context.rng) {
                accepted = Some(row);
                break;
            }
        }
        match accepted {
            Some(row) => {
                trajectory
                    .current
                    .copy_from_slice(&scratch.rows[row * n..(row + 1) * n]);
                *trajectory.current_cost = scratch.row_costs[row];
                if *trajectory.current_cost < *trajectory.best_cost {
                    *trajectory.best_cost = *trajectory.current_cost;
                    trajectory.best.copy_from_slice(trajectory.current);
                    context.publish(*trajectory.best_cost, trajectory.best);
                }
                *scratch.block = (*scratch.block / 2).max(2);
            }
            None => *scratch.block = (*scratch.block * 2).min(scratch.capacity),
        }
    }
    Ok((steps, level_best))
}

/// Executes one scalar (non-batched) SA temperature level and returns `(steps, level_best)`.
fn run_scalar_level(
    params: Parameters,
    temperature: f64,
    scale: &mut RelativeScale,
    neighbor: &mut [f64],
    trajectory: &mut SaTrajectory<'_>,
    context: &mut Context<'_, '_>,
) -> Result<(usize, f64), Stop> {
    let betas = (params.beta_min, params.beta_max);
    let relative = context.relative_temperature;
    let mut level_best = f64::INFINITY;
    let mut steps = 0;
    while steps < params.sa_max {
        steps += 1;
        context.shake_from(trajectory.current, neighbor, betas);
        let cost = context.search.eval(neighbor)?;
        level_best = level_best.min(cost);
        let delta = cost - *trajectory.current_cost;
        if accept_neighbor(delta, temperature, relative, scale, context.rng) {
            trajectory.current.copy_from_slice(neighbor);
            *trajectory.current_cost = cost;
            if cost < *trajectory.best_cost {
                *trajectory.best_cost = cost;
                trajectory.best.copy_from_slice(trajectory.current);
                context.publish(cost, trajectory.best);
            }
        }
    }
    Ok((steps, level_best))
}

/// Runs the configured post-level intensification on `trajectory.current`.
fn refine_current_level(
    local: &mut LocalSearch,
    refined: &mut [f64],
    trajectory: &SaTrajectory<'_>,
    improved: bool,
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    refined.copy_from_slice(trajectory.current);
    let mut cost = *trajectory.current_cost;
    let policy = context.candidate_intensification.sa;
    if matches!(policy, Intensification::NelderMead | Intensification::Both) {
        cost = if context.nm_exchange_enabled() {
            context
                .try_nm_exchange(local.nelder_mead_mut(), refined, cost, improved)?
                .map_or(cost, |(value, _)| value)
        } else {
            local.nelder_mead(refined, cost, context.search, context.pool, context.rng)?
        };
    }
    if matches!(policy, Intensification::Rvnd | Intensification::Both) {
        cost = local.rvnd(
            refined,
            cost,
            context.strategy,
            context.search,
            context.pool,
            context.rng,
        )?;
    }
    Ok(cost)
}

/// Runs optional improving-level RVND and configured post-level refinement after a temperature level.
fn refine_after_level(
    cycle_driver: &mut SaCycleDriver,
    local: &mut LocalSearch,
    refined: &mut [f64],
    trajectory: &mut SaTrajectory<'_>,
    previous_best: f64,
    context: &mut Context<'_, '_>,
) -> Result<bool, Stop> {
    let improved = *trajectory.best_cost < previous_best;
    cycle_driver.refine_improving_level(improved, local, refined, trajectory, context)?;
    let refined_cost = refine_current_level(
        local,
        refined,
        trajectory,
        *trajectory.best_cost < previous_best,
        context,
    )?;
    if refined_cost < *trajectory.best_cost {
        *trajectory.best_cost = refined_cost;
        trajectory.best.copy_from_slice(refined);
        trajectory.current.copy_from_slice(refined);
        *trajectory.current_cost = refined_cost;
        context.publish(*trajectory.best_cost, trajectory.best);
    }
    Ok(*trajectory.best_cost < previous_best)
}

/// Performs legacy per-level Q-learning action selection when cycle-level Q is disabled.
fn begin_level_q(
    cycle_qlearning: bool,
    controller: Option<&mut ExportedController>,
    state: usize,
    params: &mut Parameters,
    context: &mut Context<'_, '_>,
) -> Option<LevelDecision> {
    if cycle_qlearning {
        return None;
    }
    let controller = controller?;
    let timing = controller.schedule(context.search);
    let action = controller.choose_action(state, timing.epsilon, context.rng);
    let next_state = controller.state(state).actions[action];
    *params = Parameters::from(&controller.state(next_state).parameters);
    Some(LevelDecision {
        action,
        next_state,
        timing,
    })
}

/// Applies legacy per-level Q-learning reward and transition when `level_q` was selected.
fn finish_level_q(
    level_q: Option<LevelDecision>,
    summary: LevelSummary,
    controller: Option<&mut ExportedController>,
    state: &mut usize,
) {
    let (Some(decision), Some(controller)) = (level_q, controller) else {
        return;
    };
    if summary.steps == 0 {
        return;
    }
    controller.observe_epoch(summary.previous_best, summary.best_cost);
    let reward = if summary.best_cost < summary.previous_best {
        1.0
    } else {
        controller.reward(summary.best_cost, summary.level_best)
    };
    controller.update(*state, decision.action, reward, decision.timing);
    *state = decision.next_state;
}
