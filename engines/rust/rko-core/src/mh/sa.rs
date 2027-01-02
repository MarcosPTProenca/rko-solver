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

/// Owned annealing solution and saved best.
struct Walk {
    current: Vec<f64>,
    current_cost: f64,
    best: Vec<f64>,
    best_cost: f64,
}

impl Walk {
    /// Borrows the solution for a temperature level or a cycle decision.
    fn view(&mut self) -> SaTrajectory<'_> {
        SaTrajectory {
            current: &mut self.current,
            current_cost: &mut self.current_cost,
            best: &mut self.best,
            best_cost: &mut self.best_cost,
        }
    }
}

/// One simulated-annealing search: its solution, parameters, controller and buffers.
struct Annealer {
    controller: Option<ExportedController>,
    state: usize,
    params: Parameters,
    cutoff: f64,
    reannealing: bool,
    cycle_qlearning: bool,
    walk: Walk,
    scale: RelativeScale,
    neighbor: Vec<f64>,
    refined: Vec<f64>,
    scratch: BatchScratch,
    local: LocalSearch,
    driver: SaCycleDriver,
}

impl Annealer {
    /// Scores the random start and fixes the cutoff temperature.
    fn new(spec: &Spec, context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        let mut controller = None;
        let mut state = 0;
        let mut params = Parameters::from(&spec.offline);
        if spec.adaptive {
            let exported = ExportedController::for_search(spec, context)?;
            state = context.rng.below(exported.len());
            params = Parameters::from(&exported.state(state).parameters);
            controller = Some(exported);
        }
        let n = context.search.dimension();
        let mut current = vec![0.0; n];
        let mut neighbor = vec![0.0; n];
        let fixed_t0 = params.t0;
        let (cost, base_cutoff) = params.initialize(&mut current, context, &mut neighbor)?;
        let cutoff = effective_cutoff(base_cutoff, context.relative_temperature);
        context
            .search
            .begin_annealing(params.t0, cutoff, params.t0 != fixed_t0);
        let capacity = context.search.batch_size();
        Ok(Self {
            controller,
            state,
            params,
            cutoff,
            reannealing: false,
            cycle_qlearning: context.sa_cycle.cycle_qlearning,
            walk: Walk {
                best: current.clone(),
                current,
                current_cost: cost,
                best_cost: cost,
            },
            scale: RelativeScale::new(SA_SCALE_MEMORY),
            neighbor,
            refined: vec![0.0; n],
            scratch: BatchScratch {
                capacity,
                block: capacity.min(4),
                rows: Vec::new(),
                row_costs: Vec::new(),
            },
            local: LocalSearch::with_policy(PoolPolicy::Elite),
            driver: SaCycleDriver::new(context.sa_cycle),
        })
    }

    /// Cools from the starting temperature to the cutoff once, then applies the cycle rules.
    fn cycle(&mut self, context: &mut Context<'_, '_>) -> Result<(), Stop> {
        context.search.check()?;
        let controller = self.controller.as_mut();
        if let Some(chosen) =
            self.driver
                .begin_cycle(controller, self.state, self.walk.best_cost, context)
        {
            self.params = Parameters::from(chosen);
        }
        let mut improved = false;
        let mut temperature = cycle_start_temperature(
            self.params.t0,
            self.cutoff,
            self.reannealing,
            context.relative_temperature,
        );
        while temperature > self.cutoff {
            improved |= self.level(temperature, context)?;
            temperature *= self.params.alpha;
        }
        self.driver.finish_cycle(
            improved,
            self.controller.as_mut(),
            &mut self.state,
            &mut self.walk.view(),
            context,
        )?;
        self.reannealing = true;
        Ok(())
    }

    /// Runs one temperature level with its refinement and returns whether the best improved.
    fn level(&mut self, temperature: f64, context: &mut Context<'_, '_>) -> Result<bool, Stop> {
        context.search.count_annealing_level();
        let previous_best = self.walk.best_cost;
        let decision = self.begin_level(context);
        let mut trajectory = self.walk.view();
        let (steps, level_best) = if self.scratch.capacity <= 1 {
            run_scalar_level(
                self.params,
                temperature,
                &mut self.scale,
                &mut self.neighbor,
                &mut trajectory,
                context,
            )?
        } else {
            run_batched_level(
                self.params,
                temperature,
                &mut self.scale,
                &mut self.scratch,
                &mut trajectory,
                context,
            )?
        };
        let improved = refine_after_level(
            &mut self.driver,
            &mut self.local,
            &mut self.refined,
            &mut trajectory,
            previous_best,
            context,
        )?;
        if let Some(decision) = decision.filter(|_| steps > 0) {
            self.finish_level(decision, previous_best, level_best);
        }
        Ok(improved)
    }

    /// Selects the parameters of the next level when Q-learning acts on levels, not cycles.
    fn begin_level(&mut self, context: &mut Context<'_, '_>) -> Option<LevelDecision> {
        if self.cycle_qlearning {
            return None;
        }
        let controller = self.controller.as_mut()?;
        let timing = controller.schedule(context.search);
        let action = controller.choose_action(self.state, timing.epsilon, context.rng);
        let next_state = controller.state(self.state).actions[action];
        self.params = Parameters::from(&controller.state(next_state).parameters);
        Some(LevelDecision {
            action,
            next_state,
            timing,
        })
    }

    /// Rewards the decision of a finished level and moves to its target state.
    fn finish_level(&mut self, decision: LevelDecision, previous_best: f64, level_best: f64) {
        let Some(controller) = self.controller.as_mut() else {
            return;
        };
        let best_cost = self.walk.best_cost;
        controller.observe_epoch(previous_best, best_cost);
        let reward = controller.epoch_reward(previous_best, best_cost, level_best);
        controller.update(self.state, decision.action, reward, decision.timing);
        self.state = decision.next_state;
    }
}

/// Runs simulated annealing until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let mut annealer = Annealer::new(spec, context)?;
    loop {
        annealer.cycle(context)?;
    }
}

/// Selected legacy per-level Q-learning transition held until the level finishes.
#[derive(Clone, Copy)]
struct LevelDecision {
    action: usize,
    next_state: usize,
    timing: Schedule,
}

/// Reusable row buffers and adaptive block size for batched SA temperature levels.
struct BatchScratch {
    capacity: usize,
    block: usize,
    rows: Vec<f64>,
    row_costs: Vec<f64>,
}

/// Executes one batched SA temperature level and returns `(steps, level_best)`.
fn run_batched_level(
    params: Parameters,
    temperature: f64,
    scale: &mut RelativeScale,
    scratch: &mut BatchScratch,
    trajectory: &mut SaTrajectory<'_>,
    context: &mut Context<'_, '_>,
) -> Result<(usize, f64), Stop> {
    let n = trajectory.current.len();
    let betas = (params.beta_min, params.beta_max);
    let relative = context.relative_temperature;
    let mut level_best = f64::INFINITY;
    let mut steps = 0;
    while steps < params.sa_max {
        let count = scratch
            .block
            .min(params.sa_max - steps)
            .min(scratch.capacity);
        scratch.rows.resize(count * n, 0.0);
        context.shake_rows(trajectory.current, &mut scratch.rows, betas);
        scratch.row_costs.resize(count, 0.0);
        context
            .search
            .eval_rows(&scratch.rows, &mut scratch.row_costs)?;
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
                scratch.block = (scratch.block / 2).max(2);
            }
            None => scratch.block = (scratch.block * 2).min(scratch.capacity),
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
            context.nelder_mead(local, refined, cost)?
        };
    }
    if matches!(policy, Intensification::Rvnd | Intensification::Both) {
        cost = context.rvnd(local, refined, cost)?;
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
