//! Opt-in RKO 3.0 cycle-level Q-learning, improving-level RVND, and cycle restart for SA.
//!
//! Objective:
//! - Expose three independently toggleable Simulated Annealing controls from RKO 3.0
//!   without changing legacy SA defaults:
//!   1. `cycle_qlearning`: choose one Q-learning parameter state per complete annealing cycle
//!      and apply a single binary reward (`1.0` if the cycle improved best, `0.0` otherwise)
//!      only when the cycle finishes cooling (`temperature <= cutoff`).
//!   2. `improving_level_rvnd`: run bounded RVND on the saved SA best incumbent at the end of
//!      each temperature level that strictly improved it, adopting any improvement into both
//!      the saved best and the active annealing trajectory.
//!   3. `nonimproving_cycle_restart`: after a completed annealing cycle with no best-cost
//!      improvement, restart the active trajectory from a random elite pool entry (or from a
//!      `0.3`-shaken copy of the saved best when the pool has no valid entry), while retaining
//!      the saved best witness.
//!
//! Technical approach:
//! - `SaCycleOptions` stores the three independent booleans (all `false` by default).
//! - `SaCycleDriver` owns the cycle-level Q decision state, the saved `best_keys` witness,
//!   and explicit telemetry (`SaCycleStats` and `SaRestartEvent`) so both production SA and
//!   deterministic unit tests can observe every decision, update, RVND run, and restart.
//!
//! Flow (pseudocode):
//! 1. `begin_cycle`: when `cycle_qlearning`, select one action for the entire cycle (keeping
//!    the initial stay action on the first cycle when available).
//! 2. `finish_level`: when `improving_level_rvnd && level_improved`, run `LocalSearch::rvnd`
//!    on a copy of `best_keys` and update `best` + `current` + pool on strict improvement.
//! 3. `finish_cycle`: when `cycle_completed`, apply one Q update (if `cycle_qlearning`) and
//!    restart from pool elite or `0.3`-shaken `best_keys` (if `nonimproving_cycle_restart &&
//!    !cycle_improved`).
//!
//! Important criteria:
//! - Interrupted cycles (stopped mid-cooling) never double-credit or update the Q-table.
//! - Saved `best_keys` / `best_cost` witness is never overwritten by a worse restart.
//! - All three flags default to `false`, preserving legacy SA trajectories byte-for-byte.
//!
//! Inputs/Outputs:
//! - Input: `SaCycleOptions`, `Context`, `ExportedController`, `LocalSearch`, trajectory and
//!   incumbent buffers.
//! - Output: updated trajectory/incumbent, Q-table transitions, and `SaCycleStats`.

use super::Context;
use crate::local_search::LocalSearch;
use crate::qlearning::{ExportedController, Schedule};
use crate::search::Stop;

/// Shaking intensity applied to the saved SA best when no pool elite is available on restart.
pub const SA_RESTART_SHAKE: f64 = 0.3;

/// Independent opt-in RKO 3.0 Simulated Annealing cycle controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaCycleOptions {
    /// Fix one Q-learning state per complete annealing cycle with a single binary reward.
    pub cycle_qlearning: bool,
    /// Run bounded RVND on the saved SA best after each temperature level that improved it.
    pub improving_level_rvnd: bool,
    /// Restart the active SA trajectory after a completed non-improving annealing cycle.
    pub nonimproving_cycle_restart: bool,
}

impl SaCycleOptions {
    /// Returns whether any of the three opt-in SA cycle controls is enabled.
    #[inline]
    #[must_use]
    pub fn any_enabled(self) -> bool {
        self.cycle_qlearning || self.improving_level_rvnd || self.nonimproving_cycle_restart
    }

    /// Returns whether the SA loop must maintain a separate `best_keys` witness buffer.
    #[inline]
    #[must_use]
    pub fn tracks_best_keys(self) -> bool {
        self.improving_level_rvnd || self.nonimproving_cycle_restart
    }
}

/// Source used to restart the active SA trajectory after a non-improving completed cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaRestartEvent {
    /// Restarted from a random entry sampled from the shared elite pool.
    PoolElite,
    /// Pool had no valid entry; restarted from a `0.3`-shaken copy of the saved SA best.
    ShakenBest,
}

/// Deterministic counters recorded by `SaCycleDriver`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaCycleStats {
    /// Number of annealing cycles that cooled all the way to `temperature <= cutoff`.
    pub completed_cycles: u64,
    /// Number of cycle-level Q-learning parameter selections performed.
    pub q_decisions: u64,
    /// Number of cycle-level Q-learning updates applied on completed cycles.
    pub q_updates: u64,
    /// Number of improving-level RVND refinements executed.
    pub rvnd_runs: u64,
    /// Number of non-improving cycle restarts satisfied from the shared elite pool.
    pub pool_restarts: u64,
    /// Number of non-improving cycle restarts satisfied by shaking the saved SA best.
    pub shaken_restarts: u64,
    /// Most recent restart source, if any.
    pub last_restart: Option<SaRestartEvent>,
}

/// Pending cycle-level Q-learning decision held fixed until the cycle completes.
#[derive(Clone, Copy, Debug)]
struct CycleDecision {
    state: usize,
    action: usize,
    next_state: usize,
    timing: Schedule,
    start_best: f64,
}

/// Mutable SA trajectory and saved-best witness shared with `SaCycleDriver`.
pub struct SaTrajectory<'a> {
    /// Active annealing trajectory keys.
    pub current: &'a mut [f64],
    /// Objective value of `current`.
    pub current_cost: &'a mut f64,
    /// Saved SA best incumbent keys (witness).
    pub best: &'a mut [f64],
    /// Objective value of `best`.
    pub best_cost: &'a mut f64,
}

/// Coordinator for opt-in SA cycle Q-learning, improving-level RVND, and cycle restart.
#[derive(Debug)]
pub struct SaCycleDriver {
    options: SaCycleOptions,
    first_cycle: bool,
    pending: Option<CycleDecision>,
    stats: SaCycleStats,
}

impl SaCycleDriver {
    /// Builds a new driver for one SA search.
    #[must_use]
    pub fn new(options: SaCycleOptions) -> Self {
        Self {
            options,
            first_cycle: true,
            pending: None,
            stats: SaCycleStats::default(),
        }
    }

    /// Returns the recorded cycle-level counters and last restart event.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> SaCycleStats {
        self.stats
    }

    /// Selects one Q-learning parameter state for the upcoming annealing cycle when
    /// `cycle_qlearning` is enabled, returning the chosen parameter vector if updated.
    pub fn begin_cycle<'a>(
        &mut self,
        controller: Option<&'a mut ExportedController>,
        state: usize,
        best_cost: f64,
        context: &mut Context<'_, '_>,
    ) -> Option<&'a [f64]> {
        if !self.options.cycle_qlearning {
            return None;
        }
        let controller = controller?;
        let timing = controller.schedule(context.search);
        let action = if self.first_cycle {
            stay_action(controller, state)
        } else {
            controller.choose_action(state, timing.epsilon, context.rng)
        };
        self.first_cycle = false;
        let next_state = controller.state(state).actions[action];
        self.pending = Some(CycleDecision {
            state,
            action,
            next_state,
            timing,
            start_best: best_cost,
        });
        self.stats.q_decisions += 1;
        Some(&controller.state(next_state).parameters)
    }

    /// Runs bounded RVND on a copy of the saved SA best when `improving_level_rvnd` is active
    /// and the temperature level strictly improved the best cost.
    ///
    /// # Errors
    ///
    /// Propagates `Stop` if RVND hits cancellation, the budget, or a non-finite cost.
    pub fn refine_improving_level(
        &mut self,
        level_improved: bool,
        local: &mut LocalSearch,
        scratch: &mut [f64],
        trajectory: &mut SaTrajectory<'_>,
        context: &mut Context<'_, '_>,
    ) -> Result<bool, Stop> {
        if !self.options.improving_level_rvnd || !level_improved {
            return Ok(false);
        }
        context.search.check()?;
        scratch.copy_from_slice(trajectory.best);
        self.stats.rvnd_runs += 1;
        let refined_cost = local.rvnd(
            scratch,
            *trajectory.best_cost,
            context.strategy,
            context.search,
            context.pool,
            context.rng,
        )?;
        if refined_cost < *trajectory.best_cost {
            *trajectory.best_cost = refined_cost;
            trajectory.best.copy_from_slice(scratch);
            trajectory.current.copy_from_slice(scratch);
            *trajectory.current_cost = refined_cost;
            context.publish(refined_cost, trajectory.best);
            return Ok(true);
        }
        Ok(false)
    }

    /// Completes an annealing cycle: applies at most one Q-table update and runs non-improving
    /// cycle restart when enabled.
    ///
    /// # Errors
    ///
    /// Propagates `Stop` if the fallback shaken restart evaluation stops the search.
    pub fn finish_cycle(
        &mut self,
        cycle_improved: bool,
        controller: Option<&mut ExportedController>,
        state: &mut usize,
        trajectory: &mut SaTrajectory<'_>,
        context: &mut Context<'_, '_>,
    ) -> Result<Option<SaRestartEvent>, Stop> {
        self.stats.completed_cycles += 1;
        if let (Some(controller), Some(decision)) = (controller, self.pending.take()) {
            controller.observe_epoch(decision.start_best, *trajectory.best_cost);
            let reward = if cycle_improved { 1.0 } else { 0.0 };
            controller.update(decision.state, decision.action, reward, decision.timing);
            *state = decision.next_state;
            self.stats.q_updates += 1;
        }
        if !self.options.nonimproving_cycle_restart || cycle_improved {
            return Ok(None);
        }
        self.restart_trajectory(trajectory, context).map(Some)
    }

    /// Restarts `trajectory.current` from a random elite pool entry or a `0.3`-shaken copy of
    /// `trajectory.best`, preserving the saved best witness.
    fn restart_trajectory(
        &mut self,
        trajectory: &mut SaTrajectory<'_>,
        context: &mut Context<'_, '_>,
    ) -> Result<SaRestartEvent, Stop> {
        context.search.check()?;
        if let Some(elite_cost) = context.pool.sample_one(context.rng, trajectory.current) {
            *trajectory.current_cost = elite_cost;
            if elite_cost < *trajectory.best_cost {
                *trajectory.best_cost = elite_cost;
                trajectory.best.copy_from_slice(trajectory.current);
            }
            self.stats.pool_restarts += 1;
            self.stats.last_restart = Some(SaRestartEvent::PoolElite);
            return Ok(SaRestartEvent::PoolElite);
        }
        trajectory.current.copy_from_slice(trajectory.best);
        context.shaker.shake(
            trajectory.current,
            SA_RESTART_SHAKE,
            SA_RESTART_SHAKE,
            context.rng,
        );
        let cost = context.search.eval(trajectory.current)?;
        *trajectory.current_cost = cost;
        if cost < *trajectory.best_cost {
            *trajectory.best_cost = cost;
            trajectory.best.copy_from_slice(trajectory.current);
            context.publish(cost, trajectory.best);
        }
        self.stats.shaken_restarts += 1;
        self.stats.last_restart = Some(SaRestartEvent::ShakenBest);
        Ok(SaRestartEvent::ShakenBest)
    }
}

/// Returns the stay-action index for `state`, falling back to action `0` when absent.
fn stay_action(controller: &ExportedController, state: usize) -> usize {
    controller
        .state(state)
        .actions
        .iter()
        .position(|&target| target == state)
        .unwrap_or(0)
}
