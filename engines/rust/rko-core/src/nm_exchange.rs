//! Interval-gated Nelder-Mead information exchange with the shared elite pool.
//!
//! Objective:
//! - Provide opt-in, per-worker scheduling for cooperative Nelder-Mead calls based on elapsed
//!   search progress and improvement/stagnation intervals (`tau_min_nm` and `tau_max_nm`),
//!   matching RKO 3.0 `TimeForNM` semantics while keeping direct pool reads explicit.
//!
//! Technical approach:
//! - `NmExchangeOptions` holds the opt-in flag and normalized `[0, 1]` progress thresholds
//!   (`0.005` and `0.20` by default).
//! - `ExchangeClock` abstracts progress reading so production searches use `Search::progress`
//!   (combining elapsed time share and evaluation share) while unit tests inject a virtual clock.
//! - `NmExchangeGate` keeps per-worker `last_progress` and decision counters, checks `Search`
//!   stop/cancel before touching the pool, invokes `NelderMead::run_exchange` under the nested
//!   `nelder_mead_budget`, and tags every gated call with `PoolReadReason::NelderMeadExchange`.
//!
//! Flow (pseudocode):
//! 1. Verify `search.check()` before evaluating the gate or reading the pool.
//! 2. Compute `delta = max(0, progress - last_progress)`.
//! 3. Trigger when `(improved && delta >= tau_min) || (delta >= tau_max)`.
//! 4. Run `NelderMead::run_exchange`, update `last_progress` and counters, and return the result.
//!
//! Important criteria:
//! - Disabled by default (`enabled = false`), leaving legacy Nelder-Mead trajectories untouched.
//! - Direct pool reads outside this gate remain explicit exceptions (`IprRelinking`,
//!   `RestartDiversification`, and `NelderMeadLegacy`).
//! - Never panics on non-finite progress or empty pools; falls back to random simplex vertices
//!   inside `NelderMead` when the pool holds fewer than two entries.
//!
//! Inputs/Outputs:
//! - Input: `NmExchangeOptions`, worker index, progress value or `ExchangeClock`, improvement
//!   flag, `NelderMead`, keys/cost, `Search`, `Pool` and `Rng`.
//! - Output: `Result<Option<(f64, PoolReadReason)>, Stop>` and per-worker `ExchangeStats`.

use crate::engine::EngineError;
use crate::operators::NelderMead;
use crate::pool::Pool;
use crate::rng::Rng;
use crate::search::{Search, Stop};

/// Default minimum progress interval before an improvement triggers Nelder-Mead exchange.
pub const DEFAULT_TAU_MIN_NM: f64 = 0.005;

/// Default maximum progress interval without a Nelder-Mead exchange during stagnation.
pub const DEFAULT_TAU_MAX_NM: f64 = 0.20;

/// Opt-in configuration for interval-gated Nelder-Mead information exchange.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NmExchangeOptions {
    /// Whether interval-gated Nelder-Mead exchange is active (`false` keeps legacy behavior).
    pub enabled: bool,
    /// Minimum progress fraction between exchanges when an improvement was observed.
    pub tau_min: f64,
    /// Maximum progress fraction without an exchange even when stagnant.
    pub tau_max: f64,
}

impl Default for NmExchangeOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            tau_min: DEFAULT_TAU_MIN_NM,
            tau_max: DEFAULT_TAU_MAX_NM,
        }
    }
}

impl NmExchangeOptions {
    /// Checks that interval thresholds are finite, within `[0, 1]`, ordered, and only customized
    /// when gating is enabled.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` when thresholds are out of range, unordered, or non-default
    /// while `enabled` is `false`.
    pub fn validate(&self) -> Result<(), EngineError> {
        check_unit_bound("tau_min_nm", self.tau_min)?;
        check_unit_bound("tau_max_nm", self.tau_max)?;
        if self.tau_min > self.tau_max {
            return Err(EngineError::Invalid(
                "tau_min_nm must be less than or equal to tau_max_nm".to_owned(),
            ));
        }
        if !self.enabled && self.has_custom_thresholds() {
            return Err(EngineError::Invalid(
                "tau_min_nm and tau_max_nm require nm_exchange_gating = true".to_owned(),
            ));
        }
        Ok(())
    }

    /// Returns whether either threshold differs from its RKO 3.0 default.
    #[inline]
    fn has_custom_thresholds(&self) -> bool {
        self.tau_min != DEFAULT_TAU_MIN_NM || self.tau_max != DEFAULT_TAU_MAX_NM
    }
}

/// Validates that `value` is finite and within `[0, 1]`.
fn check_unit_bound(name: &str, value: f64) -> Result<(), EngineError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(EngineError::Invalid(format!(
            "{name} must be finite and within [0, 1]"
        )))
    }
}

/// Condition that caused an interval-gated Nelder-Mead exchange to fire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeReason {
    /// A recent improvement arrived after at least `tau_min` progress since the last exchange.
    ImprovedMinInterval,
    /// Progress reached `tau_max` since the last exchange without waiting for an improvement.
    StagnationMaxInterval,
}

/// Explicit classification of every shared-pool read in `rko-core`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolReadReason {
    /// Cooperative Nelder-Mead exchange authorized by `NmExchangeGate`.
    NelderMeadExchange(ExchangeReason),
    /// Ungated legacy Nelder-Mead refinement when `nm_exchange_gating` is disabled.
    NelderMeadLegacy,
    /// Explicit exception: implicit path relinking samples parent pairs directly from the pool.
    IprRelinking,
    /// Explicit exception: stagnation-triggered restart draws diversification seeds from the pool.
    RestartDiversification,
}

/// Injectable source of normalized search progress in `[0, 1]`.
pub trait ExchangeClock {
    /// Returns the current normalized search progress in `[0, 1]`.
    fn progress(&self) -> f64;
}

/// Production clock backed by `Search::progress`.
pub struct SearchClock<'a, 'b> {
    search: &'a Search<'b>,
}

impl<'a, 'b> SearchClock<'a, 'b> {
    /// Wraps a `Search` as an `ExchangeClock`.
    #[must_use]
    pub fn new(search: &'a Search<'b>) -> Self {
        Self { search }
    }
}

impl ExchangeClock for SearchClock<'_, '_> {
    #[inline]
    fn progress(&self) -> f64 {
        self.search.progress()
    }
}

/// Per-worker counters recorded by `NmExchangeGate`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExchangeStats {
    /// Total gate evaluations.
    pub checks: u64,
    /// Number of Nelder-Mead exchanges executed.
    pub executed: u64,
    /// Number of gate checks that skipped Nelder-Mead exchange.
    pub skipped: u64,
    /// Exchanges triggered by `ExchangeReason::ImprovedMinInterval`.
    pub improved_triggers: u64,
    /// Exchanges triggered by `ExchangeReason::StagnationMaxInterval`.
    pub stagnation_triggers: u64,
    /// Reason for the most recent executed exchange, if any.
    pub last_reason: Option<ExchangeReason>,
}

/// Candidate and searcher passed to a gated Nelder-Mead exchange call.
pub struct ExchangeTarget<'a> {
    /// Owned Nelder-Mead searcher of the calling metaheuristic.
    pub searcher: &'a mut NelderMead,
    /// Candidate keys refined in place when Nelder-Mead improves them.
    pub keys: &'a mut [f64],
    /// Current objective value of `keys`.
    pub cost: f64,
    /// Whether the caller observed a strict improvement in the current step.
    pub improved: bool,
}

/// Search environment required to execute a gated Nelder-Mead exchange.
pub struct ExchangeEnv<'a, 'b> {
    /// Budgeted search evaluator and incumbent tracker.
    pub search: &'a mut Search<'b>,
    /// Shared elite pool.
    pub pool: &'a Pool,
    /// Private random stream of the calling search.
    pub rng: &'a mut Rng,
}

/// Per-worker state that gates cooperative Nelder-Mead exchanges.
#[derive(Clone, Debug)]
pub struct NmExchangeGate {
    worker_id: usize,
    options: NmExchangeOptions,
    last_progress: f64,
    stats: ExchangeStats,
    snapshot: Vec<f64>,
}

impl NmExchangeGate {
    /// Creates a gate for `worker_id` starting at progress `0.0`.
    #[must_use]
    pub fn new(worker_id: usize, options: NmExchangeOptions) -> Self {
        Self {
            worker_id,
            options,
            last_progress: 0.0,
            stats: ExchangeStats::default(),
            snapshot: Vec::new(),
        }
    }

    /// Returns whether interval-gated Nelder-Mead exchange is enabled.
    #[inline]
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.options.enabled
    }

    /// Returns the owning worker/search identity.
    #[inline]
    #[must_use]
    pub fn worker_id(&self) -> usize {
        self.worker_id
    }

    /// Returns the progress recorded at the last executed exchange.
    #[inline]
    #[must_use]
    pub fn last_progress(&self) -> f64 {
        self.last_progress
    }

    /// Returns the recorded gate decision counters.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> ExchangeStats {
        self.stats
    }

    /// Evaluates whether an exchange should run at `progress` given `improved`.
    ///
    /// # Arguments
    ///
    /// * `progress` - Normalized progress in `[0, 1]`.
    /// * `improved` - Whether the caller observed an improvement since the last check.
    ///
    /// # Returns
    ///
    /// `Some(ExchangeReason)` when the gate permits an exchange, or `None` otherwise.
    #[must_use]
    pub fn decide(&self, progress: f64, improved: bool) -> Option<ExchangeReason> {
        if !self.options.enabled {
            return None;
        }
        let current = normalize_progress(progress);
        let delta = (current - self.last_progress).max(0.0);
        if improved && delta >= self.options.tau_min {
            Some(ExchangeReason::ImprovedMinInterval)
        } else if delta >= self.options.tau_max {
            Some(ExchangeReason::StagnationMaxInterval)
        } else {
            None
        }
    }

    /// Checks the gate using `Search::progress` and runs Nelder-Mead exchange when authorized.
    ///
    /// # Errors
    ///
    /// Returns `Stop` when the search is cancelled, exhausted, or observes a non-finite cost.
    pub fn try_exchange(
        &mut self,
        target: ExchangeTarget<'_>,
        env: ExchangeEnv<'_, '_>,
    ) -> Result<Option<(f64, PoolReadReason)>, Stop> {
        let progress = SearchClock::new(env.search).progress();
        self.try_exchange_at(progress, target, env)
    }

    /// Checks the gate using an injected `ExchangeClock` and runs Nelder-Mead when authorized.
    ///
    /// # Errors
    ///
    /// Returns `Stop` when the search is cancelled, exhausted, or observes a non-finite cost.
    pub fn try_exchange_with_clock<C: ExchangeClock>(
        &mut self,
        clock: &C,
        target: ExchangeTarget<'_>,
        env: ExchangeEnv<'_, '_>,
    ) -> Result<Option<(f64, PoolReadReason)>, Stop> {
        self.try_exchange_at(clock.progress(), target, env)
    }

    /// Checks the gate at an explicit progress value and runs `NelderMead::run_exchange`.
    ///
    /// # Errors
    ///
    /// Returns `Stop` when the search is cancelled, exhausted, or observes a non-finite cost.
    pub fn try_exchange_at(
        &mut self,
        progress: f64,
        target: ExchangeTarget<'_>,
        env: ExchangeEnv<'_, '_>,
    ) -> Result<Option<(f64, PoolReadReason)>, Stop> {
        env.search.check()?;
        self.stats.checks += 1;
        let exhausted = env.search.local_search.remaining() == Some(0);
        let decision = self.decide(progress, target.improved);
        let Some(reason) = decision.filter(|_| !exhausted) else {
            self.stats.skipped += 1;
            return Ok(None);
        };
        let current = normalize_progress(progress);
        let refined_cost = self.run_capped(target, env)?;
        self.last_progress = current.max(self.last_progress);
        self.stats.executed += 1;
        self.stats.last_reason = Some(reason);
        match reason {
            ExchangeReason::ImprovedMinInterval => self.stats.improved_triggers += 1,
            ExchangeReason::StagnationMaxInterval => self.stats.stagnation_triggers += 1,
        }
        Ok(Some((
            refined_cost,
            PoolReadReason::NelderMeadExchange(reason),
        )))
    }

    /// Runs the authorized Nelder-Mead under the worker's local-search cap, restoring the keys
    /// when the cap interrupts the call.
    fn run_capped(
        &mut self,
        target: ExchangeTarget<'_>,
        env: ExchangeEnv<'_, '_>,
    ) -> Result<f64, Stop> {
        let ExchangeTarget {
            searcher,
            keys,
            cost,
            ..
        } = target;
        let ExchangeEnv { search, pool, rng } = env;
        if search.local_search_budget().is_none() {
            return searcher.run_exchange(keys, cost, search, pool, rng);
        }
        self.snapshot.clear();
        self.snapshot.extend_from_slice(keys);
        let mut completed = false;
        let result = search.run_bounded_local_search(cost, |search| {
            let value = searcher.run_exchange(keys, cost, search, pool, rng)?;
            completed = true;
            Ok(value)
        });
        if !completed {
            keys.copy_from_slice(&self.snapshot);
        }
        result
    }
}

/// Clamps finite progress into `[0, 1]`, treating non-finite values as exhausted (`1.0`).
#[inline]
fn normalize_progress(progress: f64) -> f64 {
    if progress.is_finite() {
        progress.clamp(0.0, 1.0)
    } else {
        1.0
    }
}
