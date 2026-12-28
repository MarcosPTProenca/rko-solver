//! Enhanced Iterated Local Search (E-ILS) with level-based perturbation escalation.
//!
//! Objective:
//! - Escape local optima by perturbing the best solution at an intensity that escalates through
//!   fixed levels while improvements are absent, and returns to the minimum intensity after any
//!   improvement or after the level schedule completes.
//!
//! Technical approach:
//! - `NUM_LEVELS` (5) perturbation intensities spanning `[beta_min, beta_max]`; level `p` shakes
//!   the random keys with the same lower and upper bound `beta_p`.
//! - Every iteration perturbs the global best (never a trajectory copy), refines the perturbed
//!   keys with RVND through the shared local-search API and accepts only strict improvements.
//! - `EilsSchedule` counts consecutive non-improving iterations at the current level; after
//!   `nmax` of them the level increases, and after an improvement or after the last level the
//!   level resets to zero.
//! - Offline parameters only: Q-learning control is rejected explicitly. Not part of any default
//!   portfolio; selected by name.
//! - Reference: RKO 3.0 `Program/src/mh/EILS.h` (`EILSPerturbationLevel`, `EILS_NUM_LEVELS`),
//!   with the offline branch only (`runData.control == 0`).
//!
//! Flow (pseudocode):
//! 1. Build a random key vector, refine it with RVND, publish it as the incumbent.
//! 2. Loop until `Search::eval` stops:
//!    a. `beta = schedule.beta()`; copy the incumbent and shake it with `(beta, beta)`.
//!    b. Evaluate and refine the candidate with RVND.
//!    c. If the candidate strictly improves the incumbent, replace and publish it.
//!    d. Call `schedule.record(improved)` to update the level.
//!
//! Important criteria:
//! - Valid parameters: `0 <= beta_min <= beta_max <= 1` and `nmax >= 1` integer-valued.
//!   Degenerate bounds (`beta_min == beta_max`) keep every level at the same intensity.
//! - The incumbent never worsens; every candidate is produced through `Search::eval` and RVND.
//! - Each iteration performs one perturbation and one RVND call; complexity per iteration
//!   matches RVND, `O(n^2)` evaluations for the exhaustive swap neighborhood.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with offline axes `[beta_min, beta_max, nmax]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section enhanced-iterated-local-search-e-ils`.

use super::ils::initial_solution;
use super::{Context, Spec};
use crate::local_search::LocalSearch;
use crate::search::Stop;

/// Number of perturbation levels between `beta_min` and `beta_max`, matching `EILS_NUM_LEVELS`.
pub const NUM_LEVELS: usize = 5;

/// Checks the offline E-ILS parameter vector `[beta_min, beta_max, nmax]`.
///
/// Args:
///     values (&[f64]): Offline values in axis order.
///
/// Returns:
///     bool: `true` when the vector has three entries, both intensities lie in `[0, 1]` with
///     `beta_min <= beta_max`, and `nmax` is an integer of at least one.
#[must_use]
pub fn values_ok(values: &[f64]) -> bool {
    let unit = |value: f64| (0.0..=1.0).contains(&value);
    match values {
        [beta_min, beta_max, nmax] => {
            unit(*beta_min)
                && unit(*beta_max)
                && beta_min <= beta_max
                && *nmax >= 1.0
                && nmax.fract() == 0.0
        }
        _ => false,
    }
}

/// Level counter that maps consecutive failures to the perturbation intensity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EilsSchedule {
    beta_min: f64,
    beta_max: f64,
    nmax: u64,
    level: usize,
    failures: u64,
}

impl EilsSchedule {
    /// Creates a schedule at the minimum level with no recorded failures.
    ///
    /// Args:
    ///     beta_min (f64): Intensity of level zero.
    ///     beta_max (f64): Intensity of the last level.
    ///     nmax (u64): Consecutive non-improving iterations tolerated per level, at least one.
    ///
    /// Returns:
    ///     EilsSchedule: Schedule positioned at level zero.
    #[must_use]
    pub fn new(beta_min: f64, beta_max: f64, nmax: u64) -> Self {
        Self {
            beta_min,
            beta_max,
            nmax: nmax.max(1),
            level: 0,
            failures: 0,
        }
    }

    /// Returns the shaking intensity of the current level.
    ///
    /// Returns:
    ///     f64: `beta_min + level * (beta_max - beta_min) / (NUM_LEVELS - 1)`.
    #[must_use]
    pub fn beta(&self) -> f64 {
        let fraction = self.level as f64 / (NUM_LEVELS - 1) as f64;
        self.beta_min + fraction * (self.beta_max - self.beta_min)
    }

    /// Returns the zero-based index of the current level.
    ///
    /// Returns:
    ///     usize: Level in `0..NUM_LEVELS`.
    #[must_use]
    pub fn level(&self) -> usize {
        self.level
    }

    /// Records the outcome of one iteration and updates the level.
    ///
    /// An improvement resets the level and the failure count. Otherwise the failure count grows;
    /// at `nmax` failures the level increases, and passing the last level restarts at zero.
    ///
    /// Args:
    ///     improved (bool): Whether the iteration strictly improved the incumbent.
    pub fn record(&mut self, improved: bool) {
        if improved {
            self.level = 0;
            self.failures = 0;
            return;
        }
        self.failures += 1;
        if self.failures >= self.nmax {
            self.failures = 0;
            self.level += 1;
            if self.level >= NUM_LEVELS {
                self.level = 0;
            }
        }
    }
}

/// Runs E-ILS until the search budget ends.
///
/// Args:
///     spec (&Spec): Validated offline parameters `[beta_min, beta_max, nmax]`.
///     context (&mut Context<'_, '_>): Budgeted search, shared pool, private random stream.
///
/// Returns:
///     Result<(), Stop>: `Err(Stop)` when the budget, deadline or cancellation ends the run.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let [beta_min, beta_max, nmax] = [spec.offline[0], spec.offline[1], spec.offline[2]];
    let mut schedule = EilsSchedule::new(beta_min, beta_max, nmax as u64);
    let mut local = LocalSearch::new();
    let (mut best, mut best_cost) = initial_solution(&mut local, context)?;
    let mut candidate = vec![0.0; n];
    loop {
        let beta = schedule.beta();
        context.shake_from(&best, &mut candidate, (beta, beta));
        let start = context.search.eval(&candidate)?;
        let cost = local.rvnd(
            &mut candidate,
            start,
            context.strategy,
            context.search,
            context.pool,
            context.rng,
        )?;
        let improved = cost < best_cost;
        if improved {
            best_cost = cost;
            best.copy_from_slice(&candidate);
            context.publish(best_cost, &best);
        }
        schedule.record(improved);
    }
}
