//! Iterated Local Search.
//!
//! Objective:
//! - Escape local optima by perturbing the trajectory solution and re-descending with RVND.
//!
//! Technical approach:
//! - Shake a copy of the current trajectory solution with intensity in `[beta_min, beta_max]`
//!   and refine it with RVND.
//! - Under `IlsAcceptance::Strict` (the default), only strict improvements replace the trajectory
//!   solution, so the trajectory stays equal to the global best.
//! - Under `IlsAcceptance::StagnationRestart` (RKO 3.0 `ILS_ACCEPT_RESTART`), the trajectory
//!   accepts a strict improvement over the current trajectory cost or, after
//!   `STAGNATION_THRESHOLD` (10) consecutive non-improving iterations, any local optimum
//!   (including equal-cost or worse moves), resetting the counter on acceptance.
//! - The global best and elite pool only ever accept strict improvements over `best_cost`.
//! - Optional Q-learning adapts `(beta_min, beta_max)` per iteration.
//!
//! Flow (pseudocode):
//! 1. Start from a random vector refined by RVND; publish it and copy it to `current`.
//! 2. Loop: shake `current`, run RVND, update `current` via `IlsTrajectory`, and update `best`
//!    and the pool only on strict global improvement.
//! 3. Reward 1 for a global-best improvement, else the relative reward of the local optimum.
//!
//! Important criteria:
//! - Each iteration is dominated by RVND sweeps (`O(n^2)` evaluations for exhaustive swap).
//! - Equal-cost moves do not reset the stagnation counter before the threshold is reached.
//! - The global incumbent never worsens under either acceptance policy.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[beta_min, beta_max]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section iterated-local-search-ils`.

use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::search::Stop;
use std::str::FromStr;

/// Consecutive non-improving ILS iterations before `StagnationRestart` accepts a non-improving
/// local optimum, matching `ILS_MAX_NO_IMPROV` in RKO 3.0 `Program/src/mh/ILS.h`.
pub const STAGNATION_THRESHOLD: u64 = 10;

/// Acceptance policy for the ILS trajectory solution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IlsAcceptance {
    /// Legacy policy: accept only strict improvements over the current trajectory solution.
    #[default]
    Strict,
    /// RKO 3.0 policy: accept strict improvements or any local optimum once
    /// `STAGNATION_THRESHOLD` iterations pass without an accepted move.
    StagnationRestart,
}

impl FromStr for IlsAcceptance {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "strict" => Ok(Self::Strict),
            "stagnation_restart" => Ok(Self::StagnationRestart),
            other => Err(format!("unknown ILS acceptance policy: {other}")),
        }
    }
}

/// Stateful acceptance tracker for the ILS trajectory solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IlsTrajectory {
    policy: IlsAcceptance,
    iteration: u64,
    last_accept: u64,
}

impl IlsTrajectory {
    /// Creates a new trajectory tracker starting at iteration zero.
    #[must_use]
    pub fn new(policy: IlsAcceptance) -> Self {
        Self {
            policy,
            iteration: 0,
            last_accept: 0,
        }
    }

    /// Evaluates one candidate local optimum against the current trajectory cost.
    ///
    /// Advances the iteration counter by one and returns whether `candidate_cost` replaces the
    /// current trajectory solution. Under `StagnationRestart`, both strict improvements and
    /// threshold-triggered moves reset the non-improvement counter.
    pub fn accept(&mut self, candidate_cost: f64, current_cost: f64) -> bool {
        self.iteration += 1;
        let improved = candidate_cost < current_cost;
        match self.policy {
            IlsAcceptance::Strict => {
                if improved {
                    self.last_accept = self.iteration;
                }
                improved
            }
            IlsAcceptance::StagnationRestart => {
                let accepted =
                    improved || (self.iteration - self.last_accept >= STAGNATION_THRESHOLD);
                if accepted {
                    self.last_accept = self.iteration;
                }
                accepted
            }
        }
    }

    /// Returns the number of iterations elapsed since the last accepted trajectory move.
    #[must_use]
    pub fn since_accept(&self) -> u64 {
        self.iteration - self.last_accept
    }
}

/// Builds and refines the initial ILS solution, publishing it to the shared elite pool.
pub(super) fn initial_solution(
    local: &mut LocalSearch,
    context: &mut Context<'_, '_>,
) -> Result<(Vec<f64>, f64), Stop> {
    let mut best = vec![0.0; context.search.dimension()];
    random_keys(&mut best, context.rng);
    let first = context.search.eval(&best)?;
    let best_cost = local.rvnd(
        &mut best,
        first,
        context.strategy,
        context.search,
        context.pool,
        context.rng,
    )?;
    context.publish(best_cost, &best);
    Ok((best, best_cost))
}

/// Runs ILS until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut adapter = Adapter::new(spec, context)?;
    let mut local = LocalSearch::new();
    let (mut best, mut best_cost) = initial_solution(&mut local, context)?;
    let mut current = best.clone();
    let mut current_cost = best_cost;
    let mut trajectory = IlsTrajectory::new(context.ils_acceptance);
    let mut candidate = vec![0.0; n];
    loop {
        adapter.begin(context);
        let (beta_min, beta_max) = (adapter.params()[0], adapter.params()[1]);
        candidate.copy_from_slice(&current);
        context
            .shaker
            .shake(&mut candidate, beta_min, beta_max, context.rng);
        let start = context.search.eval(&candidate)?;
        let cost = local.rvnd(
            &mut candidate,
            start,
            context.strategy,
            context.search,
            context.pool,
            context.rng,
        )?;
        if trajectory.accept(cost, current_cost) {
            current_cost = cost;
            current.copy_from_slice(&candidate);
        }
        let epoch_best = best_cost;
        let mut incumbent = IlsIncumbent {
            current: &mut current,
            current_cost: &mut current_cost,
            best: &mut best,
            best_cost: &mut best_cost,
        };
        update_ils_incumbent(&mut local, &candidate, cost, &mut incumbent, context)?;
        adapter.finish_epoch(epoch_best, best_cost, cost);
    }
}

/// Mutable current and best ILS incumbents updated after each RVND descent.
struct IlsIncumbent<'a> {
    current: &'a mut [f64],
    current_cost: &'a mut f64,
    best: &'a mut [f64],
    best_cost: &'a mut f64,
}

/// Publishes strict ILS improvements and runs gated Nelder-Mead exchange when enabled.
fn update_ils_incumbent(
    local: &mut LocalSearch,
    candidate: &[f64],
    cost: f64,
    incumbent: &mut IlsIncumbent<'_>,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let improved = cost < *incumbent.best_cost;
    if improved {
        *incumbent.best_cost = cost;
        incumbent.best.copy_from_slice(candidate);
        context.publish(*incumbent.best_cost, incumbent.best);
    }
    if context.exchange_incumbent(
        local.nelder_mead_mut(),
        incumbent.current,
        (incumbent.current_cost, incumbent.best_cost),
        improved,
    )? {
        incumbent.best.copy_from_slice(incumbent.current);
    }
    Ok(())
}
