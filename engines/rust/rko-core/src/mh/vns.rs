//! Variable Neighborhood Search.
//!
//! Objective:
//! - Systematically enlarge the shaking intensity until RVND finds an improvement.
//!
//! Technical approach:
//! - Legacy mode (`VnsOptions::default()`) starts from one random vector, draws shaking
//!   intensity from `[k * beta_min, (k + 1) * beta_min)`, moves only on strict improvement,
//!   and resets `k` to 1 only on a new global best.
//! - Experimental RKO 3.0 options (`Program/src/mh/VNS.h`) allow independently selecting:
//!   - `init_starts` (e.g. 10 for best-of-10 random initialization under the same search budget),
//!   - `plateau_acceptance` (equal-cost moves replace `current` while advancing `k`, strict
//!     improvements over `current` reset `k` to 1, and shaking intensity is clamped to `1.0`).
//! - Optional Q-learning adapts `(k_max, beta_min)` per outer iteration.
//!
//! Flow (pseudocode):
//! 1. Evaluate `init_starts` random vectors under the search budget, keeping the best; publish it.
//! 2. Loop over neighborhoods `k = 1..=k_max`: shake `current`, descend with RVND, apply
//!    `VnsOptions::decide` to update `current`, `best`, the elite pool, and `k`.
//! 3. Reward 1 when the global best improved during the pass, else a relative reward.
//!
//! Important criteria:
//! - Initialization evaluations are routed through `Search::eval`, so `max_evaluations` and
//!   cancellation stop early without exceeding the budget.
//! - Global best and elite pool updates require strict improvement (`cost < best_cost`).
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[k_max, beta_min]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section variable-neighborhood-search-vns`.

use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::operators::{PoolPolicy, random_keys};
use crate::search::Stop;

/// Largest accepted number of random initialization starts for VNS.
pub const MAX_VNS_INIT_STARTS: usize = 100;

/// Opt-in RKO 3.0 VNS configuration knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VnsOptions {
    /// Number of random starting vectors evaluated before the neighborhood loop (`1` is legacy,
    /// `10` matches RKO 3.0 `VNS.h`).
    pub init_starts: usize,
    /// Enable RKO 3.0 plateau traversal, strict-improvement `k = 1` reset, and `[0, 1]` clamped
    /// shaking intensity.
    pub plateau_acceptance: bool,
}

impl Default for VnsOptions {
    fn default() -> Self {
        Self {
            init_starts: 1,
            plateau_acceptance: false,
        }
    }
}

/// Outcome of evaluating one VNS neighborhood candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VnsDecision {
    /// Whether the candidate replaces the current trajectory solution.
    pub replace_current: bool,
    /// Whether the candidate strictly improves the VNS best solution.
    pub new_best: bool,
    /// Neighborhood index `k` for the next inner iteration.
    pub next_k: usize,
}

impl VnsOptions {
    /// Computes the `(low, high)` shaking intensity bounds for neighborhood `k`.
    ///
    /// When `plateau_acceptance` is enabled, both endpoints are clamped to `[0.0, 1.0]`
    /// matching `std::min(1.0, ...)` in RKO 3.0 `Program/src/mh/VNS.h`.
    #[must_use]
    pub fn intensity_bounds(self, k: usize, beta_min: f64) -> (f64, f64) {
        let low = k as f64 * beta_min;
        let high = (k + 1) as f64 * beta_min;
        if self.plateau_acceptance {
            (low.clamp(0.0, 1.0), high.clamp(0.0, 1.0))
        } else {
            (low, high)
        }
    }

    /// Applies the active VNS acceptance and neighborhood-index transition rule.
    #[must_use]
    pub fn decide(
        self,
        candidate_cost: f64,
        current_cost: f64,
        best_cost: f64,
        k: usize,
    ) -> VnsDecision {
        if candidate_cost < current_cost {
            let new_best = candidate_cost < best_cost;
            let next_k = if self.plateau_acceptance || new_best {
                1
            } else {
                k
            };
            VnsDecision {
                replace_current: true,
                new_best,
                next_k,
            }
        } else if self.plateau_acceptance && candidate_cost == current_cost {
            VnsDecision {
                replace_current: true,
                new_best: false,
                next_k: k + 1,
            }
        } else {
            VnsDecision {
                replace_current: false,
                new_best: false,
                next_k: k + 1,
            }
        }
    }
}

/// Evaluates `starts` random vectors under the search budget and keeps the best in `current`.
fn initialize_current(
    starts: usize,
    current: &mut [f64],
    candidate: &mut [f64],
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    random_keys(current, context.rng);
    let mut best_cost = context.search.eval(current)?;
    for _ in 1..starts {
        random_keys(candidate, context.rng);
        let cost = context.search.eval(candidate)?;
        if cost < best_cost {
            best_cost = cost;
            current.copy_from_slice(candidate);
        }
    }
    Ok(best_cost)
}

/// Runs VNS until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut adapter = Adapter::new(spec, context)?;
    let mut local = LocalSearch::with_policy(PoolPolicy::Elite);
    let options = context.vns_options;
    let mut current = vec![0.0; n];
    let mut candidate = vec![0.0; n];
    let mut current_cost =
        initialize_current(options.init_starts, &mut current, &mut candidate, context)?;
    let mut best_cost = current_cost;
    context.publish(best_cost, &current);
    loop {
        adapter.begin(context);
        let k_max = (adapter.params()[0] as usize).max(1);
        let beta_min = adapter.params()[1];
        let epoch_best = best_cost;
        let mut k = 1_usize;
        while k <= k_max {
            let (low, high) = options.intensity_bounds(k, beta_min);
            let beta = context.rng.uniform(low, high);
            candidate.copy_from_slice(&current);
            context
                .shaker
                .shake(&mut candidate, beta, beta, context.rng);
            let start = context.search.eval(&candidate)?;
            let cost = local.rvnd(
                &mut candidate,
                start,
                context.strategy,
                context.search,
                context.pool,
                context.rng,
            )?;
            let decision = options.decide(cost, current_cost, best_cost, k);
            if decision.replace_current {
                current.copy_from_slice(&candidate);
                current_cost = cost;
            }
            if decision.new_best {
                best_cost = cost;
                context.publish(best_cost, &current);
            }
            context.exchange_incumbent(
                local.nelder_mead_mut(),
                &mut current,
                (&mut current_cost, &mut best_cost),
                decision.new_best,
            )?;
            k = decision.next_k;
        }
        adapter.finish_epoch(epoch_best, best_cost, current_cost);
    }
}
