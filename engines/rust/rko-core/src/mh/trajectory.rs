//! Current solution and best cost of the single-trajectory searches.
//!
//! Objective:
//! - Give ILS, VNS, LNS and GRASP one way to move, publish and exchange their current solution.
//!
//! Technical approach:
//! - The best solution of these searches is always the current one when it is found, so only
//!   its cost is kept; the keys live in the pool and in the `Search` incumbent.
//!
//! Flow (pseudocode):
//! 1. Start from a scored vector.
//! 2. `replace` the current solution when the search accepts a candidate.
//! 3. `settle` the iteration: publish a new best, then run the gated pool exchange.
//!
//! Important criteria:
//! - `best_cost` never exceeds the cost of any solution the trajectory has held.
//!
//! Inputs/Outputs:
//! - Input: candidate keys with their cost and the search `Context`.
//! - Output: the current solution, its cost and the best cost.

use super::Context;
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::search::Stop;

/// Current solution of a single-trajectory search.
pub(super) struct Trajectory {
    /// Keys of the current solution.
    pub(super) keys: Vec<f64>,
    /// Cost of the current solution.
    pub(super) cost: f64,
    /// Lowest cost the search has found.
    pub(super) best_cost: f64,
}

impl Trajectory {
    /// Starts at `keys`, whose cost is also the best one.
    pub(super) fn new(keys: Vec<f64>, cost: f64) -> Self {
        Self {
            keys,
            cost,
            best_cost: cost,
        }
    }

    /// Starts at a scored uniform random vector.
    pub(super) fn random(context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        let mut keys = vec![0.0; context.search.dimension()];
        random_keys(&mut keys, context.rng);
        let cost = context.search.eval(&keys)?;
        Ok(Self::new(keys, cost))
    }

    /// Makes an accepted candidate the current solution.
    pub(super) fn replace(&mut self, keys: &[f64], cost: f64) {
        self.keys.copy_from_slice(keys);
        self.cost = cost;
    }

    /// Ends an iteration: records and publishes the current solution when it is a new best, then
    /// runs the gated Nelder-Mead exchange on it.
    pub(super) fn settle(
        &mut self,
        new_best: bool,
        local: &mut LocalSearch,
        context: &mut Context<'_, '_>,
    ) -> Result<(), Stop> {
        if new_best {
            self.best_cost = self.cost;
            context.publish(self.best_cost, &self.keys);
        }
        context
            .exchange_incumbent(
                local.nelder_mead_mut(),
                &mut self.keys,
                (&mut self.cost, &mut self.best_cost),
                new_best,
            )
            .map(drop)
    }
}
