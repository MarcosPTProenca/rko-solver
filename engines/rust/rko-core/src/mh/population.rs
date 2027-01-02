//! Flat population storage with rank indirection.
//!
//! Objective:
//! - Hold a population of key vectors contiguously and rank it without moving keys.
//!
//! Technical approach:
//! - Keys and costs live in flat vectors addressed by slot; `order` maps rank to slot.
//! - Compaction gathers the best `size` ranked entries when a population shrinks.
//!
//! Flow (pseudocode):
//! 1. Evaluate chromosomes into slots, then `rank` sorts the slot permutation.
//! 2. Read parents through `ranked`; copy only elites between generations.
//!
//! Important criteria:
//! - Ranking is a stable sort by `total_cmp`, so equal costs keep slot order.
//!
//! Inputs/Outputs:
//! - Input: key dimension and population size.
//! - Output: slot/rank accessors over keys and costs.

use super::Context;
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::search::Stop;

pub(super) struct Population {
    pub(super) n: usize,
    pub(super) keys: Vec<f64>,
    pub(super) costs: Vec<f64>,
    pub(super) order: Vec<usize>,
}

impl Population {
    pub(super) fn new(n: usize, size: usize) -> Self {
        Self {
            n,
            keys: vec![0.0; n * size],
            costs: vec![0.0; size],
            order: (0..size).collect(),
        }
    }

    /// Draws, scores and ranks `size` uniform random chromosomes.
    pub(super) fn random(size: usize, context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        let mut population = Self::new(context.search.dimension(), size);
        random_keys(&mut population.keys, context.rng);
        context
            .search
            .eval_rows(&population.keys, &mut population.costs)?;
        population.rank(size);
        Ok(population)
    }

    pub(super) fn resize(&mut self, size: usize) {
        self.keys.resize(self.n * size, 0.0);
        self.costs.resize(size, 0.0);
    }

    #[inline]
    pub(super) fn slot(&self, slot: usize) -> &[f64] {
        &self.keys[slot * self.n..(slot + 1) * self.n]
    }

    #[inline]
    pub(super) fn slot_mut(&mut self, slot: usize) -> &mut [f64] {
        &mut self.keys[slot * self.n..(slot + 1) * self.n]
    }

    #[inline]
    pub(super) fn ranked(&self, rank: usize) -> &[f64] {
        self.slot(self.order[rank])
    }

    pub(super) fn rank(&mut self, size: usize) {
        self.order.clear();
        self.order.extend(0..size);
        let costs = &self.costs;
        self.order
            .sort_by(|&left, &right| costs[left].total_cmp(&costs[right]));
    }

    pub(super) fn compact(&mut self, size: usize, scratch: &mut Vec<f64>) {
        scratch.clear();
        scratch.reserve(self.n * size);
        let mut costs = Vec::with_capacity(size);
        for rank in 0..size.min(self.order.len()) {
            scratch.extend_from_slice(self.ranked(rank));
            costs.push(self.costs[self.order[rank]]);
        }
        std::mem::swap(&mut self.keys, scratch);
        self.costs = costs;
        self.order = (0..self.costs.len()).collect();
    }

    /// Publishes the leader when it beats `best_cost`, and returns whether it does.
    pub(super) fn publish_leader(&self, best_cost: &mut f64, context: &Context<'_, '_>) -> bool {
        let leader = self.order[0];
        let cost = self.costs[leader];
        let improved = cost < *best_cost;
        if improved {
            *best_cost = cost;
            context.publish(cost, self.slot(leader));
        }
        improved
    }

    /// Runs the gated pool exchange on the leader, in place.
    pub(super) fn exchange_leader(
        &mut self,
        local: &mut LocalSearch,
        best_cost: &mut f64,
        improved: bool,
        context: &mut Context<'_, '_>,
    ) -> Result<(), Stop> {
        let leader = self.order[0];
        let span = leader * self.n..(leader + 1) * self.n;
        context
            .exchange_incumbent(
                local.nelder_mead_mut(),
                &mut self.keys[span],
                (&mut self.costs[leader], best_cost),
                improved,
            )
            .map(drop)
    }

    /// Changes the population to `size` ranked chromosomes, keeping the best ones when it
    /// shrinks and scoring random ones when it grows; a population of that size is untouched.
    pub(super) fn resize_and_rank(
        &mut self,
        size: usize,
        scratch: &mut Vec<f64>,
        context: &mut Context<'_, '_>,
    ) -> Result<(), Stop> {
        let old = self.costs.len();
        if size == old {
            return Ok(());
        }
        if size < old {
            self.compact(size, scratch);
        } else {
            self.resize(size);
            let n = self.n;
            random_keys(&mut self.keys[old * n..size * n], context.rng);
            context
                .search
                .eval_rows(&self.keys[old * n..size * n], &mut self.costs[old..size])?;
        }
        self.rank(size);
        Ok(())
    }
}
