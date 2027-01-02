//! Allocation-free random-key operators.
//!
//! Objective:
//! - Implement blending crossover, shaking and Nelder-Mead local search on caller
//!   owned buffers so hot loops never allocate.
//!
//! Technical approach:
//! - Blending defaults to the dense kernel: one 64-bit word per gene, whose high 53 bits drive
//!   the 2% mutation test and whose bit zero drives the 50% parent choice. The opt-in sparse
//!   kernel samples geometric gaps between mutations and packs parent-choice bits, so both
//!   kernels realise the same independent Bernoulli mutation law and fair parent choice.
//! - Shaking applies `floor(n * U(beta_min, beta_max)) + 1` elementary moves chosen
//!   uniformly among random-reset, mirror, swap and neighbor-swap. The opt-in
//!   `ShakeMoves::RankBlockReversal` adds a fifth move that reverses the keys of a
//!   contiguous block of sorted ranks (ascending `(key, index)` order).
//! - Nelder-Mead treats three keys vectors as a simplex and uses blending as its
//!   centroid/reflection/expansion/contraction/shrink moves, with all points held in
//!   a fixed arena reused across calls.
//!
//! Flow (pseudocode):
//! 1. Build the simplex from the incumbent and two pool elites (random fallback).
//! 2. Sort, blend the centroid, then reflect/expand/contract/shrink until
//!    `max_iter` consecutive non-improving iterations.
//! 3. Return the best point only if it beats the incumbent.
//!
//! Important criteria:
//! - Keys stay in `[0, 1)`; complement moves are clamped to 0.9999999.
//! - Pool elites reuse their stored cost and are not re-evaluated.
//! - A cooperative call under `Search::nelder_mead_budget` never scores more vectors than its
//!   budget; it ends early with its best evaluated point, and the parent search limit still applies.
//!
//! Inputs/Outputs:
//! - Input: key slices, cost, a `Search`, the shared `Pool` and an `Rng`.
//! - Output: perturbed or improved keys and their cost.

use crate::pool::Pool;
use crate::rng::Rng;
use crate::search::{Search, Stop};

pub use crate::shaking::{ShakeMoves, Shaker, reverse_sorted_block, shake};

mod blend;
mod nm_pairs;

pub use blend::{BlendKernel, BlendSettings, DEFAULT_BLEND_MUTATION_RATE, blend, blend_with};
pub use nm_pairs::{NmCallStats, NmPairSelector, NmSelectionTrace};

/// Fills `out` with independent uniform keys.
#[inline]
pub fn random_keys(out: &mut [f64], rng: &mut Rng) {
    for slot in out {
        *slot = rng.f64();
    }
}

#[derive(Clone, Debug, Default)]
struct Point {
    keys: Vec<f64>,
    cost: f64,
}

impl Point {
    fn copy_from(&mut self, keys: &[f64], cost: f64) {
        self.keys.clear();
        self.keys.extend_from_slice(keys);
        self.cost = cost;
    }
}

const X1: usize = 0;
const X2: usize = 1;
const X3: usize = 2;
const X0: usize = 3;
const XR: usize = 4;
const XE: usize = 5;
const XC: usize = 6;
const BEST: usize = 7;
const XD: usize = 8;

/// Recipe of one simplex point: the arena slot it is built in and the two blended parents.
#[derive(Clone, Copy, Debug)]
struct Recipe {
    slot: usize,
    first: usize,
    second: usize,
    complement: bool,
}

impl Recipe {
    /// Describes `slot` as the blend of `first` with `second`, complemented when asked.
    const fn new(slot: usize, first: usize, second: usize, complement: bool) -> Self {
        Self {
            slot,
            first,
            second,
            complement,
        }
    }
}

const CENTROID: Recipe = Recipe::new(X0, X1, X2, false);
const REFLECTION: Recipe = Recipe::new(XR, X0, X3, true);
const EXPANSION: Recipe = Recipe::new(XE, XR, X0, true);
const OUTSIDE_CONTRACTION: Recipe = Recipe::new(XC, XR, X0, false);
const INSIDE_CONTRACTION: Recipe = Recipe::new(XD, X0, X3, false);

/// How Nelder-Mead picks its two pool vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PoolPolicy {
    /// Two distinct random entries; only points derived from the incumbent can win.
    #[default]
    Random,
    /// The two best entries, which may themselves be returned when they beat the incumbent.
    Elite,
}

/// Why a Nelder-Mead step stopped: the parent search ended, or the call's own budget ran out.
#[derive(Debug)]
enum Halt {
    /// The parent search refused an evaluation; the error is propagated to the caller.
    Stop(Stop),
    /// The per-call budget would be exceeded; the call returns its best evaluated point.
    Budget,
}

impl From<Stop> for Halt {
    fn from(stop: Stop) -> Self {
        Self::Stop(stop)
    }
}

/// Reusable Nelder-Mead local search over random keys.
#[derive(Clone, Debug)]
pub struct NelderMead {
    points: [Point; 9],
    policy: PoolPolicy,
    blend: BlendSettings,
    rows: Vec<f64>,
    costs: Vec<f64>,
    ends_at: u64,
    batched: bool,
    improved: bool,
    last_selection: NmSelectionTrace,
    last_call: Option<NmCallStats>,
}

impl Default for NelderMead {
    fn default() -> Self {
        Self::new(PoolPolicy::Random)
    }
}

impl NelderMead {
    /// Creates a searcher with an empty arena that grows on first use.
    #[must_use]
    pub fn new(policy: PoolPolicy) -> Self {
        Self {
            points: Default::default(),
            policy,
            blend: BlendSettings::default(),
            rows: Vec::new(),
            costs: Vec::new(),
            ends_at: u64::MAX,
            batched: false,
            improved: false,
            last_selection: NmSelectionTrace::fallback(),
            last_call: None,
        }
    }

    /// Diagnostics from the most recent completed Nelder-Mead call, if any.
    #[inline]
    #[must_use]
    pub fn last_call_stats(&self) -> Option<NmCallStats> {
        self.last_call
    }

    fn sort_simplex(&mut self) {
        if self.points[X1].cost > self.points[X2].cost {
            self.points.swap(X1, X2);
        }
        if self.points[X1].cost > self.points[X3].cost {
            self.points.swap(X1, X3);
        }
        if self.points[X2].cost > self.points[X3].cost {
            self.points.swap(X2, X3);
        }
    }

    /// Blends the parents of `recipe` into its slot.
    fn make(&mut self, recipe: Recipe, rng: &mut Rng) {
        let mut out = std::mem::take(&mut self.points[recipe.slot].keys);
        out.resize(self.points[recipe.first].keys.len(), 0.0);
        blend_with(
            &self.points[recipe.first].keys,
            &self.points[recipe.second].keys,
            recipe.complement,
            &mut out,
            rng,
            self.blend,
        );
        self.points[recipe.slot].keys = out;
    }

    /// Copies a scored point into BEST, recording the improvement, when it is strictly cheaper.
    fn consider(&mut self, slot: usize) {
        let cost = self.points[slot].cost;
        if cost < self.points[BEST].cost {
            let keys = std::mem::take(&mut self.points[slot].keys);
            self.points[BEST].copy_from(&keys, cost);
            self.points[slot].keys = keys;
            self.improved = true;
        }
    }

    fn charge(&self, search: &Search<'_>, count: u64) -> Result<(), Halt> {
        if search.evaluations().saturating_add(count) > self.ends_at {
            Err(Halt::Budget)
        } else {
            Ok(())
        }
    }

    fn evaluate(&mut self, slot: usize, search: &mut Search<'_>) -> Result<f64, Halt> {
        self.charge(search, 1)?;
        let cost = search.eval(&self.points[slot].keys)?;
        self.points[slot].cost = cost;
        self.consider(slot);
        Ok(cost)
    }

    fn evaluate_slots(&mut self, slots: &[usize], search: &mut Search<'_>) -> Result<(), Halt> {
        self.charge(search, u64::try_from(slots.len()).unwrap_or(u64::MAX))?;
        self.rows.clear();
        for &slot in slots {
            self.rows.extend_from_slice(&self.points[slot].keys);
        }
        self.costs.resize(slots.len(), 0.0);
        search.eval_rows(&self.rows, &mut self.costs)?;
        for (&slot, &cost) in slots.iter().zip(&self.costs) {
            self.points[slot].cost = cost;
        }
        Ok(())
    }

    /// Cost of one trial point, built and scored on demand unless the step scored its block.
    fn trial(
        &mut self,
        recipe: Recipe,
        search: &mut Search<'_>,
        rng: &mut Rng,
    ) -> Result<f64, Halt> {
        if self.batched {
            self.consider(recipe.slot);
            return Ok(self.points[recipe.slot].cost);
        }
        self.make(recipe, rng);
        self.evaluate(recipe.slot, search)
    }

    /// Trial that follows a reflection of cost `reflected` and the cost it must beat, or `None`
    /// when the reflected point is accepted as it is.
    fn follow_up(&self, reflected: f64) -> Option<(Recipe, f64)> {
        if reflected < self.points[X1].cost {
            Some((EXPANSION, reflected))
        } else if reflected < self.points[X2].cost {
            None
        } else if reflected < self.points[X3].cost {
            Some((OUTSIDE_CONTRACTION, reflected))
        } else {
            Some((INSIDE_CONTRACTION, self.points[X3].cost))
        }
    }

    /// Builds and scores the four possible trial points of a step in one block; a problem
    /// without batch scoring builds each point only when the step needs it.
    fn score_trials(&mut self, search: &mut Search<'_>, rng: &mut Rng) -> Result<(), Halt> {
        if !self.batched {
            return Ok(());
        }
        for recipe in [
            REFLECTION,
            EXPANSION,
            OUTSIDE_CONTRACTION,
            INSIDE_CONTRACTION,
        ] {
            self.make(recipe, rng);
        }
        self.evaluate_slots(&[XR, XE, XC, XD], search)
    }

    /// Replaces the worst vertex by the best accepted trial point, or shrinks the simplex.
    fn step(&mut self, search: &mut Search<'_>, rng: &mut Rng) -> Result<(), Halt> {
        self.score_trials(search, rng)?;
        let reflected = self.trial(REFLECTION, search, rng)?;
        let Some((recipe, bound)) = self.follow_up(reflected) else {
            self.points.swap(X3, XR);
            return Ok(());
        };
        if self.trial(recipe, search, rng)? < bound {
            self.points.swap(X3, recipe.slot);
        } else if recipe.slot == XE {
            self.points.swap(X3, XR);
        } else {
            return self.shrink(search, rng);
        }
        Ok(())
    }

    /// Moves the two worse vertices toward the best one.
    fn shrink(&mut self, search: &mut Search<'_>, rng: &mut Rng) -> Result<(), Halt> {
        for (slot, vertex) in [(XC, X2), (XD, X3)] {
            self.make(Recipe::new(slot, X1, vertex, false), rng);
            if !self.batched {
                self.evaluate(slot, search)?;
            }
        }
        if self.batched {
            self.evaluate_slots(&[XC, XD], search)?;
            self.consider(XC);
            self.consider(XD);
        }
        self.points.swap(X2, XC);
        self.points.swap(X3, XD);
        Ok(())
    }

    /// Refines `keys` in place and returns the resulting cost.
    ///
    /// `keys` is overwritten only when a strictly better point is found; otherwise
    /// it and `cost` are returned unchanged.
    pub fn run(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        search: &mut Search<'_>,
        pool: &Pool,
        rng: &mut Rng,
    ) -> Result<f64, Stop> {
        let cap = (self.policy == PoolPolicy::Elite)
            .then(|| search.nelder_mead_budget())
            .flatten();
        self.ends_at = cap.map_or(u64::MAX, |b| search.evaluations().saturating_add(b));
        self.run_bounded(keys, cost, search, pool, rng)
    }

    /// Runs a cooperative Nelder-Mead exchange, honoring `Search::nelder_mead_budget` for any
    /// pool vertex policy.
    ///
    /// # Errors
    ///
    /// Returns `Stop` when the search budget or cancellation stops an evaluation.
    pub fn run_exchange(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        search: &mut Search<'_>,
        pool: &Pool,
        rng: &mut Rng,
    ) -> Result<f64, Stop> {
        self.ends_at = match search.nelder_mead_budget() {
            Some(budget) => search.evaluations().saturating_add(budget),
            None => u64::MAX,
        };
        self.run_bounded(keys, cost, search, pool, rng)
    }

    /// Executes Nelder-Mead using the `self.ends_at` evaluation ceiling set by the caller.
    fn run_bounded(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        search: &mut Search<'_>,
        pool: &Pool,
        rng: &mut Rng,
    ) -> Result<f64, Stop> {
        let origin_cost = cost;
        let evals_before = search.evaluations();
        self.blend = search.blend();
        self.last_selection = NmSelectionTrace::fallback();
        self.points[X1].copy_from(keys, cost);
        self.points[BEST].copy_from(keys, cost);
        match self.descend(search, pool, rng) {
            Ok(()) | Err(Halt::Budget) => {}
            Err(Halt::Stop(stop)) => return Err(stop),
        }
        let improved = self.points[BEST].cost < origin_cost;
        let cost_after = if improved {
            keys.copy_from_slice(&self.points[BEST].keys);
            self.points[BEST].cost
        } else {
            origin_cost
        };
        self.last_call = Some(NmCallStats {
            cost_before: origin_cost,
            cost_after,
            evaluations: search.evaluations().saturating_sub(evals_before),
            improved,
            selection: self.last_selection,
        });
        Ok(cost_after)
    }

    /// Samples or draws the two non-best simplex vertices and copies improving elites to BEST.
    fn seed_simplex(
        &mut self,
        search: &mut Search<'_>,
        pool: &Pool,
        rng: &mut Rng,
    ) -> Result<(), Halt> {
        let (head, tail) = self.points.split_at_mut(X3);
        let (first, rest) = head.split_at_mut(X2);
        let (second, third) = (&mut rest[0], &mut tail[0]);
        let query = nm_pairs::PairQuery {
            x_keys: &first[X1].keys,
            x_cost: first[X1].cost,
            policy: self.policy,
            selector: search.nm_pair_selector(),
        };
        let (sampled, trace) =
            nm_pairs::select_pair(pool, query, rng, &mut second.keys, &mut third.keys);
        self.last_selection = trace;
        match sampled {
            Some((second_cost, third_cost)) => {
                second.cost = second_cost;
                third.cost = third_cost;
            }
            None => self.draw_random_pair(search, rng)?,
        }
        if self.policy == PoolPolicy::Elite {
            self.consider(X2);
            self.consider(X3);
        }
        Ok(())
    }

    /// Fills the two non-best simplex vertices with random keys and evaluates them.
    fn draw_random_pair(&mut self, search: &mut Search<'_>, rng: &mut Rng) -> Result<(), Halt> {
        let n = self.points[X1].keys.len();
        for slot in [X2, X3] {
            self.points[slot].keys.resize(n, 0.0);
            random_keys(&mut self.points[slot].keys, rng);
        }
        self.evaluate_slots(&[X2, X3], search)
    }

    /// Seeds the simplex and runs reflection steps until enough consecutive ones bring no
    /// improvement.
    fn descend(&mut self, search: &mut Search<'_>, pool: &Pool, rng: &mut Rng) -> Result<(), Halt> {
        let n = self.points[X1].keys.len();
        let max_iter = ((n as f64 * (-2.0_f64).exp()) as usize).max(1);
        self.seed_simplex(search, pool, rng)?;
        self.batched = search.batch_size() > 1;
        self.improved = false;
        self.refresh_centroid(search, rng)?;
        let mut iterations = 1;
        while iterations <= max_iter {
            self.step(search, rng)?;
            self.refresh_centroid(search, rng)?;
            iterations = if std::mem::take(&mut self.improved) {
                0
            } else {
                iterations + 1
            };
        }
        Ok(())
    }

    /// Ranks the simplex, then builds and scores the centroid of its two best vertices.
    fn refresh_centroid(&mut self, search: &mut Search<'_>, rng: &mut Rng) -> Result<(), Halt> {
        self.sort_simplex();
        self.make(CENTROID, rng);
        self.evaluate(X0, search).map(drop)
    }
}

#[cfg(test)]
#[path = "operators/tests.rs"]
mod tests;
