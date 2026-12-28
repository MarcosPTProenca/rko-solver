//! Adaptive Tabu Search (TS) in random-key space.
//!
//! Objective:
//! - Explore random-key space with a tabu-guided trajectory that samples a bounded neighborhood
//!   of five random-key move families, adapts move selection weights by segment performance,
//!   intensifies new global incumbents with RVND on a copy, and diversifies on stagnation.
//!
//! Technical approach:
//! - Each iteration samples `max(1, ceil(neighborhood_size * n))` neighbors from the current
//!   solution using `ts_moves` (swap, sorted-midpoint insert, sorted-order block reversal,
//!   reassign, mirror) and `MoveWeights`.
//! - Changed keys remain tabu for `min(tabu_tenure, max(1, floor(0.25 * n)))` iterations. A tabu
//!   neighbor overrides its tabu status if it strictly improves the global best (aspiration). If
//!   every sampled neighbor is tabu and none meets aspiration, the best tabu neighbor is applied.
//! - When the current solution strictly improves the global best, RVND runs on a copy of the
//!   incumbent so the tabu trajectory continues undisturbed, and the best is published to the
//!   elite pool. Optional gated Nelder-Mead exchange cooperates with the pool when enabled.
//! - After `max_no_improvement` consecutive non-improving iterations, the current solution is
//!   shaken in `[beta_min, beta_max]` and the tabu memory is cleared.
//! - Supports both fixed offline parameters and online Q-learning adaptation over
//!   `[max_no_improvement, tabu_tenure, neighborhood_size, beta_min, beta_max]`.
//! - Reference: RKO 3.0 `Program/src/mh/TS.h` (MIT License, Chaves and Resende).
//!
//! Flow (pseudocode):
//! 1. Generate and evaluate one random initial solution; set it as current and global best.
//! 2. Loop until `Search::eval` stops:
//!    a. Advance iteration, adopt Q-learning parameters if adaptive, sort current key indices.
//!    b. Sample `ceil(neighborhood_size * n)` neighbors, checking tabu status and aspiration.
//!    c. Apply the best admissible neighbor (or best tabu fallback) and mark changed keys tabu.
//!    d. On global-best improvement, refine a copy with RVND and publish to the pool.
//!    e. Record move score; every 20 iterations update move weights and reset segment counters.
//!    f. Run gated Nelder-Mead exchange when enabled.
//!    g. On `max_no_improvement` stagnant iterations, shake current solution and clear tabu memory.
//!    h. Reward the Q-learning epoch when adaptive.
//!
//! Important criteria:
//! - Valid parameters: `max_no_improvement >= 1` integer, `tabu_tenure >= 0` integer,
//!   `neighborhood_size > 0` finite, `0 <= beta_min <= beta_max <= 1`.
//! - Hot loops perform zero per-evaluation heap allocations; all scratch buffers are owned by
//!   `TsState`.
//! - Every candidate evaluation passes through `Search::eval`; the module never reads the clock.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[max_no_improvement, tabu_tenure, neighborhood_size, beta_min,
//!   beta_max]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section adaptive-tabu-search-ts`.

pub use super::ts_moves::{
    BLOCK_MAX_FRAC, MAX_TENURE_FRAC, MIN_WEIGHT, MoveKind, MoveWeights, NUM_MOVES, REACTION,
    SCORE_APPLIED, SCORE_BEST, SCORE_BETTER, SEGMENT, STEP, TabuMemory, apply_move, reflect_key,
    sort_key_order,
};
use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::search::Stop;

/// Tests whether `value` is a finite integer of at least `minimum`.
#[inline]
fn whole_at_least(value: f64, minimum: f64) -> bool {
    value.is_finite() && value >= minimum && value.fract() == 0.0
}

/// Tests whether `beta_min` and `beta_max` form a valid ordered interval in `[0, 1]`.
#[inline]
fn ordered_unit_interval(beta_min: f64, beta_max: f64) -> bool {
    (0.0..=1.0).contains(&beta_min) && (0.0..=1.0).contains(&beta_max) && beta_min <= beta_max
}

/// Checks one TS parameter vector `[max_no_improvement, tabu_tenure, neighborhood_size, beta_min,
/// beta_max]` against its domain.
///
/// # Arguments
///
/// * `values` - Offline or online values in axis order.
///
/// # Returns
///
/// `true` when all five values are finite and satisfy their integer, positivity and interval rules.
#[must_use]
pub fn values_ok(values: &[f64]) -> bool {
    match values {
        [max_no_improv, tenure, nu, beta_min, beta_max] => {
            whole_at_least(*max_no_improv, 1.0)
                && whole_at_least(*tenure, 0.0)
                && nu.is_finite()
                && *nu > 0.0
                && ordered_unit_interval(*beta_min, *beta_max)
        }
        _ => false,
    }
}

/// Returns the effective tabu tenure capped at `max(1, floor(0.25 * n))`.
///
/// # Arguments
///
/// * `tabu_tenure` - Requested tenure in iterations (zero disables blocking).
/// * `dimension` - Number of random keys `n`.
///
/// # Returns
///
/// Effective tenure in iterations.
#[inline]
#[must_use]
pub fn effective_tenure(tabu_tenure: usize, dimension: usize) -> usize {
    let cap = ((MAX_TENURE_FRAC * dimension as f64) as usize).max(1);
    tabu_tenure.min(cap)
}

/// Returns the sampled neighborhood size `max(1, ceil(neighborhood_size * n))`.
///
/// # Arguments
///
/// * `neighborhood_size` - Positive multiplier `nu`.
/// * `dimension` - Number of random keys `n`.
///
/// # Returns
///
/// Number of neighbors sampled per iteration, at least one.
#[inline]
#[must_use]
pub fn neighborhood_count(neighborhood_size: f64, dimension: usize) -> usize {
    ((neighborhood_size * dimension as f64).ceil() as usize).max(1)
}

/// Borrowed description of one evaluated neighbor submitted to `NeighborhoodSelection`.
#[derive(Clone, Copy, Debug)]
pub struct NeighborProposal<'a> {
    /// Random-key vector of the neighbor.
    pub keys: &'a [f64],
    /// Objective value of the neighbor.
    pub cost: f64,
    /// Key indices modified by the move.
    pub changed: &'a [usize],
    /// Move family that produced the neighbor.
    pub kind: MoveKind,
}

/// Reusable slot holding one best neighbor candidate and its move metadata.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Random-key vector of the candidate.
    pub keys: Vec<f64>,
    /// Objective value of the candidate.
    pub cost: f64,
    /// Indices changed by the move that produced this candidate.
    pub changed: Vec<usize>,
    /// Move family that produced this candidate, or `None` when empty.
    pub kind: Option<MoveKind>,
}

impl Candidate {
    /// Allocates an empty candidate slot for `dimension` keys.
    #[must_use]
    pub fn new(dimension: usize) -> Self {
        Self {
            keys: vec![0.0; dimension],
            cost: f64::INFINITY,
            changed: Vec::with_capacity(dimension),
            kind: None,
        }
    }

    /// Resets the slot without freeing its buffers.
    pub fn reset(&mut self) {
        self.cost = f64::INFINITY;
        self.changed.clear();
        self.kind = None;
    }

    /// Replaces the stored candidate when `proposal.cost` is strictly lower than `self.cost`.
    fn update(&mut self, proposal: NeighborProposal<'_>) {
        if proposal.cost < self.cost {
            self.keys.copy_from_slice(proposal.keys);
            self.cost = proposal.cost;
            self.changed.clear();
            self.changed.extend_from_slice(proposal.changed);
            self.kind = Some(proposal.kind);
        }
    }
}

/// Tracks the best admissible and best tabu neighbors of one TS iteration.
#[derive(Clone, Debug)]
pub struct NeighborhoodSelection {
    admissible: Candidate,
    tabu: Candidate,
}

impl NeighborhoodSelection {
    /// Allocates reusable admissible and tabu candidate slots for `dimension` keys.
    #[must_use]
    pub fn new(dimension: usize) -> Self {
        Self {
            admissible: Candidate::new(dimension),
            tabu: Candidate::new(dimension),
        }
    }

    /// Clears both slots before sampling a new neighborhood.
    pub fn reset(&mut self) {
        self.admissible.reset();
        self.tabu.reset();
    }

    /// Records one evaluated neighbor, applying aspiration when `proposal.cost < best_cost`.
    ///
    /// # Arguments
    ///
    /// * `proposal` - Evaluated neighbor keys, cost, changed indices and move family.
    /// * `is_tabu` - Whether any changed key was tabu before aspiration.
    /// * `best_cost` - Current global incumbent cost for aspiration checks.
    pub fn consider(&mut self, proposal: NeighborProposal<'_>, is_tabu: bool, best_cost: f64) {
        let forbidden = is_tabu && proposal.cost >= best_cost;
        let slot = if forbidden {
            &mut self.tabu
        } else {
            &mut self.admissible
        };
        slot.update(proposal);
    }

    /// Returns the best admissible neighbor, or the best tabu neighbor when all were forbidden.
    #[must_use]
    pub fn best(&self) -> Option<&Candidate> {
        if self.admissible.kind.is_some() {
            Some(&self.admissible)
        } else if self.tabu.kind.is_some() {
            Some(&self.tabu)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct Parameters {
    max_no_improvement: usize,
    tabu_tenure: usize,
    neighborhood_size: f64,
    beta_min: f64,
    beta_max: f64,
}

impl Parameters {
    fn from(values: &[f64]) -> Self {
        Self {
            max_no_improvement: (values[0] as usize).max(1),
            tabu_tenure: values[1] as usize,
            neighborhood_size: values[2],
            beta_min: values[3],
            beta_max: values[4],
        }
    }
}

/// Reusable state of a single Tabu Search run, keeping hot loops allocation-free.
struct TsState {
    current: Vec<f64>,
    current_cost: f64,
    best: Vec<f64>,
    best_cost: f64,
    order: Vec<usize>,
    neighbor: Vec<f64>,
    changed: Vec<usize>,
    refined: Vec<f64>,
    shaken: Vec<f64>,
    selection: NeighborhoodSelection,
    tabu: TabuMemory,
    weights: MoveWeights,
    local: LocalSearch,
    iteration: u64,
    no_improvement: usize,
}

impl TsState {
    /// Initializes random keys, evaluates the starting solution and allocates all scratch buffers.
    fn new(context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        let n = context.search.dimension();
        let mut current = vec![0.0; n];
        random_keys(&mut current, context.rng);
        let current_cost = context.search.eval(&current)?;
        let best = current.clone();
        context.publish(current_cost, &best);
        Ok(Self {
            current,
            current_cost,
            best,
            best_cost: current_cost,
            order: Vec::with_capacity(n),
            neighbor: vec![0.0; n],
            changed: Vec::with_capacity(n),
            refined: vec![0.0; n],
            shaken: vec![0.0; n],
            selection: NeighborhoodSelection::new(n),
            tabu: TabuMemory::new(n),
            weights: MoveWeights::new(),
            local: LocalSearch::new(),
            iteration: 0,
            no_improvement: 0,
        })
    }

    /// Samples `num_neighbors` moves from `self.current` into `self.selection`.
    fn sample_neighborhood(
        &mut self,
        num_neighbors: usize,
        context: &mut Context<'_, '_>,
    ) -> Result<(), Stop> {
        sort_key_order(&self.current, &mut self.order);
        self.selection.reset();
        for _ in 0..num_neighbors {
            let kind = self.weights.select(context.rng);
            self.neighbor.copy_from_slice(&self.current);
            apply_move(
                kind,
                &mut self.neighbor,
                &self.order,
                context.rng,
                &mut self.changed,
            );
            let is_tabu = self.tabu.is_tabu(&self.changed, self.iteration);
            let cost = context.search.eval(&self.neighbor)?;
            let proposal = NeighborProposal {
                keys: &self.neighbor,
                cost,
                changed: &self.changed,
                kind,
            };
            self.selection.consider(proposal, is_tabu, self.best_cost);
        }
        Ok(())
    }

    /// Applies the chosen neighbor, updates tabu memory, refines a new global best and scores the move.
    fn apply_selected(
        &mut self,
        tenure: usize,
        num_neighbors: usize,
        context: &mut Context<'_, '_>,
    ) -> Result<bool, Stop> {
        let Some(chosen) = self.selection.best() else {
            self.weights.finish_iteration(num_neighbors);
            return Ok(false);
        };
        let kind = chosen.kind.unwrap_or(MoveKind::Swap);
        let mut score = if chosen.cost < self.current_cost {
            SCORE_BETTER
        } else {
            SCORE_APPLIED
        };
        self.current.copy_from_slice(&chosen.keys);
        self.current_cost = chosen.cost;
        self.tabu.forbid(&chosen.changed, self.iteration, tenure);
        let improved = if self.current_cost < self.best_cost {
            score = SCORE_BEST;
            self.adopt_and_refine_best(context)?;
            true
        } else {
            false
        };
        self.weights.record_score(kind, score);
        self.weights.finish_iteration(num_neighbors);
        Ok(improved)
    }

    /// Saves `self.current` as the new incumbent, refines a copy with RVND and publishes the best.
    fn adopt_and_refine_best(&mut self, context: &mut Context<'_, '_>) -> Result<(), Stop> {
        self.best_cost = self.current_cost;
        self.best.copy_from_slice(&self.current);
        self.refined.copy_from_slice(&self.best);
        let refined_cost = self.local.rvnd(
            &mut self.refined,
            self.best_cost,
            context.strategy,
            context.search,
            context.pool,
            context.rng,
        )?;
        if refined_cost < self.best_cost {
            self.best_cost = refined_cost;
            self.best.copy_from_slice(&self.refined);
        }
        context.publish(self.best_cost, &self.best);
        Ok(())
    }

    /// Runs gated Nelder-Mead exchange when enabled and updates the incumbent on improvement.
    fn maybe_exchange(
        &mut self,
        improved: bool,
        context: &mut Context<'_, '_>,
    ) -> Result<bool, Stop> {
        if context.exchange_incumbent(
            self.local.nelder_mead_mut(),
            &mut self.current,
            (&mut self.current_cost, &mut self.best_cost),
            improved,
        )? {
            self.best.copy_from_slice(&self.current);
            return Ok(true);
        }
        Ok(improved)
    }

    /// Shakes the current solution and clears tabu memory after `max_no_improvement` stagnant steps.
    fn maybe_diversify(
        &mut self,
        improved: bool,
        params: Parameters,
        context: &mut Context<'_, '_>,
    ) -> Result<(), Stop> {
        if improved {
            self.no_improvement = 0;
            return Ok(());
        }
        self.no_improvement += 1;
        if self.no_improvement < params.max_no_improvement {
            return Ok(());
        }
        context.shake_from(
            &self.current,
            &mut self.shaken,
            (params.beta_min, params.beta_max),
        );
        self.current.copy_from_slice(&self.shaken);
        self.current_cost = context.search.eval(&self.current)?;
        if self.current_cost < self.best_cost {
            self.best_cost = self.current_cost;
            self.best.copy_from_slice(&self.current);
            context.publish(self.best_cost, &self.best);
        }
        self.tabu.clear();
        self.no_improvement = 0;
        Ok(())
    }
}

/// Runs adaptive Tabu Search until the search budget ends.
///
/// # Arguments
///
/// * `spec` - Validated specification with axes `[max_no_improvement, tabu_tenure,
///   neighborhood_size, beta_min, beta_max]`.
/// * `context` - Budgeted search, shared pool, private random stream and runtime options.
///
/// # Errors
///
/// Returns `Stop` when the evaluation budget, deadline or cancellation halts the run.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut adapter = Adapter::new(spec, context)?;
    let mut state = TsState::new(context)?;
    loop {
        state.iteration += 1;
        adapter.begin(context);
        let params = Parameters::from(adapter.params());
        let previous_best = state.best_cost;
        let tenure = effective_tenure(params.tabu_tenure, n);
        let num_neighbors = neighborhood_count(params.neighborhood_size, n);
        state.sample_neighborhood(num_neighbors, context)?;
        let improved = state.apply_selected(tenure, num_neighbors, context)?;
        let improved = state.maybe_exchange(improved, context)?;
        state.maybe_diversify(improved, params, context)?;
        adapter.finish_epoch(previous_best, state.best_cost, state.current_cost);
    }
}
