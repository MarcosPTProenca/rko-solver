//! Adaptive Large Neighborhood Search (ALNS) in random-key space.
//!
//! Objective:
//! - Iteratively destroy and repair subsets of random keys using adaptive roulette-wheel
//!   operator selection (four destroy and three repair families), selective RVND intensification,
//!   relative-temperature simulated-annealing acceptance, and non-improving cycle diversification.
//!
//! Technical approach:
//! - Delegates destroy (`Random`, `Related`, `Segment`, `Pool`), repair (`Greedy`, `Random`,
//!   `Pool`), scratch buffers (`AlnsScratch`), and roulette weights (`OperatorWeights`) to
//!   `alns_ops`.
//! - Selective RVND runs when the repaired candidate changed and either improves `current` or
//!   lies within one EMA move scale `scale` of `best`.
//! - Relative-temperature acceptance tracks an EMA (`SCALE_MEMORY = 0.9`) of `|delta_ofv|` and
//!   accepts worsening moves with probability `exp(-delta_ofv / (T * scale))`, cooling by
//!   `alpha_lns` down to `T_MIN = 0.01`, then reannealing at `0.3 * t0` (or `1.0` if `<= T_MIN`).
//! - Completed non-improving cycles restart from a sampled elite pool solution or, when empty,
//!   from `best` with `ceil(0.3 * n)` random keys reset and re-evaluated.
//! - Optional Q-learning adapts `[beta_min, beta_max, t0, alpha_lns]` per completed cycle, and
//!   optional gated Nelder-Mead exchange cooperates with the shared pool when enabled.
//! - Reference: RKO 3.0 `Program/src/mh/ALNS.h` (MIT License, Chaves and Resende) and Ropke and
//!   Pisinger (2006).
//!
//! Flow (pseudocode):
//! 1. Generate and evaluate one random initial solution; set `current` and `best` to it.
//! 2. Per annealing cycle:
//!    a. Adopt `[beta_min, beta_max, t0, alpha_lns]` from fixed config or Q-learning.
//!    b. Set `T = t0` on the first cycle or `0.3 * t0` on reannealing (floored to `1.0` if `<= T_MIN`).
//!    c. While `T > T_MIN`: pick destroy/repair by roulette, destroy `k` keys, repair, run
//!    selective RVND, apply relative-temperature acceptance, record scores, update weights
//!    every 50 iterations, run gated NM exchange when enabled, and cool `T *= alpha_lns`.
//!    d. Reward Q-learning on completed cycle; if non-improving, diversify from pool or shake `best`.
//!
//! Important criteria:
//! - Valid parameters: `0 <= beta_min <= beta_max <= 1`, `t0 > 0`, `0 < alpha_lns < 1`, finite.
//! - Hot loops perform zero per-evaluation heap allocations; all scratch buffers live in
//!   `AlnsState`. Every candidate passes through `Search::eval`; the module never reads the clock.
//! - Opt-in experimental algorithm (`Algorithm::Alns`); preserves existing `Algorithm::Lns` and
//!   is absent from default portfolios.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[beta_min, beta_max, t0, alpha_lns]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.

pub use super::alns_ops::{
    AlnsScratch, DestroyOp, MIN_WEIGHT, NUM_DESTROY, NUM_REPAIR, OperatorWeights, REACTION,
    REPAIR_SAMPLE, RepairOp, SCORE_ACCEPTED, SCORE_BEST, SCORE_BETTER, SEGMENT, destroy, repair,
};
use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::operators::random_keys;
use crate::search::Stop;

/// Minimum temperature ending an annealing cycle (`ALNS_T_MIN`).
pub const T_MIN: f64 = 0.01;

/// Past-weight memory for the EMA of `|delta_ofv|` (`ALNS_SCALE_MEMORY`).
pub const SCALE_MEMORY: f64 = 0.9;

/// Fraction of keys reset on non-improving cycle fallback restart (`ALNS_RESTART_SHAKE`).
pub const RESTART_SHAKE: f64 = 0.3;

/// Checks one ALNS parameter vector `[beta_min, beta_max, t0, alpha_lns]` against its domain.
///
/// # Arguments
///
/// * `values` - Offline or online parameter slice in axis order.
///
/// # Returns
///
/// `true` when `0 <= beta_min <= beta_max <= 1`, `t0 > 0`, and `0 < alpha_lns < 1`.
#[must_use]
pub fn values_ok(values: &[f64]) -> bool {
    values.len() == 4
        && values.iter().all(|value| value.is_finite())
        && super::lns::values_ok(values)
}

/// Active cycle parameters unpacked from offline or Q-learning state values.
#[derive(Clone, Copy, Debug)]
struct Parameters {
    beta_min: f64,
    beta_max: f64,
    t0: f64,
    alpha_lns: f64,
}

impl From<&[f64]> for Parameters {
    fn from(values: &[f64]) -> Self {
        Self {
            beta_min: values[0].min(values[1]),
            beta_max: values[0].max(values[1]),
            t0: values[2],
            alpha_lns: values[3],
        }
    }
}

/// Mutable search state and reusable buffers for one ALNS run.
struct AlnsState {
    current: Vec<f64>,
    current_cost: f64,
    best: Vec<f64>,
    best_cost: f64,
    candidate: Vec<f64>,
    scratch: AlnsScratch,
    local: LocalSearch,
    destroy_weights: OperatorWeights<NUM_DESTROY>,
    repair_weights: OperatorWeights<NUM_REPAIR>,
    iter_segment: usize,
    scale: f64,
    reannealing: bool,
}

impl AlnsState {
    /// Initializes ALNS from a random evaluated solution.
    fn new(context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        let dim = context.search.dimension();
        let mut keys = vec![0.0; dim];
        random_keys(&mut keys, context.rng);
        let cost = context.search.eval(&keys)?;
        context.publish(cost, &keys);
        Ok(Self {
            best: keys.clone(),
            current: keys,
            current_cost: cost,
            best_cost: cost,
            candidate: vec![0.0; dim],
            scratch: AlnsScratch::new(dim),
            local: LocalSearch::new(),
            destroy_weights: OperatorWeights::new(),
            repair_weights: OperatorWeights::new(),
            iter_segment: 0,
            scale: 0.0,
            reannealing: false,
        })
    }

    /// Runs one complete cooling cycle and returns whether `best_cost` improved.
    fn run_cycle(
        &mut self,
        params: Parameters,
        context: &mut Context<'_, '_>,
    ) -> Result<bool, Stop> {
        let start_temp = if self.reannealing {
            params.t0 * 0.3
        } else {
            params.t0
        };
        let mut temperature = if start_temp <= T_MIN { 1.0 } else { start_temp };
        let mut improved = false;
        while temperature > T_MIN {
            improved |= self.step(params, temperature, context)?;
            temperature *= params.alpha_lns;
        }
        Ok(improved)
    }

    /// Executes one destroy-repair-intensify-accept iteration at temperature `temperature`.
    fn step(
        &mut self,
        params: Parameters,
        temperature: f64,
        context: &mut Context<'_, '_>,
    ) -> Result<bool, Stop> {
        let n = context.search.dimension();
        let low = ((params.beta_min * n as f64).ceil() as usize).clamp(1, n);
        let high = ((params.beta_max * n as f64).ceil() as usize).clamp(1, n);
        let k = context.rng.range_inclusive(low.min(high), high.max(low));

        let op_d_idx = self.destroy_weights.select(context.rng);
        let op_r_idx = self.repair_weights.select(context.rng);
        let op_d = DestroyOp::from_index(op_d_idx);
        let op_r = RepairOp::from_index(op_r_idx);

        self.candidate.copy_from_slice(&self.current);
        destroy(
            &mut self.scratch,
            op_d,
            &self.candidate,
            k,
            context.pool,
            context.rng,
        );
        let cand_cost = repair(
            &mut self.scratch,
            op_r,
            &mut self.candidate,
            self.current_cost,
            (context.pool, context.search, context.rng),
        )?;
        let cand_cost = self.maybe_rvnd(op_r, cand_cost, context)?;

        let (improved, score) = self.accept(cand_cost, temperature, context);
        self.record_segment(op_d_idx, op_r_idx, score);
        self.exchange_with_pool(context, improved)
    }

    /// Runs gated Nelder-Mead pool exchange and synchronizes `best` when it improves.
    fn exchange_with_pool(
        &mut self,
        context: &mut Context<'_, '_>,
        improved: bool,
    ) -> Result<bool, Stop> {
        let exchanged = context.exchange_incumbent(
            self.local.nelder_mead_mut(),
            &mut self.current,
            (&mut self.current_cost, &mut self.best_cost),
            improved,
        )?;
        if exchanged {
            self.best.copy_from_slice(&self.current);
        }
        Ok(improved || exchanged)
    }

    /// Runs selective RVND on promising repaired solutions that changed from `current`.
    fn maybe_rvnd(
        &mut self,
        op_r: RepairOp,
        cand_cost: f64,
        context: &mut Context<'_, '_>,
    ) -> Result<f64, Stop> {
        let repaired_changed = (op_r != RepairOp::Greedy) || (cand_cost < self.current_cost);
        let near_best = self.scale > 0.0 && (cand_cost - self.best_cost) <= self.scale;
        if repaired_changed && (cand_cost < self.current_cost || near_best) {
            self.local.rvnd(
                &mut self.candidate,
                cand_cost,
                context.strategy,
                context.search,
                context.pool,
                context.rng,
            )
        } else {
            Ok(cand_cost)
        }
    }

    /// Records operator scores and updates adaptive weights at every `SEGMENT` boundary.
    fn record_segment(&mut self, op_d_idx: usize, op_r_idx: usize, score: f64) {
        self.destroy_weights.record(op_d_idx, score);
        self.repair_weights.record(op_r_idx, score);
        self.iter_segment += 1;
        if self.iter_segment >= SEGMENT {
            self.destroy_weights.update_segment();
            self.repair_weights.update_segment();
            self.iter_segment = 0;
        }
    }

    /// Updates the EMA scale of non-zero objective deltas.
    fn update_scale(&mut self, delta_ofv: f64) {
        if delta_ofv != 0.0 && delta_ofv.is_finite() {
            let abs_delta = delta_ofv.abs();
            self.scale = if self.scale == 0.0 {
                abs_delta
            } else {
                SCALE_MEMORY * self.scale + (1.0 - SCALE_MEMORY) * abs_delta
            };
        }
    }

    /// Adopts `candidate` as `current` and publishes if it improves `best`.
    fn adopt_candidate(&mut self, cand_cost: f64, context: &Context<'_, '_>) -> bool {
        self.current.copy_from_slice(&self.candidate);
        self.current_cost = cand_cost;
        self.promote_current(context)
    }

    /// Promotes `current` to `best` and publishes to the pool when strictly cheaper.
    fn promote_current(&mut self, context: &Context<'_, '_>) -> bool {
        if self.current_cost < self.best_cost {
            self.best_cost = self.current_cost;
            self.best.copy_from_slice(&self.current);
            context.publish(self.best_cost, &self.best);
            true
        } else {
            false
        }
    }

    /// Applies relative-temperature simulated-annealing acceptance and returns `(improved, score)`.
    fn accept(
        &mut self,
        cand_cost: f64,
        temperature: f64,
        context: &mut Context<'_, '_>,
    ) -> (bool, f64) {
        let delta_ofv = cand_cost - self.current_cost;
        self.update_scale(delta_ofv);
        if delta_ofv < 0.0 {
            let is_best = self.adopt_candidate(cand_cost, context);
            return (is_best, if is_best { SCORE_BEST } else { SCORE_BETTER });
        }
        if delta_ofv == 0.0 {
            self.adopt_candidate(cand_cost, context);
            return (false, 0.0);
        }
        let metropolis = self.scale > 0.0
            && temperature > 0.0
            && context.rng.f64() < (-delta_ofv / (temperature * self.scale)).exp();
        if metropolis {
            self.adopt_candidate(cand_cost, context);
            return (false, SCORE_ACCEPTED);
        }
        (false, 0.0)
    }

    /// Diversifies after a non-improving completed annealing cycle using the pool or shaken `best`.
    fn diversify(&mut self, context: &mut Context<'_, '_>) -> Result<(), Stop> {
        if let Some(elite_cost) = context
            .pool
            .sample_one(context.rng, &mut self.scratch.elite)
        {
            self.current.copy_from_slice(&self.scratch.elite);
            self.current_cost = elite_cost;
            if elite_cost < self.best_cost {
                self.best_cost = elite_cost;
                self.best.copy_from_slice(&self.scratch.elite);
            }
            return Ok(());
        }
        let n = context.search.dimension();
        self.current.copy_from_slice(&self.best);
        let num_shake = ((RESTART_SHAKE * n as f64).ceil() as usize).clamp(1, n);
        self.scratch.idx.clear();
        self.scratch.idx.extend(0..n);
        context.rng.shuffle(&mut self.scratch.idx);
        for &pos in &self.scratch.idx[..num_shake] {
            self.current[pos] = context.rng.f64();
        }
        self.current_cost = context.search.eval(&self.current)?;
        self.promote_current(context);
        Ok(())
    }
}

/// Runs Adaptive Large Neighborhood Search until the search budget ends.
///
/// # Arguments
///
/// * `spec` - Validated specification with axes `[beta_min, beta_max, t0, alpha_lns]`.
/// * `context` - Budgeted search, shared pool, private random stream and runtime options.
///
/// # Errors
///
/// Returns `Stop` when the evaluation budget, deadline or cancellation halts the run.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let mut adapter = Adapter::new(spec, context)?;
    let mut state = AlnsState::new(context)?;
    loop {
        adapter.begin(context);
        let params = Parameters::from(adapter.params());
        let previous_best = state.best_cost;
        let cycle_improved = state.run_cycle(params, context)?;
        adapter.finish_epoch(previous_best, state.best_cost, state.current_cost);
        if !cycle_improved {
            state.diversify(context)?;
        }
        state.reannealing = true;
    }
}
