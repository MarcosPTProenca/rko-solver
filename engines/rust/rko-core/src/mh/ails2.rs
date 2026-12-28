//! Adaptive Iterated Local Search II (AILS-II) in random-key space.
//!
//! Objective:
//! - Explore random-key space with three perturbation operators whose per-operator intensities
//!   adapt toward a target structural distance, paired with an adaptive local-optimum threshold
//!   acceptance rule and five-window stagnation diversification from the shared elite pool.
//!
//! Technical approach:
//! - Maintains a global incumbent `best` and an accepted trajectory `reference` solution.
//! - Each iteration picks one of three perturbation operators uniformly at random:
//!   - `Block`: contiguous block in sorted key order (reassigned to fresh keys, reversed, or
//!     shuffled in place).
//!   - `Scatter`: `k` distinct random keys reassigned uniformly in `[0, 1)`.
//!   - `Swaps`: `k` random pairwise key swaps.
//! - After evaluating the perturbed keys and refining them with shared `LocalSearch::rvnd`, the
//!   normalized broken-adjacency distance between the sorted key permutations of `reference` and
//!   the refined candidate steers that operator's intensity `omega_h` in `[0.01, 0.50]` every
//!   `gamma` uses toward `d_beta`. Note that broken-adjacency distance is a heuristic intended
//!   for order-based phenotypes.
//! - Candidate `s''` replaces `reference` when
//!   `f(s'') <= f(best) + eta * max(0, f_bar - f(best)) + 1e-9`, where `f_bar` is an exponential
//!   moving average (`0.5 * f_bar + 0.5 * win_avg`) of recent local optima.
//! - After five consecutive completed windows without a global-best improvement, `reference`
//!   restarts from a sampled elite pool entry (updating `best` if strictly better), or falls back
//!   to `best` when the pool is empty.
//! - Optional Q-learning adapts `(d_beta, eta, gamma)` per completed window, and optional
//!   interval-gated Nelder-Mead exchange cooperates with the shared elite pool when enabled.
//! - Reference: RKO 3.0 `Program/src/mh/AILS2.h` (MIT License, Chaves and Resende), inspired by
//!   Maximo, Cordeau and Nascimento (EJOR, 2024).
//!
//! Flow (pseudocode):
//! 1. Build an initial random-key local optimum via RVND; set `best` and `reference` to it.
//! 2. Per window of `gamma` iterations:
//!    a. Adopt `(d_beta, eta, gamma)` from fixed parameters or the Q-learning adapter.
//!    b. For `0..gamma`: pick operator `op`, perturb `reference`, evaluate, refine with RVND,
//!    update `omega[op]` on every `gamma`-th use, update `best` and pool on strict improvement,
//!    apply threshold acceptance to `reference`, and run gated NM exchange when enabled.
//!    c. Update `f_bar` from the window mean, reward Q-learning, and diversify on 5 stagnant windows.
//!
//! Important criteria:
//! - Valid parameters: `0 < d_beta < 1`, `eta >= 0`, `gamma >= 3` integer-valued, all finite.
//! - Hot loops perform zero per-evaluation heap allocations; all scratch buffers live in
//!   `Ails2State`. Every candidate passes through `Search::eval`; the module never reads the clock.
//! - Opt-in experimental algorithm (`Algorithm::Ails2`); absent from default portfolios.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[d_beta, eta, gamma]` (offline or online) and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.

use super::ils::initial_solution;
use super::{Adapter, Context, Spec};
use crate::local_search::LocalSearch;
use crate::rng::Rng;
use crate::search::Stop;

/// Number of perturbation operators (`AILS_NUM_PERT`).
pub const NUM_PERTURBATIONS: usize = 3;

/// Minimum per-operator perturbation intensity (`AILS_OMEGA_MIN`).
pub const OMEGA_MIN: f64 = 0.01;

/// Maximum per-operator perturbation intensity (`AILS_OMEGA_MAX`).
pub const OMEGA_MAX: f64 = 0.50;

/// Consecutive non-improving completed windows before restarting from the elite pool.
pub const RESTART_WINDOWS: u64 = 5;

/// Initial perturbation intensities `[block, scatter, swaps]` matching `AILS2.h`.
pub const INITIAL_OMEGA: [f64; NUM_PERTURBATIONS] = [0.10, 0.08, 0.10];

/// Numerical tolerance added to the acceptance threshold (`1e-9` in `AILS2.h`).
pub const ACCEPT_EPS: f64 = 1e-9;

/// Lower floor on mean observed distance when computing the adaptation ratio.
const MEAN_DIST_FLOOR: f64 = 0.01;

/// Lower clamp on the per-window intensity scaling factor.
const RATIO_MIN: f64 = 0.67;

/// Upper clamp on the per-window intensity scaling factor.
const RATIO_MAX: f64 = 1.50;

/// Checks one AILS-II parameter vector `[d_beta, eta, gamma]` against its domain.
///
/// # Arguments
///
/// * `values` - Offline or online parameter slice in axis order.
///
/// # Returns
///
/// `true` when `d_beta` lies in `(0, 1)`, `eta >= 0`, and `gamma` is an integer of at least `3`.
#[must_use]
pub fn values_ok(values: &[f64]) -> bool {
    match values {
        [d_beta, eta, gamma] => {
            d_beta.is_finite()
                && *d_beta > 0.0
                && *d_beta < 1.0
                && eta.is_finite()
                && *eta >= 0.0
                && gamma.is_finite()
                && *gamma >= 3.0
                && gamma.fract() == 0.0
        }
        _ => false,
    }
}

/// Perturbation operators of AILS-II in random-key space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Perturbation {
    /// Contiguous block in sorted key order (reassign, reverse, or shuffle).
    Block = 0,
    /// Random scatter of `k` distinct keys reassigned uniformly in `[0, 1)`.
    Scatter = 1,
    /// `k` random pairwise swaps between distinct key positions.
    Swaps = 2,
}

impl Perturbation {
    /// Converts a zero-based index into a perturbation operator.
    #[must_use]
    pub fn from_index(index: usize) -> Self {
        match index {
            0 => Self::Block,
            1 => Self::Scatter,
            _ => Self::Swaps,
        }
    }

    /// Returns the zero-based index of this operator in `0..NUM_PERTURBATIONS`.
    #[inline]
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Computes the normalized broken-adjacency distance in `[0, 1]` between two random-key vectors.
///
/// Sorts key indices of `first` and `second` deterministically (breaking key ties by index) and
/// returns the fraction of adjacent pairs in `first`'s sorted order that are no longer adjacent
/// in `second`'s sorted order. Returns `0.0` when `n < 2`.
///
/// # Arguments
///
/// * `first` - First random-key vector of length `n`.
/// * `second` - Second random-key vector of length `n`.
/// * `ord1` - Reusable scratch buffer for `first`'s sorted key indices.
/// * `ord2` - Reusable scratch buffer for `second`'s sorted key indices.
/// * `pos2` - Reusable scratch buffer mapping key index to rank in `second`.
///
/// # Returns
///
/// Normalized broken-adjacency distance in `[0.0, 1.0]`.
#[must_use]
pub fn broken_adj_distance(
    first: &[f64],
    second: &[f64],
    ord1: &mut Vec<usize>,
    ord2: &mut Vec<usize>,
    pos2: &mut Vec<usize>,
) -> f64 {
    let n = first.len().min(second.len());
    if n < 2 {
        return 0.0;
    }
    sort_key_indices(first, n, ord1);
    sort_key_indices(second, n, ord2);
    pos2.resize(n, 0);
    for (rank, &key_idx) in ord2.iter().enumerate() {
        pos2[key_idx] = rank;
    }
    let mut broken = 0usize;
    for pair in ord1.windows(2) {
        let diff = pos2[pair[0]].abs_diff(pos2[pair[1]]);
        if diff != 1 {
            broken += 1;
        }
    }
    broken as f64 / (n - 1) as f64
}

/// Fills `order` with `0..n` sorted by `keys[i]` ascending, breaking ties by index.
fn sort_key_indices(keys: &[f64], n: usize, order: &mut Vec<usize>) {
    order.clear();
    order.extend(0..n);
    order.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));
}

/// Applies one AILS-II perturbation operator in place using reusable scratch buffers.
///
/// Leaves `keys` untouched when `keys.len() < 2`. Perturbation size is
/// `k = round(omega * n).clamp(2, n)`.
///
/// # Arguments
///
/// * `op` - Perturbation operator to apply.
/// * `keys` - Random-key slice modified in place.
/// * `omega` - Fraction of keys to perturb.
/// * `rng` - Private random stream of the calling search.
/// * `idx` - Reusable scratch buffer for key indices.
/// * `vals` - Reusable scratch buffer for block key values.
pub fn perturb(
    op: Perturbation,
    keys: &mut [f64],
    omega: f64,
    rng: &mut Rng,
    idx: &mut Vec<usize>,
    vals: &mut Vec<f64>,
) {
    let n = keys.len();
    if n < 2 {
        return;
    }
    let k = ((omega * n as f64).round() as usize).clamp(2, n);
    match op {
        Perturbation::Block => perturb_block(keys, n, k, rng, idx, vals),
        Perturbation::Scatter => perturb_scatter(keys, n, k, rng, idx),
        Perturbation::Swaps => perturb_swaps(keys, n, k, rng),
    }
}

/// Perturbs a contiguous block of `k` keys in sorted key order.
fn perturb_block(
    keys: &mut [f64],
    n: usize,
    k: usize,
    rng: &mut Rng,
    idx: &mut Vec<usize>,
    vals: &mut Vec<f64>,
) {
    sort_key_indices(keys, n, idx);
    let start = rng.range_inclusive(0, n - k);
    if rng.f64() < 0.5 {
        for &key_idx in &idx[start..start + k] {
            keys[key_idx] = rng.f64();
        }
        return;
    }
    vals.clear();
    vals.extend(idx[start..start + k].iter().map(|&key_idx| keys[key_idx]));
    if rng.f64() < 0.5 {
        vals.reverse();
    } else {
        rng.shuffle(vals);
    }
    for (&key_idx, &value) in idx[start..start + k].iter().zip(vals.iter()) {
        keys[key_idx] = value;
    }
}

/// Reassigns `k` distinct randomly chosen keys to fresh uniform values in `[0, 1)`.
fn perturb_scatter(keys: &mut [f64], n: usize, k: usize, rng: &mut Rng, idx: &mut Vec<usize>) {
    idx.clear();
    idx.extend(0..n);
    for t in 0..k {
        let j = rng.range_inclusive(t, n - 1);
        idx.swap(t, j);
        keys[idx[t]] = rng.f64();
    }
}

/// Performs `k` random pairwise swaps between distinct key positions.
fn perturb_swaps(keys: &mut [f64], n: usize, k: usize, rng: &mut Rng) {
    for _ in 0..k {
        let a = rng.below(n);
        let mut b = rng.below(n - 1);
        if b >= a {
            b += 1;
        }
        keys.swap(a, b);
    }
}

/// Per-operator intensity adaptation state for AILS-II.
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorIntensities {
    omega: [f64; NUM_PERTURBATIONS],
    dist_sum: [f64; NUM_PERTURBATIONS],
    dist_cnt: [usize; NUM_PERTURBATIONS],
}

impl Default for OperatorIntensities {
    fn default() -> Self {
        Self::new()
    }
}

impl OperatorIntensities {
    /// Creates intensity state initialized to `[0.10, 0.08, 0.10]`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            omega: INITIAL_OMEGA,
            dist_sum: [0.0; NUM_PERTURBATIONS],
            dist_cnt: [0; NUM_PERTURBATIONS],
        }
    }

    /// Returns the current intensity `omega` of operator `op`.
    #[inline]
    #[must_use]
    pub fn omega(&self, op: Perturbation) -> f64 {
        self.omega[op.index()]
    }

    /// Records one observed structural distance for `op` and adapts its intensity every `gamma` uses.
    ///
    /// # Arguments
    ///
    /// * `op` - Operator that produced the candidate.
    /// * `dist` - Broken-adjacency distance in `[0, 1]`.
    /// * `d_beta` - Target structural distance in `(0, 1)`.
    /// * `gamma` - Adaptation window length (number of uses before updating).
    ///
    /// # Returns
    ///
    /// `true` when `op`'s intensity was updated on this call.
    pub fn record(&mut self, op: Perturbation, dist: f64, d_beta: f64, gamma: usize) -> bool {
        let idx = op.index();
        self.dist_sum[idx] += dist;
        self.dist_cnt[idx] += 1;
        if self.dist_cnt[idx] < gamma.max(1) {
            return false;
        }
        let mean_dist = self.dist_sum[idx] / self.dist_cnt[idx] as f64;
        let raw_ratio = d_beta / mean_dist.max(MEAN_DIST_FLOOR);
        let ratio = (0.5 + 0.5 * raw_ratio).clamp(RATIO_MIN, RATIO_MAX);
        self.omega[idx] = (self.omega[idx] * ratio).clamp(OMEGA_MIN, OMEGA_MAX);
        self.dist_sum[idx] = 0.0;
        self.dist_cnt[idx] = 0;
        true
    }
}

/// Running local-optimum mean and adaptive threshold acceptance state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThresholdAcceptance {
    f_bar: f64,
    initialized: bool,
}

impl ThresholdAcceptance {
    /// Creates an uninitialized tracker seeded with the initial best cost.
    #[must_use]
    pub fn new(initial_cost: f64) -> Self {
        Self {
            f_bar: initial_cost,
            initialized: false,
        }
    }

    /// Returns the current EMA local-optimum reference value `f_bar`.
    #[inline]
    #[must_use]
    pub fn f_bar(&self) -> f64 {
        self.f_bar
    }

    /// Returns whether at least one completed window has initialized `f_bar`.
    #[inline]
    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Computes the acceptance threshold `best_cost + eta * max(0, cur_bar - best_cost)`.
    #[must_use]
    pub fn threshold(&self, best_cost: f64, eta: f64, window_sum: f64, window_count: usize) -> f64 {
        let cur_bar = if self.initialized {
            self.f_bar
        } else if window_count > 0 {
            window_sum / window_count as f64
        } else {
            best_cost
        };
        best_cost + eta * (cur_bar - best_cost).max(0.0)
    }

    /// Tests whether `candidate_cost` is accepted as the new reference solution.
    #[must_use]
    pub fn accepts(
        &self,
        candidate_cost: f64,
        best_cost: f64,
        eta: f64,
        window_sum: f64,
        window_count: usize,
    ) -> bool {
        let limit = self.threshold(best_cost, eta, window_sum, window_count);
        candidate_cost <= limit + ACCEPT_EPS
    }

    /// Updates `f_bar` from a window's finite local-optimum sum and count.
    pub fn finish_window(&mut self, window_sum: f64, window_count: usize) {
        if window_count == 0 {
            return;
        }
        let win_avg = window_sum / window_count as f64;
        self.f_bar = if self.initialized {
            0.5 * self.f_bar + 0.5 * win_avg
        } else {
            win_avg
        };
        self.initialized = true;
    }
}

/// Active window parameters unpacked from offline or Q-learning state values.
#[derive(Clone, Copy, Debug)]
struct Parameters {
    d_beta: f64,
    eta: f64,
    gamma: usize,
}

impl From<&[f64]> for Parameters {
    fn from(values: &[f64]) -> Self {
        Self {
            d_beta: values[0],
            eta: values[1],
            gamma: (values[2] as usize).max(3),
        }
    }
}

/// Mutable search state and reusable buffers for one AILS-II run.
struct Ails2State {
    best: Vec<f64>,
    best_cost: f64,
    reference: Vec<f64>,
    reference_cost: f64,
    candidate: Vec<f64>,
    elite: Vec<f64>,
    ord1: Vec<usize>,
    ord2: Vec<usize>,
    pos2: Vec<usize>,
    idx: Vec<usize>,
    vals: Vec<f64>,
    local: LocalSearch,
    intensities: OperatorIntensities,
    acceptance: ThresholdAcceptance,
    no_improv_windows: u64,
}

impl Ails2State {
    /// Initializes AILS-II from a random local optimum refined with RVND.
    fn new(context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        let n = context.search.dimension();
        let mut local = LocalSearch::new();
        let (best, best_cost) = initial_solution(&mut local, context)?;
        let reference = best.clone();
        Ok(Self {
            best,
            best_cost,
            reference,
            reference_cost: best_cost,
            candidate: vec![0.0; n],
            elite: vec![0.0; n],
            ord1: Vec::with_capacity(n),
            ord2: Vec::with_capacity(n),
            pos2: vec![0; n],
            idx: Vec::with_capacity(n),
            vals: Vec::with_capacity(n),
            local,
            intensities: OperatorIntensities::new(),
            acceptance: ThresholdAcceptance::new(best_cost),
            no_improv_windows: 0,
        })
    }

    /// Runs one perturbation, RVND refinement, distance adaptation, acceptance and NM exchange step.
    fn step(
        &mut self,
        params: Parameters,
        window_sum: &mut f64,
        window_count: &mut usize,
        context: &mut Context<'_, '_>,
    ) -> Result<bool, Stop> {
        let op = Perturbation::from_index(context.rng.below(NUM_PERTURBATIONS));
        self.candidate.copy_from_slice(&self.reference);
        let omega = self.intensities.omega(op);
        perturb(
            op,
            &mut self.candidate,
            omega,
            context.rng,
            &mut self.idx,
            &mut self.vals,
        );
        let start_cost = context.search.eval(&self.candidate)?;
        let cand_cost = self.local.rvnd(
            &mut self.candidate,
            start_cost,
            context.strategy,
            context.search,
            context.pool,
            context.rng,
        )?;
        let dist = broken_adj_distance(
            &self.reference,
            &self.candidate,
            &mut self.ord1,
            &mut self.ord2,
            &mut self.pos2,
        );
        self.intensities
            .record(op, dist, params.d_beta, params.gamma);
        if cand_cost.is_finite() {
            *window_sum += cand_cost;
            *window_count += 1;
        }
        let mut improved = false;
        if cand_cost < self.best_cost {
            self.best_cost = cand_cost;
            self.best.copy_from_slice(&self.candidate);
            context.publish(self.best_cost, &self.best);
            improved = true;
        }
        if self.acceptance.accepts(
            cand_cost,
            self.best_cost,
            params.eta,
            *window_sum,
            *window_count,
        ) {
            self.reference.copy_from_slice(&self.candidate);
            self.reference_cost = cand_cost;
        }
        if context.exchange_incumbent(
            self.local.nelder_mead_mut(),
            &mut self.reference,
            (&mut self.reference_cost, &mut self.best_cost),
            improved,
        )? {
            self.best.copy_from_slice(&self.reference);
            improved = true;
        }
        Ok(improved)
    }

    /// Updates stagnation count and restarts `reference` from the elite pool after 5 stagnant windows.
    fn maybe_restart(&mut self, window_improved: bool, context: &mut Context<'_, '_>) {
        if window_improved {
            self.no_improv_windows = 0;
            return;
        }
        self.no_improv_windows += 1;
        if self.no_improv_windows < RESTART_WINDOWS {
            return;
        }
        if let Some(elite_cost) = context.pool.sample_one(context.rng, &mut self.elite) {
            self.reference.copy_from_slice(&self.elite);
            self.reference_cost = elite_cost;
            if elite_cost < self.best_cost {
                self.best_cost = elite_cost;
                self.best.copy_from_slice(&self.elite);
            }
        } else {
            self.reference.copy_from_slice(&self.best);
            self.reference_cost = self.best_cost;
        }
        self.no_improv_windows = 0;
    }
}

/// Runs Adaptive Iterated Local Search II until the search budget ends.
///
/// # Arguments
///
/// * `spec` - Validated specification with axes `[d_beta, eta, gamma]`.
/// * `context` - Budgeted search, shared pool, private random stream and runtime options.
///
/// # Errors
///
/// Returns `Stop` when the evaluation budget, deadline or cancellation halts the run.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let mut adapter = Adapter::new(spec, context)?;
    let mut state = Ails2State::new(context)?;
    loop {
        adapter.begin(context);
        let params = Parameters::from(adapter.params());
        let previous_best = state.best_cost;
        let mut window_sum = 0.0;
        let mut window_count = 0usize;
        let mut window_improved = false;
        for _ in 0..params.gamma {
            if state.step(params, &mut window_sum, &mut window_count, context)? {
                window_improved = true;
            }
        }
        state.acceptance.finish_window(window_sum, window_count);
        adapter.finish_epoch(previous_best, state.best_cost, state.reference_cost);
        state.maybe_restart(window_improved, context);
    }
}
