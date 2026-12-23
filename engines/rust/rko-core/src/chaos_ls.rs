//! Lorenz and logistic chaotic local search neighborhood (RKO 3.0 `ChaosLS`).
//!
//! Objective:
//! - Provide an opt-in local search sweep that perturbs one random key per trial using a
//!   coupled Lorenz (1963) attractor and r = 4 logistic map, with adaptive perturbation radius
//!   and reflected boundary handling in `[0, 1)`.
//!
//! Technical approach:
//! - `ChaosGen` seeds `(X, Y, Z)` and the logistic state `xl` from the starting key vector with
//!   small seeded jitter, warms up the Lorenz double-approximation integrator for 500 steps,
//!   and advances 20 integration steps between candidate moves.
//! - Coordinate index is selected ergodically via the arcsine-transformed logistic map, with
//!   fixed-point and short-cycle guards (`0`, `0.5`, `0.75`, `1`).
//! - Perturbation magnitude is `rmax * clamp((X - sgn(X) * XC) / DMAX, -1, 1)`, reflected into
//!   `[0, 1)` via `crate::boundary::reflect_unit`.
//! - `chaos_ls` runs at most `18 * n` trials through `Search::probe`/`Search::commit`, shrinking
//!   `rmax` by `0.7` (floor `0.01`) on improvement and growing it by `1.5` (ceiling `0.50`)
//!   every `n` consecutive non-improving trials.
//!
//! Flow (pseudocode):
//! 1. Initialize `ChaosGen` from the starting keys and run 500 Lorenz warmup steps.
//! 2. Sync the evaluator with `keys` and iterate `t = 0 .. 18 * n`.
//! 3. Draw `(idx, delta)` from `ChaosGen::next_move`, reflect `keys[idx] + delta` into `[0, 1)`.
//! 4. Score via `Search::probe`; update incumbent (strategy 1 immediately, strategy 2 at end)
//!    and adapt `rmax`.
//!
//! Important criteria:
//! - Hot loop allocates nothing per evaluation and never reads the clock directly.
//! - Non-finite or runaway Lorenz states are re-anchored safely so no NaN/Inf reaches `keys`.
//! - Interruption (`Stop`) preserves the best incumbent found before cancellation or budget end.
//!
//! Inputs/Outputs:
//! - Input: mutable key slice, its current cost, strategy (`1` or `2`), `Search` and `Rng`.
//! - Output: `Result<f64, Stop>` with the best cost and `keys` updated in place.

use crate::boundary::reflect_unit;
use crate::rng::Rng;
use crate::search::{Search, Stop};
use std::f64::consts::PI;

const SIGMA: f64 = 10.0;
const RAYL: f64 = 28.0;
const BETA: f64 = 8.0 / 3.0;
const DT: f64 = 0.01;
const XC: f64 = 8.485_281_374_238_57;
const ZC: f64 = 27.0;
const DMAX: f64 = 25.0;
const WARMUP_STEPS: usize = 500;
const MAX_STATE_ABS: f64 = 1.0e6;

/// Lorenz steps skipped between consecutive chaotic perturbations.
pub const CHAOS_SKIP: usize = 20;
/// Candidate evaluations per dimension, matching the Farey sweep budget (`18 * n`).
pub const CHAOS_TRIALS_PER_KEY: usize = 18;
/// Initial adaptive perturbation radius.
pub const CHAOS_R_INIT: f64 = 0.20;
/// Minimum adaptive perturbation radius after contractions.
pub const CHAOS_R_MIN: f64 = 0.01;
/// Maximum adaptive perturbation radius after expansions.
pub const CHAOS_R_MAX: f64 = 0.50;

/// Coupled Lorenz (1963) attractor and r = 4 logistic map generator for `ChaosLS`.
#[derive(Clone, Debug)]
pub struct ChaosGen {
    x: f64,
    y: f64,
    z: f64,
    xl: f64,
}

impl ChaosGen {
    /// Initializes the chaotic state from `keys` and executes 500 Lorenz warmup steps.
    ///
    /// # Arguments
    ///
    /// * `keys` - Starting key vector (non-empty).
    /// * `rng` - Random source used for initial `1e-6` jitter and logistic cycle escapes.
    ///
    /// # Returns
    ///
    /// A warmed-up `ChaosGen` positioned on the Lorenz attractor.
    #[must_use]
    pub fn init(keys: &[f64], rng: &mut Rng) -> Self {
        let key = |index: usize| -> f64 {
            if keys.is_empty() {
                0.5
            } else {
                let value = keys[index.min(keys.len() - 1)];
                if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.5
                }
            }
        };
        let n = keys.len().max(1);
        let x = -10.0 + 20.0 * key(0) + 1.0e-6 * rng.uniform(-1.0, 1.0);
        let y = -10.0 + 20.0 * key(n / 2) + 1.0e-6 * rng.uniform(-1.0, 1.0);
        let z = 10.0 + 30.0 * key(n - 1) + 1.0e-6 * rng.uniform(-1.0, 1.0);
        let xl = (0.1 + 0.8 * key(n / 3) + 1.0e-6 * rng.uniform(-1.0, 1.0)).clamp(0.1, 0.9);
        let mut generator = Self { x, y, z, xl };
        for _ in 0..WARMUP_STEPS {
            generator.lorenz_step();
        }
        generator
    }

    /// Returns the current `(x, y, z, xl)` chaotic state for inspection and testing.
    #[must_use]
    pub fn state(&self) -> (f64, f64, f64, f64) {
        (self.x, self.y, self.z, self.xl)
    }

    #[inline]
    fn derivative(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
        (
            -SIGMA * x + SIGMA * y,
            -x * z + RAYL * x - y,
            x * y - BETA * z,
        )
    }

    /// Advances the Lorenz system by one double-approximation step (Lorenz 1963, eqs. 9, 10, 14).
    pub fn lorenz_step(&mut self) {
        let (dx, dy, dz) = Self::derivative(self.x, self.y, self.z);
        let (x1, y1, z1) = (self.x + dx * DT, self.y + dy * DT, self.z + dz * DT);
        let (dx1, dy1, dz1) = Self::derivative(x1, y1, z1);
        let (x2, y2, z2) = (x1 + dx1 * DT, y1 + dy1 * DT, z1 + dz1 * DT);
        self.x = 0.5 * (self.x + x2);
        self.y = 0.5 * (self.y + y2);
        self.z = 0.5 * (self.z + z2);
        if !(self.x.is_finite()
            && self.y.is_finite()
            && self.z.is_finite()
            && self.x.abs() <= MAX_STATE_ABS
            && self.y.abs() <= MAX_STATE_ABS
            && self.z.abs() <= MAX_STATE_ABS)
        {
            self.x = XC;
            self.y = XC;
            self.z = ZC;
        }
    }

    /// Advances the r = 4 logistic map and returns an arcsine-transformed uniform value in `[0, 1]`.
    ///
    /// # Arguments
    ///
    /// * `rng` - Random source used only when finite precision approaches a fixed point or short
    ///   cycle (`0`, `0.5`, `0.75`, `1`).
    ///
    /// # Returns
    ///
    /// A finite value in `[0, 1]`.
    pub fn logistic_uniform(&mut self, rng: &mut Rng) -> f64 {
        self.xl = 4.0 * self.xl * (1.0 - self.xl);
        if !self.xl.is_finite()
            || self.xl < 1.0e-9
            || self.xl > 1.0 - 1.0e-9
            || (self.xl - 0.75).abs() < 1.0e-9
            || (self.xl - 0.5).abs() < 1.0e-9
        {
            self.xl = rng.uniform(0.1, 0.9);
        }
        ((2.0 / PI) * self.xl.clamp(0.0, 1.0).sqrt().asin()).clamp(0.0, 1.0)
    }

    /// Produces the next chaotic `(index, delta)` move after `skip` Lorenz steps.
    ///
    /// # Arguments
    ///
    /// * `n` - Positive problem dimension.
    /// * `rmax` - Current adaptive radius in `[CHAOS_R_MIN, CHAOS_R_MAX]`.
    /// * `skip` - Number of Lorenz integration steps between samples.
    /// * `rng` - Random source for logistic cycle escape.
    ///
    /// # Returns
    ///
    /// `(index, delta)` with `index < n` and `delta` in `[-rmax, rmax]`.
    pub fn next_move(&mut self, n: usize, rmax: f64, skip: usize, rng: &mut Rng) -> (usize, f64) {
        for _ in 0..skip {
            self.lorenz_step();
        }
        let u = self.logistic_uniform(rng);
        let idx = ((u * n as f64) as usize).min(n - 1);
        let sgn = if self.x >= 0.0 { 1.0 } else { -1.0 };
        let dev = ((self.x - sgn * XC) / DMAX).clamp(-1.0, 1.0);
        (idx, rmax * dev)
    }
}

/// Runs strategy-1 (first-improvement) chaotic local search trials.
fn chaos_ls_first(
    keys: &mut [f64],
    mut best_cost: f64,
    trials: usize,
    generator: &mut ChaosGen,
    search: &mut Search<'_>,
    rng: &mut Rng,
) -> Result<f64, Stop> {
    let n = keys.len();
    let mut rmax = CHAOS_R_INIT;
    let mut fails = 0usize;
    for _ in 0..trials {
        let (idx, delta) = generator.next_move(n, rmax, CHAOS_SKIP, rng);
        let next_value = reflect_unit(keys[idx] + delta).unwrap_or(keys[idx]);
        let value = search.probe(keys, &[(idx, next_value)])?;
        if value < best_cost {
            best_cost = value;
            search.commit(keys, &[(idx, next_value)]);
            rmax = (rmax * 0.7).max(CHAOS_R_MIN);
            fails = 0;
        } else {
            fails += 1;
            if fails.is_multiple_of(n) {
                rmax = (rmax * 1.5).min(CHAOS_R_MAX);
            }
        }
    }
    Ok(best_cost)
}

/// Runs strategy-2 (best-improvement) chaotic local search trials, preserving the best move on stop.
fn chaos_ls_best(
    keys: &mut [f64],
    mut best_cost: f64,
    trials: usize,
    generator: &mut ChaosGen,
    search: &mut Search<'_>,
    rng: &mut Rng,
) -> Result<f64, Stop> {
    let n = keys.len();
    let mut rmax = CHAOS_R_INIT;
    let mut fails = 0usize;
    let mut best_move: Option<(usize, f64)> = None;
    for _ in 0..trials {
        let (idx, delta) = generator.next_move(n, rmax, CHAOS_SKIP, rng);
        let next_value = reflect_unit(keys[idx] + delta).unwrap_or(keys[idx]);
        let value = match search.probe(keys, &[(idx, next_value)]) {
            Ok(v) => v,
            Err(stop) => {
                if let Some((bi, bv)) = best_move {
                    search.commit(keys, &[(bi, bv)]);
                }
                return Err(stop);
            }
        };
        if value < best_cost {
            best_cost = value;
            best_move = Some((idx, next_value));
            rmax = (rmax * 0.7).max(CHAOS_R_MIN);
            fails = 0;
        } else {
            fails += 1;
            if fails.is_multiple_of(n) {
                rmax = (rmax * 1.5).min(CHAOS_R_MAX);
            }
        }
    }
    if let Some((bi, bv)) = best_move {
        search.commit(keys, &[(bi, bv)]);
    }
    Ok(best_cost)
}

/// Runs the bounded RKO 3.0 Lorenz/logistic chaotic local search sweep (`18 * n` trials).
///
/// # Arguments
///
/// * `keys` - Current random-key vector, updated in place when an improving move is accepted.
/// * `cost` - Known objective value of `keys`.
/// * `strategy` - `1` for first-improvement sequential acceptance, `2` for fixed-base best.
/// * `search` - Budgeted evaluator enforcing deadlines, evaluation caps and cancellation.
/// * `rng` - Private random stream of the calling search.
///
/// # Returns
///
/// `Ok(best_cost)` after at most `18 * keys.len()` evaluations, or `Err(Stop)` when interrupted
/// (with `keys` preserving the best move accepted so far).
pub fn chaos_ls(
    keys: &mut [f64],
    cost: f64,
    strategy: u8,
    search: &mut Search<'_>,
    rng: &mut Rng,
) -> Result<f64, Stop> {
    let n = keys.len();
    if n == 0 {
        return Ok(cost);
    }
    let trials = n.saturating_mul(CHAOS_TRIALS_PER_KEY);
    let mut generator = ChaosGen::init(keys, rng);
    search.sync(keys);
    if strategy == 1 {
        chaos_ls_first(keys, cost, trials, &mut generator, search, rng)
    } else {
        chaos_ls_best(keys, cost, trials, &mut generator, search, rng)
    }
}
