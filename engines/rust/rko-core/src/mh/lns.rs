//! Large Neighborhood Search with Farey repair.
//!
//! Objective:
//! - Destroy a random subset of keys, greedily repair them over Farey values and
//!   accept the result with a simulated-annealing criterion.
//!
//! Technical approach:
//! - Destroy sets between `beta_min * n` and `beta_max * n` random keys to zero.
//! - Repair visits each destroyed key and keeps its best Farey candidate, reusing
//!   the running cost so no evaluation is wasted on an unchanged vector.
//! - A Nelder-Mead pass follows; Metropolis acceptance cools geometrically and
//!   restarts at `0.3 * t0` after reaching 0.01.
//!
//! Flow (pseudocode):
//! 1. Start from a random vector refined by Nelder-Mead; publish it.
//! 2. Destroy, repair, refine, accept by Metropolis at the current temperature.
//! 3. Cool and reward by the relative quality against the best before the move.
//!
//! Important criteria:
//! - Per iteration cost is `O(destroyed * 18)` evaluations plus Nelder-Mead.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[beta_min, beta_max, t0, alpha_lns]` and a `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section large-neighborhood-search-lns`.

use super::trajectory::Trajectory;
use super::{Adapter, Context, Spec};
use crate::local_search::{FAREY, LocalSearch};
use crate::operators::PoolPolicy;
use crate::rng::Rng;
use crate::search::{Search, Stop};

/// Checks the LNS domains of `[beta_min, beta_max, t0, alpha_lns]`.
///
/// # Arguments
///
/// * `values` - Four LNS parameter values in axis order.
///
/// # Returns
///
/// `true` when the shaking bounds are ordered in `[0, 1]`, `t0` is positive and `alpha_lns`
/// lies strictly between zero and one.
pub(super) fn values_ok(values: &[f64]) -> bool {
    let unit = |value: f64| (0.0..=1.0).contains(&value);
    unit(values[0])
        && unit(values[1])
        && values[0] <= values[1]
        && values[2] > 0.0
        && values[3] > 0.0
        && values[3] < 1.0
}

/// Temperature factor of every annealing pass after the first one.
const REHEAT: f64 = 0.3;

/// Runs LNS until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let mut adapter = Adapter::new(spec, context)?;
    let mut local = LocalSearch::with_policy(PoolPolicy::Elite);
    let mut trajectory = initialize(&mut local, context)?;
    let mut neighborhood = Neighborhood::new(trajectory.keys.len());
    let mut heat = 1.0;
    loop {
        context.search.check()?;
        let mut temperature = adapter.params()[2] * heat;
        heat = REHEAT;
        while temperature > 0.01 {
            adapter.begin(context);
            let params = adapter.params();
            let (betas, alpha) = ((params[0], params[1]), params[3]);
            let previous_best = trajectory.best_cost;
            let rebuilt = neighborhood.rebuild(&trajectory.keys, betas, &mut local, context)?;
            let candidate = (neighborhood.candidate.as_slice(), rebuilt);
            let cost = accept(&mut trajectory, candidate, temperature, &mut local, context)?;
            temperature *= alpha;
            adapter.finish(
                adapter.reward(previous_best, cost),
                previous_best,
                trajectory.best_cost,
            );
        }
    }
}

/// Starts from a random vector, refined unless the exchange gate replaces that refinement.
fn initialize(local: &mut LocalSearch, context: &mut Context<'_, '_>) -> Result<Trajectory, Stop> {
    let mut start = Trajectory::random(context)?;
    let cost = maybe_legacy_nm(local, &mut start.keys, start.cost, context)?;
    context.publish(cost, &start.keys);
    Ok(Trajectory::new(start.keys, cost))
}

/// Applies LNS Metropolis acceptance to `candidate`, its keys and cost, and ends the iteration.
///
/// Returns the lower of the candidate cost and the resulting trajectory cost.
fn accept(
    trajectory: &mut Trajectory,
    candidate: (&[f64], f64),
    temperature: f64,
    local: &mut LocalSearch,
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    let (keys, cost) = candidate;
    let accepted = metropolis_accept(cost - trajectory.cost, temperature, context.rng);
    if accepted {
        trajectory.replace(keys, cost);
    }
    let new_best = accepted && cost < trajectory.best_cost;
    trajectory.settle(new_best, local, context)?;
    Ok(cost.min(trajectory.cost))
}

/// Evaluates the LNS Metropolis acceptance test for a cost change `delta`.
#[inline]
fn metropolis_accept(delta: f64, temperature: f64, rng: &mut Rng) -> bool {
    delta <= 0.0 || (temperature > 0.0 && rng.f64() < (-delta / temperature).exp())
}

/// Runs legacy ungated Nelder-Mead when interval-gated exchange is disabled.
fn maybe_legacy_nm(
    local: &mut LocalSearch,
    keys: &mut [f64],
    cost: f64,
    context: &mut Context<'_, '_>,
) -> Result<f64, Stop> {
    if context.nm_exchange_enabled() {
        return Ok(cost);
    }
    context.nelder_mead(local, keys, cost)
}

/// Destroy-and-repair step with its reusable buffers.
struct Neighborhood {
    candidate: Vec<f64>,
    positions: Vec<usize>,
    rows: Vec<f64>,
    row_costs: Vec<f64>,
}

impl Neighborhood {
    /// Allocates the buffers for `n` keys.
    fn new(n: usize) -> Self {
        Self {
            candidate: vec![0.0; n],
            positions: Vec::with_capacity(n),
            rows: Vec::new(),
            row_costs: Vec::new(),
        }
    }

    /// Zeroes a random share of `source` within `betas`, repairs and refines it in `candidate`,
    /// and returns its cost.
    fn rebuild(
        &mut self,
        source: &[f64],
        betas: (f64, f64),
        local: &mut LocalSearch,
        context: &mut Context<'_, '_>,
    ) -> Result<f64, Stop> {
        let n = source.len();
        let low = ((betas.0 * n as f64) as usize).max(1);
        let high = ((betas.1 * n as f64) as usize).max(1);
        let intensity = context
            .rng
            .range_inclusive(low.min(high), high.max(low))
            .min(n);
        self.candidate.copy_from_slice(source);
        self.positions.clear();
        self.positions.extend(0..n);
        for index in 0..intensity {
            let other = index + context.rng.below(n - index);
            self.positions.swap(index, other);
            self.candidate[self.positions[index]] = 0.0;
        }
        let destroyed = context.search.eval(&self.candidate)?;
        let repaired = self.repair(destroyed, intensity, context.search)?;
        maybe_legacy_nm(local, &mut self.candidate, repaired, context)
    }

    /// Re-sets each destroyed position to the best of the Farey values, one position at a time.
    fn repair(
        &mut self,
        mut cost: f64,
        intensity: usize,
        search: &mut Search<'_>,
    ) -> Result<f64, Stop> {
        let steps = FAREY.len() - 1;
        for &position in &self.positions[..intensity] {
            self.rows.clear();
            for &value in &FAREY[..steps] {
                let offset = self.rows.len();
                self.rows.extend_from_slice(&self.candidate);
                self.rows[offset + position] = value;
            }
            self.row_costs.resize(steps, 0.0);
            search.eval_rows(&self.rows, &mut self.row_costs)?;
            for (&value, &row_cost) in FAREY[..steps].iter().zip(&self.row_costs) {
                if row_cost < cost {
                    cost = row_cost;
                    self.candidate[position] = value;
                }
            }
        }
        Ok(cost)
    }
}
