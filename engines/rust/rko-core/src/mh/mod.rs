//! Metaheuristic implementations and their shared run context.
//!
//! Objective:
//! - Group the search algorithms behind one calling convention so the portfolio
//!   scheduler can run them uniformly on worker threads.
//!
//! Technical approach:
//! - Each algorithm is a function over a `Context` bundling the budgeted `Search`,
//!   the shared `Pool`, a private `Rng`, and the algorithm's `Spec`.
//! - Algorithms never check the clock themselves: every candidate goes through
//!   `Search::eval`, whose `Stop` error unwinds the loop through `?`.
//! - `Adapter` wraps the optional Q-learning controller so every algorithm adopts
//!   online parameters with the same begin/finish protocol.
//!
//! Flow (pseudocode):
//! 1. The scheduler builds a `Context` per search.
//! 2. The algorithm loops until `Search::eval` returns `Stop`.
//! 3. The scheduler reads the incumbent and counters from the `Search`.
//!
//! Important criteria:
//! - A `Context` is owned by one thread; only the `Pool` is shared.
//! - Parameter vectors follow the axis order of the packaged TOML files.
//!
//! Inputs/Outputs:
//! - Input: a `Spec` (offline values or feasible online states) and a `Context`.
//! - Output: `Result<(), Stop>`; results live in the `Search` incumbent and the pool.

pub mod brkga;
pub mod brkga_cs;
pub mod brkga_cs_community;
mod community_clock;
mod community_graph;
pub mod de;
pub mod ga;
pub mod grasp;
pub mod grasp_rcl;
pub mod ils;
pub mod ipr;
pub mod lns;
pub mod multi_start;
mod population;
pub mod pso;
pub mod pso_restart;
pub mod sa;
pub mod sa_temperature;
pub mod vns;

use crate::boundary::Boundary;
use crate::operators::Shaker;
use crate::pool::Pool;
use crate::pool_credit::PublicationStamp;
use crate::qlearning::{ActionSpace, ExportedController, QLearning, Schedule};
use crate::rng::Rng;
use crate::search::{Search, Stop};

/// Dispatch target of one algorithm, run with its parameter spec and context.
type Runner = fn(&Spec, &mut Context<'_, '_>) -> Result<(), Stop>;

/// Algorithms implemented natively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    /// Simulated annealing.
    Sa,
    /// Iterated local search.
    Ils,
    /// Variable neighborhood search.
    Vns,
    /// Large neighborhood search.
    Lns,
    /// Biased random-key genetic algorithm.
    Brkga,
    /// BRKGA with community-based elite refinement.
    BrkgaCs,
    /// Particle swarm optimization.
    Pso,
    /// Genetic algorithm.
    Ga,
    /// Greedy randomized adaptive search.
    Grasp,
    /// Implicit path relinking.
    Ipr,
    /// Random multi-start.
    MultiStart,
    /// Differential evolution over random keys (opt-in, not in any default portfolio).
    De,
}

/// Catalogue row per variant, in declaration order: algorithm, canonical name, dispatch.
const CATALOG: [(Algorithm, &str, Runner); 12] = [
    (Algorithm::Sa, "SA", sa::run),
    (Algorithm::Ils, "ILS", ils::run),
    (Algorithm::Vns, "VNS", vns::run),
    (Algorithm::Lns, "LNS", lns::run),
    (Algorithm::Brkga, "BRKGA", brkga::run),
    (Algorithm::BrkgaCs, "BRKGA_CS", brkga_cs::run),
    (Algorithm::Pso, "PSO", pso::run),
    (Algorithm::Ga, "GA", ga::run),
    (Algorithm::Grasp, "GRASP", grasp::run),
    (Algorithm::Ipr, "IPR", ipr::run),
    (Algorithm::MultiStart, "MultiStart", multi_start::run),
    (Algorithm::De, "DE", de::run),
];

impl Algorithm {
    /// Canonical display name, matching the Python registry.
    #[must_use]
    pub fn name(self) -> &'static str {
        CATALOG[self as usize].1
    }

    /// Parses a name case-insensitively, accepting `-` or `_` separators.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        let key = name.replace('-', "_");
        if key.eq_ignore_ascii_case("MULTI_START") {
            return Some(Self::MultiStart);
        }
        CATALOG
            .iter()
            .find(|(_, label, _)| label.eq_ignore_ascii_case(&key))
            .map(|(algorithm, _, _)| *algorithm)
    }

    /// Every implemented algorithm in canonical order.
    #[must_use]
    pub fn all() -> [Self; 12] {
        CATALOG.map(|(algorithm, _, _)| algorithm)
    }

    /// Dispatch function that runs this algorithm.
    #[must_use]
    fn runner(self) -> Runner {
        CATALOG[self as usize].2
    }
}

/// Parameters for one search: fixed values or feasible online states.
#[derive(Clone, Debug)]
pub struct Spec {
    /// Algorithm to run.
    pub algorithm: Algorithm,
    /// Offline parameter values in axis order.
    pub offline: Vec<f64>,
    /// Feasible online parameter vectors in enumeration order.
    pub states: Vec<Vec<f64>>,
    /// Whether Q-learning selects parameters online.
    pub adaptive: bool,
    /// Q-learning action policy; `Unrestricted` is the default and keeps legacy links.
    pub action_space: ActionSpace,
}

/// Everything one search needs while running.
pub struct Context<'a, 'b> {
    /// Budgeted evaluator and incumbent.
    pub search: &'a mut Search<'b>,
    /// Shared elite pool.
    pub pool: &'a Pool,
    /// Private random stream.
    pub rng: &'a mut Rng,
    /// Index recorded as the producer of pool entries.
    pub source: usize,
    /// Local-search sweep strategy: 1 sequential acceptance, 2 fixed-base best.
    pub strategy: u8,
    /// Use the progress-driven Q-learning schedule and scale-free reward.
    pub progress_schedule: bool,
    /// Reward each adaptive epoch 1 for a strict improvement of its start best and 0 otherwise.
    pub binary_epoch_reward: bool,
    /// Drive adaptive epsilon from the epoch best-cost improvements instead of the clock.
    pub improvement_schedule: bool,
    /// Social guidance of PSO: false keeps the global best; true uses the ring neighbourhood.
    pub pso_ring_topology: bool,
    /// Opt-in RKO 3.0 PSO velocity initialization and reflected-velocity sign policy.
    pub pso_motion: pso::PsoMotionOptions,
    /// Opt-in RKO 3.0 stagnation-triggered partial PSO swarm restart.
    pub pso_stagnation_restart: bool,
    /// Enable the repository-only offline SA temperature experiment.
    pub sa_t0_auto: bool,
    /// Shaker of this search, shared by ILS, VNS, SA and the SA temperature probe.
    pub shaker: Shaker,
    /// Boundary policy applied to PSO position proposals.
    pub boundary: Boundary,
    /// Acceptance policy for the ILS trajectory solution.
    pub ils_acceptance: ils::IlsAcceptance,
    /// Opt-in RKO 3.0 VNS initialization and plateau acceptance settings.
    pub vns_options: vns::VnsOptions,
    /// Construction policy for GRASP; `Legacy` preserves greedy 10%-sample construction.
    pub grasp_construction: grasp_rcl::GraspConstruction,
    /// Community schedule of BRKGA-CS; `Legacy` preserves the existing refinement.
    pub brkga_cs_community: brkga_cs_community::CommunityRule,
    /// Opt-in RKO 3.0 relative-temperature EMA Metropolis acceptance for SA and GRASP.
    pub relative_temperature: bool,
    /// Opt-in RKO 3.0 BRKGA parent-selection and adaptive population-growth settings.
    pub brkga_options: brkga::BrkgaOptions,
    /// Opt-in RKO 3.0 DE Metropolis selection and best-trial refinement settings.
    pub de_options: de::DeOptions,
}

impl Context<'_, '_> {
    /// Shakes `source` into `out` with the context's shaker and private random stream.
    ///
    /// # Arguments
    ///
    /// * `source` - Keys to perturb.
    /// * `out` - Destination buffer, overwritten with the shaken keys.
    /// * `betas` - Lower and upper shaking intensity bounds.
    pub fn shake_from(&mut self, source: &[f64], out: &mut [f64], betas: (f64, f64)) {
        self.shaker.shake_from(source, out, betas, self.rng);
    }

    /// Shakes `source` into each consecutive row of `rows` with the context's shaker.
    ///
    /// # Arguments
    ///
    /// * `source` - Keys to perturb; its length is the row width.
    /// * `rows` - Flat row-major destination, a whole number of rows long.
    /// * `betas` - Lower and upper shaking intensity bounds.
    pub fn shake_rows(&mut self, source: &[f64], rows: &mut [f64], betas: (f64, f64)) {
        self.shaker.shake_rows(source, rows, betas, self.rng);
    }

    /// Offers a verified candidate to the shared pool, stamped with this search's clock.
    ///
    /// The clock is read only when the pool records credit, so the default path performs
    /// no clock read beyond `Pool::insert_stamped`.
    ///
    /// # Arguments
    ///
    /// * `cost` - Objective value of the candidate; non-finite values are rejected.
    /// * `keys` - Random keys of the candidate.
    ///
    /// # Returns
    ///
    /// `(admitted, new_best)` as reported by `Pool::insert_stamped`.
    pub fn publish(&self, cost: f64, keys: &[f64]) -> (bool, bool) {
        let stamp = if self.pool.records_credit() {
            PublicationStamp {
                evaluations: self.search.evaluations(),
                elapsed: self.search.run_elapsed(),
            }
        } else {
            PublicationStamp::default()
        };
        self.pool.insert_stamped(cost, keys, self.source, stamp)
    }
}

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
fn lns_values_ok(values: &[f64]) -> bool {
    let unit = |value: f64| (0.0..=1.0).contains(&value);
    unit(values[0])
        && unit(values[1])
        && values[0] <= values[1]
        && values[2] > 0.0
        && values[3] > 0.0
        && values[3] < 1.0
}

impl Algorithm {
    /// Number of values in an online state vector for this algorithm.
    #[must_use]
    pub fn state_len(self) -> usize {
        match self {
            Self::Sa => 5,
            Self::Ils | Self::Vns => 2,
            Self::Lns | Self::Brkga | Self::BrkgaCs | Self::Pso => 4,
            Self::Ga | Self::Grasp => 3,
            Self::Ipr | Self::MultiStart => 0,
            Self::De => 3,
        }
    }

    fn offline_lens(self) -> &'static [usize] {
        match self {
            Self::Sa => &[5],
            Self::Ils | Self::Vns | Self::Grasp => &[2],
            Self::Lns | Self::Brkga | Self::Pso => &[4],
            Self::BrkgaCs => &[4, 5],
            Self::Ga => &[3],
            Self::Ipr | Self::MultiStart => &[0],
            Self::De => &[3],
        }
    }

    /// Joint constraints of the BRKGA variants: room for crossover offspring and, for BRKGA,
    /// at least one mutant so every generation draws a fresh uniform chromosome.
    fn genetic_values_ok(self, values: &[f64]) -> bool {
        let unit = |value: f64| (0.0..=1.0).contains(&value);
        let population = values[0];
        let elite = (population * values[1]).floor().max(1.0);
        let mutants = if self == Self::Brkga {
            (population * values[2]).floor()
        } else {
            0.0
        };
        population >= 2.0
            && unit(values[1])
            && unit(values[2])
            && unit(values[3])
            && (self != Self::Brkga || mutants >= 1.0)
            && elite + mutants < population
            && values.get(4).is_none_or(|sigma| unit(*sigma))
    }

    /// Checks one parameter vector (`online` selects the GRASP axis layout).
    pub fn validate_values(self, values: &[f64], online: bool) -> Result<(), String> {
        let label = self.name();
        let expected = if online {
            &[self.state_len()][..]
        } else {
            self.offline_lens()
        };
        if !expected.contains(&values.len()) {
            return Err(format!(
                "{label}: expected {expected:?} parameter values, got {}",
                values.len()
            ));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("{label}: parameters must be finite"));
        }
        let unit = |value: f64| (0.0..=1.0).contains(&value);
        let ok = match self {
            Self::Sa => {
                values[0] >= 1.0
                    && values[1] > 0.0
                    && values[2] > 0.0
                    && values[2] < 1.0
                    && unit(values[3])
                    && unit(values[4])
                    && values[3] <= values[4]
            }
            Self::Ils => unit(values[0]) && unit(values[1]) && values[0] <= values[1],
            Self::Vns => values[0] >= 1.0 && values[1] >= 0.0,
            Self::Lns => lns_values_ok(values),
            Self::Brkga | Self::BrkgaCs => self.genetic_values_ok(values),
            Self::Pso => {
                values[0] >= 1.0 && values[1] >= 0.0 && values[2] >= 0.0 && values[3] >= 0.0
            }
            Self::Ga => values[0] >= 3.0 && unit(values[1]) && unit(values[2]),
            Self::Grasp => {
                let (start, end) = if online {
                    (values[1], values[2])
                } else {
                    (values[0], values[1])
                };
                start > 0.0 && end > 0.0 && end <= start && (!online || unit(values[0]))
            }
            Self::De => de::values_ok(values),
            Self::Ipr | Self::MultiStart => true,
        };
        if ok {
            Ok(())
        } else {
            Err(format!(
                "{label}: parameter values {values:?} violate the algorithm's constraints"
            ))
        }
    }
}

impl Spec {
    /// Validates the offline vector or every online state before a run.
    pub fn validate(&self) -> Result<(), String> {
        if self.adaptive && self.algorithm.state_len() > 0 {
            if self.states.is_empty() {
                return Err(format!(
                    "{}: online parameters contain no feasible states",
                    self.algorithm.name()
                ));
            }
            for state in &self.states {
                self.algorithm.validate_values(state, true)?;
            }
            if let ActionSpace::Adjacent { axes } = &self.action_space {
                QLearning::validate_adjacent(axes, &self.states)
                    .map_err(|message| format!("{}: {message}", self.algorithm.name()))?;
            }
            Ok(())
        } else {
            if self.action_space != ActionSpace::Unrestricted {
                return Err(format!(
                    "{}: the adjacent action space requires an adaptive search with online parameters",
                    self.algorithm.name()
                ));
            }
            self.algorithm.validate_values(&self.offline, false)
        }
    }

    /// Runs the configured algorithm until the search budget is exhausted.
    pub fn run(&self, context: &mut Context<'_, '_>) -> Result<(), Stop> {
        (self.algorithm.runner())(self, context)
    }
}

/// Online parameter selection shared by all adaptive algorithms.
pub(crate) struct Adapter {
    controller: Option<ExportedController>,
    state: usize,
    action: usize,
    schedule: Option<Schedule>,
    current: Vec<f64>,
}

impl Adapter {
    /// Builds the adapter, choosing a random initial state when adaptive.
    pub(crate) fn new(spec: &Spec, context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        if !spec.adaptive {
            return Ok(Self {
                controller: None,
                state: 0,
                action: 0,
                schedule: None,
                current: spec.offline.clone(),
            });
        }
        let controller = ExportedController::for_search(spec, context)?;
        let state = context.rng.below(controller.len());
        let current = controller.state(state).parameters.clone();
        Ok(Self {
            controller: Some(controller),
            state,
            action: 0,
            schedule: None,
            current,
        })
    }

    /// Current parameter vector.
    pub(crate) fn params(&self) -> &[f64] {
        &self.current
    }

    /// Whether Q-learning is active.
    pub(crate) fn adaptive(&self) -> bool {
        self.controller.is_some()
    }

    /// Chooses the next action and adopts its parameters; no-op when offline.
    pub(crate) fn begin(&mut self, context: &mut Context<'_, '_>) {
        if let Some(controller) = self.controller.as_mut() {
            let timing = controller.schedule(context.search);
            self.action = controller.choose_action(self.state, timing.epsilon, context.rng);
            let target = controller.state(self.state).actions[self.action];
            self.current
                .clone_from(&controller.state(target).parameters);
            self.schedule = Some(timing);
        }
    }

    /// Reward for a non-improving transition under the active schedule mode.
    pub(crate) fn reward(&self, previous_best: f64, candidate: f64) -> f64 {
        match self.controller.as_ref() {
            Some(controller) => controller.reward(previous_best, candidate),
            None => QLearning::relative_reward(previous_best, candidate),
        }
    }

    /// Finishes an epoch: reward 1 when the best strictly improved, else the relative reward of
    /// the candidate against the final best, then `finish`.
    ///
    /// # Arguments
    ///
    /// * `previous_best` - Best cost held at the start of the epoch.
    /// * `best` - Best cost held at the end of the epoch.
    /// * `candidate` - Cost compared with `best` by the non-improving reward.
    pub(crate) fn finish_epoch(&mut self, previous_best: f64, best: f64, candidate: f64) {
        let reward = if best < previous_best {
            1.0
        } else {
            self.reward(best, candidate)
        };
        self.finish(reward, previous_best, best);
    }

    /// Rewards the last action, records the epoch's best-cost change and moves to its target
    /// state; no-op when offline.
    ///
    /// # Arguments
    ///
    /// * `reward` - Reward of the transition under the active reward mode.
    /// * `previous_best` - Best cost held at the start of the epoch.
    /// * `best` - Best cost held at the end of the epoch.
    pub(crate) fn finish(&mut self, reward: f64, previous_best: f64, best: f64) {
        if let (Some(controller), Some(timing)) = (self.controller.as_mut(), self.schedule) {
            controller.observe_epoch(previous_best, best);
            let next = controller.state(self.state).actions[self.action];
            controller.update(self.state, self.action, reward, timing);
            self.state = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_rows_follow_variant_order() {
        for (index, (algorithm, _, _)) in CATALOG.iter().enumerate() {
            assert_eq!(*algorithm as usize, index);
            assert_eq!(Algorithm::parse(algorithm.name()), Some(*algorithm));
        }
        assert_eq!(Algorithm::parse("multi-start"), Some(Algorithm::MultiStart));
        assert_eq!(Algorithm::parse("brkga-cs"), Some(Algorithm::BrkgaCs));
        assert_eq!(Algorithm::parse("nope"), None);
    }
}
