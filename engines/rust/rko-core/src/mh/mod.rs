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
pub mod ga;
pub mod grasp;
pub mod grasp_rcl;
pub mod ils;
pub mod ipr;
mod ipr_paths;
pub mod lns;
pub mod multi_start;
mod population;
pub mod pso;
pub mod pso_restart;
pub mod sa;
pub mod sa_cycle;
pub mod sa_temperature;
pub mod vns;

use crate::boundary::Boundary;
use crate::nm_exchange::{ExchangeEnv, ExchangeTarget, NmExchangeGate, PoolReadReason};
use crate::operators::{NelderMead, Shaker};
use crate::pool::Pool;
use crate::pool_credit::PublicationStamp;
use crate::qlearning::{ActionSpace, ExportedController, QLearning, Schedule};
use crate::rng::Rng;
use crate::search::{Search, Stop};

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
}

impl Algorithm {
    /// Canonical display name, matching the Python registry.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Sa => "SA",
            Self::Ils => "ILS",
            Self::Vns => "VNS",
            Self::Lns => "LNS",
            Self::Brkga => "BRKGA",
            Self::BrkgaCs => "BRKGA_CS",
            Self::Pso => "PSO",
            Self::Ga => "GA",
            Self::Grasp => "GRASP",
            Self::Ipr => "IPR",
            Self::MultiStart => "MultiStart",
        }
    }

    /// Parses a name case-insensitively, accepting `-` or `_` separators.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_uppercase().replace('-', "_").as_str() {
            "SA" => Some(Self::Sa),
            "ILS" => Some(Self::Ils),
            "VNS" => Some(Self::Vns),
            "LNS" => Some(Self::Lns),
            "BRKGA" => Some(Self::Brkga),
            "BRKGA_CS" => Some(Self::BrkgaCs),
            "PSO" => Some(Self::Pso),
            "GA" => Some(Self::Ga),
            "GRASP" => Some(Self::Grasp),
            "IPR" => Some(Self::Ipr),
            "MULTISTART" | "MULTI_START" => Some(Self::MultiStart),
            _ => None,
        }
    }

    /// Every implemented algorithm in canonical order.
    #[must_use]
    pub fn all() -> [Self; 11] {
        [
            Self::Sa,
            Self::Ils,
            Self::Vns,
            Self::Lns,
            Self::Brkga,
            Self::BrkgaCs,
            Self::Pso,
            Self::Ga,
            Self::Grasp,
            Self::Ipr,
            Self::MultiStart,
        ]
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
    /// Opt-in RKO 3.0 path-relinking strategy of the IPR search.
    pub ipr_options: ipr::IprOptions,
    /// Opt-in per-method RVND intensification; `NelderMead` keeps the legacy refinement.
    pub candidate_intensification: crate::local_search::CandidateIntensification,
    /// Per-worker interval gate for cooperative Nelder-Mead information exchange.
    pub nm_exchange: NmExchangeGate,
    /// Opt-in RKO 3.0 SA cycle Q-learning, improving-level RVND, and cycle restart settings.
    pub sa_cycle: sa_cycle::SaCycleOptions,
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

    /// Returns whether interval-gated Nelder-Mead information exchange is enabled.
    #[inline]
    #[must_use]
    pub fn nm_exchange_enabled(&self) -> bool {
        self.nm_exchange.is_enabled()
    }

    /// Evaluates the per-worker Nelder-Mead exchange gate and runs `searcher` when authorized.
    ///
    /// # Arguments
    ///
    /// * `searcher` - Owned Nelder-Mead searcher of the calling metaheuristic.
    /// * `keys` - Candidate keys updated in place when Nelder-Mead strictly improves them.
    /// * `cost` - Objective value of `keys`.
    /// * `improved` - Whether the caller observed a strict improvement in the current step.
    ///
    /// # Returns
    ///
    /// `Ok(Some((refined_cost, reason)))` when the gate ran Nelder-Mead, or `Ok(None)` when skipped.
    ///
    /// # Errors
    ///
    /// Returns `Stop` when the search stops or observes a non-finite cost.
    pub fn try_nm_exchange(
        &mut self,
        searcher: &mut NelderMead,
        keys: &mut [f64],
        cost: f64,
        improved: bool,
    ) -> Result<Option<(f64, PoolReadReason)>, Stop> {
        let target = ExchangeTarget {
            searcher,
            keys,
            cost,
            improved,
        };
        let env = ExchangeEnv {
            search: self.search,
            pool: self.pool,
            rng: self.rng,
        };
        self.nm_exchange.try_exchange(target, env)
    }

    /// Runs a gated Nelder-Mead exchange when enabled, updating `current_cost`, `best_cost` and
    /// publishing strict improvements to the shared pool; returns `Ok(false)` when disabled.
    ///
    /// # Errors
    ///
    /// Returns `Stop` when the search stops or observes a non-finite cost.
    pub fn exchange_incumbent(
        &mut self,
        searcher: &mut NelderMead,
        keys: &mut [f64],
        costs: (&mut f64, &mut f64),
        improved: bool,
    ) -> Result<bool, Stop> {
        if !self.nm_exchange.is_enabled() {
            return Ok(false);
        }
        let (current_cost, best_cost) = costs;
        let Some((refined_cost, _)) =
            self.try_nm_exchange(searcher, keys, *current_cost, improved)?
        else {
            return Ok(false);
        };
        *current_cost = refined_cost;
        if refined_cost < *best_cost {
            *best_cost = refined_cost;
            self.publish(*best_cost, keys);
            return Ok(true);
        }
        Ok(false)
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
            Self::Lns => {
                unit(values[0])
                    && unit(values[1])
                    && values[0] <= values[1]
                    && values[2] > 0.0
                    && values[3] > 0.0
                    && values[3] < 1.0
            }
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
        match self.algorithm {
            Algorithm::Sa => sa::run(self, context),
            Algorithm::Ils => ils::run(self, context),
            Algorithm::Vns => vns::run(self, context),
            Algorithm::Lns => lns::run(self, context),
            Algorithm::Brkga => brkga::run(self, context),
            Algorithm::BrkgaCs => brkga_cs::run(self, context),
            Algorithm::Pso => pso::run(self, context),
            Algorithm::Ga => ga::run(self, context),
            Algorithm::Grasp => grasp::run(self, context),
            Algorithm::Ipr => ipr::run(self, context),
            Algorithm::MultiStart => multi_start::run(self, context),
        }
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
