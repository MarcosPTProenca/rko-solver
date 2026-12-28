//! Q-learning controller for online parameter adaptation.
//!
//! Objective:
//! - Choose metaheuristic parameter vectors during a search by learning, over a
//!   discrete state graph, which single-axis moves lead to improvements.
//!
//! Technical approach:
//! - Each feasible Cartesian parameter combination is a state. The default `Unrestricted`
//!   policy links every pair of states that differ in at most one axis (legacy).
//! - The opt-in `Adjacent` policy links a state only to itself and to the states one sorted
//!   distinct grid position away along one axis; infeasible positions are never skipped, so an
//!   action never jumps over a hole. Each state has at most `2m + 1` actions for `m` axes.
//!   Adjacency is found through mixed-radix grid codes and a sorted index, not all pairs.
//! - Initial Q-values are uniform in `[0.005, 0.01)`; selection is epsilon-greedy with
//!   a cosine schedule that restarts every tenth of the search progress with a lower ceiling.
//! - Progress is `max(elapsed / horizon, evaluations / max_evaluations)` in `[0, 1]`, so the
//!   schedule is the same for a 2 s and a 100 s run and for runs bounded only by evaluations.
//! - Rewards are 1 for a strict improvement and otherwise `-min(1, (candidate - previous) /
//!   max(|previous|, |candidate|))`, which does not depend on the scale of the objective.
//! - Opt-in `binary_reward` replaces the penalty by 0: an epoch earns 1 only for a strict
//!   improvement of the algorithm-local best at its start, and 0 otherwise.
//! - Opt-in Q-table snapshots (`snapshot`, `exchange`) export the final Q-values of an adaptive
//!   search and import them into a later search of the same algorithm and grid; the default never
//!   reads or writes a table.
//! - The default (`progress_schedule` false) is the legacy whole-second window and the fixed
//!   reward scale of 1; the progress schedule, scale-free reward and binary reward are opt-in.
//! - Opt-in `improvement_schedule` drives epsilon from the epochs instead of the clock: it starts
//!   at 0.95 and each epoch that strictly improves the best cost multiplies it by `1 - delta`,
//!   where `delta` is the relative best improvement capped at 0.1; epsilon never drops below 0.1.
//!   The learning factor keeps the progress decay; restart counters and rewards are untouched.
//!
//! Flow (pseudocode):
//! 1. Build states and their actions from the filtered grid (all pairs, or grid neighbours).
//! 2. Per decision: update epsilon/learning factor from progress, pick an action, adopt its state.
//! 3. After observing the outcome, apply the Bellman update to that action.
//!
//! Important criteria:
//! - The greedy action is the first maximum after every update.
//! - Learning factor decays linearly with progress to 0.1; discount factor is 0.8.
//! - Epsilon ceiling drops by 0.1 for every tenth of progress crossed, down to 0.1.
//!
//! Inputs/Outputs:
//! - Input: feasible parameter vectors, the time horizon, search progress and an `Rng`.
//! - Output: chosen state indices, learning factors and updated Q-values.
//!
//! References:
//! - `docs/references.md, section q-learning-parameter-control`.

use crate::mh::Context;
use crate::mh::Spec;
use crate::rng::Rng;
use crate::search::Search;
use crate::search::Stop;

/// Number of epsilon restart windows per search horizon (each spans a tenth of progress).
mod adjacent;

pub use adjacent::GraphStats;
mod exchange;
mod snapshot;

pub use exchange::{ExportSlot, ExportedController, QTableExchange};
pub use snapshot::{Provenance, QTableSnapshot, SCHEMA_LINE, SnapshotState};

const RESTART_WINDOWS: f64 = 10.0;

/// Epsilon ceiling of the improvement schedule before any epoch is observed.
pub const IMPROVEMENT_START_EPSILON: f64 = 0.95;

/// Largest relative best improvement that one epoch can contribute to the improvement schedule.
pub const IMPROVEMENT_DELTA_CAP: f64 = 0.1;

/// Smallest cost scale used as a divisor by the scale-free reward.
pub const REWARD_SCALE_FLOOR: f64 = f64::MIN_POSITIVE;

/// Action policy of the Q-learning graph; the default keeps the legacy unrestricted links.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ActionSpace {
    /// Link every pair of states that differ in at most one parameter.
    #[default]
    Unrestricted,
    /// Stay, or move one parameter one sorted distinct grid position up or down.
    Adjacent {
        /// Values of each axis of the full grid, in any order; duplicates are collapsed.
        axes: Vec<Vec<f64>>,
    },
}

/// Parameter vector with its outgoing actions and Q-values.
#[derive(Clone, Debug)]
pub struct QState {
    /// Parameter values in axis order.
    pub parameters: Vec<f64>,
    /// Destination state of each action.
    pub actions: Vec<usize>,
    /// Q-value of each action.
    pub q: Vec<f64>,
    /// Largest Q-value among actions.
    pub max_q: f64,
    /// Index of the first action holding `max_q`.
    pub max_action: usize,
}

/// Exploration and learning schedule produced for one decision.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    /// Exploration probability.
    pub epsilon: f64,
    /// Learning factor.
    pub learning: f64,
    /// Discount factor.
    pub discount: f64,
}

/// Q-learning state graph and schedule.
#[derive(Clone, Debug)]
pub struct QLearning {
    states: Vec<QState>,
    epsilon_max: f64,
    epsilon_min: f64,
    restart: usize,
    horizon: f64,
    window: usize,
    progress_schedule: bool,
    binary_reward: bool,
    improvement_schedule: bool,
    improvement_epsilon: f64,
}

impl QLearning {
    /// Enumerates the Cartesian product of `axes`, keeping combinations accepted by `keep`.
    #[must_use]
    pub fn grid_states(axes: &[Vec<f64>], keep: impl Fn(&[f64]) -> bool) -> Vec<Vec<f64>> {
        let mut states = Vec::new();
        if axes.is_empty() || axes.iter().any(Vec::is_empty) {
            return states;
        }
        let mut counters = vec![0_usize; axes.len()];
        loop {
            let candidate: Vec<f64> = counters
                .iter()
                .zip(axes)
                .map(|(&index, axis)| axis[index])
                .collect();
            if keep(&candidate) {
                states.push(candidate);
            }
            let mut position = axes.len();
            loop {
                if position == 0 {
                    return states;
                }
                position -= 1;
                counters[position] += 1;
                if counters[position] < axes[position].len() {
                    break;
                }
                counters[position] = 0;
            }
        }
    }

    /// Builds the graph over `parameters` with the legacy unrestricted policy.
    ///
    /// # Errors
    ///
    /// Returns a message when `parameters` is empty.
    pub fn new(parameters: Vec<Vec<f64>>, horizon: f64, rng: &mut Rng) -> Result<Self, String> {
        if parameters.is_empty() {
            return Err("Online parameters contain no feasible states.".to_owned());
        }
        let mut states: Vec<QState> = parameters
            .iter()
            .map(|values| QState {
                parameters: values.clone(),
                actions: Vec::new(),
                q: Vec::new(),
                max_q: 0.0,
                max_action: 0,
            })
            .collect();
        for from in 0..states.len() {
            for to in 0..states.len() {
                let distance = parameters[from]
                    .iter()
                    .zip(&parameters[to])
                    .filter(|(left, right)| left != right)
                    .count();
                if distance <= 1 {
                    let initial = rng.uniform(0.005, 0.01);
                    let state = &mut states[from];
                    state.actions.push(to);
                    state.q.push(initial);
                    if initial > state.max_q {
                        state.max_q = initial;
                        state.max_action = state.actions.len() - 1;
                    }
                }
            }
        }
        Ok(Self::from_graph(states, horizon))
    }

    /// Wraps finished states with the default schedule and the legacy whole-second window.
    fn from_graph(states: Vec<QState>, horizon: f64) -> Self {
        Self {
            states,
            epsilon_max: 1.0,
            epsilon_min: 0.1,
            restart: 1,
            horizon,
            window: ((horizon * 0.1) as usize).max(1),
            progress_schedule: false,
            binary_reward: false,
            improvement_schedule: false,
            improvement_epsilon: IMPROVEMENT_START_EPSILON,
        }
    }

    /// Builds the controller of one search from its spec, honouring its action policy and the
    /// context's schedule mode.
    ///
    /// # Errors
    ///
    /// Returns `Stop::InvalidCost` when the spec holds no feasible online state or an invalid
    /// adjacent grid; `Spec::validate` rejects those before any search starts.
    pub fn for_context(spec: &Spec, context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        let mut controller = Self::from_spec(spec, context.search.budget(), context.rng)
            .map_err(|_| Stop::InvalidCost)?;
        if let Some(snapshot) = context.search.qtable().import_for(spec.algorithm) {
            controller.load(snapshot).map_err(|_| Stop::InvalidCost)?;
        }
        Ok(controller
            .with_progress_schedule(context.progress_schedule)
            .with_binary_reward(context.binary_epoch_reward)
            .with_improvement_schedule(context.improvement_schedule))
    }

    /// Builds the graph of a spec with its action policy and fresh uniform initial Q-values,
    /// without applying any import.
    ///
    /// # Arguments
    ///
    /// * `spec` - Search specification whose feasible states and action policy define the graph.
    /// * `horizon` - Search budget in seconds used by the epsilon restart window.
    /// * `rng` - Stream that draws the initial Q-values.
    ///
    /// # Returns
    ///
    /// The controller with the legacy default schedule.
    ///
    /// # Errors
    ///
    /// Returns a message when the spec has no feasible state or an invalid adjacent grid.
    pub fn from_spec(spec: &Spec, horizon: f64, rng: &mut Rng) -> Result<Self, String> {
        let states = spec.states.clone();
        match &spec.action_space {
            ActionSpace::Unrestricted => Self::new(states, horizon, rng),
            ActionSpace::Adjacent { axes } => Self::new_adjacent(axes, states, horizon, rng),
        }
    }

    /// Selects the progress schedule and scale-free reward; false keeps the legacy mode.
    #[must_use]
    pub fn with_progress_schedule(mut self, progress_schedule: bool) -> Self {
        self.progress_schedule = progress_schedule;
        self
    }

    /// Selects the binary epoch reward; false keeps the magnitude reward of the active schedule.
    #[must_use]
    pub fn with_binary_reward(mut self, binary_reward: bool) -> Self {
        self.binary_reward = binary_reward;
        self
    }

    /// Selects the improvement-driven epsilon; false keeps the clock-based or progress schedule.
    #[must_use]
    pub fn with_improvement_schedule(mut self, improvement_schedule: bool) -> Self {
        self.improvement_schedule = improvement_schedule;
        self
    }

    /// Records one epoch of the improvement schedule and decays epsilon when the best improved.
    ///
    /// The decay is `epsilon := max(epsilon_min, epsilon * (1 - delta))`, where `delta` is the
    /// relative improvement `(previous - candidate) / |previous|` capped at `IMPROVEMENT_DELTA_CAP`.
    /// A previous cost below `REWARD_SCALE_FLOOR` in magnitude has no relative scale and uses the
    /// cap. Equal or worse costs and nonfinite values leave epsilon unchanged; so does any call
    /// while the improvement schedule is off.
    ///
    /// # Arguments
    ///
    /// * `previous_best` - Best cost held at the start of the epoch.
    /// * `candidate` - Best cost held at the end of the epoch.
    pub fn observe_epoch(&mut self, previous_best: f64, candidate: f64) {
        if !self.improvement_schedule
            || !previous_best.is_finite()
            || !candidate.is_finite()
            || candidate >= previous_best
        {
            return;
        }
        let delta = if previous_best.abs() < REWARD_SCALE_FLOOR {
            IMPROVEMENT_DELTA_CAP
        } else {
            ((previous_best - candidate) / previous_best.abs()).min(IMPROVEMENT_DELTA_CAP)
        };
        self.improvement_epsilon = (self.improvement_epsilon * (1.0 - delta)).max(self.epsilon_min);
    }

    /// Number of states.
    #[must_use]
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Whether the graph has no states.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Read access to a state.
    #[must_use]
    pub fn state(&self, index: usize) -> &QState {
        &self.states[index]
    }

    /// Computes the schedule of one decision from the search clock and evaluation counter.
    pub fn schedule(&mut self, search: &Search<'_>) -> Schedule {
        self.schedule_at(search.elapsed(), search.progress())
    }

    /// Computes epsilon, learning and discount factors for one decision.
    ///
    /// # Arguments
    ///
    /// * `elapsed` - Seconds since the search started; used only by the legacy schedule.
    /// * `progress` - Search progress in `[0, 1]`; values outside are clamped.
    pub fn schedule_at(&mut self, elapsed: f64, progress: f64) -> Schedule {
        if self.improvement_schedule {
            return Schedule {
                epsilon: self.improvement_epsilon,
                learning: 1.0 - 0.9 * progress.clamp(0.0, 1.0),
                discount: 0.8,
            };
        }
        if !self.progress_schedule {
            return self.legacy_schedule(elapsed);
        }
        let scaled = progress.clamp(0.0, 1.0) * RESTART_WINDOWS;
        while self.restart as f64 <= scaled {
            self.restart += 1;
            self.epsilon_max = (self.epsilon_max - 0.1).max(self.epsilon_min);
        }
        let phase = scaled.fract();
        let epsilon = self.epsilon_min
            + 0.5
                * (self.epsilon_max - self.epsilon_min)
                * (1.0 + (phase * std::f64::consts::PI).cos());
        Schedule {
            epsilon,
            learning: 1.0 - 0.9 * progress.clamp(0.0, 1.0),
            discount: 0.8,
        }
    }

    /// Earlier schedule: whole-second restart windows of a tenth of the horizon.
    fn legacy_schedule(&mut self, elapsed: f64) -> Schedule {
        self.window = ((self.horizon * 0.1) as usize).max(1);
        let epsilon = if elapsed >= (self.restart * self.window) as f64 {
            self.restart += 1;
            self.epsilon_max = (self.epsilon_max - 0.1).max(self.epsilon_min);
            self.epsilon_max
        } else {
            let phase = ((elapsed as usize) % self.window) as f64 / self.window as f64;
            self.epsilon_min
                + 0.5
                    * (self.epsilon_max - self.epsilon_min)
                    * (1.0 + (phase * std::f64::consts::PI).cos())
        };
        let learning = if self.horizon > 0.0 {
            1.0 - 0.9 * elapsed / self.horizon
        } else {
            1.0
        };
        Schedule {
            epsilon,
            learning,
            discount: 0.8,
        }
    }

    /// Selects an action index of `state` with an epsilon-greedy policy.
    pub fn choose_action(&self, state: usize, epsilon: f64, rng: &mut Rng) -> usize {
        let node = &self.states[state];
        if rng.f64() <= 1.0 - epsilon {
            node.max_action
        } else {
            rng.below(node.actions.len())
        }
    }

    /// Applies the Bellman update to `(state, action)`.
    pub fn update(&mut self, state: usize, action: usize, reward: f64, schedule: Schedule) {
        let next = self.states[state].actions[action];
        let next_max = self.states[next].max_q;
        let node = &mut self.states[state];
        let old = node.q[action];
        node.q[action] = old + schedule.learning * (reward + schedule.discount * next_max - old);
        let mut best = 0;
        for (index, &value) in node.q.iter().enumerate() {
            if value > node.q[best] {
                best = index;
            }
        }
        node.max_action = best;
        node.max_q = node.q[best];
    }

    /// Reward for strict improvement, or a scale-free penalty in `[-1, 0]` otherwise.
    ///
    /// The penalty is `-min(1, (candidate - previous) / max(|previous|, |candidate|))`, so it
    /// depends only on the relative worsening and is zero when the costs are equal.
    #[must_use]
    pub fn progress_reward(previous_best: f64, candidate: f64) -> f64 {
        if candidate < previous_best {
            return 1.0;
        }
        if candidate == previous_best {
            return 0.0;
        }
        let scale = previous_best
            .abs()
            .max(candidate.abs())
            .max(REWARD_SCALE_FLOOR);
        -((candidate - previous_best) / scale).min(1.0)
    }

    /// Binary epoch reward: 1 for a strict improvement of `previous_best`, otherwise 0.
    ///
    /// Ties and worsening candidates earn 0, and the rule depends only on the sign of the
    /// difference, so negative and zero objectives are ranked exactly as positive ones.
    #[must_use]
    pub fn binary_epoch_reward(previous_best: f64, candidate: f64) -> f64 {
        if candidate < previous_best { 1.0 } else { 0.0 }
    }

    /// Earlier reward: improvement is 1, otherwise the difference over `max(|a|, |b|, 1)`.
    #[must_use]
    pub fn relative_reward(previous_best: f64, candidate: f64) -> f64 {
        if candidate < previous_best {
            return 1.0;
        }
        let scale = previous_best.abs().max(candidate.abs()).max(1.0);
        (previous_best / scale - candidate / scale).max(-1.0)
    }

    /// Reward of one epoch: 1 when the best strictly improved, else `reward(best, candidate)`.
    #[must_use]
    pub fn epoch_reward(&self, previous_best: f64, best: f64, candidate: f64) -> f64 {
        if best < previous_best {
            1.0
        } else {
            self.reward(best, candidate)
        }
    }

    /// Reward under the active mode.
    #[must_use]
    pub fn reward(&self, previous_best: f64, candidate: f64) -> f64 {
        if self.binary_reward {
            Self::binary_epoch_reward(previous_best, candidate)
        } else if self.progress_schedule {
            Self::progress_reward(previous_best, candidate)
        } else {
            Self::relative_reward(previous_best, candidate)
        }
    }
}

#[cfg(test)]
mod tests;
