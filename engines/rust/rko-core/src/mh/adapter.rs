//! Online parameter selection shared by the adaptive metaheuristics.
//!
//! # Objective
//! - Give every search one way to read fixed parameters or let Q-learning choose them.
//!
//! # Technical approach
//! - A fixed search keeps its offline vector; an adaptive one follows a controller over the
//!   grid states and rewards it after each epoch.
//!
//! # Flow (pseudocode)
//! 1. Build the adapter from the spec.
//! 2. At each epoch select an action, run with its parameters and report the reward.
//!
//! # Criteria
//! - A fixed search draws no random number for parameter selection.
//!
//! # Inputs/Outputs
//! - Input: a `Spec`, the search `Context` and the objective values of each epoch.
//! - Output: the parameter vector in force.

use super::{Context, Spec};
use crate::qlearning::{ExportedController, QLearning, Schedule};
use crate::search::Stop;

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
