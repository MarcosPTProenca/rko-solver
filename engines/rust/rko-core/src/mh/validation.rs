//! Consistency checks of a `Spec` before a search starts.
//!
//! Objective:
//! - Reject a `Spec` whose offline vector, online states, action graph or algorithm/control
//!   combination cannot be run, before any evaluation is spent.
//!
//! Technical approach:
//! - Adaptive specs with online states validate every state against the algorithm's domain and
//!   the adjacent action graph; offline specs validate the single offline vector.
//! - E-ILS is offline-only: adaptive control and non-`Unrestricted` action spaces are refused.
//!
//! Flow (pseudocode):
//! 1. If the spec is adaptive with online states, run `validate_online`.
//! 2. Otherwise run `validate_offline`.
//! 3. Each check returns the first violated constraint as a message.
//!
//! Important criteria:
//! - Validation is pure and performs no search evaluation or clock read.
//! - The first failing constraint is reported; success means every constraint holds.
//!
//! Inputs/Outputs:
//! - Input: a `Spec` reference.
//! - Output: `Result<(), String>`; `Err` carries the violated constraint.

use super::{Algorithm, Spec};
use crate::qlearning::{ActionSpace, QLearning};

impl Spec {
    /// Validates the offline vector or every online state before a run.
    pub fn validate(&self) -> Result<(), String> {
        if self.adaptive && self.algorithm.state_len() > 0 {
            self.validate_online()
        } else {
            self.validate_offline()
        }
    }

    /// Checks every online state and the adjacent action graph of an adaptive search.
    fn validate_online(&self) -> Result<(), String> {
        if self.states.is_empty() {
            return Err(format!(
                "{}: online parameters contain no feasible states",
                self.algorithm.name()
            ));
        }
        self.states
            .iter()
            .try_for_each(|state| self.algorithm.validate_values(state, true))?;
        if self.algorithm == Algorithm::Eda && !self.offline.is_empty() {
            self.algorithm.validate_values(&self.offline, false)?;
        }
        if let ActionSpace::Adjacent { axes } = &self.action_space {
            return QLearning::validate_adjacent(axes, &self.states)
                .map_err(|message| format!("{}: {message}", self.algorithm.name()));
        }
        Ok(())
    }

    /// Checks the offline vector, refusing online control for E-ILS and any adjacent action space.
    fn validate_offline(&self) -> Result<(), String> {
        if self.adaptive && self.algorithm == Algorithm::Eils {
            return Err(
                "EILS: online (Q-learning) control is not supported; use offline parameters"
                    .to_owned(),
            );
        }
        if self.action_space != ActionSpace::Unrestricted {
            return Err(format!(
                "{}: the adjacent action space requires an adaptive search with online parameters",
                self.algorithm.name()
            ));
        }
        self.algorithm.validate_values(&self.offline, false)
    }
}
