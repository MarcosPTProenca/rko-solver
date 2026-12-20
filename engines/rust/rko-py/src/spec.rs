//! Conversion of Python search specifications into `rko_core::mh::Spec` values.
//!
//! Objective:
//! - Accept the per-algorithm specification tuple sent by the Python runner and build the
//!   engine's `Spec`, including the optional Q-learning action space.
//!
//! Technical approach:
//! - `SpecInput` extracts the five-element tuple `(name, offline, states, adaptive,
//!   adjacent_axes)` and falls back to the legacy four-element tuple, read as unrestricted.
//! - `parse_specs` resolves the algorithm name and maps `adjacent_axes` to `ActionSpace`.
//!
//! Flow (pseudocode):
//! 1. Try the five-element tuple; otherwise extract four elements and set no axes.
//! 2. Parse the algorithm name or raise `ValueError`.
//! 3. `Some(axes)` becomes `ActionSpace::Adjacent`, `None` becomes `ActionSpace::Unrestricted`.
//!
//! Important criteria:
//! - Grid and state validation stays in `Spec::validate`; this module only converts types.
//!
//! Inputs/Outputs:
//! - Input: Python sequences of specification tuples.
//! - Output: `Vec<Spec>` or a Python `ValueError`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rko_core::mh::{Algorithm, Spec};
use rko_core::qlearning::ActionSpace;

/// `(name, offline, states, adaptive, adjacent_axes)`; `adjacent_axes` is `None` for the
/// unrestricted action space and the full grid axes for the adjacent one.
type SpecTuple = (String, Vec<f64>, Vec<Vec<f64>>, bool, Option<Vec<Vec<f64>>>);

/// One Python specification, accepting the legacy four-element tuple as unrestricted.
pub(crate) struct SpecInput(SpecTuple);

impl<'a, 'py> FromPyObject<'a, 'py> for SpecInput {
    type Error = PyErr;

    fn extract(borrowed: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let object = borrowed.to_owned();
        if let Ok(full) = object.extract::<SpecTuple>() {
            return Ok(Self(full));
        }
        let (name, offline, states, adaptive) =
            object.extract::<(String, Vec<f64>, Vec<Vec<f64>>, bool)>()?;
        Ok(Self((name, offline, states, adaptive, None)))
    }
}

/// Converts Python specification tuples into engine specs.
///
/// # Errors
///
/// Returns a Python `ValueError` for an unknown algorithm name.
pub(crate) fn parse_specs(specs: Vec<SpecInput>) -> PyResult<Vec<Spec>> {
    specs
        .into_iter()
        .map(
            |SpecInput((name, offline, states, adaptive, adjacent_axes))| {
                let algorithm = Algorithm::parse(&name)
                    .ok_or_else(|| PyValueError::new_err(format!("Unknown algorithm: {name}")))?;
                let action_space = match adjacent_axes {
                    Some(axes) => ActionSpace::Adjacent { axes },
                    None => ActionSpace::Unrestricted,
                };
                Ok(Spec {
                    algorithm,
                    offline,
                    states,
                    adaptive,
                    action_space,
                })
            },
        )
        .collect()
}
