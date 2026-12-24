//! Parsing of the opt-in DE run flags in the native `flags` tuple.
//!
//! Objective:
//! - Read the two experimental DE settings, Metropolis selection and best-trial refinement,
//!   from fixed positions of the Python flags tuple.
//!
//! Technical approach:
//! - Position 31 holds `metropolis` and position 32 holds `best_refinement`; both are booleans
//!   that default to `false` when the tuple is shorter.
//! - Element types are checked by extraction, so a wrong type is reported as a `TypeError`.
//!
//! Flow (pseudocode):
//! 1. Read the boolean at position 31 with default `false`.
//! 2. Read the boolean at position 32 with default `false`.
//! 3. Return the pair as `DeOptions`.
//!
//! Important criteria:
//! - Shorter tuples keep the legacy greedy DE selection without refinement.
//!
//! Inputs/Outputs:
//! - Input: the validated flags tuple.
//! - Output: `DeOptions` for the portfolio configuration.

use crate::flags::field;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rko_core::mh::de::DeOptions;

/// Reads positions 31 and 32 of the flags tuple as the DE options.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// `DeOptions` with `metropolis` from position 31 and `best_refinement` from position 32.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but is not a boolean.
pub(crate) fn read_de_options(tuple: &Bound<'_, PyTuple>) -> PyResult<DeOptions> {
    Ok(DeOptions {
        metropolis: field(tuple, 31, false)?,
        best_refinement: field(tuple, 32, false)?,
    })
}
