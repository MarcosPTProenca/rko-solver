//! Parser for the optional run-flags tuple of the native `run` entry point.
//!
//! Objective:
//! - Accept the optional `flags` tuple of the native run call and return one normalized shape.
//!
//! Technical approach:
//! - The tuple length selects the accepted shape, from two to six elements; omitted trailing
//!   values take their defaults.
//! - Any other length, or a value that is not a tuple, is extracted as the full six-element
//!   shape so that PyO3 reports the mismatch.
//!
//! Flow (pseudocode):
//! 1. If `flags` is absent, return the defaults.
//! 2. Read the tuple length; a non-tuple counts as length zero.
//! 3. Extract the shape matching the length and fill the missing trailing values.
//!
//! Important criteria:
//! - A non-boolean reward flag fails with a PyO3 TypeError before any search starts.
//! - The fifth element is the binary epoch reward flag and the sixth is the Nelder-Mead budget;
//!   a budget of zero disables the option.
//!
//! Inputs/Outputs:
//! - Input: optional Python object holding the flags tuple.
//! - Output: `(prefill, progress_schedule, policy, collision, binary_epoch_reward, budget)`.

use pyo3::prelude::*;
use pyo3::types::PyTuple;

/// Normalized run flags: prefill, progress schedule, replacement policy, collision policy,
/// binary epoch reward flag and Nelder-Mead evaluation budget.
type RunFlags = (bool, bool, String, String, bool, u64);

/// Parses the optional run-flags tuple into one normalized shape.
///
/// Args:
///     flags (Option<&Bound<'_, PyAny>>): Optional flags tuple from Python.
///
/// Returns:
///     PyResult<RunFlags>: Normalized flags with defaults for omitted values.
///
/// Raises:
///     TypeError: When an element has the wrong type for its position.
///     ValueError: When the tuple length matches none of the accepted shapes.
pub(crate) fn parse_flags(flags: Option<&Bound<'_, PyAny>>) -> PyResult<RunFlags> {
    let Some(flags) = flags else {
        return Ok(defaults());
    };
    let length = flags.cast::<PyTuple>().map_or(0, |tuple| tuple.len());
    match length {
        2 => flags
            .extract::<(bool, bool)>()
            .map(|(a, b)| (a, b, "current".to_owned(), "keep".to_owned(), false, 0)),
        3 => flags
            .extract::<(bool, bool, String)>()
            .map(|(a, b, c)| (a, b, c, "keep".to_owned(), false, 0)),
        4 => flags
            .extract::<(bool, bool, String, String)>()
            .map(|(a, b, c, d)| (a, b, c, d, false, 0)),
        5 => flags
            .extract::<(bool, bool, String, String, bool)>()
            .map(|(a, b, c, d, e)| (a, b, c, d, e, 0)),
        _ => flags.extract::<RunFlags>(),
    }
}

/// Returns the defaults used when no flags tuple is supplied.
fn defaults() -> RunFlags {
    (
        false,
        false,
        "current".to_owned(),
        "keep".to_owned(),
        false,
        0,
    )
}
