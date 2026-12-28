//! Private inspection of the configuration the run flags decode to.
//!
//! Objective:
//! - Let the Python slot tests observe which `Config` fields a flags tuple reaches, without
//!   running a search or embedding an interpreter in cargo tests.
//!
//! Technical approach:
//! - Parse the tuple with the same `parse_flags` and `apply_to` calls as `run` and return the
//!   pretty `Debug` form of the resulting `Config`.
//!
//! Flow (pseudocode):
//! 1. Parse the flags.
//! 2. Apply them onto a default `Config`.
//! 3. Return its `Debug` text.
//!
//! Important criteria:
//! - Private test hook: the text format is not a stable interface.
//!
//! Inputs/Outputs:
//! - Input: an optional Python flags tuple.
//! - Output: the `Debug` text, or the error `run` would raise while reading the flags.

use super::parse_flags;
use pyo3::prelude::*;
use rko_core::engine::Config;

/// Returns the pretty `Debug` form of the `Config` decoded from a flags tuple.
///
/// # Arguments
///
/// * `flags` - Flags tuple as passed to `run`, or `None` for the defaults.
///
/// # Returns
///
/// The `Debug` text of the default `Config` with the flags applied.
///
/// # Errors
///
/// Returns the PyO3 `TypeError` or `ValueError` raised by flag parsing.
#[pyfunction]
#[pyo3(name = "_parsed_flags_debug", signature = (flags=None))]
pub(crate) fn parsed_flags_debug(flags: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    let mut config = Config::default();
    parse_flags(flags)?.apply_to(&mut config)?;
    Ok(format!("{config:#?}"))
}
