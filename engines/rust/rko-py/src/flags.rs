//! Parsing of the positional run flags accepted by the native `run` entry point.
//!
//! Objective:
//! - Turn the optional Python flags tuple into typed option values, keeping every
//!   documented shorter shape working.
//!
//! Technical approach:
//! - Require a tuple of two to nine elements and read each position with `field`, which
//!   falls back to the default when the tuple is shorter than that position.
//! - Element types are checked by extraction, so a wrong type is reported as a `TypeError`.
//! - The fifth element is the binary epoch reward flag; the sixth is the shake move-set name;
//!   the seventh is the cooperative Nelder-Mead evaluation budget, where `0` disables it; the
//!   eighth and ninth are the blending kernel name and mutation rate.
//!
//! Flow (pseudocode):
//! 1. A missing flags argument yields the defaults.
//! 2. Reject any value that is not a tuple, and any tuple outside two to nine elements.
//! 3. Read positions 0 to 8 with their defaults and return the flags tuple.
//!
//! Important criteria:
//! - Shorter tuples keep the defaults, so existing callers are unaffected.
//! - Name validation happens later, in the typed parsers of `lib.rs`.
//!
//! Inputs/Outputs:
//! - Input: an optional Python object holding the flags tuple.
//! - Output: `(prefill, progress_schedule, policy, collision, binary_epoch_reward, shake, nelder_mead_budget, blend_kernel, blend_mutation_rate)`.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

/// Parsed run flags as `(prefill, progress_schedule, policy, collision, binary_epoch_reward, shake, nelder_mead_budget, blend_kernel, blend_mutation_rate)`.
pub(crate) type RunFlags = (bool, bool, String, String, bool, String, u64, String, f64);

/// Parses run flags: `(prefill, progress_schedule)`, optionally followed by a replacement
/// policy name, a prefill collision policy name, the binary epoch reward flag, a shake
/// move-set name and the Nelder-Mead evaluation budget.
///
/// # Arguments
///
/// * `flags` - Tuple of two to nine elements, or `None` for the defaults.
///
/// # Returns
///
/// The parsed `RunFlags`; the policy defaults to `current`, the collision policy to `keep`,
/// the binary epoch reward to `false`, the shake set to `classic` and the budget to `0`.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the value is not a tuple, its length is outside two to nine,
/// or an element has the wrong type.
pub(crate) fn parse_flags(flags: Option<&Bound<'_, PyAny>>) -> PyResult<RunFlags> {
    let Some(flags) = flags else {
        return Ok(defaults(false, false));
    };
    let tuple = checked_tuple(flags)?;
    let (prefill, progress, policy, collision) = read_head(&tuple)?;
    let (binary, shake, budget) = read_tail(&tuple)?;
    let (kernel, rate) = read_blend(&tuple)?;
    Ok((
        prefill, progress, policy, collision, binary, shake, budget, kernel, rate,
    ))
}

/// Reads the first four flags positions, using their defaults when the tuple is shorter.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The prefill flag, the progress flag, the replacement policy and the collision policy.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but has the wrong type.
fn read_head(tuple: &Bound<'_, PyTuple>) -> PyResult<(bool, bool, String, String)> {
    Ok((
        field(tuple, 0, false)?,
        field(tuple, 1, false)?,
        field(tuple, 2, "current".to_owned())?,
        field(tuple, 3, "keep".to_owned())?,
    ))
}

/// Reads the fifth, sixth and seventh flags positions, using their defaults when the tuple is shorter.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The binary epoch reward flag, the shake move-set name and the Nelder-Mead budget.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but has the wrong type.
fn read_tail(tuple: &Bound<'_, PyTuple>) -> PyResult<(bool, String, u64)> {
    Ok((
        field(tuple, 4, false)?,
        field(tuple, 5, "classic".to_owned())?,
        field(tuple, 6, 0_u64)?,
    ))
}

/// Reads the eighth and ninth flags positions, using the dense kernel and the default rate
/// when the tuple is shorter.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
///
/// # Returns
///
/// The blending kernel name and the per-gene mutation rate.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when an element exists but has the wrong type.
fn read_blend(tuple: &Bound<'_, PyTuple>) -> PyResult<(String, f64)> {
    Ok((
        field(tuple, 7, "dense".to_owned())?,
        field(tuple, 8, rko_core::operators::DEFAULT_BLEND_MUTATION_RATE)?,
    ))
}

/// Casts the flags value to a tuple and checks that it has two to nine elements.
///
/// # Arguments
///
/// * `flags` - Python object supplied as the flags argument.
///
/// # Returns
///
/// The same object as a tuple.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the value is not a tuple or its length is outside two to nine.
fn checked_tuple<'py>(flags: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let tuple = flags.cast::<PyTuple>()?.clone();
    if (2..=9).contains(&tuple.len()) {
        Ok(tuple)
    } else {
        Err(PyTypeError::new_err(format!(
            "run flags must be a tuple of 2 to 9 elements, got {}",
            tuple.len()
        )))
    }
}

/// Extracts one position of the flags tuple, or returns the default when it is absent.
///
/// # Arguments
///
/// * `tuple` - Validated flags tuple.
/// * `index` - Zero-based position to read.
/// * `default` - Value returned when the tuple is shorter than `index + 1`.
///
/// # Returns
///
/// The extracted element, or `default` when the position is absent.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the element exists but cannot be extracted as `T`.
fn field<'py, T>(tuple: &Bound<'py, PyTuple>, index: usize, default: T) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    if index < tuple.len() {
        tuple.get_item(index)?.extract::<T>()
    } else {
        Ok(default)
    }
}

/// Builds the flags tuple that keeps every option at its default.
///
/// # Arguments
///
/// * `prefill` - Whether the pool is prefilled.
/// * `progress` - Whether the progress schedule is enabled.
///
/// # Returns
///
/// The `RunFlags` with the default policy, collision, reward, shake names and budget.
fn defaults(prefill: bool, progress: bool) -> RunFlags {
    (
        prefill,
        progress,
        "current".to_owned(),
        "keep".to_owned(),
        false,
        "classic".to_owned(),
        0,
        "dense".to_owned(),
        rko_core::operators::DEFAULT_BLEND_MUTATION_RATE,
    )
}
