//! Parsing of the positional run flags accepted by the native `run` entry point.
//!
//! Objective:
//! - Turn the optional Python flags tuple into typed option names, keeping every
//!   documented shorter shape working.
//!
//! Technical approach:
//! - Extract the widest accepted tuple first and fall back to shorter shapes, filling
//!   each missing field with its default (`current`, `keep`, `classic`).
//!
//! Flow (pseudocode):
//! 1. A missing flags argument yields the defaults.
//! 2. Try the two-, three-, four- and five-element shapes in that order.
//! 3. Any other shape is rejected by the extraction error.
//!
//! Important criteria:
//! - Shorter tuples keep the defaults, so existing callers are unaffected.
//! - Name validation happens later, in the typed parsers of `lib.rs`.
//!
//! Inputs/Outputs:
//! - Input: an optional Python object holding the flags tuple.
//! - Output: `(prefill, progress_schedule, replacement, collision, shake)` names.

use pyo3::prelude::*;

/// Parses run flags: `(prefill, progress_schedule)`, optionally followed by a replacement
/// policy name, a prefill collision policy name and a shake move-set name.
///
/// # Arguments
///
/// * `flags` - Tuple of two to five elements, or `None` for the defaults.
///
/// Returns `(prefill, progress_schedule, policy_name, collision_name, shake_name)`; the policy
/// defaults to `current`, the collision policy to `keep` and the shake set to `classic`.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the tuple matches none of the shapes.
pub(crate) fn parse_flags(
    flags: Option<&Bound<'_, PyAny>>,
) -> PyResult<(bool, bool, String, String, String)> {
    let Some(flags) = flags else {
        return Ok((
            false,
            false,
            "current".to_owned(),
            "keep".to_owned(),
            "classic".to_owned(),
        ));
    };
    if let Ok((prefill, progress)) = flags.extract::<(bool, bool)>() {
        return Ok((
            prefill,
            progress,
            "current".to_owned(),
            "keep".to_owned(),
            "classic".to_owned(),
        ));
    }
    if let Ok((prefill, progress, policy)) = flags.extract::<(bool, bool, String)>() {
        return Ok((
            prefill,
            progress,
            policy,
            "keep".to_owned(),
            "classic".to_owned(),
        ));
    }
    if let Ok((prefill, progress, policy, collision)) =
        flags.extract::<(bool, bool, String, String)>()
    {
        return Ok((prefill, progress, policy, collision, "classic".to_owned()));
    }
    flags.extract::<(bool, bool, String, String, String)>()
}
