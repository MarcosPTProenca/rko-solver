//! Parsing of the positional run flags accepted by the native `run` entry point.
//!
//! Objective:
//! - Turn the optional Python flags tuple into typed option values, keeping every
//!   documented shorter shape working.
//!
//! Technical approach:
//! - Extract the widest accepted tuple first and fall back to shorter shapes, filling
//!   each missing field with its default (`current`, `keep`, `false`, `classic`).
//! - The fifth element is the binary epoch reward flag; the sixth is the shake move-set name.
//!
//! Flow (pseudocode):
//! 1. A missing flags argument yields the defaults.
//! 2. Try the six-, five-, four-, three- and two-element shapes in that order.
//! 3. Any other shape is rejected by the extraction error.
//!
//! Important criteria:
//! - Shorter tuples keep the defaults, so existing callers are unaffected.
//! - Name validation happens later, in the typed parsers of `lib.rs`.
//!
//! Inputs/Outputs:
//! - Input: an optional Python object holding the flags tuple.
//! - Output: `(prefill, progress_schedule, policy, collision, binary_epoch_reward, shake)`.

use pyo3::prelude::*;

/// Parsed run flags as `(prefill, progress_schedule, policy, collision, binary_epoch_reward, shake)`.
pub(crate) type RunFlags = (bool, bool, String, String, bool, String);

/// Parses run flags: `(prefill, progress_schedule)`, optionally followed by a replacement
/// policy name, a prefill collision policy name, the binary epoch reward flag and a shake
/// move-set name.
///
/// # Arguments
///
/// * `flags` - Tuple of two to six elements, or `None` for the defaults.
///
/// # Returns
///
/// The parsed `RunFlags`; the policy defaults to `current`, the collision policy to `keep`,
/// the binary epoch reward to `false` and the shake set to `classic`.
///
/// # Errors
///
/// Returns a PyO3 `TypeError` when the tuple matches none of the shapes.
pub(crate) fn parse_flags(flags: Option<&Bound<'_, PyAny>>) -> PyResult<RunFlags> {
    let Some(flags) = flags else {
        return Ok(defaults(false, false));
    };
    if let Ok((prefill, progress, policy, collision, binary, shake)) =
        flags.extract::<(bool, bool, String, String, bool, String)>()
    {
        return Ok((prefill, progress, policy, collision, binary, shake));
    }
    if let Ok((prefill, progress, policy, collision, binary)) =
        flags.extract::<(bool, bool, String, String, bool)>()
    {
        return Ok((
            prefill,
            progress,
            policy,
            collision,
            binary,
            "classic".to_owned(),
        ));
    }
    if let Ok((prefill, progress, policy, collision)) =
        flags.extract::<(bool, bool, String, String)>()
    {
        return Ok((
            prefill,
            progress,
            policy,
            collision,
            false,
            "classic".to_owned(),
        ));
    }
    if let Ok((prefill, progress, policy)) = flags.extract::<(bool, bool, String)>() {
        return Ok((
            prefill,
            progress,
            policy,
            "keep".to_owned(),
            false,
            "classic".to_owned(),
        ));
    }
    let (prefill, progress) = flags.extract::<(bool, bool)>()?;
    Ok(defaults(prefill, progress))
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
/// The `RunFlags` with the default policy, collision, reward and shake names.
fn defaults(prefill: bool, progress: bool) -> RunFlags {
    (
        prefill,
        progress,
        "current".to_owned(),
        "keep".to_owned(),
        false,
        "classic".to_owned(),
    )
}
