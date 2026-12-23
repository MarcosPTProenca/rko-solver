//! Boundary policies that keep continuous random keys inside `[0, 1)`.
//!
//! Objective:
//! - Map a proposed key value into the half-open unit interval, either by rejecting it
//!   (legacy behavior) or by reflecting it across the interval walls (opt-in).
//!
//! Technical approach:
//! - `reflect_unit` folds the triangle wave of period 2: `t = |value| mod 2` in `[0, 2)`, then
//!   `t` when `t < 1` and `2 - t` otherwise. The fold is even, so the sign is dropped first;
//!   any number of wall crossings is handled by the modulus, and both steps are exact in
//!   binary floating point.
//! - The fold can produce exactly 1.0 (for inputs that are odd integers), so the result is
//!   capped at the largest double below one, `1 - 2^-53`, to keep the upper bound strict.
//! - `Boundary::Reject` accepts a value only when it already lies in `[0, 1)`; `Boundary::Reflect`
//!   applies `reflect_unit`. Both refuse non-finite values.
//!
//! Flow (pseudocode):
//! 1. Reject NaN and infinities for every policy.
//! 2. Reject: return the value when `0 <= value < 1`, otherwise `None`.
//! 3. Reflect: `t = |value| mod 2`; return `t` if `t < 1`, else `2 - t`.
//! 4. Cap the result at `1 - 2^-53` and normalize a negative zero to `0`.
//!
//! Important criteria:
//! - The output of every accepted value lies in `[0, 1)`.
//! - Reflection is idempotent on `[0, 1)` and periodic with period 2.
//! - Unknown policy names are refused by `FromStr`; nothing falls back silently.
//!
//! Inputs/Outputs:
//! - Input: a candidate key value as `f64` and a policy name or variant.
//! - Output: `Some(key)` inside `[0, 1)`, or `None` when the policy refuses the value.

use std::str::FromStr;

/// Largest double strictly below one, the upper bound of reflected keys.
const BELOW_ONE: f64 = 1.0 - f64::EPSILON / 2.0;

/// Reflects a finite value into `[0, 1)` with period 2 and walls at 0 and 1.
///
/// # Arguments
///
/// * `value` - Candidate key value; any finite magnitude is accepted.
///
/// # Returns
///
/// `Some(key)` with `0 <= key < 1`, or `None` when `value` is NaN or infinite.
#[must_use]
pub fn reflect_unit(value: f64) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    let period = value.abs() % 2.0;
    let folded = if period < 1.0 { period } else { 2.0 - period };
    Some(folded.min(BELOW_ONE))
}

/// Opt-in policy that decides what happens to a proposed key outside `[0, 1)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Boundary {
    /// Refuse any value outside `[0, 1)`; the caller keeps its previous position (legacy).
    #[default]
    Reject,
    /// Fold the value back into `[0, 1)` by reflection across the walls.
    Reflect,
}

impl Boundary {
    /// Applies this policy to one candidate key value.
    ///
    /// # Arguments
    ///
    /// * `value` - Candidate key value.
    ///
    /// # Returns
    ///
    /// `Some(key)` with `0 <= key < 1` when the policy accepts the value, otherwise `None`.
    #[must_use]
    pub fn apply(self, value: f64) -> Option<f64> {
        match self {
            Self::Reject => (0.0..1.0).contains(&value).then_some(value),
            Self::Reflect => reflect_unit(value),
        }
    }
}

impl FromStr for Boundary {
    type Err = String;

    /// Parses the policy name `reject` or `reflect`.
    ///
    /// # Arguments
    ///
    /// * `text` - Exact policy name.
    ///
    /// # Returns
    ///
    /// The matching `Boundary` variant.
    ///
    /// # Errors
    ///
    /// Returns a message naming the accepted values when `text` is neither name.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "reject" => Ok(Self::Reject),
            "reflect" => Ok(Self::Reflect),
            other => Err(format!(
                "boundary must be 'reject' or 'reflect', got '{other}'"
            )),
        }
    }
}
