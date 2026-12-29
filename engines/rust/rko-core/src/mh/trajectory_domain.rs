//! Parameter-domain checks of the single-trajectory searches.
//!
//! Objective:
//! - Validate the offline parameter vectors of SA, ILS, VNS and E-ILS against their
//!   documented domains, so the `Algorithm` registry stays small.
//!
//! Technical approach:
//! - `Algorithm::trajectory_values_ok` dispatches on the algorithm and delegates to one check
//!   per family; shared helpers test closed unit intervals and ordered intensity pairs.
//! - Checks are pure comparisons over the finite values already validated by the caller.
//!
//! Flow (pseudocode):
//! 1. The caller has checked length and finiteness of `values`.
//! 2. Dispatch on the algorithm to its family check.
//! 3. Return whether every constraint of that family holds.
//!
//! Important criteria:
//! - Non-trajectory algorithms are not handled here and return `true`.
//! - Boundary values are accepted: intensities may equal `0` or `1`, and `beta_min == beta_max`
//!   is a valid degenerate interval.
//!
//! Inputs/Outputs:
//! - Input: an `Algorithm` and an offline parameter slice.
//! - Output: `bool`; `true` when the vector satisfies the family domain.

use super::{Algorithm, ails2, alns, eils, ts};

impl Algorithm {
    /// Domain check of the single-trajectory searches (SA, ILS, VNS, E-ILS, TS, AILS-II and ALNS).
    pub(super) fn trajectory_values_ok(self, values: &[f64]) -> bool {
        match self {
            Self::Sa => sa_values_ok(values),
            Self::Ils => unit_pair_ok(values),
            Self::Vns => values[0] >= 1.0 && values[1] >= 0.0,
            Self::Eils => eils::values_ok(values),
            Self::Ts => ts::values_ok(values),
            Self::Ails2 => ails2::values_ok(values),
            Self::Alns => alns::values_ok(values),
            _ => true,
        }
    }
}

/// Tests whether a value lies in the closed unit interval.
fn unit(value: f64) -> bool {
    (0.0..=1.0).contains(&value)
}

/// Checks the simulated-annealing vector `[t0, alpha, beta_min, beta_max]` of the SA axes.
fn sa_values_ok(values: &[f64]) -> bool {
    values[0] >= 1.0
        && values[1] > 0.0
        && values[2] > 0.0
        && values[2] < 1.0
        && unit(values[3])
        && unit(values[4])
        && values[3] <= values[4]
}

/// Checks that the first two values are ordered unit-interval intensities `[beta_min, beta_max]`.
fn unit_pair_ok(values: &[f64]) -> bool {
    unit(values[0]) && unit(values[1]) && values[0] <= values[1]
}
