//! Independent verifier of a claimed TSP solution.
//!
//! Objective:
//! - Accept a witness only if the original data supports it.
//!
//! Technical approach:
//! - Mark each claimed id and recompute the length from the coordinates, sharing neither the
//!   prepared distances nor any code with the decoder or the objective.
//!
//! Flow (pseudocode):
//! 1. Reject ids that are unknown or repeated, then missing cities.
//! 2. Add the rounded distance of each consecutive pair, closing the tour.
//! 3. Reject a length that differs from the claim.
//!
//! Important criteria:
//! - Verification is exact and never repairs a claim.
//!
//! Inputs/Outputs:
//! - Input: an `Instance` and a `Claim`.
//! - Output: `Ok(())` or `VerifyError` naming the first violation.

use crate::instance::Instance;
use serde::Deserialize;
use serde::Serialize;
use std::collections::BTreeSet;
use std::fmt;

/// Solution as claimed by a producer; its fields are the solution fields of the documents.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Claim {
    /// City ids in visiting order.
    pub tour: Vec<u64>,
    /// Claimed closed tour length.
    pub length: u64,
}

impl Claim {
    /// Direction of the original objective.
    pub const DIRECTION: &str = "minimize";

    /// Value of the original objective.
    #[must_use]
    pub fn value(&self) -> u64 {
        self.length
    }
}

/// Reason a claim was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// An id is not part of the instance.
    UnknownCity(u64),
    /// A city was visited twice.
    RepeatedCity(u64),
    /// Some cities were not visited.
    MissingCities {
        /// Visited cities.
        visited: usize,
        /// Cities of the instance.
        cities: usize,
    },
    /// The claimed length differs from the recomputed one.
    Mismatch {
        /// Claimed value.
        claimed: u64,
        /// Recomputed value.
        actual: u64,
    },
}

impl fmt::Display for VerifyError {
    /// Writes a one-line diagnostic.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("verification failed: ")?;
        match self {
            Self::UnknownCity(id) => write!(formatter, "unknown city {id}"),
            Self::RepeatedCity(id) => write!(formatter, "city {id} visited twice"),
            Self::MissingCities { visited, cities } => {
                write!(formatter, "{visited} of {cities} cities visited")
            }
            Self::Mismatch { claimed, actual } => {
                write!(formatter, "claimed length {claimed}, recomputed {actual}")
            }
        }
    }
}

impl std::error::Error for VerifyError {}

/// Recomputes a claimed solution from the instance.
///
/// # Errors
///
/// Returns `VerifyError` for unknown, repeated or missing cities or a wrong length.
pub fn verify(instance: &Instance, claim: &Claim) -> Result<(), VerifyError> {
    let cities = instance.coordinates();
    let mut visited = BTreeSet::new();
    let mut stops = Vec::with_capacity(claim.tour.len());
    for &id in &claim.tour {
        let index = usize::try_from(id).ok().and_then(|id| id.checked_sub(1));
        let Some(&stop) = index.and_then(|index| cities.get(index)) else {
            return Err(VerifyError::UnknownCity(id));
        };
        if !visited.insert(id) {
            return Err(VerifyError::RepeatedCity(id));
        }
        stops.push(stop);
    }
    if visited.len() != cities.len() {
        return Err(VerifyError::MissingCities {
            visited: visited.len(),
            cities: cities.len(),
        });
    }
    let following = stops.iter().cycle().skip(1);
    let actual = stops.iter().zip(following).map(|(a, b)| edge(*a, *b)).sum();
    if claim.length == actual {
        Ok(())
    } else {
        Err(VerifyError::Mismatch {
            claimed: claim.length,
            actual,
        })
    }
}

/// TSPLIB `EUC_2D` distance of two points.
fn edge(from: (f64, f64), to: (f64, f64)) -> u64 {
    let squared = (to.0 - from.0).powi(2) + (to.1 - from.1).powi(2);
    (squared.sqrt() + 0.5).floor() as u64
}
