//! Objective of the TSP search: minimize the closed tour length.
//!
//! Objective:
//! - Score a tour for an engine that minimizes and describe it as a claim.
//!
//! Technical approach:
//! - Sum the prepared integer distances in `u64`.
//!
//! Flow (pseudocode):
//! 1. Start from the last city, which closes the tour.
//! 2. Add the distance to each city in order.
//!
//! Important criteria:
//! - Costs are exact: a tour of `MAX_CITIES` cities stays far below 2^53.
//! - The objective does not check that the tour is a permutation; `verify` rejects one that
//!   is not before any result is reported.
//!
//! Inputs/Outputs:
//! - Input: an `Instance` and city indices in visiting order.
//! - Output: the length, a finite cost, or a `Claim`.

use crate::instance::Instance;
use crate::verify::Claim;

/// Decision taken per tour position: the index of the visited city.
pub type Choice = usize;

/// Length of the closed tour.
#[must_use]
pub fn length(instance: &Instance, tour: &[Choice]) -> u64 {
    let mut previous = tour.last().copied().unwrap_or_default();
    let mut total = 0;
    for &city in tour {
        total += instance.distance(previous, city);
        previous = city;
    }
    total
}

/// Whether a cost belongs to a feasible tour.
#[must_use]
pub fn is_feasible(cost: f64) -> bool {
    cost.is_finite()
}

/// Returns the minimization cost of a tour.
#[must_use]
pub fn cost(instance: &Instance, tour: &[Choice]) -> f64 {
    length(instance, tour) as f64
}

/// Describes a tour with the city ids in visiting order.
#[must_use]
pub fn claim(instance: &Instance, tour: &[Choice]) -> Claim {
    Claim {
        tour: tour.iter().map(|&city| city as u64 + 1).collect(),
        length: length(instance, tour),
    }
}
