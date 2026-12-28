//! Sorting random-key decoder: the only file a search improvement has to change.
//!
//! Objective:
//! - Map one key vector to a visiting order of the cities.
//!
//! Technical approach:
//! - Keys are positions: visit the cities by ascending key.
//!
//! Flow (pseudocode):
//! 1. Write the city indices in instance order.
//! 2. Sort them by key, ties by ascending index.
//!
//! Important criteria:
//! - Deterministic for equal inputs; `f64::total_cmp` orders every key value.
//! - The sort is in place, so no allocation happens per evaluation.
//! - The decoder does not score; `objective` does, and `verify` checks the final witness.
//!
//! Inputs/Outputs:
//! - Input: an `Instance`, one key per city, reusable `Scratch` and a tour of zeros.
//! - Output: `tour` holding every city index once.

use crate::instance::Instance;

/// Working memory reused by one worker across evaluations; sorting needs none.
#[derive(Debug, Default)]
pub struct Scratch {}

/// Orders the cities by ascending key.
///
/// `keys` and `tour` have one entry per city, and `tour` is all zeros on entry.
pub fn decode(_instance: &Instance, keys: &[f64], _scratch: &mut Scratch, tour: &mut [usize]) {
    for (index, city) in tour.iter_mut().enumerate() {
        *city = index;
    }
    tour.sort_unstable_by(|&left, &right| {
        keys[left]
            .total_cmp(&keys[right])
            .then_with(|| left.cmp(&right))
    });
}
