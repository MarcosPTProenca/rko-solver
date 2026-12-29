//! Deliberately weak TSP seed decoder used only by the ignored Podman isolation test.
//!
//! Objective:
//! - Produce a valid but non-sorting tour so the maintained sorting decoder strictly improves it.
//!
//! Technical approach:
//! - Ignore the random keys and always emit the identity permutation `0..n`.
//!
//! Flow (pseudocode):
//! 1. Fill `tour[i] = i` for every city index `i`.
//!
//! Important criteria:
//! - Deterministic, feasible for every TSP instance, and zero heap allocation.
//!
//! Inputs/Outputs:
//! - Input: `Instance`, `keys`, `Scratch`, and `tour`.
//! - Output: `tour` containing `0..n`.

use crate::instance::Instance;

/// Empty reusable scratch space.
#[derive(Debug, Default)]
pub struct Scratch {}

/// Emits the fixed identity tour regardless of the random keys.
pub fn decode(_instance: &Instance, _keys: &[f64], _scratch: &mut Scratch, tour: &mut [usize]) {
    for (index, city) in tour.iter_mut().enumerate() {
        *city = index;
    }
}
