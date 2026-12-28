//! Seed of the isolation tests: a valid decoder with a known weakness.
//!
//! Objective:
//! - Leave room for a source-only improvement.
//!
//! Technical approach:
//! - Pack items by key, but consider only the first half of them.
//!
//! Flow (pseudocode):
//! 1. Order the first half of the items by key.
//! 2. Take each one that still fits.
//!
//! Important criteria:
//! - Every selection is feasible.
//!
//! Inputs/Outputs:
//! - Input: an instance and its keys.
//! - Output: the selection mask.

use crate::instance::Instance;

/// Working memory of one worker.
#[derive(Debug, Default)]
pub struct Scratch {
    /// Item indices in decoding order.
    order: Vec<usize>,
}

/// Selects items of the first half greedily by key.
pub fn decode(instance: &Instance, keys: &[f64], scratch: &mut Scratch, selected: &mut [bool]) {
    scratch.order.clear();
    scratch.order.extend(0..keys.len() / 2);
    scratch
        .order
        .sort_unstable_by(|&left, &right| keys[right].total_cmp(&keys[left]));
    let mut remaining = instance.capacity();
    for &index in &scratch.order {
        let weight = instance.items()[index].weight;
        if weight <= remaining {
            selected[index] = true;
            remaining -= weight;
        }
    }
}
