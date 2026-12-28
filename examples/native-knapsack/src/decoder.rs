//! Greedy random-key decoder: the only part of this package meant to be changed.
//!
//! Objective:
//! - Map one key vector to a selection of items.
//!
//! Technical approach:
//! - Keys are priorities: visit items by key and take each one that still fits.
//!
//! Flow (pseudocode):
//! 1. Order item indices by key descending, ties by ascending index.
//! 2. For each item in that order, select it when its weight fits the remaining capacity.
//!
//! Important criteria:
//! - Deterministic for equal inputs; `f64::total_cmp` orders every key value.
//! - Buffers live in `Scratch` and are reused, so no allocation happens per evaluation.
//! - The decoder does not score; `objective` does, and `verify` checks the final witness.
//!
//! Inputs/Outputs:
//! - Input: an `Instance`, one key per item, reusable `Scratch` and a mask of `false`.
//! - Output: `selected[i]` set to `true` for every chosen item.

use crate::instance::Instance;

/// Working memory reused by one worker across evaluations.
#[derive(Debug, Default)]
pub struct Scratch {
    /// Item indices in decoding order.
    order: Vec<usize>,
}

/// Selects items greedily in priority order.
///
/// `keys` and `selected` have one entry per item, and `selected` is all `false` on entry.
pub fn decode(instance: &Instance, keys: &[f64], scratch: &mut Scratch, selected: &mut [bool]) {
    let order = &mut scratch.order;
    order.clear();
    order.extend(0..instance.items().len());
    order.sort_unstable_by(|&left, &right| {
        keys[right]
            .total_cmp(&keys[left])
            .then_with(|| left.cmp(&right))
    });
    let mut remaining = instance.capacity();
    for &index in order.iter() {
        let weight = instance.items()[index].weight;
        if weight <= remaining {
            selected[index] = true;
            remaining -= weight;
        }
    }
}
