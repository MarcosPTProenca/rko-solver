//! Independent verifier of one knapsack witness.
//!
//! Objective:
//! - Recompute feasibility and both objectives from the instance alone.
//!
//! Technical approach:
//! - Sum the chosen item ids with no code shared with the decoder.
//!
//! Flow (pseudocode):
//! 1. Reject unknown or repeated ids.
//! 2. Sum weight and profits and check the capacity.
//! 3. Compare with the claimed objectives.
//!
//! Important criteria:
//! - A claim is accepted only when every value matches exactly.
//!
//! Inputs/Outputs:
//! - Input: instance, item ids and claimed objectives.
//! - Output: success or a `VerifyError`.

use crate::instance::Instance;
use crate::instance::Objectives;

/// Reason a witness was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// An item id does not exist.
    UnknownItem,
    /// An item id appears twice.
    RepeatedItem,
    /// The chosen items exceed the capacity.
    OverCapacity,
    /// The claimed objectives differ from the recomputed ones.
    WrongObjectives,
}

impl std::fmt::Display for VerifyError {
    /// Writes a one-line diagnostic.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "witness rejected: {self:?}")
    }
}

impl std::error::Error for VerifyError {}

/// Checks that `items` is a feasible selection worth exactly `claimed`.
///
/// # Errors
///
/// Returns the first `VerifyError` found.
pub fn verify(instance: &Instance, items: &[u32], claimed: Objectives) -> Result<(), VerifyError> {
    let mut used = vec![false; instance.items.len()];
    let mut weight = 0_u64;
    let mut profit = [0_u64; 2];
    for &id in items {
        let item = instance
            .items
            .get(id as usize)
            .ok_or(VerifyError::UnknownItem)?;
        if std::mem::replace(&mut used[id as usize], true) {
            return Err(VerifyError::RepeatedItem);
        }
        weight += item.weight;
        profit[0] += item.profit[0];
        profit[1] += item.profit[1];
    }
    if weight > instance.capacity {
        return Err(VerifyError::OverCapacity);
    }
    if profit != claimed {
        return Err(VerifyError::WrongObjectives);
    }
    Ok(())
}
