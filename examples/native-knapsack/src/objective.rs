//! Objective of the Knapsack search: maximize profit, expressed as a minimization cost.
//!
//! Objective:
//! - Score a selection for an engine that minimizes and describe it as a claim.
//!
//! Technical approach:
//! - Sum weight and profit in `u64`; negate the profit of a feasible selection.
//!
//! Flow (pseudocode):
//! 1. Accumulate the totals of the selected items.
//! 2. If the weight exceeds the capacity, return the positive excess.
//! 3. Otherwise return minus the profit.
//!
//! Important criteria:
//! - Feasible costs are at most zero and infeasible costs are at least one.
//! - Costs are exact because instance totals do not exceed 2^53.
//!
//! Inputs/Outputs:
//! - Input: an `Instance` and a selection mask.
//! - Output: a finite cost, or a `Claim`.

use crate::instance::Instance;
use crate::verify::Claim;

/// Decision taken per key: whether the item is selected.
pub type Choice = bool;

/// Returns `(profit, weight)` of the selected items.
fn totals(instance: &Instance, selected: &[Choice]) -> (u64, u64) {
    instance
        .items()
        .iter()
        .zip(selected)
        .filter(|(_, taken)| **taken)
        .fold((0, 0), |(profit, weight), (item, _)| {
            (profit + item.profit, weight + item.weight)
        })
}

/// Whether a cost belongs to a feasible selection.
#[must_use]
pub fn is_feasible(cost: f64) -> bool {
    cost.is_finite() && cost <= 0.0
}

/// Returns the minimization cost of a selection.
#[must_use]
pub fn cost(instance: &Instance, selected: &[Choice]) -> f64 {
    let (profit, weight) = totals(instance, selected);
    match weight.checked_sub(instance.capacity()) {
        Some(excess) if excess > 0 => excess as f64,
        _ => -(profit as f64),
    }
}

/// Describes a selection with the item ids in instance order.
#[must_use]
pub fn claim(instance: &Instance, selected: &[Choice]) -> Claim {
    let (profit, weight) = totals(instance, selected);
    let chosen = instance.items().iter().zip(selected);
    Claim {
        selected: chosen
            .filter(|(_, taken)| **taken)
            .map(|(item, _)| item.id.clone())
            .collect(),
        profit,
        weight,
    }
}
