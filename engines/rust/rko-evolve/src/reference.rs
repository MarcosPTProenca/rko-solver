//! Exact reference and constructive control of a Knapsack instance.
//!
//! Objective:
//! - Give the panel a scale that does not depend on any decoder.
//!
//! Technical approach:
//! - Dynamic programming over capacity gives the optimum; a profit-to-weight greedy gives an
//!   independent control that a useful decoder should beat.
//!
//! Flow (pseudocode):
//! 1. Refuse an instance whose table would be too large.
//! 2. Fill `best[c]`, the largest profit with weight at most `c`, one item at a time.
//! 3. Normalize a verified profit to a loss in `[0, 1]`.
//!
//! Important criteria:
//! - `O(items * capacity)` time with at most `MAX_WORK` steps.
//! - A verified profit above the optimum means that this reference is wrong, so it is an error.
//!
//! Inputs/Outputs:
//! - Input: a validated `Instance`, or two profits.
//! - Output: profits, or a loss.

use crate::spec::Direction;
use problem_package::instance::Instance;

/// Largest accepted number of table updates.
pub const MAX_WORK: u64 = 200_000_000;

/// Computes the optimal profit.
///
/// # Errors
///
/// Returns a message when the table is too large or the optimum is zero.
pub fn optimum(instance: &Instance) -> Result<u64, String> {
    let items = instance.items();
    let capacity = instance
        .capacity()
        .min(items.iter().map(|item| item.weight).sum());
    if (capacity + 1).saturating_mul(items.len() as u64) > MAX_WORK {
        return Err("instance is too large for the exact reference".to_owned());
    }
    let mut best = vec![0_u64; capacity as usize + 1];
    for item in items.iter().filter(|item| item.weight <= capacity) {
        let weight = item.weight as usize;
        for load in (weight..best.len()).rev() {
            best[load] = best[load].max(best[load - weight] + item.profit);
        }
    }
    match best[capacity as usize] {
        0 => Err("instance has no positive optimum to compare with".to_owned()),
        profit => Ok(profit),
    }
}

/// Profit of taking items by decreasing profit per weight, ties in file order.
#[must_use]
pub fn greedy(instance: &Instance) -> u64 {
    let mut items: Vec<_> = instance.items().iter().collect();
    items.sort_by(|left, right| {
        let left_first = u128::from(left.profit) * u128::from(right.weight);
        let right_first = u128::from(right.profit) * u128::from(left.weight);
        right_first.cmp(&left_first)
    });
    let mut remaining = instance.capacity();
    let mut profit = 0;
    for item in items {
        if item.weight <= remaining {
            remaining -= item.weight;
            profit += item.profit;
        }
    }
    profit
}

/// Normalized distance of a verified profit to the optimum.
///
/// # Errors
///
/// Returns a message when the profit exceeds the optimum.
pub fn loss(optimum: u64, profit: u64) -> Result<f64, String> {
    optimum
        .checked_sub(profit)
        .map(|gap| gap as f64 / optimum as f64)
        .ok_or_else(|| "verified profit exceeds the exact reference".to_owned())
}

/// Directed loss of a verified external objective value (lower is always better).
///
/// When `reference` is `Some(r)` with `r > 0`, computes the normalized gap to `r`:
/// `(value - r) / r` for minimization and `(r - value) / r` for maximization.
/// When `reference` is `None`, returns `value` for minimization and `-value` for maximization.
///
/// # Errors
///
/// Returns a message when `value` is not finite or `reference` is not finite and positive.
pub fn external_loss(
    direction: Direction,
    reference: Option<f64>,
    value: f64,
) -> Result<f64, String> {
    if !value.is_finite() {
        return Err("verified objective is not finite".to_owned());
    }
    let score = match (direction, reference) {
        (Direction::Minimize, Some(reference)) => {
            if !reference.is_finite() || reference <= 0.0 {
                return Err("reference objective must be finite and positive".to_owned());
            }
            (value - reference) / reference
        }
        (Direction::Maximize, Some(reference)) => {
            if !reference.is_finite() || reference <= 0.0 {
                return Err("reference objective must be finite and positive".to_owned());
            }
            (reference - value) / reference
        }
        (Direction::Minimize, None) => value,
        (Direction::Maximize, None) => -value,
    };
    if score.is_finite() {
        Ok(score)
    } else {
        Err("computed loss is not finite".to_owned())
    }
}
