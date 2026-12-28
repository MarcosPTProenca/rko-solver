//! Independent verifier of a claimed Knapsack solution.
//!
//! Objective:
//! - Accept a witness only if the original data supports it.
//!
//! Technical approach:
//! - Look up each claimed id in the instance and recompute the totals with its own `u128`
//!   arithmetic, sharing no code with the decoder or the objective.
//!
//! Flow (pseudocode):
//! 1. Index the instance items by id.
//! 2. Reject unknown or repeated ids while accumulating weight and profit.
//! 3. Reject an over-capacity selection and totals that differ from the claim.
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
use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt;

/// Solution as claimed by a producer; its fields are the solution fields of the documents.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Claim {
    /// Identifiers of the selected items.
    pub selected: Vec<String>,
    /// Claimed total profit.
    pub profit: u64,
    /// Claimed total weight.
    pub weight: u64,
}

impl Claim {
    /// Direction of the original objective.
    pub const DIRECTION: &str = "maximize";

    /// Value of the original objective.
    #[must_use]
    pub fn value(&self) -> u64 {
        self.profit
    }
}

/// Reason a claim was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// An id is not part of the instance.
    UnknownId(String),
    /// An id was selected twice.
    DuplicateId(String),
    /// The true weight exceeds the capacity.
    OverCapacity {
        /// Recomputed weight.
        weight: u128,
        /// Instance capacity.
        capacity: u64,
    },
    /// A claimed total differs from the recomputed one.
    Mismatch {
        /// Name of the total.
        field: &'static str,
        /// Claimed value.
        claimed: u64,
        /// Recomputed value.
        actual: u128,
    },
}

impl fmt::Display for VerifyError {
    /// Writes a one-line diagnostic.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownId(id) => write!(formatter, "verification failed: unknown id '{id}'"),
            Self::DuplicateId(id) => write!(formatter, "verification failed: duplicate id '{id}'"),
            Self::OverCapacity { weight, capacity } => write!(
                formatter,
                "verification failed: weight {weight} exceeds capacity {capacity}"
            ),
            Self::Mismatch {
                field,
                claimed,
                actual,
            } => write!(
                formatter,
                "verification failed: claimed {field} {claimed}, recomputed {actual}"
            ),
        }
    }
}

impl std::error::Error for VerifyError {}

/// Recomputes a claimed solution from the instance.
///
/// # Errors
///
/// Returns `VerifyError` for unknown or duplicate ids, excess weight or wrong totals.
pub fn verify(instance: &Instance, claim: &Claim) -> Result<(), VerifyError> {
    let items: HashMap<&str, (u64, u64)> = instance
        .items()
        .iter()
        .map(|item| (item.id.as_str(), (item.profit, item.weight)))
        .collect();
    let mut seen = HashSet::new();
    let mut profit = 0_u128;
    let mut weight = 0_u128;
    for id in &claim.selected {
        let Some(&(item_profit, item_weight)) = items.get(id.as_str()) else {
            return Err(VerifyError::UnknownId(id.clone()));
        };
        if !seen.insert(id.as_str()) {
            return Err(VerifyError::DuplicateId(id.clone()));
        }
        profit += u128::from(item_profit);
        weight += u128::from(item_weight);
    }
    if weight > u128::from(instance.capacity()) {
        return Err(VerifyError::OverCapacity {
            weight,
            capacity: instance.capacity(),
        });
    }
    matches("profit", claim.profit, profit)?;
    matches("weight", claim.weight, weight)
}

/// Compares one claimed total with the recomputed one.
fn matches(field: &'static str, claimed: u64, actual: u128) -> Result<(), VerifyError> {
    if u128::from(claimed) == actual {
        Ok(())
    } else {
        Err(VerifyError::Mismatch {
            field,
            claimed,
            actual,
        })
    }
}
