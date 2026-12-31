//! Biobjective 0/1 knapsack instance and reader.
//!
//! Objective:
//! - Parse the `mobkp-instances` text format once, outside any search.
//!
//! Technical approach:
//! - Whitespace-separated unsigned integers: `n m`, capacity, `n` lines of weight and `m`
//!   profits, then optionally the front size and the front points.
//!
//! Flow (pseudocode):
//! 1. Read and bound the dimensions.
//! 2. Read the items and check that every total stays exact.
//! 3. Read the reference front when present and reject trailing data.
//!
//! Important criteria:
//! - Only `m = 2` is accepted; totals stay below 2^53 so scalar costs are exact.
//! - The input is untrusted: every count is bounded before allocation.
//!
//! Inputs/Outputs:
//! - Input: file contents.
//! - Output: an immutable `Instance` or an `InstanceError`.

/// Largest accepted number of items.
pub const MAX_ITEMS: usize = 10_000;

/// Largest accepted number of reference points.
pub const MAX_FRONT: usize = 1_000_000;

/// Largest accepted weight or profit total.
const MAX_TOTAL: u64 = 1 << 53;

/// Values of both objectives, maximized.
pub type Objectives = [u64; 2];

/// One knapsack item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    /// Capacity used by the item.
    pub weight: u64,
    /// Profit in each objective.
    pub profit: Objectives,
}

/// Immutable problem data shared by every arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    /// Knapsack capacity.
    pub capacity: u64,
    /// Items in file order.
    pub items: Vec<Item>,
    /// Complete nondominated set published with the instance; empty when absent.
    pub reference: Vec<Objectives>,
}

/// Reason an instance was rejected.
#[derive(Debug, PartialEq, Eq)]
pub enum InstanceError {
    /// The file ended early.
    Truncated,
    /// A token is not an unsigned integer.
    Malformed(String),
    /// A count, objective number or total is outside the supported range.
    Unsupported(&'static str),
}

impl std::fmt::Display for InstanceError {
    /// Writes a one-line diagnostic.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => write!(formatter, "instance ended early"),
            Self::Malformed(token) => write!(formatter, "malformed integer: {token}"),
            Self::Unsupported(what) => write!(formatter, "unsupported instance: {what}"),
        }
    }
}

impl std::error::Error for InstanceError {}

/// Reads the next unsigned integer of the file.
fn next<'a>(tokens: &mut impl Iterator<Item = &'a str>) -> Result<u64, InstanceError> {
    let token = tokens.next().ok_or(InstanceError::Truncated)?;
    token
        .parse()
        .map_err(|_| InstanceError::Malformed(token.chars().take(32).collect()))
}

impl Instance {
    /// Parses an instance in the `mobkp-instances` format.
    ///
    /// # Errors
    ///
    /// Returns `InstanceError` for truncated, malformed, oversized or non-biobjective data.
    pub fn parse(text: &str) -> Result<Self, InstanceError> {
        let mut tokens = text.split_ascii_whitespace().peekable();
        let count = next(&mut tokens)? as usize;
        if next(&mut tokens)? != 2 {
            return Err(InstanceError::Unsupported("objective count must be 2"));
        }
        if count == 0 || count > MAX_ITEMS {
            return Err(InstanceError::Unsupported("item count"));
        }
        let capacity = next(&mut tokens)?;
        let mut items = Vec::with_capacity(count);
        let mut totals = [0_u64; 3];
        for _ in 0..count {
            let weight = next(&mut tokens)?;
            let profit = [next(&mut tokens)?, next(&mut tokens)?];
            for (total, value) in totals.iter_mut().zip([weight, profit[0], profit[1]]) {
                *total = total
                    .checked_add(value)
                    .filter(|sum| *sum < MAX_TOTAL)
                    .ok_or(InstanceError::Unsupported("totals exceed 2^53"))?;
            }
            items.push(Item { weight, profit });
        }
        let mut reference = Vec::new();
        if tokens.peek().is_some() {
            let size = next(&mut tokens)? as usize;
            if size > MAX_FRONT {
                return Err(InstanceError::Unsupported("front size"));
            }
            for _ in 0..size {
                reference.push([next(&mut tokens)?, next(&mut tokens)?]);
            }
        }
        if tokens.next().is_some() {
            return Err(InstanceError::Unsupported("trailing data"));
        }
        Ok(Self {
            capacity,
            items,
            reference,
        })
    }
}
