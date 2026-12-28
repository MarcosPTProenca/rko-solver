//! Typed, validated and immutable Knapsack instance reader.
//!
//! Objective:
//! - Turn an untrusted JSON file into data the search can trust without further checks.
//!
//! Technical approach:
//! - Bounded read, strict `serde` schema with unknown fields rejected, then semantic checks.
//!
//! Flow (pseudocode):
//! 1. Read the file with the `MAX_FILE_BYTES` limit.
//! 2. Parse the document and check the format version and item count.
//! 3. Check identifiers and accumulate the weight and profit totals.
//!
//! Important criteria:
//! - Totals never exceed 2^53, so every selection sum is exact in `u64` and in `f64`.
//! - Zero capacity, weight and profit are valid.
//! - An `Instance` cannot be modified after loading.
//!
//! Inputs/Outputs:
//! - Input: `{"format_version":1,"capacity":u64,"items":[{"id","weight","profit"}]}`.
//! - Output: `Instance`, or `InstanceError` naming the violated rule.

use crate::input::Object;
use crate::input::read_file;
use serde::Deserialize;
use std::collections::HashSet;
use std::fmt;
use std::path::Path;

/// Largest accepted instance file.
pub const MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Largest accepted number of items.
pub const MAX_ITEMS: usize = 100_000;
/// Largest accepted identifier length in bytes.
pub const MAX_ID_BYTES: usize = 128;
/// Largest accepted total weight and total profit.
pub const MAX_TOTAL: u64 = 1 << 53;
/// Only supported value of `format_version`.
pub const FORMAT_VERSION: u64 = 1;

/// One item of an instance.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Item {
    /// Unique identifier reported in solutions.
    pub id: String,
    /// Capacity the item consumes.
    pub weight: u64,
    /// Value gained by selecting the item.
    pub profit: u64,
}

/// On-disk document before semantic validation.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    /// Schema version of the file.
    format_version: u64,
    /// Knapsack capacity.
    capacity: u64,
    /// Items in decision order.
    items: Vec<Object<Item>>,
}

/// Validated, immutable Knapsack instance.
#[derive(Clone, Debug)]
pub struct Instance {
    /// Knapsack capacity.
    capacity: u64,
    /// Items in file order, which defines the key order.
    items: Vec<Item>,
}

/// Reason an instance was rejected.
#[derive(Debug)]
pub enum InstanceError {
    /// The file could not be read or is larger than `MAX_FILE_BYTES`.
    Io(std::io::Error),
    /// The text is not a document of the expected shape and types.
    Schema(serde_json::Error),
    /// A semantic rule was violated.
    Invalid(String),
}

impl fmt::Display for InstanceError {
    /// Writes a one-line diagnostic.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "cannot read instance: {error}"),
            Self::Schema(error) => write!(formatter, "malformed instance: {error}"),
            Self::Invalid(message) => write!(formatter, "invalid instance: {message}"),
        }
    }
}

impl std::error::Error for InstanceError {}

impl Instance {
    /// Loads and validates an instance file with a bounded read.
    ///
    /// # Errors
    ///
    /// Returns `InstanceError` for unreadable, oversized, malformed or invalid files.
    pub fn load(path: &Path) -> Result<Self, InstanceError> {
        Self::parse(&read_file(path, MAX_FILE_BYTES).map_err(InstanceError::Io)?)
    }

    /// Parses and validates an instance document.
    ///
    /// # Errors
    ///
    /// Returns `InstanceError` for malformed or invalid documents.
    pub fn parse(bytes: &[u8]) -> Result<Self, InstanceError> {
        let Object(document): Object<Document> =
            serde_json::from_slice(bytes).map_err(InstanceError::Schema)?;
        if document.format_version != FORMAT_VERSION {
            return Err(InstanceError::Invalid(format!(
                "format_version must be {FORMAT_VERSION}"
            )));
        }
        let items: Vec<Item> = document.items.into_iter().map(|item| item.0).collect();
        check_items(&items).map_err(InstanceError::Invalid)?;
        Ok(Self {
            capacity: document.capacity,
            items,
        })
    }

    /// Knapsack capacity.
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Items in file order; the index of an item is the index of its random key.
    #[must_use]
    pub fn items(&self) -> &[Item] {
        &self.items
    }
}

/// Checks the item count, identifiers and totals, returning the first violated rule.
fn check_items(items: &[Item]) -> Result<(), String> {
    if !(1..=MAX_ITEMS).contains(&items.len()) {
        return Err(format!("item count must be from 1 to {MAX_ITEMS}"));
    }
    let mut seen = HashSet::with_capacity(items.len());
    for item in items {
        if !(1..=MAX_ID_BYTES).contains(&item.id.len()) {
            return Err(format!("item ids must have 1 to {MAX_ID_BYTES} bytes"));
        }
        if !seen.insert(item.id.as_str()) {
            return Err(format!("duplicate item id '{}'", item.id));
        }
    }
    check_total("weight", items.iter().map(|item| item.weight))?;
    check_total("profit", items.iter().map(|item| item.profit))
}

/// Rejects a sum above `MAX_TOTAL`, including one that overflows `u64`.
fn check_total(name: &str, mut values: impl Iterator<Item = u64>) -> Result<(), String> {
    values
        .try_fold(0_u64, |total, value| {
            total.checked_add(value).filter(|sum| *sum <= MAX_TOTAL)
        })
        .map(|_| ())
        .ok_or_else(|| format!("total {name} exceeds 2^53"))
}
