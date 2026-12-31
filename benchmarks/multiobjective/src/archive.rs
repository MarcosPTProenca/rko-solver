//! Bounded nondominated archive for two maximized objectives.
//!
//! Objective:
//! - Keep an approximation of the Pareto front outside the engine.
//!
//! Technical approach:
//! - Entries stay sorted by ascending first objective, hence strictly descending second
//!   objective, so dominance is decided by one binary search.
//!
//! Flow (pseudocode):
//! 1. Reject a vector that an entry dominates or equals.
//! 2. Remove the entries the vector dominates and insert it.
//! 3. When over capacity, drop the interior entry with the smallest crowding distance.
//!
//! Important criteria:
//! - Duplicate policy: one witness per objective vector, the first one offered.
//! - Both extreme entries survive truncation; truncations are counted.
//! - The content approximates the front; it is complete only if a reference confirms it.
//!
//! Inputs/Outputs:
//! - Input: objective vectors with a lazily built witness.
//! - Output: the sorted mutually nondominated entries.

use crate::instance::Objectives;

/// One retained solution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Objective vector of the witness.
    pub objectives: Objectives,
    /// Chosen item ids.
    pub items: Vec<u32>,
}

/// Mutually nondominated solutions, at most `capacity` of them.
#[derive(Clone, Debug)]
pub struct Archive {
    /// Largest number of entries.
    capacity: usize,
    /// Entries sorted by ascending first objective.
    entries: Vec<Entry>,
    /// Entries dropped to respect the capacity.
    truncated: u64,
}

impl Archive {
    /// Creates an empty archive holding at most `capacity` entries, never fewer than two.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(2),
            entries: Vec::new(),
            truncated: 0,
        }
    }

    /// Retained entries, sorted by ascending first objective.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Objective vectors of the retained entries, in the same order.
    #[must_use]
    pub fn front(&self) -> Vec<Objectives> {
        self.entries.iter().map(|entry| entry.objectives).collect()
    }

    /// Number of entries dropped because the archive was full.
    #[must_use]
    pub fn truncated(&self) -> u64 {
        self.truncated
    }

    /// Offers a vector and reports whether it entered; `witness` runs only if it does.
    pub fn offer(&mut self, objectives: Objectives, witness: impl FnOnce() -> Vec<u32>) -> bool {
        let start = self
            .entries
            .partition_point(|entry| entry.objectives[0] < objectives[0]);
        if self
            .entries
            .get(start)
            .is_some_and(|entry| entry.objectives[1] >= objectives[1])
        {
            return false;
        }
        let first =
            self.entries[..start].partition_point(|entry| entry.objectives[1] > objectives[1]);
        let mut end = start;
        if self
            .entries
            .get(end)
            .is_some_and(|entry| entry.objectives[0] == objectives[0])
        {
            end += 1;
        }
        let entry = Entry {
            objectives,
            items: witness(),
        };
        self.entries.splice(first..end, [entry]);
        if self.entries.len() > self.capacity {
            self.truncate_most_crowded();
        }
        true
    }

    /// Removes the interior entry whose neighbours are closest, relative to the front range.
    fn truncate_most_crowded(&mut self) {
        let last = self.entries.len() - 1;
        let span = |axis: usize| {
            let low = self.entries[0].objectives[axis];
            let high = self.entries[last].objectives[axis];
            low.abs_diff(high).max(1) as f64
        };
        let spans = [span(0), span(1)];
        let crowding = |index: usize| {
            let before = self.entries[index - 1].objectives;
            let after = self.entries[index + 1].objectives;
            before[0].abs_diff(after[0]) as f64 / spans[0]
                + before[1].abs_diff(after[1]) as f64 / spans[1]
        };
        let victim = (1..last).min_by(|&a, &b| crowding(a).total_cmp(&crowding(b)));
        if let Some(index) = victim {
            self.entries.remove(index);
            self.truncated += 1;
        }
    }
}
