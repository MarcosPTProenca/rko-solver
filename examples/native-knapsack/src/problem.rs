//! Adapter from the Knapsack modules to the `rko_core` problem contract.
//!
//! Objective:
//! - Let the unmodified engine evaluate key vectors of this problem.
//!
//! Technical approach:
//! - One thread-local workspace per worker holds the decoder scratch and selection mask.
//!
//! Flow (pseudocode):
//! 1. Clear the thread's selection mask.
//! 2. Decode the keys into it.
//! 3. Return the objective cost.
//!
//! Important criteria:
//! - No allocation per evaluation once a worker's buffers reached the instance size.
//! - The adapter holds no mutable state of its own and is `Sync`.
//!
//! Inputs/Outputs:
//! - Input: a key slice with one entry per item.
//! - Output: a finite cost to minimize, or the claimed solution with its cost.

use crate::decoder;
use crate::instance::Instance;
use crate::objective;
use crate::verify::Claim;
use rko_core::problem::Problem;
use std::cell::RefCell;

/// Per-thread buffers of the adapter.
#[derive(Default)]
struct Workspace {
    /// Decoder working memory.
    scratch: decoder::Scratch,
    /// Selection mask of the current evaluation.
    selected: Vec<bool>,
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::default();
}

/// Knapsack instance seen as a random-key problem.
#[derive(Clone, Debug)]
pub struct PackageProblem {
    /// Immutable data shared by all workers.
    instance: Instance,
}

impl PackageProblem {
    /// Wraps a validated instance.
    #[must_use]
    pub fn new(instance: Instance) -> Self {
        Self { instance }
    }

    /// The wrapped instance.
    #[must_use]
    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// Decodes `keys` and passes the selection mask to `body`.
    pub fn with_selection<T>(&self, keys: &[f64], body: impl FnOnce(&[bool]) -> T) -> T {
        WORKSPACE.with_borrow_mut(|workspace| {
            workspace.selected.clear();
            workspace.selected.resize(self.dimension(), false);
            decoder::decode(
                &self.instance,
                keys,
                &mut workspace.scratch,
                &mut workspace.selected,
            );
            body(&workspace.selected)
        })
    }

    /// Decodes `keys` into the solution they claim and its cost.
    #[must_use]
    pub fn claim(&self, keys: &[f64]) -> (Claim, f64) {
        self.with_selection(keys, |selected| {
            let (profit, weight) = objective::totals(&self.instance, selected);
            let chosen = self.instance.items().iter().zip(selected);
            let claim = Claim {
                selected: chosen
                    .filter(|(_, taken)| **taken)
                    .map(|(item, _)| item.id.clone())
                    .collect(),
                profit,
                weight,
            };
            (claim, objective::cost(&self.instance, selected))
        })
    }
}

impl Problem for PackageProblem {
    /// One random key per item.
    fn dimension(&self) -> usize {
        self.instance.items().len()
    }

    /// Cost of the selection decoded from `keys`.
    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.with_selection(keys, |selected| objective::cost(&self.instance, selected))
    }
}
