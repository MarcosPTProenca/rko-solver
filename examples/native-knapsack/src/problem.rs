//! Adapter from the problem modules to the `rko_core` problem contract.
//!
//! Objective:
//! - Let the unmodified engine evaluate key vectors of this problem.
//!
//! Technical approach:
//! - One thread-local workspace per worker holds the decoder scratch and the decision, which
//!   has one `objective::Choice` per key.
//!
//! Flow (pseudocode):
//! 1. Reset the thread's decision to default choices.
//! 2. Decode the keys into it.
//! 3. Return the objective cost.
//!
//! Important criteria:
//! - No allocation per evaluation once a worker's buffers reached the instance size.
//! - The adapter holds no mutable state of its own and is `Sync`.
//!
//! Inputs/Outputs:
//! - Input: a key slice with `Instance::dimension` entries.
//! - Output: a finite cost to minimize, or the claimed solution with its cost.

use crate::decoder;
use crate::instance::Instance;
use crate::objective;
use crate::objective::Choice;
use crate::verify::Claim;
use rko_core::problem::Problem;
use std::cell::RefCell;

/// Per-thread buffers of the adapter.
#[derive(Default)]
struct Workspace {
    /// Decoder working memory.
    scratch: decoder::Scratch,
    /// Decision of the current evaluation.
    decision: Vec<Choice>,
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::default();
}

/// Problem instance seen as a random-key problem.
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

    /// Decodes `keys` and passes the decision to `body`.
    pub fn with_decision<T>(&self, keys: &[f64], body: impl FnOnce(&[Choice]) -> T) -> T {
        WORKSPACE.with_borrow_mut(|workspace| {
            workspace.decision.clear();
            workspace
                .decision
                .resize(self.dimension(), Choice::default());
            decoder::decode(
                &self.instance,
                keys,
                &mut workspace.scratch,
                &mut workspace.decision,
            );
            body(&workspace.decision)
        })
    }

    /// Decodes `keys` into the solution they claim and its cost.
    #[must_use]
    pub fn claim(&self, keys: &[f64]) -> (Claim, f64) {
        self.with_decision(keys, |decision| {
            (
                objective::claim(&self.instance, decision),
                objective::cost(&self.instance, decision),
            )
        })
    }
}

impl Problem for PackageProblem {
    /// Number of random keys.
    fn dimension(&self) -> usize {
        self.instance.dimension()
    }

    /// Cost of the decision decoded from `keys`.
    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.with_decision(keys, |decision| objective::cost(&self.instance, decision))
    }
}
