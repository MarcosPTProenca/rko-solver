//! Adapter from the TSP modules to the `rko_core` problem contract.
//!
//! Objective:
//! - Let the unmodified engine evaluate key vectors of this problem.
//!
//! Technical approach:
//! - One thread-local workspace per worker holds the decoder scratch and the tour.
//!
//! Flow (pseudocode):
//! 1. Reset the thread's tour to zeros.
//! 2. Decode the keys into it.
//! 3. Return the objective cost.
//!
//! Important criteria:
//! - No allocation per evaluation once a worker's buffers reached the instance size.
//! - The adapter holds no mutable state of its own and is `Sync`.
//!
//! Inputs/Outputs:
//! - Input: a key slice with one entry per city.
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
    /// City indices of the current evaluation in visiting order.
    tour: Vec<usize>,
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::default();
}

/// TSP instance seen as a random-key problem.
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

    /// Decodes `keys` and passes the city indices in visiting order to `body`.
    pub fn with_tour<T>(&self, keys: &[f64], body: impl FnOnce(&[usize]) -> T) -> T {
        WORKSPACE.with_borrow_mut(|workspace| {
            workspace.tour.clear();
            workspace.tour.resize(self.dimension(), 0);
            decoder::decode(
                &self.instance,
                keys,
                &mut workspace.scratch,
                &mut workspace.tour,
            );
            body(&workspace.tour)
        })
    }

    /// Decodes `keys` into the solution they claim and its cost.
    #[must_use]
    pub fn claim(&self, keys: &[f64]) -> (Claim, f64) {
        self.with_tour(keys, |tour| {
            let claim = Claim {
                tour: tour.iter().map(|&city| city as u64 + 1).collect(),
                length: objective::length(&self.instance, tour),
            };
            (claim, objective::cost(&self.instance, tour))
        })
    }
}

impl Problem for PackageProblem {
    /// One random key per city.
    fn dimension(&self) -> usize {
        self.instance.coordinates().len()
    }

    /// Cost of the tour decoded from `keys`.
    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.with_tour(keys, |tour| objective::cost(&self.instance, tour))
    }
}
