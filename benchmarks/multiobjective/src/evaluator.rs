//! The decoder shared by every arm, with evaluation counting and observation.
//!
//! Objective:
//! - Map random keys to a feasible selection and count every decoder call of an arm.
//!
//! Technical approach:
//! - Items are tried in descending key order and kept when they still fit; ties break by id.
//! - Every decoded vector is offered to an archive that belongs to the problem package, so
//!   all evaluated solutions can be observed without any engine instrumentation.
//!
//! Flow (pseudocode):
//! 1. Order the item ids by key and fill the knapsack greedily.
//! 2. Count the call and offer the objectives to the observation archive.
//!
//! Important criteria:
//! - Deterministic and always feasible. With non-negative profits, every nondominated
//!   vector is reachable by some key vector.
//! - Scratch buffers are per thread; an allocation happens only when the archive accepts.
//!
//! Inputs/Outputs:
//! - Input: one key per item.
//! - Output: the objective vector; the observation archive and the call count.

use crate::archive::Archive;
use crate::instance::Instance;
use crate::instance::Objectives;
use std::cell::RefCell;
use std::sync::Mutex;

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// Reusable decoding buffers of one thread.
#[derive(Default)]
struct Scratch {
    /// Item ids in priority order.
    order: Vec<u32>,
    /// Chosen item ids.
    chosen: Vec<u32>,
}

/// What the evaluator has seen so far.
#[derive(Clone, Debug)]
pub struct Observation {
    /// Decoder calls.
    pub evaluations: u64,
    /// Nondominated vectors among all decoded solutions.
    pub archive: Archive,
}

/// Counting decoder bound to one instance.
#[derive(Debug)]
pub struct Evaluator<'a> {
    /// Problem data.
    instance: &'a Instance,
    /// Counter and observation archive.
    observed: Mutex<Observation>,
}

/// Fills `scratch.chosen` from the keys and returns the objectives.
fn decode_into(instance: &Instance, keys: &[f64], scratch: &mut Scratch) -> Objectives {
    let Scratch { order, chosen } = scratch;
    order.clear();
    order.extend(0..instance.items.len() as u32);
    order.sort_unstable_by(|&a, &b| {
        keys[b as usize]
            .total_cmp(&keys[a as usize])
            .then(a.cmp(&b))
    });
    chosen.clear();
    let mut room = instance.capacity;
    let mut profit = [0_u64; 2];
    for &id in order.iter() {
        let item = instance.items[id as usize];
        if item.weight <= room {
            room -= item.weight;
            profit[0] += item.profit[0];
            profit[1] += item.profit[1];
            chosen.push(id);
        }
    }
    profit
}

impl<'a> Evaluator<'a> {
    /// Creates an evaluator whose observation archive holds at most `capacity` entries.
    #[must_use]
    pub fn new(instance: &'a Instance, capacity: usize) -> Self {
        Self {
            instance,
            observed: Mutex::new(Observation {
                evaluations: 0,
                archive: Archive::new(capacity),
            }),
        }
    }

    /// Problem data of the evaluator.
    #[must_use]
    pub fn instance(&self) -> &'a Instance {
        self.instance
    }

    /// Decodes `keys`, counts the call and returns the objectives.
    ///
    /// # Panics
    ///
    /// Panics when `keys` is shorter than the item count or a previous call panicked.
    pub fn evaluate(&self, keys: &[f64]) -> Objectives {
        SCRATCH.with_borrow_mut(|scratch| {
            let objectives = decode_into(self.instance, keys, scratch);
            let mut observed = self.observed.lock().expect("observation lock poisoned");
            observed.evaluations += 1;
            observed
                .archive
                .offer(objectives, || scratch.chosen.clone());
            objectives
        })
    }

    /// Decodes `keys` again as a counted witness and returns the chosen ids and objectives.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as `evaluate`.
    pub fn witness(&self, keys: &[f64]) -> (Vec<u32>, Objectives) {
        let objectives = self.evaluate(keys);
        (
            SCRATCH.with_borrow(|scratch| scratch.chosen.clone()),
            objectives,
        )
    }

    /// Returns the call count and the observation archive.
    ///
    /// # Panics
    ///
    /// Panics when a previous call panicked.
    #[must_use]
    pub fn finish(self) -> Observation {
        self.observed
            .into_inner()
            .expect("observation lock poisoned")
    }
}
