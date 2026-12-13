//! Zero-allocation native execution runtime for compiled declarative decoders.
//!
//! Objective:
//! - Execute validated `DecoderPlan` instances inside `rko_core::problem::Problem` with
//!   deterministic tie-breaking, zero Python/GIL callbacks, and zero per-evaluation allocations.
//!
//! Technical approach:
//! - Share immutable `DecoderPlan` and `InstanceData` across threads via `Arc`.
//! - Keep mutable evaluation scratch buffers inside `thread_local!` `RefCell<DecoderScratch>`,
//!   optionally pre-reserved once per worker in `Problem::with_thread_context`.
//!
//! Flow (pseudocode):
//! 1. Validate key slice length and coordinate finiteness.
//! 2. Reset thread-local `order`, `remaining`, `assignments`, and `activated` buffers without freeing.
//! 3. Execute IR operations (`SortEntities`, `AssignFirstFeasible`, `ReduceCost`) in sequence.
//! 4. Return finite `score` to `Search::eval`, or `f64::NAN` on invalid keys.
//!
//! Important criteria:
//! - Tie-breaking sorts by `(partial_cmp(key_l, key_r).unwrap_or(Equal), left.cmp(&right))` so
//!   `-0.0` and `+0.0` match Python's `(float(key), id)` deterministic ordering.
//! - Unassigned entities retain `UNASSIGNED` internally and `-1` in `DecodedAssignment`.
//!
//! Inputs/Outputs:
//! - Input: validated `DecoderPlan` and candidate `&[f64]` key vector.
//! - Output: finite scalar score (`Problem::evaluate`) or full `DecodedAssignment` witness.

use super::ir::{CostMode, DecoderError, DecoderOp, DecoderPlan, UNASSIGNED};
use crate::problem::Problem;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::sync::Arc;

/// Complete deterministic phenotype, feasibility witness, and objective breakdown.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAssignment {
    /// Entity IDs ordered by ascending `(key, entity_id)`.
    pub order: Vec<u32>,
    /// Assigned resource ID per entity, or `-1` when unassigned.
    pub assignments: Vec<i64>,
    /// Remaining integer capacity per resource after greedy assignment.
    pub remaining_capacity: Vec<i64>,
    /// Number of entities left unassigned.
    pub unassigned_count: usize,
    /// Whether every entity received a feasible eligible resource.
    pub feasible: bool,
    /// Unpenalized objective value under the compiled `CostMode`.
    pub objective: f64,
    /// Penalized minimization score (`objective + penalty * unassigned_count`).
    pub score: f64,
}

pub(super) struct DecoderScratch {
    pub(super) order: Vec<u32>,
    pub(super) remaining: Vec<i64>,
    pub(super) assignments: Vec<u32>,
    pub(super) activated: Vec<u8>,
}

impl DecoderScratch {
    const fn new() -> Self {
        Self {
            order: Vec::new(),
            remaining: Vec::new(),
            assignments: Vec::new(),
            activated: Vec::new(),
        }
    }

    pub(super) fn reserve_for(&mut self, entity_count: usize, resource_count: usize) {
        if self.order.capacity() < entity_count {
            self.order.reserve(entity_count - self.order.capacity());
        }
        if self.assignments.capacity() < entity_count {
            self.assignments
                .reserve(entity_count - self.assignments.capacity());
        }
        if self.remaining.capacity() < resource_count {
            self.remaining
                .reserve(resource_count - self.remaining.capacity());
        }
        if self.activated.capacity() < resource_count {
            self.activated
                .reserve(resource_count - self.activated.capacity());
        }
    }
}

thread_local! {
    static DECODER_SCRATCH: RefCell<DecoderScratch> = const { RefCell::new(DecoderScratch::new()) };
}

/// Thread-safe compiled decoder implementing `rko_core::problem::Problem`.
#[derive(Clone, Debug)]
pub struct CompiledDecoder {
    plan: Arc<DecoderPlan>,
}

impl CompiledDecoder {
    /// Validate and compile a `DecoderPlan` into an immutable native problem evaluator.
    pub fn compile(plan: DecoderPlan) -> Result<Self, DecoderError> {
        plan.validate()?;
        Ok(Self {
            plan: Arc::new(plan),
        })
    }

    /// Return the validated decoder plan owned by this compiled decoder.
    #[must_use]
    pub fn plan(&self) -> &DecoderPlan {
        &self.plan
    }

    /// Decode and evaluate `keys`, returning the full assignment and feasibility witness.
    pub fn decode(&self, keys: &[f64]) -> Result<DecodedAssignment, DecoderError> {
        DECODER_SCRATCH.with_borrow_mut(|scratch| {
            let (objective, unassigned_count, score) = self.execute_into_scratch(keys, scratch)?;
            let assignments = scratch
                .assignments
                .iter()
                .map(|&res| {
                    if res == UNASSIGNED {
                        -1
                    } else {
                        i64::from(res)
                    }
                })
                .collect();
            Ok(DecodedAssignment {
                order: scratch.order.clone(),
                assignments,
                remaining_capacity: scratch.remaining.clone(),
                unassigned_count,
                feasible: unassigned_count == 0,
                objective,
                score,
            })
        })
    }

    /// Pre-size the calling thread's scratch buffers and invoke `probe` with capacity info.
    #[cfg(test)]
    pub(super) fn measure_scratch_after<F>(&self, body: F) -> (usize, usize, usize, usize)
    where
        F: FnOnce(),
    {
        let data = &self.plan.data;
        DECODER_SCRATCH.with_borrow_mut(|scratch| {
            scratch.reserve_for(data.entity_count, data.resource_count);
        });
        body();
        DECODER_SCRATCH.with_borrow(|scratch| {
            (
                scratch.order.as_ptr() as usize,
                scratch.assignments.as_ptr() as usize,
                scratch.remaining.as_ptr() as usize,
                scratch.activated.as_ptr() as usize,
            )
        })
    }

    fn execute_into_scratch(
        &self,
        keys: &[f64],
        scratch: &mut DecoderScratch,
    ) -> Result<(f64, usize, f64), DecoderError> {
        self.validate_keys(keys)?;
        let data = &self.plan.data;
        scratch.reserve_for(data.entity_count, data.resource_count);
        let mut unassigned = 0usize;
        let mut result = (0.0_f64, 0usize, 0.0_f64);
        for op in &self.plan.operations {
            match *op {
                DecoderOp::SortEntities { key_slice, .. } => {
                    self.run_sort(keys, key_slice, scratch);
                }
                DecoderOp::AssignFirstFeasible { .. } => {
                    unassigned = self.run_assign(scratch);
                }
                DecoderOp::ReduceCost { cost_mode, .. } => {
                    result = self.run_reduce(cost_mode, unassigned, scratch)?;
                }
            }
        }
        Ok(result)
    }

    fn validate_keys(&self, keys: &[f64]) -> Result<(), DecoderError> {
        if keys.len() != self.plan.key_dimension {
            return Err(DecoderError::InvalidBufferLength {
                field: "keys",
                expected: self.plan.key_dimension,
                actual: keys.len(),
            });
        }
        if let Some(index) = keys.iter().position(|key| !key.is_finite()) {
            return Err(DecoderError::NonFiniteValue {
                field: "keys",
                index,
            });
        }
        Ok(())
    }

    fn run_sort(&self, keys: &[f64], slice_idx: usize, scratch: &mut DecoderScratch) {
        let slice_spec = &self.plan.key_slices[slice_idx];
        let slice = &keys[slice_spec.offset..slice_spec.offset + slice_spec.length];
        scratch.order.clear();
        scratch.order.extend(0..self.plan.data.entity_count as u32);
        scratch.order.sort_unstable_by(|&left, &right| {
            slice[left as usize]
                .partial_cmp(&slice[right as usize])
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.cmp(&right))
        });
    }

    fn run_assign(&self, scratch: &mut DecoderScratch) -> usize {
        let data = &self.plan.data;
        scratch.remaining.clear();
        scratch.remaining.extend_from_slice(&data.capacities);
        scratch.assignments.clear();
        scratch.assignments.resize(data.entity_count, UNASSIGNED);
        let mut unassigned = 0usize;
        for &entity in &scratch.order {
            let e_idx = entity as usize;
            let chosen = Self::first_feasible(data, e_idx, &mut scratch.remaining);
            scratch.assignments[e_idx] = chosen;
            if chosen == UNASSIGNED {
                unassigned += 1;
            }
        }
        unassigned
    }

    fn first_feasible(data: &super::ir::InstanceData, entity: usize, remaining: &mut [i64]) -> u32 {
        let demand = data.demands[entity];
        let start = data.eligibility_offsets[entity] as usize;
        let stop = data.eligibility_offsets[entity + 1] as usize;
        for &target in &data.eligibility_targets[start..stop] {
            let r_idx = target as usize;
            if remaining[r_idx] >= demand {
                remaining[r_idx] -= demand;
                return target;
            }
        }
        UNASSIGNED
    }

    fn run_reduce(
        &self,
        cost_mode: CostMode,
        unassigned: usize,
        scratch: &mut DecoderScratch,
    ) -> Result<(f64, usize, f64), DecoderError> {
        let objective = match cost_mode {
            CostMode::PerAssignment => self.reduce_per_assignment(scratch),
            CostMode::FixedActivation => self.reduce_fixed_activation(scratch),
        };
        let score = objective + self.plan.data.infeasibility_penalty * (unassigned as f64);
        if !objective.is_finite() || !score.is_finite() {
            return Err(DecoderError::NonFiniteValue {
                field: "score",
                index: 0,
            });
        }
        Ok((objective, unassigned, score))
    }

    fn reduce_per_assignment(&self, scratch: &DecoderScratch) -> f64 {
        let costs = &self.plan.data.resource_costs;
        let mut total = 0.0_f64;
        for &res in &scratch.assignments {
            if res != UNASSIGNED {
                total += costs[res as usize];
            }
        }
        total
    }

    fn reduce_fixed_activation(&self, scratch: &mut DecoderScratch) -> f64 {
        let data = &self.plan.data;
        scratch.activated.clear();
        scratch.activated.resize(data.resource_count, 0);
        for &res in &scratch.assignments {
            if res != UNASSIGNED {
                scratch.activated[res as usize] = 1;
            }
        }
        let mut total = 0.0_f64;
        for (r_idx, &flag) in scratch.activated.iter().enumerate() {
            if flag != 0 {
                total += data.resource_costs[r_idx];
            }
        }
        total
    }
}

impl Problem for CompiledDecoder {
    fn dimension(&self) -> usize {
        self.plan.key_dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        DECODER_SCRATCH.with_borrow_mut(|scratch| match self.execute_into_scratch(keys, scratch) {
            Ok((_, _, score)) => score,
            Err(_) => f64::NAN,
        })
    }

    fn with_thread_context(&self, body: &mut dyn FnMut()) {
        let data = &self.plan.data;
        DECODER_SCRATCH.with_borrow_mut(|scratch| {
            scratch.reserve_for(data.entity_count, data.resource_count);
        });
        body();
    }
}
