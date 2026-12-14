//! Native `CompiledDecoder` runtime and `DecodedAssignment` witness assembly.
//!
//! Objective:
//! - Implement `rko_core::problem::Problem` and `CompiledDecoder::decode` over precompiled
//!   `DecoderPlan`s and thread-local `DecoderScratch` buffers.
//!
//! Technical approach:
//! - Share validated `DecoderPlan` and precomputed `TimelinePlan` mappings across worker
//!   threads via `Arc`.
//! - Keep mutable evaluation scratch buffers inside `thread_local!` `RefCell<DecoderScratch>`,
//!   optionally pre-reserved once per worker in `Problem::with_thread_context`.
//! - Dispatch each IR step in `DecoderPlan::operations` to `ops`, `ops_group`, and
//!   `ops_timeline`, collecting separated objective and feasibility witnesses on `decode`.
//!
//! Flow (pseudocode):
//! 1. Compile and validate `DecoderPlan` plus timeline owner maps once in `compile()`.
//! 2. Validate key slice length and finiteness on evaluation.
//! 3. Execute IR operations into `DECODER_SCRATCH` with zero heap reallocations.
//! 4. Return scalar `score` (`Problem::evaluate` / `evaluate_checked`) or `DecodedAssignment` (`decode`).
//!
//! Important criteria:
//! - Zero `unsafe` code, zero Python callbacks, and zero per-evaluation heap allocations.
//!
//! Inputs/Outputs:
//! - Input: Validated `DecoderPlan` and candidate `&[f64]` key vector.
//! - Output: Scalar score (`Problem::evaluate` / `evaluate_checked`) or `DecodedAssignment`.

use super::ir::{DecoderError, DecoderOp, DecoderPlan, UNASSIGNED};
use super::ops::{AssignCfg, ExecState, run_assign, run_filter_candidates, run_reduce, run_sort};
use super::ops_group::{GroupCfg, run_group_compatible, run_split_by_capacity};
use super::ops_timeline::TimelineView;
#[cfg(test)]
use super::scratch::collect_scratch_ptrs;
use super::scratch::{DecoderScratch, TimelinePlan, build_timeline_plans};
use crate::problem::Problem;
use std::cell::RefCell;
use std::sync::Arc;

/// Complete deterministic phenotype, feasibility witness, and separated objective breakdown.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAssignment {
    /// Entity IDs ordered by ascending `(key, entity_id)`.
    pub order: Vec<u32>,
    /// Assigned resource ID per entity, or `-1` when unassigned.
    pub assignments: Vec<i64>,
    /// Remaining integer capacity per resource after assignment or grouping.
    pub remaining_capacity: Vec<i64>,
    /// Number of entities left unassigned.
    pub unassigned_count: usize,
    /// Total integer capacity overflow across resources, groups, and splits.
    pub capacity_violation: i64,
    /// Whether every entity is assigned with zero capacity violation.
    pub feasible: bool,
    /// Unpenalized per-assignment cost term.
    pub per_assignment_cost: f64,
    /// Unpenalized shared resource, group, and split activation cost term.
    pub activation_cost: f64,
    /// Unpenalized total objective (`per_assignment_cost + activation_cost`).
    pub objective: f64,
    /// Penalized minimization score (`objective + penalty * unassigned + cap_penalty * violation`).
    pub score: f64,
    /// Assigned parent group ID per entity, or `-1` when unused or unassigned.
    pub group_assignments: Vec<i64>,
    /// Resource ID bound to each active parent group (`0..active_group_count`).
    pub group_resources: Vec<u32>,
    /// Assigned split sub-group ID per entity, or `-1` when unused or unassigned.
    pub split_assignments: Vec<i64>,
    /// Total number of opened parent groups.
    pub active_group_count: usize,
    /// Total number of opened capacity-split sub-groups.
    pub active_split_count: usize,
}

thread_local! {
    static DECODER_SCRATCH: RefCell<DecoderScratch> = const { RefCell::new(DecoderScratch::new()) };
}

/// Thread-safe compiled decoder implementing `rko_core::problem::Problem`.
#[derive(Clone, Debug)]
pub struct CompiledDecoder {
    plan: Arc<DecoderPlan>,
    timelines: Arc<Vec<TimelinePlan>>,
    op_timelines: Arc<Vec<Vec<usize>>>,
}

impl CompiledDecoder {
    /// Validate and compile a `DecoderPlan` into an immutable native problem evaluator.
    pub fn compile(plan: DecoderPlan) -> Result<Self, DecoderError> {
        plan.validate()?;
        let (timelines, op_timelines) = build_timeline_plans(&plan);
        Ok(Self {
            plan: Arc::new(plan),
            timelines: Arc::new(timelines),
            op_timelines: Arc::new(op_timelines),
        })
    }

    /// Return the validated decoder plan owned by this compiled decoder.
    #[must_use]
    pub fn plan(&self) -> &DecoderPlan {
        &self.plan
    }

    /// Evaluate `keys` and return the finite penalized scalar score with zero allocations.
    pub fn evaluate_checked(&self, keys: &[f64]) -> Result<f64, DecoderError> {
        DECODER_SCRATCH.with_borrow_mut(|scratch| {
            let state = self.execute_into_scratch(keys, scratch)?;
            Ok(state.score)
        })
    }

    /// Decode and evaluate `keys`, returning the full phenotype, feasibility, and score witness.
    pub fn decode(&self, keys: &[f64]) -> Result<DecodedAssignment, DecoderError> {
        DECODER_SCRATCH.with_borrow_mut(|scratch| {
            let state = self.execute_into_scratch(keys, scratch)?;
            Ok(build_decoded_assignment(&state, scratch))
        })
    }

    #[cfg(test)]
    pub(super) fn measure_scratch_after<F>(&self, body: F) -> (usize, usize, usize, usize)
    where
        F: FnOnce(),
    {
        self.reserve_thread_scratch();
        body();
        DECODER_SCRATCH.with_borrow(|scratch| {
            (
                scratch.sort_pairs.as_ptr() as usize,
                scratch.assignments.as_ptr() as usize,
                scratch.remaining.as_ptr() as usize,
                scratch.activated.as_ptr() as usize,
            )
        })
    }

    #[cfg(test)]
    pub(super) fn measure_all_scratch_ptrs<F>(&self, body: F) -> Vec<usize>
    where
        F: FnOnce(),
    {
        self.reserve_thread_scratch();
        body();
        DECODER_SCRATCH.with_borrow(collect_scratch_ptrs)
    }

    fn reserve_thread_scratch(&self) {
        let data = &self.plan.data;
        DECODER_SCRATCH.with_borrow_mut(|scratch| {
            scratch.reserve_for(
                data.entity_count,
                data.resource_count,
                data.eligibility_targets.len(),
                &self.timelines,
            );
        });
    }

    fn execute_into_scratch(
        &self,
        keys: &[f64],
        scratch: &mut DecoderScratch,
    ) -> Result<ExecState, DecoderError> {
        self.validate_keys(keys)?;
        let data = &self.plan.data;
        scratch.reserve_for(
            data.entity_count,
            data.resource_count,
            data.eligibility_targets.len(),
            &self.timelines,
        );
        let mut state = ExecState::default();
        for (op_index, op) in self.plan.operations.iter().enumerate() {
            self.step_op(op_index, op, keys, &mut state, scratch)?;
        }
        Ok(state)
    }

    fn step_op(
        &self,
        op_index: usize,
        op: &DecoderOp,
        keys: &[f64],
        state: &mut ExecState,
        scratch: &mut DecoderScratch,
    ) -> Result<(), DecoderError> {
        let data = &self.plan.data;
        let view = TimelineView::new(&self.timelines, &self.op_timelines[op_index]);
        match op {
            DecoderOp::SortEntities { key_slice, .. } => {
                run_sort(
                    keys,
                    &self.plan.key_slices[*key_slice],
                    data.entity_count,
                    scratch,
                );
                Ok(())
            }
            DecoderOp::FilterCandidates {
                source, predicates, ..
            } => {
                run_filter_candidates(data, source.is_some(), predicates, scratch);
                Ok(())
            }
            DecoderOp::AssignFirstFeasible {
                candidates,
                capacity_slot,
                policy,
                ..
            } => {
                let cfg = AssignCfg {
                    use_filtered: candidates.is_some(),
                    capacity_slot: *capacity_slot,
                    policy: *policy,
                };
                run_assign(data, cfg, view, state, scratch);
                Ok(())
            }
            DecoderOp::GroupCompatible {
                candidates,
                capacity_slot,
                max_groups_slot,
                allow_capacity_overflow,
                predicates,
                ..
            } => {
                let cfg = GroupCfg {
                    use_filtered: candidates.is_some(),
                    capacity_slot: *capacity_slot,
                    max_groups_slot: *max_groups_slot,
                    allow_overflow: *allow_capacity_overflow,
                    predicates,
                };
                run_group_compatible(data, &cfg, view, state, scratch);
                Ok(())
            }
            DecoderOp::SplitByCapacity {
                sub_capacity_slot,
                max_splits_slot,
                ..
            } => {
                run_split_by_capacity(data, *sub_capacity_slot, *max_splits_slot, state, scratch);
                Ok(())
            }
            DecoderOp::ReduceCost { cost_mode, .. } => run_reduce(data, *cost_mode, state, scratch),
        }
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
}

impl Problem for CompiledDecoder {
    fn dimension(&self) -> usize {
        self.plan.key_dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        DECODER_SCRATCH.with_borrow_mut(|scratch| match self.execute_into_scratch(keys, scratch) {
            Ok(state) => state.score,
            Err(_) => f64::NAN,
        })
    }

    fn with_thread_context(&self, body: &mut dyn FnMut()) {
        self.reserve_thread_scratch();
        body();
    }
}

fn build_decoded_assignment(state: &ExecState, scratch: &DecoderScratch) -> DecodedAssignment {
    let assignments = map_sentinel_slice(&scratch.assignments);
    let group_assignments = if state.has_groups {
        map_sentinel_slice(&scratch.group_assignments)
    } else {
        Vec::new()
    };
    let group_resources = if state.has_groups {
        scratch.group_resource[..state.active_group_count].to_vec()
    } else {
        Vec::new()
    };
    let split_assignments = if state.has_splits {
        map_sentinel_slice(&scratch.split_assignments)
    } else {
        Vec::new()
    };
    DecodedAssignment {
        order: scratch.order.clone(),
        assignments,
        remaining_capacity: scratch.remaining.clone(),
        unassigned_count: state.unassigned,
        capacity_violation: state.capacity_violation,
        feasible: state.feasible,
        per_assignment_cost: state.per_assignment_cost,
        activation_cost: state.activation_cost,
        objective: state.objective,
        score: state.score,
        group_assignments,
        group_resources,
        split_assignments,
        active_group_count: state.active_group_count,
        active_split_count: state.active_split_count,
    }
}

fn map_sentinel_slice(values: &[u32]) -> Vec<i64> {
    values
        .iter()
        .map(|&entry| {
            if entry == UNASSIGNED {
                -1
            } else {
                i64::from(entry)
            }
        })
        .collect()
}
