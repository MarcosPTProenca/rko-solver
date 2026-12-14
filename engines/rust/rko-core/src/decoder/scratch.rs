//! Thread-local zero-allocation scratch buffers and precompiled timeline plans.
//!
//! Objective:
//! - Own reusable `thread_local!` evaluation buffers (`DecoderScratch`, `TimelineScratch`) and
//!   precomputed immutable `TimelinePlan` owner mappings compiled once per `DecoderPlan`.
//!
//! Technical approach:
//! - Map arbitrary signed owner IDs onto contiguous `0..owner_count` indices once during
//!   compilation using `BTreeMap` so hot-path conflict checks use flat slice lookups.
//! - Pre-reserve every scratch vector up to its static compile-time upper bound (`entity_count`,
//!   `resource_count`, `eligibility_targets.len()`) so search evaluations perform zero heap churn.
//!
//! Flow (pseudocode):
//! 1. Build `TimelinePlan` and `op_timelines` across `DecoderPlan::operations`.
//! 2. Pre-reserve `DecoderScratch` and `TimelineScratch` slots in `reserve_for`.
//! 3. Expose `with_scratch` / `collect_scratch_ptrs` to `runtime` and tests.
//!
//! Important criteria:
//! - Always clear vectors before resizing capacity so `reserve` never under-allocates.
//! - Zero `unsafe` code and zero cross-thread mutable sharing.
//!
//! Inputs/Outputs:
//! - Input: Validated `DecoderPlan` dimensions and timeline predicates.
//! - Output: Compiled timeline mappings and pre-sized thread-local scratch buffers.

use super::ir::{DecoderOp, DecoderPlan, UNASSIGNED};
use super::predicates::PredicateAtom;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub(super) struct TimelinePlan {
    pub(super) interval_table: usize,
    pub(super) track_entity: bool,
    pub(super) entity_owner_ids: Vec<u32>,
    pub(super) entity_owner_count: usize,
    pub(super) track_resource: bool,
    pub(super) resource_owner_ids: Vec<u32>,
    pub(super) resource_owner_count: usize,
}

#[derive(Default)]
pub(super) struct TimelineScratch {
    pub(super) entity_head: Vec<u32>,
    pub(super) entity_next: Vec<u32>,
    pub(super) entity_start: Vec<i64>,
    pub(super) entity_end: Vec<i64>,
    pub(super) res_head: Vec<u32>,
    pub(super) res_next: Vec<u32>,
    pub(super) res_start: Vec<i64>,
    pub(super) res_end: Vec<i64>,
    pub(super) res_group: Vec<u32>,
}

impl TimelineScratch {
    pub(super) fn reserve_for(&mut self, plan: &TimelinePlan, entity_count: usize) {
        if plan.track_entity {
            ensure_capacity(&mut self.entity_head, plan.entity_owner_count);
            ensure_capacity(&mut self.entity_next, entity_count);
            ensure_capacity(&mut self.entity_start, entity_count);
            ensure_capacity(&mut self.entity_end, entity_count);
        }
        if plan.track_resource {
            ensure_capacity(&mut self.res_head, plan.resource_owner_count);
            ensure_capacity(&mut self.res_next, entity_count);
            ensure_capacity(&mut self.res_start, entity_count);
            ensure_capacity(&mut self.res_end, entity_count);
            ensure_capacity(&mut self.res_group, entity_count);
        }
    }

    pub(super) fn reset(&mut self, plan: &TimelinePlan) {
        if plan.track_entity {
            self.entity_head.clear();
            self.entity_head.resize(plan.entity_owner_count, UNASSIGNED);
            self.entity_next.clear();
            self.entity_start.clear();
            self.entity_end.clear();
        }
        if plan.track_resource {
            self.res_head.clear();
            self.res_head.resize(plan.resource_owner_count, UNASSIGNED);
            self.res_next.clear();
            self.res_start.clear();
            self.res_end.clear();
            self.res_group.clear();
        }
    }
}

pub(super) struct DecoderScratch {
    pub(super) sort_pairs: Vec<(u64, u32)>,
    pub(super) order: Vec<u32>,
    pub(super) remaining: Vec<i64>,
    pub(super) assignments: Vec<u32>,
    pub(super) activated: Vec<u8>,
    pub(super) filtered_offsets: Vec<u32>,
    pub(super) filtered_targets: Vec<u32>,
    pub(super) prev_filtered_offsets: Vec<u32>,
    pub(super) prev_filtered_targets: Vec<u32>,
    pub(super) group_assignments: Vec<u32>,
    pub(super) group_resource: Vec<u32>,
    pub(super) group_load: Vec<i64>,
    pub(super) group_head: Vec<u32>,
    pub(super) group_tail: Vec<u32>,
    pub(super) group_res_next: Vec<u32>,
    pub(super) member_next: Vec<u32>,
    pub(super) res_group_head: Vec<u32>,
    pub(super) res_group_tail: Vec<u32>,
    pub(super) res_group_count: Vec<usize>,
    pub(super) split_assignments: Vec<u32>,
    pub(super) split_resource: Vec<u32>,
    pub(super) split_load: Vec<i64>,
    pub(super) split_parent_next: Vec<u32>,
    pub(super) parent_split_head: Vec<u32>,
    pub(super) parent_split_tail: Vec<u32>,
    pub(super) parent_split_count: Vec<usize>,
    pub(super) timelines: Vec<TimelineScratch>,
}

impl DecoderScratch {
    pub(super) const fn new() -> Self {
        Self {
            sort_pairs: Vec::new(),
            order: Vec::new(),
            remaining: Vec::new(),
            assignments: Vec::new(),
            activated: Vec::new(),
            filtered_offsets: Vec::new(),
            filtered_targets: Vec::new(),
            prev_filtered_offsets: Vec::new(),
            prev_filtered_targets: Vec::new(),
            group_assignments: Vec::new(),
            group_resource: Vec::new(),
            group_load: Vec::new(),
            group_head: Vec::new(),
            group_tail: Vec::new(),
            group_res_next: Vec::new(),
            member_next: Vec::new(),
            res_group_head: Vec::new(),
            res_group_tail: Vec::new(),
            res_group_count: Vec::new(),
            split_assignments: Vec::new(),
            split_resource: Vec::new(),
            split_load: Vec::new(),
            split_parent_next: Vec::new(),
            parent_split_head: Vec::new(),
            parent_split_tail: Vec::new(),
            parent_split_count: Vec::new(),
            timelines: Vec::new(),
        }
    }

    pub(super) fn reserve_for(
        &mut self,
        entity_count: usize,
        resource_count: usize,
        target_count: usize,
        timeline_plans: &[TimelinePlan],
    ) {
        self.reserve_core(entity_count, resource_count, target_count);
        self.reserve_groups(entity_count, resource_count);
        self.reserve_splits(entity_count);
        if self.timelines.len() < timeline_plans.len() {
            self.timelines
                .resize_with(timeline_plans.len(), TimelineScratch::default);
        }
        for (slot, plan) in self.timelines.iter_mut().zip(timeline_plans) {
            slot.reserve_for(plan, entity_count);
        }
    }

    fn reserve_core(&mut self, entity_count: usize, resource_count: usize, target_count: usize) {
        ensure_capacity(&mut self.sort_pairs, entity_count);
        ensure_capacity(&mut self.order, entity_count);
        ensure_capacity(&mut self.assignments, entity_count);
        ensure_capacity(&mut self.remaining, resource_count);
        ensure_capacity(&mut self.activated, resource_count);
        ensure_capacity(&mut self.filtered_offsets, entity_count + 1);
        ensure_capacity(&mut self.filtered_targets, target_count);
        ensure_capacity(&mut self.prev_filtered_offsets, entity_count + 1);
        ensure_capacity(&mut self.prev_filtered_targets, target_count);
    }

    fn reserve_groups(&mut self, entity_count: usize, resource_count: usize) {
        ensure_capacity(&mut self.group_assignments, entity_count);
        ensure_capacity(&mut self.group_resource, entity_count);
        ensure_capacity(&mut self.group_load, entity_count);
        ensure_capacity(&mut self.group_head, entity_count);
        ensure_capacity(&mut self.group_tail, entity_count);
        ensure_capacity(&mut self.group_res_next, entity_count);
        ensure_capacity(&mut self.member_next, entity_count);
        ensure_capacity(&mut self.res_group_head, resource_count);
        ensure_capacity(&mut self.res_group_tail, resource_count);
        ensure_capacity(&mut self.res_group_count, resource_count);
    }

    fn reserve_splits(&mut self, entity_count: usize) {
        ensure_capacity(&mut self.split_assignments, entity_count);
        ensure_capacity(&mut self.split_resource, entity_count);
        ensure_capacity(&mut self.split_load, entity_count);
        ensure_capacity(&mut self.split_parent_next, entity_count);
        ensure_capacity(&mut self.parent_split_head, entity_count);
        ensure_capacity(&mut self.parent_split_tail, entity_count);
        ensure_capacity(&mut self.parent_split_count, entity_count);
    }
}

fn ensure_capacity<T>(vec: &mut Vec<T>, needed: usize) {
    vec.clear();
    if vec.capacity() < needed {
        vec.reserve(needed - vec.capacity());
    }
}

struct TimelineBuilder<'a> {
    plan: &'a DecoderPlan,
    timelines: Vec<TimelinePlan>,
    slot_timelines: Vec<Vec<usize>>,
    op_timelines: Vec<Vec<usize>>,
}

impl<'a> TimelineBuilder<'a> {
    fn new(plan: &'a DecoderPlan) -> Self {
        let len = plan.operations.len();
        Self {
            plan,
            timelines: Vec::new(),
            slot_timelines: vec![Vec::new(); len],
            op_timelines: vec![Vec::new(); len],
        }
    }

    fn step(&mut self, idx: usize, op: &DecoderOp) {
        match op {
            DecoderOp::FilterCandidates {
                output,
                source,
                predicates,
            } => {
                let mut ids = source
                    .map(|src| self.slot_timelines[src].clone())
                    .unwrap_or_default();
                append_time_plans(self.plan, predicates, &mut self.timelines, &mut ids);
                self.slot_timelines[*output] = ids;
            }
            DecoderOp::AssignFirstFeasible {
                candidates: Some(src),
                ..
            } => {
                self.op_timelines[idx] = self.slot_timelines[*src].clone();
            }
            DecoderOp::GroupCompatible {
                candidates,
                predicates,
                ..
            } => {
                let mut ids = candidates
                    .map(|src| self.slot_timelines[src].clone())
                    .unwrap_or_default();
                append_time_plans(self.plan, predicates, &mut self.timelines, &mut ids);
                self.op_timelines[idx] = ids;
            }
            _ => {}
        }
    }
}

pub(super) fn build_timeline_plans(plan: &DecoderPlan) -> (Vec<TimelinePlan>, Vec<Vec<usize>>) {
    let mut builder = TimelineBuilder::new(plan);
    for (idx, op) in plan.operations.iter().enumerate() {
        builder.step(idx, op);
    }
    (builder.timelines, builder.op_timelines)
}

fn append_time_plans(
    plan: &DecoderPlan,
    predicates: &[PredicateAtom],
    timelines: &mut Vec<TimelinePlan>,
    out_ids: &mut Vec<usize>,
) {
    for atom in predicates {
        if let PredicateAtom::NoTimeConflict {
            interval_table,
            entity_owner_attr,
            resource_owner_attr,
        } = atom
        {
            let timeline_id = timelines.len();
            timelines.push(compile_timeline_plan(
                plan,
                *interval_table,
                *entity_owner_attr,
                *resource_owner_attr,
            ));
            out_ids.push(timeline_id);
        }
    }
}

fn compile_timeline_plan(
    plan: &DecoderPlan,
    interval_table: usize,
    entity_owner_attr: Option<usize>,
    resource_owner_attr: Option<usize>,
) -> TimelinePlan {
    let data = &plan.data;
    let track_entity = entity_owner_attr.is_some() || resource_owner_attr.is_none();
    let (entity_owner_ids, entity_owner_count) = if !track_entity {
        (Vec::new(), 0)
    } else if let Some(attr) = entity_owner_attr {
        dense_owner_ids(&data.entity_attributes[attr])
    } else {
        (vec![0; data.entity_count], 1)
    };
    let track_resource = resource_owner_attr.is_some();
    let (resource_owner_ids, resource_owner_count) = if let Some(attr) = resource_owner_attr {
        dense_owner_ids(&data.resource_attributes[attr])
    } else {
        (Vec::new(), 0)
    };
    TimelinePlan {
        interval_table,
        track_entity,
        entity_owner_ids,
        entity_owner_count,
        track_resource,
        resource_owner_ids,
        resource_owner_count,
    }
}

fn dense_owner_ids(values: &[i64]) -> (Vec<u32>, usize) {
    let mut map = BTreeMap::new();
    let mut ids = Vec::with_capacity(values.len());
    for &value in values {
        let next_id = map.len() as u32;
        let id = *map.entry(value).or_insert(next_id);
        ids.push(id);
    }
    (ids, map.len())
}

#[cfg(test)]
pub(super) fn collect_scratch_ptrs(scratch: &DecoderScratch) -> Vec<usize> {
    let mut ptrs = vec![
        scratch.sort_pairs.as_ptr() as usize,
        scratch.order.as_ptr() as usize,
        scratch.assignments.as_ptr() as usize,
        scratch.remaining.as_ptr() as usize,
        scratch.activated.as_ptr() as usize,
        scratch.filtered_offsets.as_ptr() as usize,
        scratch.filtered_targets.as_ptr() as usize,
        scratch.prev_filtered_offsets.as_ptr() as usize,
        scratch.prev_filtered_targets.as_ptr() as usize,
        scratch.group_assignments.as_ptr() as usize,
        scratch.group_resource.as_ptr() as usize,
        scratch.group_load.as_ptr() as usize,
        scratch.group_head.as_ptr() as usize,
        scratch.group_tail.as_ptr() as usize,
        scratch.group_res_next.as_ptr() as usize,
        scratch.member_next.as_ptr() as usize,
        scratch.res_group_head.as_ptr() as usize,
        scratch.res_group_tail.as_ptr() as usize,
        scratch.res_group_count.as_ptr() as usize,
        scratch.split_assignments.as_ptr() as usize,
        scratch.split_resource.as_ptr() as usize,
        scratch.split_load.as_ptr() as usize,
        scratch.split_parent_next.as_ptr() as usize,
        scratch.parent_split_head.as_ptr() as usize,
        scratch.parent_split_tail.as_ptr() as usize,
        scratch.parent_split_count.as_ptr() as usize,
    ];
    for tl in &scratch.timelines {
        ptrs.push(tl.entity_head.as_ptr() as usize);
        ptrs.push(tl.entity_next.as_ptr() as usize);
        ptrs.push(tl.entity_start.as_ptr() as usize);
        ptrs.push(tl.entity_end.as_ptr() as usize);
        ptrs.push(tl.res_head.as_ptr() as usize);
        ptrs.push(tl.res_next.as_ptr() as usize);
        ptrs.push(tl.res_start.as_ptr() as usize);
        ptrs.push(tl.res_end.as_ptr() as usize);
        ptrs.push(tl.res_group.as_ptr() as usize);
    }
    ptrs
}
