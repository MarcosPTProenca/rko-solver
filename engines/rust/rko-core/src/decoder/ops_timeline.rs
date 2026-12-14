//! Hot-path interval overlap verification and recording over precompiled timelines.
//!
//! Objective:
//! - Check and record non-overlapping resource intervals per entity owner and resource owner
//!   inside pre-reserved `TimelineScratch` buffers without heap allocation.
//!
//! Technical approach:
//! - Wrap active `TimelinePlan` slice references in `TimelineView` and pass `(entity, res, group)`
//!   in `TimelineProbe` to keep helper parameter counts `<= 5` and complexity `<= 6`.
//!
//! Flow (pseudocode):
//! 1. Reset active `TimelineScratch` linked-list heads at the start of an operator.
//! 2. Verify every active timeline allows `(entity, res, group)` before placement.
//! 3. Record non-empty `[start, end)` spans onto entity and resource linked lists upon placement.
//!
//! Important criteria:
//! - Zero-duration intervals (`start >= end`) never conflict or insert list entries.
//! - Same-group entries on a shared resource owner do not conflict with their own group.
//!
//! Inputs/Outputs:
//! - Input: `InstanceData`, `TimelineView`, `TimelineProbe`, and `TimelineScratch` slices.
//! - Output: Boolean feasibility or updated linked-list entries.

use super::ir::{InstanceData, UNASSIGNED};
use super::predicates::intervals_overlap;
use super::scratch::{TimelinePlan, TimelineScratch};

#[derive(Clone, Copy)]
pub(super) struct TimelineView<'a> {
    all_plans: &'a [TimelinePlan],
    active_ids: &'a [usize],
}

impl<'a> TimelineView<'a> {
    pub(super) fn new(all_plans: &'a [TimelinePlan], active_ids: &'a [usize]) -> Self {
        Self {
            all_plans,
            active_ids,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct TimelineProbe {
    pub(super) entity: usize,
    pub(super) res: usize,
    pub(super) group: u32,
}

#[derive(Clone, Copy)]
struct Span {
    start: i64,
    end: i64,
}

pub(super) fn reset_active_timelines(view: TimelineView<'_>, scratches: &mut [TimelineScratch]) {
    for &tid in view.active_ids {
        scratches[tid].reset(&view.all_plans[tid]);
    }
}

fn active_span(data: &InstanceData, plan: &TimelinePlan, res: usize) -> Option<Span> {
    let interval = &data.intervals[plan.interval_table];
    let span = Span {
        start: interval.starts[res],
        end: interval.ends[res],
    };
    (span.start < span.end).then_some(span)
}

pub(super) fn timelines_accept(
    data: &InstanceData,
    probe: TimelineProbe,
    view: TimelineView<'_>,
    scratches: &[TimelineScratch],
) -> bool {
    for &tid in view.active_ids {
        let plan = &view.all_plans[tid];
        let Some(span) = active_span(data, plan, probe.res) else {
            continue;
        };
        if !entity_timeline_accepts(plan, &scratches[tid], probe.entity, span)
            || !resource_timeline_accepts(plan, &scratches[tid], probe, span)
        {
            return false;
        }
    }
    true
}

fn entity_timeline_accepts(
    plan: &TimelinePlan,
    scratch: &TimelineScratch,
    entity: usize,
    span: Span,
) -> bool {
    if !plan.track_entity {
        return true;
    }
    let owner = plan.entity_owner_ids[entity] as usize;
    let mut cursor = scratch.entity_head[owner];
    while cursor != UNASSIGNED {
        let idx = cursor as usize;
        if intervals_overlap(
            span.start,
            span.end,
            scratch.entity_start[idx],
            scratch.entity_end[idx],
        ) {
            return false;
        }
        cursor = scratch.entity_next[idx];
    }
    true
}

fn resource_timeline_accepts(
    plan: &TimelinePlan,
    scratch: &TimelineScratch,
    probe: TimelineProbe,
    span: Span,
) -> bool {
    if !plan.track_resource {
        return true;
    }
    let owner = plan.resource_owner_ids[probe.res] as usize;
    let mut cursor = scratch.res_head[owner];
    while cursor != UNASSIGNED {
        let idx = cursor as usize;
        let same_group = probe.group != UNASSIGNED && scratch.res_group[idx] == probe.group;
        if !same_group
            && intervals_overlap(
                span.start,
                span.end,
                scratch.res_start[idx],
                scratch.res_end[idx],
            )
        {
            return false;
        }
        cursor = scratch.res_next[idx];
    }
    true
}

pub(super) fn record_timelines(
    data: &InstanceData,
    probe: TimelineProbe,
    view: TimelineView<'_>,
    scratches: &mut [TimelineScratch],
) {
    for &tid in view.active_ids {
        let plan = &view.all_plans[tid];
        let Some(span) = active_span(data, plan, probe.res) else {
            continue;
        };
        record_one_entry(plan, &mut scratches[tid], probe, span);
    }
}

fn record_one_entry(
    plan: &TimelinePlan,
    scratch: &mut TimelineScratch,
    probe: TimelineProbe,
    span: Span,
) {
    if plan.track_entity {
        let owner = plan.entity_owner_ids[probe.entity] as usize;
        let idx = scratch.entity_start.len() as u32;
        scratch.entity_start.push(span.start);
        scratch.entity_end.push(span.end);
        scratch.entity_next.push(scratch.entity_head[owner]);
        scratch.entity_head[owner] = idx;
    }
    if plan.track_resource {
        let owner = plan.resource_owner_ids[probe.res] as usize;
        let idx = scratch.res_start.len() as u32;
        scratch.res_start.push(span.start);
        scratch.res_end.push(span.end);
        scratch.res_group.push(probe.group);
        scratch.res_next.push(scratch.res_head[owner]);
        scratch.res_head[owner] = idx;
    }
}
