//! Hot-path grouping (`GroupCompatible`) and capacity-splitting (`SplitByCapacity`) kernels.
//!
//! Objective:
//! - Partition ordered entities into compatible groups on resources and split formed parent
//!   groups into capacity-bounded sub-groups with zero per-evaluation heap allocations.
//!
//! Technical approach:
//! - Store per-resource group lists and per-group member/split lists inside flat pre-reserved
//!   arrays in `DecoderScratch`, wrapped in `GroupCtx` so every helper stays `<= 5` params
//!   and `<= 7` cyclomatic complexity.
//!
//! Flow (pseudocode):
//! 1. Reset group linked-list arrays and active timelines.
//! 2. For each ordered entity, try hard-feasible existing groups or open a new group; fall back
//!    to solo/existing soft overflow if enabled.
//! 3. Update remaining capacity, overflow violations, and group witness metadata.
//! 4. When `SplitByCapacity` runs, bin-pack each parent group's members into sub-groups.
//!
//! Important criteria:
//! - Parent group creation order and member insertion order stay deterministic.
//! - Soft capacity and split overflows accumulate cleanly into `capacity_violation`.
//!
//! Inputs/Outputs:
//! - Input: `InstanceData`, `GroupCfg`, `TimelineView`, and scratch buffers.
//! - Output: Updated group/split assignments and capacity-violation witnesses.

use super::ir::{InstanceData, UNASSIGNED};
use super::ops::ExecState;
use super::ops_timeline::{
    TimelineProbe, TimelineView, record_timelines, reset_active_timelines, timelines_accept,
};
use super::predicates::{PredicateAtom, eval_resource_filter};
use super::scratch::DecoderScratch;

pub(super) struct GroupCfg<'a> {
    pub(super) use_filtered: bool,
    pub(super) capacity_slot: usize,
    pub(super) max_groups_slot: Option<usize>,
    pub(super) allow_overflow: bool,
    pub(super) predicates: &'a [PredicateAtom],
}

#[derive(Clone, Copy)]
struct GroupTarget {
    entity: usize,
    res: usize,
    demand: i64,
    cap_limit: Option<i64>,
}

struct GroupCtx<'a> {
    data: &'a InstanceData,
    cfg: &'a GroupCfg<'a>,
    cap_slice: &'a [i64],
    max_groups: Option<&'a [i64]>,
    view: TimelineView<'a>,
    group_count: usize,
}

impl<'a> GroupCtx<'a> {
    fn candidate_range(&self, entity: usize, scratch: &DecoderScratch) -> (usize, usize) {
        if self.cfg.use_filtered {
            (
                scratch.filtered_offsets[entity] as usize,
                scratch.filtered_offsets[entity + 1] as usize,
            )
        } else {
            (
                self.data.eligibility_offsets[entity] as usize,
                self.data.eligibility_offsets[entity + 1] as usize,
            )
        }
    }

    fn candidate_at(&self, idx: usize, scratch: &DecoderScratch) -> usize {
        if self.cfg.use_filtered {
            scratch.filtered_targets[idx] as usize
        } else {
            self.data.eligibility_targets[idx] as usize
        }
    }

    fn place_entity(&mut self, entity: usize, scratch: &mut DecoderScratch) -> bool {
        self.try_pass(entity, false, scratch)
            || (self.cfg.allow_overflow && self.try_pass(entity, true, scratch))
    }

    fn try_pass(&mut self, entity: usize, soft: bool, scratch: &mut DecoderScratch) -> bool {
        let (start, stop) = self.candidate_range(entity, scratch);
        let demand = self.data.demands[entity];
        for idx in start..stop {
            let res = self.candidate_at(idx, scratch);
            let target = GroupTarget {
                entity,
                res,
                demand,
                cap_limit: (!soft).then_some(self.cap_slice[res]),
            };
            if self.try_resource(target, soft, scratch) {
                return true;
            }
        }
        false
    }

    fn try_resource(
        &mut self,
        target: GroupTarget,
        soft: bool,
        scratch: &mut DecoderScratch,
    ) -> bool {
        if soft {
            if self.try_open(target, scratch) {
                return true;
            }
            return self.try_existing(target, scratch);
        }
        self.try_existing(target, scratch) || self.try_open(target, scratch)
    }

    fn try_existing(&self, target: GroupTarget, scratch: &mut DecoderScratch) -> bool {
        if let Some(group) =
            find_fitting_group(self.data, self.cfg.predicates, target, self.view, scratch)
        {
            append_to_group(
                self.data,
                target.entity,
                target.res,
                group,
                self.view,
                scratch,
            );
            return true;
        }
        false
    }

    fn try_open(&mut self, target: GroupTarget, scratch: &mut DecoderScratch) -> bool {
        if can_open_new_group(self.data, target, self.max_groups, self.view, scratch) {
            open_new_group(
                self.data,
                target.entity,
                target.res,
                self.view,
                &mut self.group_count,
                scratch,
            );
            return true;
        }
        false
    }
}

pub(super) fn run_group_compatible(
    data: &InstanceData,
    cfg: &GroupCfg<'_>,
    view: TimelineView<'_>,
    state: &mut ExecState,
    scratch: &mut DecoderScratch,
) {
    init_group_scratch(data, view, scratch);
    let cap_slice = data
        .capacity_slice(cfg.capacity_slot)
        .expect("validated capacity slot");
    let max_groups = cfg
        .max_groups_slot
        .map(|slot| data.capacity_slice(slot).expect("validated slot"));
    let mut ctx = GroupCtx {
        data,
        cfg,
        cap_slice,
        max_groups,
        view,
        group_count: 0,
    };
    let mut unassigned = 0usize;
    for order_idx in 0..data.entity_count {
        let entity = scratch.order[order_idx] as usize;
        if !ctx.place_entity(entity, scratch) {
            unassigned += 1;
        }
    }
    finalize_group_state(data, cap_slice, ctx.group_count, unassigned, state, scratch);
}

fn init_group_scratch(data: &InstanceData, view: TimelineView<'_>, scratch: &mut DecoderScratch) {
    scratch.assignments.clear();
    scratch.assignments.resize(data.entity_count, UNASSIGNED);
    scratch.group_assignments.clear();
    scratch
        .group_assignments
        .resize(data.entity_count, UNASSIGNED);
    scratch.member_next.clear();
    scratch.member_next.resize(data.entity_count, UNASSIGNED);
    scratch.group_resource.clear();
    scratch.group_load.clear();
    scratch.group_head.clear();
    scratch.group_tail.clear();
    scratch.group_res_next.clear();
    scratch.res_group_head.clear();
    scratch
        .res_group_head
        .resize(data.resource_count, UNASSIGNED);
    scratch.res_group_tail.clear();
    scratch
        .res_group_tail
        .resize(data.resource_count, UNASSIGNED);
    scratch.res_group_count.clear();
    scratch.res_group_count.resize(data.resource_count, 0);
    reset_active_timelines(view, &mut scratch.timelines);
}

fn find_fitting_group(
    data: &InstanceData,
    predicates: &[PredicateAtom],
    target: GroupTarget,
    view: TimelineView<'_>,
    scratch: &DecoderScratch,
) -> Option<usize> {
    let mut cursor = scratch.res_group_head[target.res];
    while cursor != UNASSIGNED {
        let group = cursor as usize;
        let fits = target
            .cap_limit
            .is_none_or(|cap| scratch.group_load[group] + target.demand <= cap);
        let probe = TimelineProbe {
            entity: target.entity,
            res: target.res,
            group: cursor,
        };
        if fits
            && timelines_accept(data, probe, view, &scratch.timelines)
            && group_predicates_accept(data, predicates, target, group, scratch)
        {
            return Some(group);
        }
        cursor = scratch.group_res_next[group];
    }
    None
}

fn can_open_new_group(
    data: &InstanceData,
    target: GroupTarget,
    max_groups: Option<&[i64]>,
    view: TimelineView<'_>,
    scratch: &DecoderScratch,
) -> bool {
    if let Some(cap) = target.cap_limit
        && target.demand > cap
    {
        return false;
    }
    if let Some(limits) = max_groups
        && (scratch.res_group_count[target.res] as i64) >= limits[target.res]
    {
        return false;
    }
    let probe = TimelineProbe {
        entity: target.entity,
        res: target.res,
        group: UNASSIGNED,
    };
    timelines_accept(data, probe, view, &scratch.timelines)
}

fn group_predicates_accept(
    data: &InstanceData,
    predicates: &[PredicateAtom],
    target: GroupTarget,
    group: usize,
    scratch: &DecoderScratch,
) -> bool {
    let head = scratch.group_head[group] as usize;
    for atom in predicates {
        if !single_group_atom_accepts(data, atom, target, head, group, scratch) {
            return false;
        }
    }
    true
}

fn single_group_atom_accepts(
    data: &InstanceData,
    atom: &PredicateAtom,
    target: GroupTarget,
    head: usize,
    group: usize,
    scratch: &DecoderScratch,
) -> bool {
    match atom {
        PredicateAtom::SameEntityAttr {
            attr,
            resource_filter,
        } => {
            !eval_resource_filter(resource_filter, data, target.res)
                || data.entity_attributes[*attr][target.entity]
                    == data.entity_attributes[*attr][head]
        }
        PredicateAtom::CompatibleEntityEntity { relation, forbid } => {
            group_members_compatible(data, *relation, *forbid, target.entity, group, scratch)
        }
        _ => true,
    }
}

fn group_members_compatible(
    data: &InstanceData,
    relation: usize,
    forbid: bool,
    entity: usize,
    group: usize,
    scratch: &DecoderScratch,
) -> bool {
    let rel = &data.relations[relation];
    let mut member = scratch.group_head[group];
    while member != UNASSIGNED {
        if !rel.entity_pair_allowed(entity, member as usize, forbid) {
            return false;
        }
        member = scratch.member_next[member as usize];
    }
    true
}

fn append_to_group(
    data: &InstanceData,
    entity: usize,
    res: usize,
    group: usize,
    view: TimelineView<'_>,
    scratch: &mut DecoderScratch,
) {
    let tail = scratch.group_tail[group] as usize;
    scratch.member_next[tail] = entity as u32;
    scratch.member_next[entity] = UNASSIGNED;
    scratch.group_tail[group] = entity as u32;
    scratch.group_load[group] += data.demands[entity];
    scratch.assignments[entity] = res as u32;
    scratch.group_assignments[entity] = group as u32;
    let probe = TimelineProbe {
        entity,
        res,
        group: group as u32,
    };
    record_timelines(data, probe, view, &mut scratch.timelines);
}

fn open_new_group(
    data: &InstanceData,
    entity: usize,
    res: usize,
    view: TimelineView<'_>,
    group_count: &mut usize,
    scratch: &mut DecoderScratch,
) {
    let group = *group_count;
    *group_count += 1;
    let group_u32 = group as u32;
    scratch.group_resource.push(res as u32);
    scratch.group_load.push(data.demands[entity]);
    scratch.group_head.push(entity as u32);
    scratch.group_tail.push(entity as u32);
    scratch.group_res_next.push(UNASSIGNED);
    scratch.member_next[entity] = UNASSIGNED;
    if scratch.res_group_head[res] == UNASSIGNED {
        scratch.res_group_head[res] = group_u32;
    } else {
        let prev_tail = scratch.res_group_tail[res] as usize;
        scratch.group_res_next[prev_tail] = group_u32;
    }
    scratch.res_group_tail[res] = group_u32;
    scratch.res_group_count[res] += 1;
    scratch.assignments[entity] = res as u32;
    scratch.group_assignments[entity] = group_u32;
    let probe = TimelineProbe {
        entity,
        res,
        group: group_u32,
    };
    record_timelines(data, probe, view, &mut scratch.timelines);
}

fn finalize_group_state(
    data: &InstanceData,
    cap_slice: &[i64],
    group_count: usize,
    unassigned: usize,
    state: &mut ExecState,
    scratch: &mut DecoderScratch,
) {
    scratch.remaining.clear();
    scratch.remaining.resize(data.resource_count, 0);
    for (r, &opened) in scratch.res_group_count.iter().enumerate() {
        scratch.remaining[r] = if opened == 0 {
            cap_slice[r]
        } else {
            cap_slice[r] * (opened as i64)
        };
    }
    let mut violation = 0i64;
    for g in 0..group_count {
        let r = scratch.group_resource[g] as usize;
        let load = scratch.group_load[g];
        scratch.remaining[r] -= load;
        if load > cap_slice[r] {
            violation += load - cap_slice[r];
        }
    }
    state.unassigned = unassigned;
    state.capacity_violation = violation;
    state.has_groups = true;
    state.has_splits = false;
    state.active_group_count = group_count;
    state.active_split_count = 0;
}

struct SplitBounds {
    cap: i64,
    limit: Option<usize>,
}

pub(super) fn run_split_by_capacity(
    data: &InstanceData,
    sub_capacity_slot: usize,
    max_splits_slot: Option<usize>,
    state: &mut ExecState,
    scratch: &mut DecoderScratch,
) {
    let sub_cap = data
        .capacity_slice(sub_capacity_slot)
        .expect("validated sub_capacity slot");
    let max_splits = max_splits_slot.map(|slot| data.capacity_slice(slot).expect("validated slot"));
    init_split_scratch(data.entity_count, state.active_group_count, scratch);
    let mut split_count = 0usize;
    for group in 0..state.active_group_count {
        split_one_parent(data, group, sub_cap, max_splits, &mut split_count, scratch);
    }
    let mut split_violation = 0i64;
    for sg in 0..split_count {
        let r = scratch.split_resource[sg] as usize;
        let overflow = scratch.split_load[sg] - sub_cap[r];
        if overflow > 0 {
            split_violation += overflow;
        }
    }
    state.capacity_violation += split_violation;
    state.has_splits = true;
    state.active_split_count = split_count;
}

fn init_split_scratch(entity_count: usize, group_count: usize, scratch: &mut DecoderScratch) {
    scratch.split_assignments.clear();
    scratch.split_assignments.resize(entity_count, UNASSIGNED);
    scratch.split_resource.clear();
    scratch.split_load.clear();
    scratch.split_parent_next.clear();
    scratch.parent_split_head.clear();
    scratch.parent_split_head.resize(group_count, UNASSIGNED);
    scratch.parent_split_tail.clear();
    scratch.parent_split_tail.resize(group_count, UNASSIGNED);
    scratch.parent_split_count.clear();
    scratch.parent_split_count.resize(group_count, 0);
}

fn split_one_parent(
    data: &InstanceData,
    group: usize,
    sub_cap: &[i64],
    max_splits: Option<&[i64]>,
    split_count: &mut usize,
    scratch: &mut DecoderScratch,
) {
    let res = scratch.group_resource[group] as usize;
    let bounds = SplitBounds {
        cap: sub_cap[res],
        limit: max_splits.map(|slice| slice[res] as usize),
    };
    let mut member = scratch.group_head[group];
    while member != UNASSIGNED {
        let entity = member as usize;
        let demand = data.demands[entity];
        let chosen = pick_split_for_member(group, res, demand, &bounds, split_count, scratch);
        scratch.split_assignments[entity] = chosen as u32;
        member = scratch.member_next[entity];
    }
}

fn pick_split_for_member(
    group: usize,
    res: usize,
    demand: i64,
    bounds: &SplitBounds,
    split_count: &mut usize,
    scratch: &mut DecoderScratch,
) -> usize {
    let mut cursor = scratch.parent_split_head[group];
    let mut min_split: Option<(usize, i64)> = None;
    while cursor != UNASSIGNED {
        let sg = cursor as usize;
        let load = scratch.split_load[sg];
        if load + demand <= bounds.cap {
            scratch.split_load[sg] = load + demand;
            return sg;
        }
        if min_split.is_none_or(|(_, best)| load < best) {
            min_split = Some((sg, load));
        }
        cursor = scratch.split_parent_next[sg];
    }
    let can_open = bounds
        .limit
        .is_none_or(|max_count| scratch.parent_split_count[group] < max_count);
    if can_open {
        return open_split(group, res, demand, split_count, scratch);
    }
    let (fallback, _) = min_split.expect("max_splits >= 1 guarantees existing sub-group");
    scratch.split_load[fallback] += demand;
    fallback
}

fn open_split(
    group: usize,
    res: usize,
    demand: i64,
    split_count: &mut usize,
    scratch: &mut DecoderScratch,
) -> usize {
    let sg = *split_count;
    *split_count += 1;
    let sg_u32 = sg as u32;
    scratch.split_resource.push(res as u32);
    scratch.split_load.push(demand);
    scratch.split_parent_next.push(UNASSIGNED);
    if scratch.parent_split_head[group] == UNASSIGNED {
        scratch.parent_split_head[group] = sg_u32;
    } else {
        let prev = scratch.parent_split_tail[group] as usize;
        scratch.split_parent_next[prev] = sg_u32;
    }
    scratch.parent_split_tail[group] = sg_u32;
    scratch.parent_split_count[group] += 1;
    sg
}
