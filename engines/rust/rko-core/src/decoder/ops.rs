//! Hot-path execution kernels for sorting, candidate filtering, assignment, and cost reduction.
//!
//! Objective:
//! - Execute `SortEntities`, `FilterCandidates`, `AssignFirstFeasible`, and `ReduceCost`
//!   inside pre-reserved `DecoderScratch` buffers with zero per-evaluation heap allocations.
//!
//! Technical approach:
//! - Keep named configuration structs (`AssignCfg`) and concise single-purpose helpers so
//!   every function respects `<= 6` parameters and `<= 7` cyclomatic complexity.
//! - Separate per-assignment cost, shared activation cost, unassigned entities, and integer
//!   capacity violations without double-counting shared resource or group hours.
//!
//! Flow (pseudocode):
//! 1. Sort entity indices stably by ascending `(key, entity_id)`.
//! 2. Optionally filter CSR candidate rows into `filtered_offsets`/`filtered_targets`.
//! 3. Greedily assign entities under hard or soft capacity and timeline conflict checks.
//! 4. Reduce separated costs and compute feasibility and penalized score.
//!
//! Important criteria:
//! - Non-finite cost totals fail explicitly with `DecoderError::NonFiniteValue`.
//!
//! Inputs/Outputs:
//! - Input: `InstanceData`, operation parameters, `TimelineView`, and scratch buffers.
//! - Output: Updated `ExecState` and scratch buffers, or `Err(DecoderError)`.

use super::ir::{AssignPolicy, CostMode, DecoderError, InstanceData, KeySlice, UNASSIGNED};
use super::ops_timeline::{
    TimelineProbe, TimelineView, record_timelines, reset_active_timelines, timelines_accept,
};
use super::predicates::{PredicateAtom, eval_static_candidate_atom, is_static_candidate_atom};
use super::scratch::DecoderScratch;

#[derive(Default)]
pub(super) struct ExecState {
    pub(super) unassigned: usize,
    pub(super) capacity_violation: i64,
    pub(super) has_groups: bool,
    pub(super) has_splits: bool,
    pub(super) active_group_count: usize,
    pub(super) active_split_count: usize,
    pub(super) per_assignment_cost: f64,
    pub(super) activation_cost: f64,
    pub(super) objective: f64,
    pub(super) feasible: bool,
    pub(super) score: f64,
}

#[derive(Clone, Copy)]
pub(super) struct AssignCfg {
    pub(super) use_filtered: bool,
    pub(super) capacity_slot: usize,
    pub(super) policy: AssignPolicy,
}

#[inline]
fn sortable_key(key: f64) -> u64 {
    let bits = (key + 0.0).to_bits();
    let mask = (((bits as i64) >> 63) as u64) | (1_u64 << 63);
    bits ^ mask
}

pub(super) fn run_sort(
    keys: &[f64],
    slice_spec: &KeySlice,
    entity_count: usize,
    scratch: &mut DecoderScratch,
) {
    let slice = &keys[slice_spec.offset..slice_spec.offset + slice_spec.length];
    scratch.sort_pairs.clear();
    scratch.sort_pairs.extend(
        slice
            .iter()
            .take(entity_count)
            .enumerate()
            .map(|(entity, &key)| (sortable_key(key), entity as u32)),
    );
    scratch.sort_pairs.sort_unstable();
    scratch.order.clear();
    scratch
        .order
        .extend(scratch.sort_pairs.iter().map(|&(_, entity)| entity));
}

pub(super) fn run_filter_candidates(
    data: &InstanceData,
    chained: bool,
    predicates: &[PredicateAtom],
    scratch: &mut DecoderScratch,
) {
    if chained {
        std::mem::swap(
            &mut scratch.filtered_offsets,
            &mut scratch.prev_filtered_offsets,
        );
        std::mem::swap(
            &mut scratch.filtered_targets,
            &mut scratch.prev_filtered_targets,
        );
    }
    let (src_offsets, src_targets) = if chained {
        (
            scratch.prev_filtered_offsets.as_slice(),
            scratch.prev_filtered_targets.as_slice(),
        )
    } else {
        (
            data.eligibility_offsets.as_slice(),
            data.eligibility_targets.as_slice(),
        )
    };
    scratch.filtered_offsets.clear();
    scratch.filtered_targets.clear();
    scratch.filtered_offsets.push(0);
    for entity in 0..data.entity_count {
        let start = src_offsets[entity] as usize;
        let stop = src_offsets[entity + 1] as usize;
        for &target in &src_targets[start..stop] {
            if candidate_matches_static(predicates, data, entity, target as usize) {
                scratch.filtered_targets.push(target);
            }
        }
        scratch
            .filtered_offsets
            .push(scratch.filtered_targets.len() as u32);
    }
}

fn candidate_matches_static(
    predicates: &[PredicateAtom],
    data: &InstanceData,
    entity: usize,
    resource: usize,
) -> bool {
    for atom in predicates {
        if is_static_candidate_atom(atom)
            && !eval_static_candidate_atom(atom, data, entity, resource)
        {
            return false;
        }
    }
    true
}

pub(super) fn run_assign(
    data: &InstanceData,
    cfg: AssignCfg,
    view: TimelineView<'_>,
    state: &mut ExecState,
    scratch: &mut DecoderScratch,
) {
    let cap_slice = data
        .capacity_slice(cfg.capacity_slot)
        .expect("validated capacity slot");
    scratch.remaining.clear();
    scratch.remaining.extend_from_slice(cap_slice);
    scratch.assignments.clear();
    scratch.assignments.resize(data.entity_count, UNASSIGNED);
    reset_active_timelines(view, &mut scratch.timelines);

    let mut unassigned = 0usize;
    let allow_soft = cfg.policy == AssignPolicy::FirstFeasibleSoftCapacity;
    for entity_idx in 0..data.entity_count {
        let entity = scratch.order[entity_idx] as usize;
        let chosen =
            pick_assign_candidate(data, cfg.use_filtered, entity, allow_soft, view, scratch);
        scratch.assignments[entity] = chosen;
        if chosen == UNASSIGNED {
            unassigned += 1;
        } else {
            let probe = TimelineProbe {
                entity,
                res: chosen as usize,
                group: UNASSIGNED,
            };
            record_timelines(data, probe, view, &mut scratch.timelines);
        }
    }
    finalize_assign_state(unassigned, state, scratch);
}

fn finalize_assign_state(unassigned: usize, state: &mut ExecState, scratch: &DecoderScratch) {
    state.unassigned = unassigned;
    state.capacity_violation = scratch
        .remaining
        .iter()
        .filter(|&&val| val < 0)
        .map(|&val| -val)
        .sum();
    state.has_groups = false;
    state.has_splits = false;
    state.active_group_count = 0;
    state.active_split_count = 0;
}

fn pick_assign_candidate(
    data: &InstanceData,
    use_filtered: bool,
    entity: usize,
    allow_soft: bool,
    view: TimelineView<'_>,
    scratch: &mut DecoderScratch,
) -> u32 {
    if let Some(chosen) = scan_assign_pass(data, use_filtered, entity, false, view, scratch) {
        return chosen;
    }
    if allow_soft
        && let Some(chosen) = scan_assign_pass(data, use_filtered, entity, true, view, scratch)
    {
        return chosen;
    }
    UNASSIGNED
}

fn scan_assign_pass(
    data: &InstanceData,
    use_filtered: bool,
    entity: usize,
    ignore_capacity: bool,
    view: TimelineView<'_>,
    scratch: &mut DecoderScratch,
) -> Option<u32> {
    let (offsets, targets) = candidate_csr(data, use_filtered, scratch);
    let demand = data.demands[entity];
    let range = (offsets[entity] as usize)..(offsets[entity + 1] as usize);
    for idx in range {
        let target = targets[idx];
        let res = target as usize;
        if !ignore_capacity && scratch.remaining[res] < demand {
            continue;
        }
        let probe = TimelineProbe {
            entity,
            res,
            group: UNASSIGNED,
        };
        if !timelines_accept(data, probe, view, &scratch.timelines) {
            continue;
        }
        scratch.remaining[res] -= demand;
        return Some(target);
    }
    None
}

pub(super) fn candidate_csr<'a>(
    data: &'a InstanceData,
    use_filtered: bool,
    scratch: &'a DecoderScratch,
) -> (&'a [u32], &'a [u32]) {
    if use_filtered {
        (
            scratch.filtered_offsets.as_slice(),
            scratch.filtered_targets.as_slice(),
        )
    } else {
        (
            data.eligibility_offsets.as_slice(),
            data.eligibility_targets.as_slice(),
        )
    }
}

pub(super) fn run_reduce(
    data: &InstanceData,
    cost_mode: CostMode,
    state: &mut ExecState,
    scratch: &mut DecoderScratch,
) -> Result<(), DecoderError> {
    let (per_assignment, activation) = match cost_mode {
        CostMode::PerAssignment => (sum_per_assignment(data, 0, scratch), 0.0),
        CostMode::FixedActivation => (0.0, sum_activation(data, 0, state, scratch)),
        CostMode::Composite {
            per_assignment,
            activation,
            split_activation,
        } => reduce_composite(
            data,
            [per_assignment, activation, split_activation],
            state,
            scratch,
        ),
    };
    let objective = per_assignment + activation;
    let feasible = state.unassigned == 0 && state.capacity_violation == 0;
    let score = objective
        + data.infeasibility_penalty * (state.unassigned as f64)
        + data.capacity_violation_penalty * (state.capacity_violation as f64);
    ensure_finite_scores(per_assignment, activation, objective, score)?;
    state.per_assignment_cost = per_assignment;
    state.activation_cost = activation;
    state.objective = objective;
    state.feasible = feasible;
    state.score = score;
    Ok(())
}

fn ensure_finite_scores(
    per_assignment: f64,
    activation: f64,
    objective: f64,
    score: f64,
) -> Result<(), DecoderError> {
    if per_assignment.is_finite()
        && activation.is_finite()
        && objective.is_finite()
        && score.is_finite()
    {
        return Ok(());
    }
    Err(DecoderError::NonFiniteValue {
        field: "score",
        index: 0,
    })
}

fn reduce_composite(
    data: &InstanceData,
    slots: [Option<usize>; 3],
    state: &ExecState,
    scratch: &mut DecoderScratch,
) -> (f64, f64) {
    let per_cost = slots[0].map_or(0.0, |slot| sum_per_assignment(data, slot, scratch));
    let mut act_cost = slots[1].map_or(0.0, |slot| sum_activation(data, slot, state, scratch));
    if let Some(split_slot) = slots[2] {
        let costs = data.cost_slice(split_slot).expect("validated cost slot");
        for sg in 0..state.active_split_count {
            act_cost += costs[scratch.split_resource[sg] as usize];
        }
    }
    (per_cost, act_cost)
}

fn sum_per_assignment(data: &InstanceData, slot: usize, scratch: &DecoderScratch) -> f64 {
    let costs = data.cost_slice(slot).expect("validated cost slot");
    let mut total = 0.0_f64;
    for &res in &scratch.assignments {
        if res != UNASSIGNED {
            total += costs[res as usize];
        }
    }
    total
}

fn sum_activation(
    data: &InstanceData,
    slot: usize,
    state: &ExecState,
    scratch: &mut DecoderScratch,
) -> f64 {
    let costs = data.cost_slice(slot).expect("validated cost slot");
    if state.has_groups {
        return scratch.group_resource[..state.active_group_count]
            .iter()
            .map(|&res| costs[res as usize])
            .sum();
    }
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
            total += costs[r_idx];
        }
    }
    total
}
