//! Topological operation-DAG and predicate-atom validation for IR v1 and v2 plans.
//!
//! Objective:
//! - Type-check slots, predicate compatibility, capacity bindings, and composite cost modes
//!   across `DecoderPlan::operations`.
//!
//! Technical approach:
//! - Track active slots (`EntityOrder`, `CandidateSet`, `Assignments`, `Groups`, `Splits`,
//!   `Score`) and inherited candidate metadata using small cohesive check structs.
//!
//! Flow (pseudocode):
//! 1. Initialize `DagState` sized to `plan.operations.len()`.
//! 2. Step each `DecoderOp`, validating schema version constraints, slot types, and predicates.
//! 3. Confirm `plan.result_slot` references the final `Score` operation.
//!
//! Important criteria:
//! - Keep every validator helper `<= 7` cyclomatic complexity and `<= 6` parameters.
//!
//! Inputs/Outputs:
//! - Input: `DecoderPlan`.
//! - Output: `Ok(())` when DAG and predicates are valid, or `Err(DecoderError)`.

use super::ir::{
    AssignPolicy, CostMode, DecoderError, DecoderOp, DecoderPlan, InstanceData, SCHEMA_VERSION,
};
use super::predicates::PredicateAtom;
use super::validate_predicates::{validate_atom_bounds, validate_group_atoms};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotKind {
    EntityOrder,
    CandidateSet,
    Assignments,
    Groups,
    Splits,
    Score,
}

#[derive(Clone, Default)]
struct CandidateMeta {
    capacity_fits: Vec<usize>,
}

struct AssignCheck {
    output: usize,
    order: usize,
    candidates: Option<usize>,
    capacity_slot: usize,
    policy: AssignPolicy,
}

struct GroupCheck<'a> {
    output: usize,
    order: usize,
    candidates: Option<usize>,
    capacity_slot: usize,
    max_groups_slot: Option<usize>,
    allow_overflow: bool,
    predicates: &'a [PredicateAtom],
}

#[derive(Default)]
struct DagState {
    slots: Vec<Option<SlotKind>>,
    candidate_meta: Vec<Option<CandidateMeta>>,
    live_order: Option<usize>,
    live_candidates: Option<usize>,
    live_assignments: Option<usize>,
    live_score: Option<usize>,
}

impl DagState {
    fn new(slot_count: usize) -> Self {
        Self {
            slots: vec![None; slot_count],
            candidate_meta: vec![None; slot_count],
            live_order: None,
            live_candidates: None,
            live_assignments: None,
            live_score: None,
        }
    }

    fn bind_slot(&mut self, output: usize, kind: SlotKind) -> Result<(), DecoderError> {
        if output >= self.slots.len() {
            return Err(DecoderError::InvalidPlan(format!(
                "output slot {output} exceeds operation count {}",
                self.slots.len()
            )));
        }
        if self.slots[output].is_some() {
            return Err(DecoderError::InvalidPlan(format!(
                "duplicate assignment to output slot {output}"
            )));
        }
        self.slots[output] = Some(kind);
        Ok(())
    }

    fn require_candidate_slot(&self, slot: usize) -> Result<Option<&CandidateMeta>, DecoderError> {
        if self.slots.get(slot).copied().flatten() != Some(SlotKind::CandidateSet)
            || self.live_candidates != Some(slot)
        {
            return Err(DecoderError::InvalidPlan(format!(
                "candidates slot {slot} must reference the active CandidateSet"
            )));
        }
        Ok(self.candidate_meta[slot].as_ref())
    }
}

pub(super) fn validate_operations(plan: &DecoderPlan) -> Result<(), DecoderError> {
    if plan.operations.is_empty() {
        return Err(DecoderError::InvalidPlan(
            "operations must not be empty".to_owned(),
        ));
    }
    let mut state = DagState::new(plan.operations.len());
    for op in &plan.operations {
        step_dag(plan, op, &mut state)?;
    }
    if state.live_score != Some(plan.result_slot) {
        return Err(DecoderError::InvalidPlan(format!(
            "result_slot {} must reference the final Score operation",
            plan.result_slot
        )));
    }
    Ok(())
}

fn step_dag(plan: &DecoderPlan, op: &DecoderOp, state: &mut DagState) -> Result<(), DecoderError> {
    match op {
        DecoderOp::SortEntities { output, key_slice } => {
            validate_sort(plan, *output, *key_slice, state)
        }
        DecoderOp::FilterCandidates {
            output,
            source,
            predicates,
        } => validate_filter(plan, *output, *source, predicates, state),
        DecoderOp::AssignFirstFeasible {
            output,
            order,
            candidates,
            capacity_slot,
            policy,
        } => {
            let check = AssignCheck {
                output: *output,
                order: *order,
                candidates: *candidates,
                capacity_slot: *capacity_slot,
                policy: *policy,
            };
            validate_assign(plan, &check, state)
        }
        DecoderOp::GroupCompatible {
            output,
            order,
            candidates,
            capacity_slot,
            max_groups_slot,
            allow_capacity_overflow,
            predicates,
        } => {
            let check = GroupCheck {
                output: *output,
                order: *order,
                candidates: *candidates,
                capacity_slot: *capacity_slot,
                max_groups_slot: *max_groups_slot,
                allow_overflow: *allow_capacity_overflow,
                predicates,
            };
            validate_group(plan, &check, state)
        }
        DecoderOp::SplitByCapacity {
            output,
            groups,
            sub_capacity_slot,
            max_splits_slot,
        } => validate_split(
            plan,
            *output,
            *groups,
            *sub_capacity_slot,
            *max_splits_slot,
            state,
        ),
        DecoderOp::ReduceCost {
            output,
            assignments,
            cost_mode,
        } => validate_reduce(plan, *output, *assignments, *cost_mode, state),
    }
}

fn require_v2(plan: &DecoderPlan, feature: &str) -> Result<(), DecoderError> {
    if plan.schema_version == SCHEMA_VERSION {
        return Err(DecoderError::UnsupportedOperation(format!(
            "{feature} requires schema_version 2"
        )));
    }
    Ok(())
}

fn validate_sort(
    plan: &DecoderPlan,
    output: usize,
    key_slice: usize,
    state: &mut DagState,
) -> Result<(), DecoderError> {
    let slice = plan
        .key_slices
        .get(key_slice)
        .ok_or_else(|| DecoderError::InvalidPlan(format!("unknown key slice index {key_slice}")))?;
    if slice.length != plan.data.entity_count {
        return Err(DecoderError::InvalidKeyLayout(format!(
            "key slice '{}' length {} must equal entity_count {}",
            slice.name, slice.length, plan.data.entity_count
        )));
    }
    state.bind_slot(output, SlotKind::EntityOrder)?;
    state.live_order = Some(output);
    Ok(())
}

fn validate_filter(
    plan: &DecoderPlan,
    output: usize,
    source: Option<usize>,
    predicates: &[PredicateAtom],
    state: &mut DagState,
) -> Result<(), DecoderError> {
    require_v2(plan, "filter_candidates")?;
    let mut meta = CandidateMeta::default();
    if let Some(src) = source
        && let Some(parent) = state.require_candidate_slot(src)?
    {
        meta.capacity_fits.extend_from_slice(&parent.capacity_fits);
    }
    validate_filter_atoms(&plan.data, predicates, &mut meta)?;
    state.bind_slot(output, SlotKind::CandidateSet)?;
    state.candidate_meta[output] = Some(meta);
    state.live_candidates = Some(output);
    Ok(())
}

fn validate_filter_atoms(
    data: &InstanceData,
    predicates: &[PredicateAtom],
    meta: &mut CandidateMeta,
) -> Result<(), DecoderError> {
    for atom in predicates {
        validate_atom_bounds(data, atom)?;
        match atom {
            PredicateAtom::CompatibleEntityEntity { .. } | PredicateAtom::SameEntityAttr { .. } => {
                return Err(DecoderError::InvalidPlan(
                    "group predicate cannot be used inside filter_candidates".to_owned(),
                ));
            }
            PredicateAtom::CapacityFits { capacity_buffer } => {
                meta.capacity_fits.push(*capacity_buffer);
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_assign(
    plan: &DecoderPlan,
    check: &AssignCheck,
    state: &mut DagState,
) -> Result<(), DecoderError> {
    validate_assign_targets(plan, check, state)?;
    check_candidate_binding(
        check.candidates,
        check.capacity_slot,
        check.policy == AssignPolicy::FirstFeasibleSoftCapacity,
        state,
    )?;
    state.bind_slot(check.output, SlotKind::Assignments)?;
    state.live_assignments = Some(check.output);
    Ok(())
}

fn validate_assign_targets(
    plan: &DecoderPlan,
    check: &AssignCheck,
    state: &DagState,
) -> Result<(), DecoderError> {
    let has_v2_cfg = check.candidates.is_some()
        || check.capacity_slot != 0
        || check.policy != AssignPolicy::FirstFeasible;
    if has_v2_cfg {
        require_v2(plan, "v2 assign configuration")?;
    }
    if state.live_order != Some(check.order) {
        return Err(DecoderError::InvalidPlan(format!(
            "assign_first_feasible order slot {} must reference the active entity order",
            check.order
        )));
    }
    if plan.data.capacity_slice(check.capacity_slot).is_none() {
        return Err(DecoderError::InvalidPlan(format!(
            "unknown capacity slot {}",
            check.capacity_slot
        )));
    }
    Ok(())
}

fn check_candidate_binding(
    candidates: Option<usize>,
    capacity_slot: usize,
    soft_capacity: bool,
    state: &DagState,
) -> Result<(), DecoderError> {
    let Some(c_slot) = candidates else {
        return Ok(());
    };
    let Some(meta) = state.require_candidate_slot(c_slot)? else {
        return Ok(());
    };
    for &cap_buf in &meta.capacity_fits {
        if soft_capacity {
            return Err(DecoderError::InvalidPlan(
                "soft capacity policy contradicts upstream hard CapacityFits predicate".to_owned(),
            ));
        }
        if cap_buf != capacity_slot {
            return Err(DecoderError::InvalidPlan(format!(
                "CapacityFits capacity slot {cap_buf} does not match operator capacity slot {capacity_slot}"
            )));
        }
    }
    Ok(())
}

fn validate_group(
    plan: &DecoderPlan,
    check: &GroupCheck<'_>,
    state: &mut DagState,
) -> Result<(), DecoderError> {
    require_v2(plan, "group_compatible")?;
    if state.live_order != Some(check.order) {
        return Err(DecoderError::InvalidPlan(format!(
            "group_compatible order slot {} must reference the active entity order",
            check.order
        )));
    }
    validate_group_buffers(&plan.data, check.capacity_slot, check.max_groups_slot)?;
    check_candidate_binding(
        check.candidates,
        check.capacity_slot,
        check.allow_overflow,
        state,
    )?;
    validate_group_atoms(
        &plan.data,
        check.predicates,
        check.capacity_slot,
        check.allow_overflow,
    )?;
    state.bind_slot(check.output, SlotKind::Groups)?;
    state.live_assignments = Some(check.output);
    Ok(())
}

fn validate_group_buffers(
    data: &InstanceData,
    capacity_slot: usize,
    max_groups_slot: Option<usize>,
) -> Result<(), DecoderError> {
    if data.capacity_slice(capacity_slot).is_none() {
        return Err(DecoderError::InvalidPlan(format!(
            "unknown group capacity slot {capacity_slot}"
        )));
    }
    if let Some(slot) = max_groups_slot
        && data.capacity_slice(slot).is_none()
    {
        return Err(DecoderError::InvalidPlan(format!(
            "unknown max_groups slot {slot}"
        )));
    }
    Ok(())
}

fn validate_split(
    plan: &DecoderPlan,
    output: usize,
    groups: usize,
    sub_capacity_slot: usize,
    max_splits_slot: Option<usize>,
    state: &mut DagState,
) -> Result<(), DecoderError> {
    require_v2(plan, "split_by_capacity")?;
    if state.live_assignments != Some(groups)
        || state.slots.get(groups).copied().flatten() != Some(SlotKind::Groups)
    {
        return Err(DecoderError::InvalidPlan(format!(
            "split_by_capacity groups slot {groups} must reference active GroupCompatible output"
        )));
    }
    validate_split_buffers(&plan.data, sub_capacity_slot, max_splits_slot)?;
    state.bind_slot(output, SlotKind::Splits)?;
    state.live_assignments = Some(output);
    Ok(())
}

fn validate_split_buffers(
    data: &InstanceData,
    sub_capacity_slot: usize,
    max_splits_slot: Option<usize>,
) -> Result<(), DecoderError> {
    if data.capacity_slice(sub_capacity_slot).is_none() {
        return Err(DecoderError::InvalidPlan(format!(
            "unknown sub_capacity slot {sub_capacity_slot}"
        )));
    }
    if let Some(slot) = max_splits_slot {
        let limits = data
            .capacity_slice(slot)
            .ok_or_else(|| DecoderError::InvalidPlan(format!("unknown max_splits slot {slot}")))?;
        if let Some(index) = limits.iter().position(|&limit| limit < 1) {
            return Err(DecoderError::InvalidPlan(format!(
                "max_splits entry at resource {index} must be at least 1"
            )));
        }
    }
    Ok(())
}

fn validate_reduce(
    plan: &DecoderPlan,
    output: usize,
    assignments: usize,
    cost_mode: CostMode,
    state: &mut DagState,
) -> Result<(), DecoderError> {
    let source_kind = state.slots.get(assignments).copied().flatten();
    let valid_source = matches!(
        source_kind,
        Some(SlotKind::Assignments | SlotKind::Groups | SlotKind::Splits)
    );
    if state.live_assignments != Some(assignments) || !valid_source {
        return Err(DecoderError::InvalidPlan(format!(
            "reduce_cost assignments slot {assignments} must reference active assignments, groups, or splits"
        )));
    }
    if let CostMode::Composite {
        per_assignment,
        activation,
        split_activation,
    } = cost_mode
    {
        require_v2(plan, "composite cost_mode")?;
        validate_composite_cost(
            &plan.data,
            [per_assignment, activation, split_activation],
            source_kind,
        )?;
    }
    state.bind_slot(output, SlotKind::Score)?;
    state.live_score = Some(output);
    Ok(())
}

fn validate_composite_cost(
    data: &InstanceData,
    slots: [Option<usize>; 3],
    source_kind: Option<SlotKind>,
) -> Result<(), DecoderError> {
    if slots.iter().all(Option::is_none) {
        return Err(DecoderError::InvalidPlan(
            "composite cost_mode requires at least one cost slot".to_owned(),
        ));
    }
    for slot in slots.into_iter().flatten() {
        if data.cost_slice(slot).is_none() {
            return Err(DecoderError::InvalidPlan(format!(
                "unknown composite cost slot {slot}"
            )));
        }
    }
    if slots[2].is_some() && source_kind != Some(SlotKind::Splits) {
        return Err(DecoderError::InvalidPlan(
            "split_activation cost slot requires upstream split_by_capacity output".to_owned(),
        ));
    }
    Ok(())
}
