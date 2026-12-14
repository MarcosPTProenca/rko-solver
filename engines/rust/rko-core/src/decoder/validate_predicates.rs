//! Predicate atom bounds and operator-context validation for IR v2 plans.
//!
//! Objective:
//! - Verify attribute indices, sorted constant sets, CSR relation domains, time-interval tables,
//!   and filter-vs-group placement rules for every `PredicateAtom`.
//!
//! Technical approach:
//! - Split static/relation/dynamic predicate bounds checks into small cohesive helpers so
//!   cyclomatic complexity stays `<= 7` across every validator function.
//!
//! Flow (pseudocode):
//! 1. Validate buffer bounds (`validate_atom_bounds`) per `PredicateAtom` variant.
//! 2. Enforce group-level rules (`validate_group_atoms`) checking `CapacityFits` alignment.
//! 3. Validate nested resource-only `SameEntityAttr` filter guards.
//!
//! Important criteria:
//! - Zero `unsafe` code, zero `//` comments, and explicit `DecoderError` diagnostics.
//!
//! Inputs/Outputs:
//! - Input: `InstanceData` and slices of `PredicateAtom`.
//! - Output: `Ok(())` when valid or `Err(DecoderError)`.

use super::ir::{DecoderError, InstanceData};
use super::predicates::{PredicateAtom, RelationDomain};

pub(super) fn validate_group_atoms(
    data: &InstanceData,
    predicates: &[PredicateAtom],
    capacity_slot: usize,
    allow_overflow: bool,
) -> Result<(), DecoderError> {
    for atom in predicates {
        validate_atom_bounds(data, atom)?;
        check_group_atom_kind(atom, capacity_slot, allow_overflow)?;
    }
    Ok(())
}

fn check_group_atom_kind(
    atom: &PredicateAtom,
    capacity_slot: usize,
    allow_overflow: bool,
) -> Result<(), DecoderError> {
    match atom {
        PredicateAtom::CompatibleEntityEntity { .. }
        | PredicateAtom::SameEntityAttr { .. }
        | PredicateAtom::NoTimeConflict { .. } => Ok(()),
        PredicateAtom::CapacityFits { capacity_buffer } => {
            check_capacity_fits(*capacity_buffer, capacity_slot, allow_overflow)
        }
        _ => Err(DecoderError::InvalidPlan(
            "static candidate predicate must be placed in filter_candidates before group_compatible"
                .to_owned(),
        )),
    }
}

fn check_capacity_fits(
    capacity_buffer: usize,
    capacity_slot: usize,
    allow_overflow: bool,
) -> Result<(), DecoderError> {
    if allow_overflow {
        return Err(DecoderError::InvalidPlan(
            "group_compatible allow_capacity_overflow contradicts hard CapacityFits predicate"
                .to_owned(),
        ));
    }
    if capacity_buffer != capacity_slot {
        return Err(DecoderError::InvalidPlan(format!(
            "CapacityFits slot {capacity_buffer} does not match group capacity slot {capacity_slot}"
        )));
    }
    Ok(())
}

pub(super) fn validate_atom_bounds(
    data: &InstanceData,
    atom: &PredicateAtom,
) -> Result<(), DecoderError> {
    match atom {
        PredicateAtom::EntityResourceAttrEq {
            entity_attr,
            resource_attr,
        } => {
            check_entity_attr(data, *entity_attr)?;
            check_resource_attr(data, *resource_attr)
        }
        PredicateAtom::EntityAttrEqConst { attr, .. } => check_entity_attr(data, *attr),
        PredicateAtom::ResourceAttrEqConst { attr, .. } => check_resource_attr(data, *attr),
        PredicateAtom::EntityAttrInSet { attr, values }
        | PredicateAtom::ResourceAttrInSet { attr, values } => {
            validate_in_set_atom(data, atom, *attr, values)
        }
        _ => validate_relation_or_dynamic_atom(data, atom),
    }
}

fn validate_in_set_atom(
    data: &InstanceData,
    atom: &PredicateAtom,
    attr: usize,
    values: &[i64],
) -> Result<(), DecoderError> {
    if matches!(atom, PredicateAtom::EntityAttrInSet { .. }) {
        check_entity_attr(data, attr)?;
    } else {
        check_resource_attr(data, attr)?;
    }
    check_sorted_unique_set(values)
}

fn validate_relation_or_dynamic_atom(
    data: &InstanceData,
    atom: &PredicateAtom,
) -> Result<(), DecoderError> {
    match atom {
        PredicateAtom::CompatibleEntityResource { relation, .. } => {
            check_relation(data, *relation, RelationDomain::EntityResource)
        }
        PredicateAtom::CompatibleEntityEntity { relation, .. } => {
            check_relation(data, *relation, RelationDomain::EntityEntity)
        }
        PredicateAtom::SameEntityAttr {
            attr,
            resource_filter,
        } => validate_same_attr(data, *attr, resource_filter),
        PredicateAtom::CapacityFits { capacity_buffer } => {
            if data.capacity_slice(*capacity_buffer).is_none() {
                return Err(DecoderError::InvalidPlan(format!(
                    "unknown CapacityFits capacity slot {capacity_buffer}"
                )));
            }
            Ok(())
        }
        PredicateAtom::NoTimeConflict {
            interval_table,
            entity_owner_attr,
            resource_owner_attr,
        } => validate_time_atom(
            data,
            *interval_table,
            *entity_owner_attr,
            *resource_owner_attr,
        ),
        _ => unreachable!("handled by validate_atom_bounds"),
    }
}

fn validate_same_attr(
    data: &InstanceData,
    attr: usize,
    resource_filter: &[PredicateAtom],
) -> Result<(), DecoderError> {
    check_entity_attr(data, attr)?;
    for sub in resource_filter {
        validate_resource_filter_atom(data, sub)?;
    }
    Ok(())
}

fn validate_resource_filter_atom(
    data: &InstanceData,
    atom: &PredicateAtom,
) -> Result<(), DecoderError> {
    match atom {
        PredicateAtom::ResourceAttrEqConst { attr, .. } => check_resource_attr(data, *attr),
        PredicateAtom::ResourceAttrInSet { attr, values } => {
            check_resource_attr(data, *attr)?;
            check_sorted_unique_set(values)
        }
        _ => Err(DecoderError::InvalidPlan(
            "SameEntityAttr resource_filter supports only resource attribute predicates".to_owned(),
        )),
    }
}

fn validate_time_atom(
    data: &InstanceData,
    interval_table: usize,
    entity_owner_attr: Option<usize>,
    resource_owner_attr: Option<usize>,
) -> Result<(), DecoderError> {
    if interval_table >= data.intervals.len() {
        return Err(DecoderError::InvalidPlan(format!(
            "unknown interval_table slot {interval_table}"
        )));
    }
    if let Some(attr) = entity_owner_attr {
        check_entity_attr(data, attr)?;
    }
    if let Some(attr) = resource_owner_attr {
        check_resource_attr(data, attr)?;
    }
    Ok(())
}

fn check_entity_attr(data: &InstanceData, attr: usize) -> Result<(), DecoderError> {
    if attr >= data.entity_attributes.len() {
        return Err(DecoderError::InvalidPlan(format!(
            "unknown entity_attributes slot {attr}"
        )));
    }
    Ok(())
}

fn check_resource_attr(data: &InstanceData, attr: usize) -> Result<(), DecoderError> {
    if attr >= data.resource_attributes.len() {
        return Err(DecoderError::InvalidPlan(format!(
            "unknown resource_attributes slot {attr}"
        )));
    }
    Ok(())
}

fn check_relation(
    data: &InstanceData,
    relation: usize,
    expected: RelationDomain,
) -> Result<(), DecoderError> {
    let rel = data
        .relations
        .get(relation)
        .ok_or_else(|| DecoderError::InvalidPlan(format!("unknown relations slot {relation}")))?;
    if rel.domain != expected {
        return Err(DecoderError::InvalidPlan(format!(
            "relation slot {relation} domain mismatch"
        )));
    }
    Ok(())
}

fn check_sorted_unique_set(values: &[i64]) -> Result<(), DecoderError> {
    if values.is_empty() {
        return Err(DecoderError::InvalidPlan(
            "InSet predicate requires at least one constant".to_owned(),
        ));
    }
    for pair in values.windows(2) {
        if pair[0] >= pair[1] {
            return Err(DecoderError::InvalidPlan(
                "InSet predicate constants must be strictly increasing".to_owned(),
            ));
        }
    }
    Ok(())
}
