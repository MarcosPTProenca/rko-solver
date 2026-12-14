//! Typed relation tables, interval tables, and native predicate atoms for declarative decoders.
//!
//! Objective:
//! - Define domain-neutral compatibility CSR relations, resource interval tables, and composable
//!   predicate atoms compiled into IR v2 without Python callbacks.
//!
//! Technical approach:
//! - Store compatibility/exclusion relations in sorted unique CSR rows for `O(log deg)` binary
//!   search during candidate filtering and group compatibility checks.
//! - Represent discrete or half-open intervals `[start, end)` per resource with zero-length
//!   intervals `[t, t)` treated as non-conflicting.
//!
//! Flow (pseudocode):
//! 1. Validate `RelationCsr` row counts, monotone offsets, target bounds, and strict sorting.
//! 2. Validate `IntervalTable` lengths, non-negativity, and `start <= end`.
//! 3. Evaluate static candidate atoms and resource filter atoms against `InstanceData`.
//!
//! Important criteria:
//! - Zero `unsafe` code, zero external dependencies, and zero allocations during predicate evaluation.
//!
//! Inputs/Outputs:
//! - Input: `InstanceData` tables, entity index, resource index, and `PredicateAtom`.
//! - Output: Boolean satisfaction or `DecoderError` on malformed static tables.

use super::ir::{DecoderError, InstanceData};

/// Index domain of a sparse CSR compatibility or exclusion relation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelationDomain {
    /// Relates each entity row (`0..entity_count`) to resource IDs (`0..resource_count`).
    EntityResource,
    /// Relates each entity row (`0..entity_count`) to peer entity IDs (`0..entity_count`).
    EntityEntity,
}

/// Immutable CSR adjacency relation with strictly sorted unique target IDs per row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationCsr {
    /// Source-to-target index domain of this relation.
    pub domain: RelationDomain,
    /// CSR row offsets of length `entity_count + 1`.
    pub offsets: Vec<u32>,
    /// Strictly increasing target IDs within each entity row.
    pub targets: Vec<u32>,
}

impl RelationCsr {
    /// Validate CSR dimensions, offset monotonicity, target range, and per-row strict sorting.
    pub fn validate(&self, entity_count: usize, resource_count: usize) -> Result<(), DecoderError> {
        let expected_offsets = entity_count + 1;
        if self.offsets.len() != expected_offsets {
            return Err(DecoderError::InvalidBufferLength {
                field: "relation_offsets",
                expected: expected_offsets,
                actual: self.offsets.len(),
            });
        }
        if self.offsets[0] != 0 {
            return Err(DecoderError::InvalidCsr(
                "relation_offsets[0] must be 0".to_owned(),
            ));
        }
        if self.offsets[entity_count] as usize != self.targets.len() {
            return Err(DecoderError::InvalidCsr(
                "relation_offsets[entity_count] must equal relation_targets length".to_owned(),
            ));
        }
        let target_limit = match self.domain {
            RelationDomain::EntityResource => resource_count,
            RelationDomain::EntityEntity => entity_count,
        };
        for row in 0..entity_count {
            self.validate_row(row, target_limit)?;
        }
        Ok(())
    }

    fn validate_row(&self, row: usize, target_limit: usize) -> Result<(), DecoderError> {
        let start = self.offsets[row] as usize;
        let stop = self.offsets[row + 1] as usize;
        if start > stop {
            return Err(DecoderError::InvalidCsr(
                "relation_offsets must be non-decreasing".to_owned(),
            ));
        }
        let mut previous: Option<u32> = None;
        for &target in &self.targets[start..stop] {
            if (target as usize) >= target_limit {
                return Err(DecoderError::InvalidCsr(format!(
                    "relation target {target} exceeds domain limit {target_limit}"
                )));
            }
            if let Some(prev) = previous
                && prev >= target
            {
                return Err(DecoderError::InvalidCsr(
                    "relation targets within each row must be strictly increasing".to_owned(),
                ));
            }
            previous = Some(target);
        }
        Ok(())
    }

    /// Return true when `target` is present in `row`'s sorted CSR slice.
    #[must_use]
    pub fn contains(&self, row: usize, target: u32) -> bool {
        let start = self.offsets[row] as usize;
        let stop = self.offsets[row + 1] as usize;
        self.targets[start..stop].binary_search(&target).is_ok()
    }

    /// Evaluate pairwise compatibility between entities `a` and `b`.
    #[must_use]
    pub fn entity_pair_allowed(&self, a: usize, b: usize, forbid: bool) -> bool {
        let ab = self.contains(a, b as u32);
        let ba = self.contains(b, a as u32);
        if forbid { !(ab || ba) } else { ab && ba }
    }
}

/// Immutable half-open integer interval `[start, end)` per resource.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntervalTable {
    /// Non-negative interval start per resource.
    pub starts: Vec<i64>,
    /// Interval end (`>= starts[r]`) per resource.
    pub ends: Vec<i64>,
}

impl IntervalTable {
    /// Validate interval array lengths, non-negative starts, and `start <= end` invariants.
    pub fn validate(&self, resource_count: usize) -> Result<(), DecoderError> {
        if self.starts.len() != resource_count {
            return Err(DecoderError::InvalidBufferLength {
                field: "interval_starts",
                expected: resource_count,
                actual: self.starts.len(),
            });
        }
        if self.ends.len() != resource_count {
            return Err(DecoderError::InvalidBufferLength {
                field: "interval_ends",
                expected: resource_count,
                actual: self.ends.len(),
            });
        }
        for (index, (&start, &end)) in self.starts.iter().zip(&self.ends).enumerate() {
            if start < 0 {
                return Err(DecoderError::NegativeValue {
                    field: "interval_starts",
                    index,
                });
            }
            if end < start {
                return Err(DecoderError::InvalidPlan(format!(
                    "interval end {end} precedes start {start} at resource {index}"
                )));
            }
        }
        Ok(())
    }
}

/// Return true when two half-open non-empty intervals `[a_start, a_end)` and `[b_start, b_end)` overlap.
#[must_use]
pub fn intervals_overlap(a_start: i64, a_end: i64, b_start: i64, b_end: i64) -> bool {
    a_start < a_end && b_start < b_end && a_start < b_end && b_start < a_end
}

/// Typed domain-neutral predicate atom evaluated natively in Rust.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PredicateAtom {
    /// Require `entity_attributes[entity_attr][e] == resource_attributes[resource_attr][r]`.
    EntityResourceAttrEq {
        /// Index into `InstanceData::entity_attributes`.
        entity_attr: usize,
        /// Index into `InstanceData::resource_attributes`.
        resource_attr: usize,
    },
    /// Require `entity_attributes[attr][e] == value`.
    EntityAttrEqConst {
        /// Index into `InstanceData::entity_attributes`.
        attr: usize,
        /// Required signed integer constant.
        value: i64,
    },
    /// Require `resource_attributes[attr][r] == value`.
    ResourceAttrEqConst {
        /// Index into `InstanceData::resource_attributes`.
        attr: usize,
        /// Required signed integer constant.
        value: i64,
    },
    /// Require `entity_attributes[attr][e]` to belong to sorted unique `values`.
    EntityAttrInSet {
        /// Index into `InstanceData::entity_attributes`.
        attr: usize,
        /// Nonempty strictly increasing allowed constants.
        values: Vec<i64>,
    },
    /// Require `resource_attributes[attr][r]` to belong to sorted unique `values`.
    ResourceAttrInSet {
        /// Index into `InstanceData::resource_attributes`.
        attr: usize,
        /// Nonempty strictly increasing allowed constants.
        values: Vec<i64>,
    },
    /// Require or forbid `(e, r)` membership in an `EntityResource` relation.
    CompatibleEntityResource {
        /// Index into `InstanceData::relations`.
        relation: usize,
        /// False requires membership; true forbids membership.
        forbid: bool,
    },
    /// Require or forbid pairwise `(e1, e2)` membership in an `EntityEntity` relation.
    CompatibleEntityEntity {
        /// Index into `InstanceData::relations`.
        relation: usize,
        /// False requires mutual compatibility; true forbids conflict.
        forbid: bool,
    },
    /// Require entities within one group to share `entity_attributes[attr]` when `resource_filter` matches.
    SameEntityAttr {
        /// Index into `InstanceData::entity_attributes`.
        attr: usize,
        /// Resource-only static filter controlling when equality applies (`[]` means always).
        resource_filter: Vec<PredicateAtom>,
    },
    /// Require hard capacity feasibility against `capacity_buffer`.
    CapacityFits {
        /// Capacity slot index (`0` for primary `capacities`, `1..` for `extra_capacities`).
        capacity_buffer: usize,
    },
    /// Require non-overlapping intervals in `interval_table` per owner.
    NoTimeConflict {
        /// Index into `InstanceData::intervals`.
        interval_table: usize,
        /// Optional index into `InstanceData::entity_attributes` identifying conflict owner.
        entity_owner_attr: Option<usize>,
        /// Optional index into `InstanceData::resource_attributes` identifying conflict owner.
        resource_owner_attr: Option<usize>,
    },
}

pub(super) fn is_static_candidate_atom(atom: &PredicateAtom) -> bool {
    matches!(
        atom,
        PredicateAtom::EntityResourceAttrEq { .. }
            | PredicateAtom::EntityAttrEqConst { .. }
            | PredicateAtom::ResourceAttrEqConst { .. }
            | PredicateAtom::EntityAttrInSet { .. }
            | PredicateAtom::ResourceAttrInSet { .. }
            | PredicateAtom::CompatibleEntityResource { .. }
    )
}

pub(super) fn eval_static_candidate_atom(
    atom: &PredicateAtom,
    data: &InstanceData,
    entity: usize,
    resource: usize,
) -> bool {
    match atom {
        PredicateAtom::EntityResourceAttrEq {
            entity_attr,
            resource_attr,
        } => {
            data.entity_attributes[*entity_attr][entity]
                == data.resource_attributes[*resource_attr][resource]
        }
        PredicateAtom::EntityAttrEqConst { attr, value } => {
            data.entity_attributes[*attr][entity] == *value
        }
        PredicateAtom::ResourceAttrEqConst { attr, value } => {
            data.resource_attributes[*attr][resource] == *value
        }
        _ => eval_membership_or_compat_atom(atom, data, entity, resource),
    }
}

fn eval_membership_or_compat_atom(
    atom: &PredicateAtom,
    data: &InstanceData,
    entity: usize,
    resource: usize,
) -> bool {
    match atom {
        PredicateAtom::EntityAttrInSet { attr, values } => values
            .binary_search(&data.entity_attributes[*attr][entity])
            .is_ok(),
        PredicateAtom::ResourceAttrInSet { attr, values } => values
            .binary_search(&data.resource_attributes[*attr][resource])
            .is_ok(),
        PredicateAtom::CompatibleEntityResource { relation, forbid } => {
            let contains = data.relations[*relation].contains(entity, resource as u32);
            if *forbid { !contains } else { contains }
        }
        _ => true,
    }
}

pub(super) fn eval_resource_filter(
    atoms: &[PredicateAtom],
    data: &InstanceData,
    resource: usize,
) -> bool {
    for atom in atoms {
        let matched = match atom {
            PredicateAtom::ResourceAttrEqConst { attr, value } => {
                data.resource_attributes[*attr][resource] == *value
            }
            PredicateAtom::ResourceAttrInSet { attr, values } => values
                .binary_search(&data.resource_attributes[*attr][resource])
                .is_ok(),
            _ => false,
        };
        if !matched {
            return false;
        }
    }
    true
}
