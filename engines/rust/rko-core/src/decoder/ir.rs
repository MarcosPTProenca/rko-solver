//! Typed intermediate representation structures for declarative decoders.
//!
//! Objective:
//! - Define versioned IR v1 and v2 structures, immutable numeric instance buffers,
//!   assignment/cost modes, and explicit error types shared with Python compilation.
//!
//! Technical approach:
//! - Keep `SCHEMA_VERSION = 1` strictly backward compatible for Slice 1 plans while introducing
//!   `SCHEMA_VERSION_V2 = 2` for typed attribute/relation tables, predicates, grouping, and
//!   capacity-bounded splitting.
//! - Separate validation logic into `validate` so IR definitions remain compact and cohesive.
//!
//! Flow (pseudocode):
//! 1. Construct `InstanceData` with demands, capacities, CSR eligibility, and optional v2 tables.
//! 2. Build a topological `Vec<DecoderOp>` over `KeySlice` and `PredicateAtom` descriptors.
//! 3. Validate via `DecoderPlan::validate` before building `CompiledDecoder`.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero external crate dependencies.
//! - Explicit rejection of unsupported schema versions, ops, domains, or double-counted modes.
//!
//! Inputs/Outputs:
//! - Input: `DecoderPlan` constructed natively or across the PyO3 compilation boundary.
//! - Output: Validated immutable `DecoderPlan` or `DecoderError`.

use super::predicates::{IntervalTable, PredicateAtom, RelationCsr};
use std::fmt;

/// Supported IR schema version for Slice 1 declarative decoders.
pub const SCHEMA_VERSION: u32 = 1;

/// Extended IR schema version supporting predicates, grouping, splitting, and soft capacity.
pub const SCHEMA_VERSION_V2: u32 = 2;

/// Compact sentinel representing an unassigned entity in internal buffers.
pub const UNASSIGNED: u32 = u32::MAX;

/// Explicit failure produced while validating or evaluating a declarative decoder plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecoderError {
    /// IR schema version is not supported by this runtime.
    UnsupportedSchemaVersion(u32),
    /// Entity, resource, or key-slice count is invalid or overflows `u32` limits.
    InvalidDimension(&'static str),
    /// Numeric buffer length does not match the declared entity or resource count.
    InvalidBufferLength {
        /// Field name that failed length validation.
        field: &'static str,
        /// Expected number of elements.
        expected: usize,
        /// Actual number of elements supplied.
        actual: usize,
    },
    /// Integer or floating-point input contains a forbidden negative value.
    NegativeValue {
        /// Field name containing the negative entry.
        field: &'static str,
        /// Element index where the negative value occurred.
        index: usize,
    },
    /// Floating-point buffer or key coordinate contains `NaN` or infinity.
    NonFiniteValue {
        /// Field name containing the non-finite entry.
        field: &'static str,
        /// Element index where the non-finite value occurred.
        index: usize,
    },
    /// Sparse CSR eligibility offsets or target indices violate structural invariants.
    InvalidCsr(String),
    /// Key-slice partition is empty, duplicated, overlapping, or mis-sized.
    InvalidKeyLayout(String),
    /// Requested operator or semantic mode is not supported in the active schema version.
    UnsupportedOperation(String),
    /// Operation DAG, slot typing, predicate, or result reference is malformed.
    InvalidPlan(String),
}

impl DecoderError {
    fn format_data_error(&self, f: &mut fmt::Formatter<'_>) -> Option<fmt::Result> {
        match self {
            Self::UnsupportedSchemaVersion(version) => Some(write!(
                f,
                "unsupported decoder IR schema version {version}; expected {SCHEMA_VERSION} or {SCHEMA_VERSION_V2}"
            )),
            Self::InvalidDimension(message) => Some(write!(f, "invalid dimension: {message}")),
            Self::InvalidBufferLength {
                field,
                expected,
                actual,
            } => Some(write!(
                f,
                "invalid buffer length for '{field}': expected {expected}, got {actual}"
            )),
            Self::NegativeValue { field, index } => {
                Some(write!(f, "negative value in '{field}' at index {index}"))
            }
            Self::NonFiniteValue { field, index } => {
                Some(write!(f, "non-finite value in '{field}' at index {index}"))
            }
            _ => None,
        }
    }
}

impl fmt::Display for DecoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(result) = self.format_data_error(f) {
            return result;
        }
        match self {
            Self::InvalidCsr(message) => write!(f, "invalid CSR eligibility: {message}"),
            Self::InvalidKeyLayout(message) => write!(f, "invalid key layout: {message}"),
            Self::UnsupportedOperation(message) => {
                write!(f, "unsupported decoder operation: {message}")
            }
            Self::InvalidPlan(message) => write!(f, "invalid decoder plan: {message}"),
            _ => unreachable!("handled by format_data_error"),
        }
    }
}

impl std::error::Error for DecoderError {}

/// Assignment policy supported by `AssignFirstFeasible`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignPolicy {
    /// Assign only when remaining resource capacity satisfies entity demand.
    FirstFeasible,
    /// Prefer feasible capacity first, falling back to soft overflow when none fits.
    FirstFeasibleSoftCapacity,
}

/// Objective accumulation mode supported by `ReduceCost`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostMode {
    /// Accumulate `resource_costs[r]` once per assigned entity.
    PerAssignment,
    /// Accumulate `resource_costs[r]` once per active resource or parent group.
    FixedActivation,
    /// Accumulate separated per-assignment, parent activation, and split activation cost slots.
    Composite {
        /// Optional cost slot index summed per assigned entity.
        per_assignment: Option<usize>,
        /// Optional cost slot index summed once per active resource or parent group.
        activation: Option<usize>,
        /// Optional cost slot index summed once per active capacity-split sub-group.
        split_activation: Option<usize>,
    },
}

/// Contiguous slice of the random-key chromosome bound to a named semantic field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeySlice {
    /// Symbolic name of the slice.
    pub name: String,
    /// Zero-based starting index inside the chromosome.
    pub offset: usize,
    /// Positive number of random-key coordinates in this slice.
    pub length: usize,
}

/// Immutable numeric instance arrays, CSR eligibility graph, and typed v2 attribute tables.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceData {
    /// Number of entities in `0..entity_count`.
    pub entity_count: usize,
    /// Number of candidate resources in `0..resource_count`.
    pub resource_count: usize,
    /// Non-negative integer demand per entity.
    pub demands: Vec<i64>,
    /// Non-negative integer primary capacity per resource (`slot 0`).
    pub capacities: Vec<i64>,
    /// CSR row offsets of length `entity_count + 1`.
    pub eligibility_offsets: Vec<u32>,
    /// CSR eligible resource indices in `0..resource_count`.
    pub eligibility_targets: Vec<u32>,
    /// Non-negative finite primary cost per resource (`slot 0`).
    pub resource_costs: Vec<f64>,
    /// Non-negative finite penalty multiplied by unassigned entity count.
    pub infeasibility_penalty: f64,
    /// Optional signed entity attribute columns (`slot 0..`).
    pub entity_attributes: Vec<Vec<i64>>,
    /// Optional signed resource attribute columns (`slot 0..`).
    pub resource_attributes: Vec<Vec<i64>>,
    /// Optional additional non-negative integer capacity buffers (`slot 1..`).
    pub extra_capacities: Vec<Vec<i64>>,
    /// Optional additional non-negative finite resource cost buffers (`slot 1..`).
    pub extra_costs: Vec<Vec<f64>>,
    /// Optional sparse compatibility/exclusion CSR relations (`slot 0..`).
    pub relations: Vec<RelationCsr>,
    /// Optional interval tables per resource (`slot 0..`).
    pub intervals: Vec<IntervalTable>,
    /// Non-negative finite penalty multiplied by total integer capacity violation.
    pub capacity_violation_penalty: f64,
}

impl InstanceData {
    /// Resolve capacity slice `slot` (`0` = primary `capacities`, `k >= 1` = `extra_capacities[k - 1]`).
    #[must_use]
    pub fn capacity_slice(&self, slot: usize) -> Option<&[i64]> {
        if slot == 0 {
            Some(&self.capacities)
        } else {
            self.extra_capacities.get(slot - 1).map(Vec::as_slice)
        }
    }

    /// Resolve cost slice `slot` (`0` = primary `resource_costs`, `k >= 1` = `extra_costs[k - 1]`).
    #[must_use]
    pub fn cost_slice(&self, slot: usize) -> Option<&[f64]> {
        if slot == 0 {
            Some(&self.resource_costs)
        } else {
            self.extra_costs.get(slot - 1).map(Vec::as_slice)
        }
    }

    /// Return true when any Slice 2 extension buffer or capacity penalty is populated.
    #[must_use]
    pub fn has_extensions(&self) -> bool {
        !self.entity_attributes.is_empty()
            || !self.resource_attributes.is_empty()
            || !self.extra_capacities.is_empty()
            || !self.extra_costs.is_empty()
            || !self.relations.is_empty()
            || !self.intervals.is_empty()
            || self.capacity_violation_penalty != 0.0
    }
}

/// Typed operation executed deterministically in topological order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecoderOp {
    /// Sort entities `0..entity_count` deterministically by ascending `(key, entity_id)`.
    SortEntities {
        /// Destination slot index receiving the `EntityOrder` value.
        output: usize,
        /// Index into `DecoderPlan::key_slices` supplying entity priority keys.
        key_slice: usize,
    },
    /// Filter each entity's eligible CSR candidate resources with native static/dynamic predicates.
    FilterCandidates {
        /// Destination slot index receiving the `CandidateSet` value.
        output: usize,
        /// Optional upstream `CandidateSet` slot; `None` reads `eligibility_*` directly.
        source: Option<usize>,
        /// Conjunction of static candidate predicates and propagated dynamic constraints.
        predicates: Vec<PredicateAtom>,
    },
    /// Assign each entity in order to its first feasible candidate resource.
    AssignFirstFeasible {
        /// Destination slot index receiving the `Assignments` value.
        output: usize,
        /// Producer slot index supplying the `EntityOrder`.
        order: usize,
        /// Optional upstream `CandidateSet` slot; `None` reads `eligibility_*` directly.
        candidates: Option<usize>,
        /// Capacity buffer slot index (`0` = primary `capacities`).
        capacity_slot: usize,
        /// Hard or soft capacity acceptance policy.
        policy: AssignPolicy,
    },
    /// Pack ordered entities into compatible groups sharing a resource up to capacity and group limits.
    GroupCompatible {
        /// Destination slot index receiving the `Groups` value.
        output: usize,
        /// Producer slot index supplying the `EntityOrder`.
        order: usize,
        /// Optional upstream `CandidateSet` slot; `None` reads `eligibility_*` directly.
        candidates: Option<usize>,
        /// Capacity buffer slot index for parent groups.
        capacity_slot: usize,
        /// Optional capacity buffer slot index bounding opened groups per resource.
        max_groups_slot: Option<usize>,
        /// Allow soft capacity overflow fallback when no hard-feasible group or resource fits.
        allow_capacity_overflow: bool,
        /// Group compatibility, attribute equality, and time-conflict predicate atoms.
        predicates: Vec<PredicateAtom>,
    },
    /// Partition each formed parent group into sub-groups bounded by a secondary capacity buffer.
    SplitByCapacity {
        /// Destination slot index receiving the `Splits` value.
        output: usize,
        /// Producer slot index supplying the `Groups` value.
        groups: usize,
        /// Capacity buffer slot index bounding each split sub-group.
        sub_capacity_slot: usize,
        /// Optional capacity buffer slot index bounding sub-groups per parent group.
        max_splits_slot: Option<usize>,
    },
    /// Reduce assignments, groups, or splits to separated objective terms and penalized search score.
    ReduceCost {
        /// Destination slot index receiving the `Score` value.
        output: usize,
        /// Producer slot index supplying `Assignments`, `Groups`, or `Splits`.
        assignments: usize,
        /// Resource cost accumulation semantics.
        cost_mode: CostMode,
    },
}

/// Validated self-contained decoder compilation artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct DecoderPlan {
    /// IR format version (`1` or `2`).
    pub schema_version: u32,
    /// Total expected random-key vector length.
    pub key_dimension: usize,
    /// Non-overlapping contiguous partition of `0..key_dimension`.
    pub key_slices: Vec<KeySlice>,
    /// Topological sequence of IR operations.
    pub operations: Vec<DecoderOp>,
    /// Slot index of the final `Score` output.
    pub result_slot: usize,
    /// Immutable numeric instance arrays and CSR graph.
    pub data: InstanceData,
}
