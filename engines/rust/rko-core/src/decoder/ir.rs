//! Typed intermediate representation and compile-time validator for declarative decoders.
//!
//! Objective:
//! - Define the versioned, domain-neutral IR v1 structures, immutable instance buffers, and
//!   validation invariants shared between Python compilation and native Rust execution.
//!
//! Technical approach:
//! - Represent entity sets, random-key slices, CSR eligibility graphs, demands, capacities, and
//!   resource costs as dense validated buffers inside `InstanceData` and `DecoderPlan`.
//! - Model the decoder as a deterministic topological DAG over dense operation slots with
//!   explicit typed references and strict `CostMode` semantics.
//!
//! Flow (pseudocode):
//! 1. Check `schema_version == SCHEMA_VERSION`.
//! 2. Validate positive dimensions, non-negative integer domains, finite costs, and CSR bounds.
//! 3. Validate contiguous non-overlapping `key_slices` partitioning `0..key_dimension`.
//! 4. Type-check and topologically verify each `DecoderOp` and final `result_slot`.
//!
//! Important criteria:
//! - Unsupported schema versions, ops, malformed CSR structures, or domain violations fail
//!   explicitly with `DecoderError` before search starts.
//! - Zero `unsafe` code and zero external crate dependencies.
//!
//! Inputs/Outputs:
//! - Input: `DecoderPlan` containing `KeySlice`, `DecoderOp`, and `InstanceData`.
//! - Output: `Ok(())` when every invariant holds, or `Err(DecoderError)`.

use std::collections::HashSet;
use std::fmt;

/// Supported IR schema version for Slice 1 declarative decoders.
pub const SCHEMA_VERSION: u32 = 1;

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
    /// Requested operator or semantic mode is not supported in IR v1.
    UnsupportedOperation(String),
    /// Operation DAG, slot typing, or result reference is malformed.
    InvalidPlan(String),
}

impl DecoderError {
    fn format_data_error(&self, f: &mut fmt::Formatter<'_>) -> Option<fmt::Result> {
        match self {
            Self::UnsupportedSchemaVersion(version) => Some(write!(
                f,
                "unsupported decoder IR schema version {version}; expected {SCHEMA_VERSION}"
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

/// Objective accumulation mode supported by `ReduceCost`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostMode {
    /// Accumulate `resource_costs[r]` once per assigned entity.
    PerAssignment,
    /// Accumulate `resource_costs[r]` once per distinct resource with at least one assignment.
    FixedActivation,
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

/// Immutable numeric instance arrays and CSR eligibility graph.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceData {
    /// Number of entities in `0..entity_count`.
    pub entity_count: usize,
    /// Number of candidate resources in `0..resource_count`.
    pub resource_count: usize,
    /// Non-negative integer demand per entity.
    pub demands: Vec<i64>,
    /// Non-negative integer capacity per resource.
    pub capacities: Vec<i64>,
    /// CSR row offsets of length `entity_count + 1`.
    pub eligibility_offsets: Vec<u32>,
    /// CSR eligible resource indices in `0..resource_count`.
    pub eligibility_targets: Vec<u32>,
    /// Non-negative finite cost per resource.
    pub resource_costs: Vec<f64>,
    /// Non-negative finite penalty multiplied by unassigned entity count.
    pub infeasibility_penalty: f64,
}

impl InstanceData {
    /// Validate dimensions, numeric domains, and CSR structural invariants.
    pub fn validate(&self) -> Result<(), DecoderError> {
        self.validate_counts()?;
        self.validate_lengths()?;
        self.validate_non_negative_ints()?;
        self.validate_finite_costs()?;
        self.validate_csr_offsets()?;
        self.validate_csr_targets()
    }

    fn validate_counts(&self) -> Result<(), DecoderError> {
        if self.entity_count == 0 || self.resource_count == 0 {
            return Err(DecoderError::InvalidDimension(
                "entity_count and resource_count must be positive",
            ));
        }
        if self.entity_count >= UNASSIGNED as usize || self.resource_count >= UNASSIGNED as usize {
            return Err(DecoderError::InvalidDimension(
                "entity_count and resource_count must fit below u32::MAX",
            ));
        }
        Ok(())
    }

    fn validate_lengths(&self) -> Result<(), DecoderError> {
        if self.demands.len() != self.entity_count {
            return Err(DecoderError::InvalidBufferLength {
                field: "demands",
                expected: self.entity_count,
                actual: self.demands.len(),
            });
        }
        if self.capacities.len() != self.resource_count {
            return Err(DecoderError::InvalidBufferLength {
                field: "capacities",
                expected: self.resource_count,
                actual: self.capacities.len(),
            });
        }
        if self.resource_costs.len() != self.resource_count {
            return Err(DecoderError::InvalidBufferLength {
                field: "resource_costs",
                expected: self.resource_count,
                actual: self.resource_costs.len(),
            });
        }
        Ok(())
    }

    fn validate_non_negative_ints(&self) -> Result<(), DecoderError> {
        if let Some(index) = self.demands.iter().position(|&value| value < 0) {
            return Err(DecoderError::NegativeValue {
                field: "demands",
                index,
            });
        }
        if let Some(index) = self.capacities.iter().position(|&value| value < 0) {
            return Err(DecoderError::NegativeValue {
                field: "capacities",
                index,
            });
        }
        Ok(())
    }

    fn validate_finite_costs(&self) -> Result<(), DecoderError> {
        for (index, &cost) in self.resource_costs.iter().enumerate() {
            if !cost.is_finite() {
                return Err(DecoderError::NonFiniteValue {
                    field: "resource_costs",
                    index,
                });
            }
            if cost < 0.0 {
                return Err(DecoderError::NegativeValue {
                    field: "resource_costs",
                    index,
                });
            }
        }
        if !self.infeasibility_penalty.is_finite() {
            return Err(DecoderError::NonFiniteValue {
                field: "infeasibility_penalty",
                index: 0,
            });
        }
        if self.infeasibility_penalty < 0.0 {
            return Err(DecoderError::NegativeValue {
                field: "infeasibility_penalty",
                index: 0,
            });
        }
        Ok(())
    }

    fn validate_csr_offsets(&self) -> Result<(), DecoderError> {
        let expected_len = self.entity_count + 1;
        if self.eligibility_offsets.len() != expected_len {
            return Err(DecoderError::InvalidBufferLength {
                field: "eligibility_offsets",
                expected: expected_len,
                actual: self.eligibility_offsets.len(),
            });
        }
        if self.eligibility_offsets[0] != 0 {
            return Err(DecoderError::InvalidCsr(
                "eligibility_offsets[0] must be 0".to_owned(),
            ));
        }
        if self.eligibility_offsets[self.entity_count] as usize != self.eligibility_targets.len() {
            return Err(DecoderError::InvalidCsr(
                "eligibility_offsets[entity_count] must equal eligibility_targets length"
                    .to_owned(),
            ));
        }
        for pair in self.eligibility_offsets.windows(2) {
            if pair[0] > pair[1] {
                return Err(DecoderError::InvalidCsr(
                    "eligibility_offsets must be non-decreasing".to_owned(),
                ));
            }
        }
        Ok(())
    }

    fn validate_csr_targets(&self) -> Result<(), DecoderError> {
        for (index, &target) in self.eligibility_targets.iter().enumerate() {
            if (target as usize) >= self.resource_count {
                return Err(DecoderError::InvalidCsr(format!(
                    "eligibility_targets[{index}] = {target} exceeds resource_count {}",
                    self.resource_count
                )));
            }
        }
        Ok(())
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
    /// Assign each entity in order to its first eligible resource with remaining capacity.
    AssignFirstFeasible {
        /// Destination slot index receiving the `Assignments` value.
        output: usize,
        /// Producer slot index supplying the `EntityOrder`.
        order: usize,
    },
    /// Reduce assignments to an unpenalized objective and penalized search score.
    ReduceCost {
        /// Destination slot index receiving the `Score` value.
        output: usize,
        /// Producer slot index supplying the `Assignments`.
        assignments: usize,
        /// Resource cost accumulation semantics.
        cost_mode: CostMode,
    },
}

/// Validated self-contained decoder compilation artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct DecoderPlan {
    /// IR format version; must equal `SCHEMA_VERSION`.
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotKind {
    EntityOrder,
    Assignments,
    Score,
}

#[derive(Default)]
struct DagState {
    slots: Vec<Option<SlotKind>>,
    live_order: Option<usize>,
    live_assignments: Option<usize>,
    live_score: Option<usize>,
}

impl DagState {
    fn new(slot_count: usize) -> Self {
        Self {
            slots: vec![None; slot_count],
            live_order: None,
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
}

impl DecoderPlan {
    /// Validate schema version, instance data, key layout, and typed operation DAG.
    pub fn validate(&self) -> Result<(), DecoderError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(DecoderError::UnsupportedSchemaVersion(self.schema_version));
        }
        self.data.validate()?;
        self.validate_key_layout()?;
        self.validate_operations()
    }

    fn validate_key_layout(&self) -> Result<(), DecoderError> {
        if self.key_dimension == 0 {
            return Err(DecoderError::InvalidKeyLayout(
                "key_dimension must be positive".to_owned(),
            ));
        }
        if self.key_slices.is_empty() {
            return Err(DecoderError::InvalidKeyLayout(
                "key_slices must not be empty".to_owned(),
            ));
        }
        let mut names = HashSet::with_capacity(self.key_slices.len());
        let mut expected_offset = 0usize;
        for slice in &self.key_slices {
            Self::validate_slice(slice, &mut names, &mut expected_offset)?;
        }
        if expected_offset != self.key_dimension {
            return Err(DecoderError::InvalidKeyLayout(format!(
                "key slices cover {expected_offset} keys, expected {}",
                self.key_dimension
            )));
        }
        Ok(())
    }

    fn validate_slice<'a>(
        slice: &'a KeySlice,
        names: &mut HashSet<&'a str>,
        expected_offset: &mut usize,
    ) -> Result<(), DecoderError> {
        if slice.name.trim().is_empty() {
            return Err(DecoderError::InvalidKeyLayout(
                "key slice name must be nonempty".to_owned(),
            ));
        }
        if !names.insert(slice.name.as_str()) {
            return Err(DecoderError::InvalidKeyLayout(format!(
                "duplicate key slice name '{}'",
                slice.name
            )));
        }
        if slice.length == 0 {
            return Err(DecoderError::InvalidKeyLayout(format!(
                "key slice '{}' length must be positive",
                slice.name
            )));
        }
        if slice.offset != *expected_offset {
            return Err(DecoderError::InvalidKeyLayout(format!(
                "key slice '{}' must start at offset {}, got {}",
                slice.name, *expected_offset, slice.offset
            )));
        }
        *expected_offset = expected_offset.checked_add(slice.length).ok_or_else(|| {
            DecoderError::InvalidKeyLayout("key layout offset overflow".to_owned())
        })?;
        Ok(())
    }

    fn validate_operations(&self) -> Result<(), DecoderError> {
        if self.operations.is_empty() {
            return Err(DecoderError::InvalidPlan(
                "operations must not be empty".to_owned(),
            ));
        }
        let mut state = DagState::new(self.operations.len());
        for op in &self.operations {
            self.step_dag(op, &mut state)?;
        }
        if state.live_score != Some(self.result_slot) {
            return Err(DecoderError::InvalidPlan(format!(
                "result_slot {} must reference the final Score operation",
                self.result_slot
            )));
        }
        Ok(())
    }

    fn step_dag(&self, op: &DecoderOp, state: &mut DagState) -> Result<(), DecoderError> {
        match op {
            DecoderOp::SortEntities { output, key_slice } => {
                self.validate_sort(*output, *key_slice, state)
            }
            DecoderOp::AssignFirstFeasible { output, order } => {
                self.validate_assign(*output, *order, state)
            }
            DecoderOp::ReduceCost {
                output,
                assignments,
                ..
            } => self.validate_reduce(*output, *assignments, state),
        }
    }

    fn validate_sort(
        &self,
        output: usize,
        key_slice: usize,
        state: &mut DagState,
    ) -> Result<(), DecoderError> {
        let slice = self.key_slices.get(key_slice).ok_or_else(|| {
            DecoderError::InvalidPlan(format!("unknown key slice index {key_slice}"))
        })?;
        if slice.length != self.data.entity_count {
            return Err(DecoderError::InvalidKeyLayout(format!(
                "key slice '{}' length {} must equal entity_count {}",
                slice.name, slice.length, self.data.entity_count
            )));
        }
        state.bind_slot(output, SlotKind::EntityOrder)?;
        state.live_order = Some(output);
        Ok(())
    }

    fn validate_assign(
        &self,
        output: usize,
        order: usize,
        state: &mut DagState,
    ) -> Result<(), DecoderError> {
        if state.live_order != Some(order) {
            return Err(DecoderError::InvalidPlan(format!(
                "assign_first_feasible order slot {order} must reference the active entity order"
            )));
        }
        state.bind_slot(output, SlotKind::Assignments)?;
        state.live_assignments = Some(output);
        Ok(())
    }

    fn validate_reduce(
        &self,
        output: usize,
        assignments: usize,
        state: &mut DagState,
    ) -> Result<(), DecoderError> {
        if state.live_assignments != Some(assignments) {
            return Err(DecoderError::InvalidPlan(format!(
                "reduce_cost assignments slot {assignments} must reference active assignments"
            )));
        }
        state.bind_slot(output, SlotKind::Score)?;
        state.live_score = Some(output);
        Ok(())
    }
}
