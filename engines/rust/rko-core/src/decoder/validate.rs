//! Compile-time domain, CSR, key-layout, and schema-version validation for IR plans.
//!
//! Objective:
//! - Enforce numeric buffer bounds, CSR invariants, contiguous key-slice layouts, and v1/v2
//!   schema boundaries before compiling a `DecoderPlan`.
//!
//! Technical approach:
//! - Split `InstanceData` length/domain/CSR/table checks into small helpers (`<= 7` complexity).
//! - Delegate topological operation and predicate checking to `validate_ops`.
//!
//! Flow (pseudocode):
//! 1. Verify `schema_version` is `1` or `2`.
//! 2. Validate `InstanceData` counts, lengths, non-negativity, finiteness, CSR, and v2 tables.
//! 3. Enforce v1 boundary when `schema_version == 1`.
//! 4. Validate `key_slices` partition and run `validate_ops::validate_operations`.
//!
//! Important criteria:
//! - Zero `unsafe` code and explicit `DecoderError` diagnostics on every violation.
//!
//! Inputs/Outputs:
//! - Input: `InstanceData` or `DecoderPlan`.
//! - Output: `Ok(())` when valid or `Err(DecoderError)`.

use super::ir::{
    DecoderError, DecoderPlan, InstanceData, KeySlice, SCHEMA_VERSION, SCHEMA_VERSION_V2,
    UNASSIGNED,
};
use super::validate_ops::validate_operations;
use std::collections::HashSet;

impl InstanceData {
    /// Validate dimensions, numeric domains, CSR structures, and v2 attribute/interval tables.
    pub fn validate(&self) -> Result<(), DecoderError> {
        self.validate_core()?;
        self.validate_extensions()
    }

    fn validate_core(&self) -> Result<(), DecoderError> {
        self.validate_counts()?;
        self.validate_v1_lengths()?;
        self.validate_non_negative_ints()?;
        self.validate_finite_costs()
    }

    fn validate_extensions(&self) -> Result<(), DecoderError> {
        self.validate_v2_lengths()?;
        self.validate_csr_offsets()?;
        self.validate_csr_targets()?;
        self.validate_v2_tables()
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

    fn validate_v1_lengths(&self) -> Result<(), DecoderError> {
        check_len("demands", self.entity_count, self.demands.len())?;
        check_len("capacities", self.resource_count, self.capacities.len())?;
        check_len(
            "resource_costs",
            self.resource_count,
            self.resource_costs.len(),
        )
    }

    fn validate_v2_lengths(&self) -> Result<(), DecoderError> {
        check_column_lengths(
            "entity_attributes",
            &self.entity_attributes,
            self.entity_count,
        )?;
        check_column_lengths(
            "resource_attributes",
            &self.resource_attributes,
            self.resource_count,
        )?;
        check_column_lengths(
            "extra_capacities",
            &self.extra_capacities,
            self.resource_count,
        )?;
        for cost in &self.extra_costs {
            check_len("extra_costs", self.resource_count, cost.len())?;
        }
        Ok(())
    }

    fn validate_non_negative_ints(&self) -> Result<(), DecoderError> {
        check_non_neg_i64("demands", &self.demands)?;
        check_non_neg_i64("capacities", &self.capacities)?;
        for cap in &self.extra_capacities {
            check_non_neg_i64("extra_capacities", cap)?;
        }
        Ok(())
    }

    fn validate_finite_costs(&self) -> Result<(), DecoderError> {
        check_non_neg_f64("resource_costs", &self.resource_costs)?;
        for cost in &self.extra_costs {
            check_non_neg_f64("extra_costs", cost)?;
        }
        check_scalar_penalty("infeasibility_penalty", self.infeasibility_penalty)?;
        check_scalar_penalty(
            "capacity_violation_penalty",
            self.capacity_violation_penalty,
        )
    }

    fn validate_csr_offsets(&self) -> Result<(), DecoderError> {
        check_len(
            "eligibility_offsets",
            self.entity_count + 1,
            self.eligibility_offsets.len(),
        )?;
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

    fn validate_v2_tables(&self) -> Result<(), DecoderError> {
        for relation in &self.relations {
            relation.validate(self.entity_count, self.resource_count)?;
        }
        for interval in &self.intervals {
            interval.validate(self.resource_count)?;
        }
        Ok(())
    }
}

fn check_column_lengths(
    field: &'static str,
    columns: &[Vec<i64>],
    expected: usize,
) -> Result<(), DecoderError> {
    for col in columns {
        check_len(field, expected, col.len())?;
    }
    Ok(())
}

fn check_len(field: &'static str, expected: usize, actual: usize) -> Result<(), DecoderError> {
    if actual != expected {
        return Err(DecoderError::InvalidBufferLength {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

fn check_non_neg_i64(field: &'static str, values: &[i64]) -> Result<(), DecoderError> {
    if let Some(index) = values.iter().position(|&value| value < 0) {
        return Err(DecoderError::NegativeValue { field, index });
    }
    Ok(())
}

fn check_non_neg_f64(field: &'static str, values: &[f64]) -> Result<(), DecoderError> {
    for (index, &cost) in values.iter().enumerate() {
        if !cost.is_finite() {
            return Err(DecoderError::NonFiniteValue { field, index });
        }
        if cost < 0.0 {
            return Err(DecoderError::NegativeValue { field, index });
        }
    }
    Ok(())
}

fn check_scalar_penalty(field: &'static str, value: f64) -> Result<(), DecoderError> {
    if !value.is_finite() {
        return Err(DecoderError::NonFiniteValue { field, index: 0 });
    }
    if value < 0.0 {
        return Err(DecoderError::NegativeValue { field, index: 0 });
    }
    Ok(())
}

impl DecoderPlan {
    /// Validate schema version, instance data, key layout, and typed operation DAG.
    pub fn validate(&self) -> Result<(), DecoderError> {
        if self.schema_version != SCHEMA_VERSION && self.schema_version != SCHEMA_VERSION_V2 {
            return Err(DecoderError::UnsupportedSchemaVersion(self.schema_version));
        }
        self.data.validate()?;
        self.validate_schema_boundary()?;
        self.validate_key_layout()?;
        validate_operations(self)
    }

    fn validate_schema_boundary(&self) -> Result<(), DecoderError> {
        if self.schema_version == SCHEMA_VERSION && self.data.has_extensions() {
            return Err(DecoderError::UnsupportedOperation(
                "extended attribute, relation, capacity, or interval buffers require schema_version 2"
                    .to_owned(),
            ));
        }
        Ok(())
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
}
