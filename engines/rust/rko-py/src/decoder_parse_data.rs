//! PyO3 `InstanceData` numeric buffer and extension-table extraction helpers.
//!
//! Objective:
//! - Extract immutable v1 arrays and optional v2 attribute, capacity, cost, CSR relation, and
//!   interval tables from `DecoderData.to_native_dict(...)`.
//!
//! Technical approach:
//! - Split primary core-buffer extraction, optional v2 table extraction, and single-entry
//!   relation/interval dictionary parsing into small helpers (`<= 7` complexity).
//!
//! Flow (pseudocode):
//! 1. Parse scalar counts/penalties and mandatory v1 NumPy/sequence arrays.
//! 2. Attach optional v2 attribute, capacity, cost, relation, and interval collections.
//! 3. Validate relation domain tags and return complete `InstanceData`.
//!
//! Important criteria:
//! - Zero `unsafe` code, zero `//` comments, and explicit `PyBool` checks throughout.
//!
//! Inputs/Outputs:
//! - Input: Bound `PyDict` from `DecoderData.to_native_dict`.
//! - Output: `InstanceData` ready for `rko_core::decoder::CompiledDecoder::compile`.

use crate::decoder_parse::{
    extract_f64_vec, extract_i64_vec, extract_u32_vec, optional_f64, require_f64, require_item,
    require_string, require_usize,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rko_core::decoder::{InstanceData, IntervalTable, RelationCsr, RelationDomain};

struct V1Buffers {
    entity_count: usize,
    resource_count: usize,
    demands: Vec<i64>,
    capacities: Vec<i64>,
    eligibility_offsets: Vec<u32>,
    eligibility_targets: Vec<u32>,
    resource_costs: Vec<f64>,
    infeasibility_penalty: f64,
}

struct V2Tables {
    entity_attributes: Vec<Vec<i64>>,
    resource_attributes: Vec<Vec<i64>>,
    extra_capacities: Vec<Vec<i64>>,
    extra_costs: Vec<Vec<f64>>,
    relations: Vec<RelationCsr>,
    intervals: Vec<IntervalTable>,
    capacity_violation_penalty: f64,
}

pub(super) fn parse_instance_data(data: &Bound<'_, PyDict>) -> PyResult<InstanceData> {
    let core = parse_v1_buffers(data)?;
    let v2 = parse_v2_tables(data)?;
    Ok(InstanceData {
        entity_count: core.entity_count,
        resource_count: core.resource_count,
        demands: core.demands,
        capacities: core.capacities,
        eligibility_offsets: core.eligibility_offsets,
        eligibility_targets: core.eligibility_targets,
        resource_costs: core.resource_costs,
        infeasibility_penalty: core.infeasibility_penalty,
        entity_attributes: v2.entity_attributes,
        resource_attributes: v2.resource_attributes,
        extra_capacities: v2.extra_capacities,
        extra_costs: v2.extra_costs,
        relations: v2.relations,
        intervals: v2.intervals,
        capacity_violation_penalty: v2.capacity_violation_penalty,
    })
}

fn parse_v2_tables(data: &Bound<'_, PyDict>) -> PyResult<V2Tables> {
    let (entity_attributes, resource_attributes, extra_capacities, extra_costs) =
        parse_v2_cols(data)?;
    let relations = optional_relations(data)?;
    let intervals = optional_intervals(data)?;
    let capacity_violation_penalty = optional_f64(data, "capacity_violation_penalty", 0.0)?;
    Ok(V2Tables {
        entity_attributes,
        resource_attributes,
        extra_capacities,
        extra_costs,
        relations,
        intervals,
        capacity_violation_penalty,
    })
}

type V2Cols = (Vec<Vec<i64>>, Vec<Vec<i64>>, Vec<Vec<i64>>, Vec<Vec<f64>>);

fn parse_v2_cols(data: &Bound<'_, PyDict>) -> PyResult<V2Cols> {
    Ok((
        optional_cols(data, "entity_attributes", extract_i64_vec)?,
        optional_cols(data, "resource_attributes", extract_i64_vec)?,
        optional_cols(data, "extra_capacities", extract_i64_vec)?,
        optional_cols(data, "extra_costs", extract_f64_vec)?,
    ))
}

fn parse_v1_buffers(data: &Bound<'_, PyDict>) -> PyResult<V1Buffers> {
    let (entity_count, resource_count) = parse_counts(data)?;
    let (demands, capacities) = parse_primary_sizing(data)?;
    let (eligibility_offsets, eligibility_targets) = parse_csr_buffers(data)?;
    let (resource_costs, infeasibility_penalty) = parse_primary_costs(data)?;
    Ok(V1Buffers {
        entity_count,
        resource_count,
        demands,
        capacities,
        eligibility_offsets,
        eligibility_targets,
        resource_costs,
        infeasibility_penalty,
    })
}

fn parse_counts(data: &Bound<'_, PyDict>) -> PyResult<(usize, usize)> {
    Ok((
        require_usize(data, "entity_count")?,
        require_usize(data, "resource_count")?,
    ))
}

fn parse_primary_costs(data: &Bound<'_, PyDict>) -> PyResult<(Vec<f64>, f64)> {
    let costs = extract_f64_vec(&require_item(data, "resource_costs")?, "resource_costs")?;
    let penalty = require_f64(data, "infeasibility_penalty")?;
    Ok((costs, penalty))
}

fn parse_primary_sizing(data: &Bound<'_, PyDict>) -> PyResult<(Vec<i64>, Vec<i64>)> {
    let demands = extract_i64_vec(&require_item(data, "demands")?, "demands")?;
    let capacities = extract_i64_vec(&require_item(data, "capacities")?, "capacities")?;
    Ok((demands, capacities))
}

fn parse_csr_buffers(data: &Bound<'_, PyDict>) -> PyResult<(Vec<u32>, Vec<u32>)> {
    let offsets = extract_u32_vec(
        &require_item(data, "eligibility_offsets")?,
        "eligibility_offsets",
    )?;
    let targets = extract_u32_vec(
        &require_item(data, "eligibility_targets")?,
        "eligibility_targets",
    )?;
    Ok((offsets, targets))
}

fn optional_cols<T, F>(data: &Bound<'_, PyDict>, key: &str, parse: F) -> PyResult<Vec<Vec<T>>>
where
    F: Fn(&Bound<'_, PyAny>, &str) -> PyResult<Vec<T>>,
{
    let Some(item) = data.get_item(key)? else {
        return Ok(Vec::new());
    };
    let list = item.cast::<PyList>()?;
    list.iter().map(|entry| parse(&entry, key)).collect()
}

fn optional_relations(data: &Bound<'_, PyDict>) -> PyResult<Vec<RelationCsr>> {
    let Some(item) = data.get_item("relations")? else {
        return Ok(Vec::new());
    };
    let list = item.cast::<PyList>()?;
    list.iter()
        .map(|entry| parse_one_relation(entry.cast::<PyDict>()?))
        .collect()
}

fn parse_relation_domain(raw: &str) -> PyResult<RelationDomain> {
    match raw {
        "entity_resource" => Ok(RelationDomain::EntityResource),
        "entity_entity" => Ok(RelationDomain::EntityEntity),
        other => Err(PyValueError::new_err(format!(
            "unsupported relation domain {other:?}"
        ))),
    }
}

fn parse_one_relation(dict: &Bound<'_, PyDict>) -> PyResult<RelationCsr> {
    let domain = parse_relation_domain(require_string(dict, "domain")?.as_str())?;
    Ok(RelationCsr {
        domain,
        offsets: extract_u32_vec(&require_item(dict, "offsets")?, "offsets")?,
        targets: extract_u32_vec(&require_item(dict, "targets")?, "targets")?,
    })
}

fn optional_intervals(data: &Bound<'_, PyDict>) -> PyResult<Vec<IntervalTable>> {
    let Some(item) = data.get_item("intervals")? else {
        return Ok(Vec::new());
    };
    let list = item.cast::<PyList>()?;
    list.iter()
        .map(|entry| parse_one_interval(entry.cast::<PyDict>()?))
        .collect()
}

fn parse_one_interval(dict: &Bound<'_, PyDict>) -> PyResult<IntervalTable> {
    Ok(IntervalTable {
        starts: extract_i64_vec(&require_item(dict, "starts")?, "starts")?,
        ends: extract_i64_vec(&require_item(dict, "ends")?, "ends")?,
    })
}
