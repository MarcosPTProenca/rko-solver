//! Strict PyO3 dictionary parser for IR v1 and v2 declarative decoder plans.
//!
//! Objective:
//! - Decode Python plan dictionaries into validated `rko_core::decoder::DecoderPlan` structs
//!   once per compile, rejecting booleans-as-ints, unsupported opcodes, and invalid domains.
//!
//! Technical approach:
//! - Extract header metadata and v1/v2 operations in small focused helpers while delegating
//!   predicate atoms (`decoder_parse_predicates`) and instance tables (`decoder_parse_data`).
//!
//! Flow (pseudocode):
//! 1. Parse header scalars, key slices, operations, and instance data into `DecoderPlan`.
//! 2. Validate scalar types via explicit `PyBool` rejection helpers shared with sibling modules.
//!
//! Important criteria:
//! - Zero `unsafe` code, zero `//` comments, and every helper `<= 7` cyclomatic complexity.
//!
//! Inputs/Outputs:
//! - Input: Bound `PyDict` matching `DecoderIR.to_native_plan`.
//! - Output: `(instance_digest, DecoderPlan)` or `PyValueError`.

use crate::decoder_parse_data::parse_instance_data;
use crate::decoder_parse_predicates::parse_predicates;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use rko_core::decoder::{AssignPolicy, CostMode, DecoderOp, DecoderPlan, KeySlice};

struct PlanHeader {
    schema_version: u32,
    instance_digest: String,
    key_dimension: usize,
    result_slot: usize,
}

pub(super) fn parse_plan(plan: &Bound<'_, PyDict>) -> PyResult<(String, DecoderPlan)> {
    let header = parse_plan_header(plan)?;
    let (key_slices, operations, data) = parse_plan_body(plan)?;
    Ok((
        header.instance_digest,
        DecoderPlan {
            schema_version: header.schema_version,
            key_dimension: header.key_dimension,
            key_slices,
            operations,
            result_slot: header.result_slot,
            data,
        },
    ))
}

fn parse_plan_body(
    plan: &Bound<'_, PyDict>,
) -> PyResult<(
    Vec<KeySlice>,
    Vec<DecoderOp>,
    rko_core::decoder::InstanceData,
)> {
    let key_slices = parse_key_slices(&require_list(plan, "key_slices")?)?;
    let operations = parse_operations(&require_list(plan, "operations")?)?;
    let data = parse_instance_data(&require_dict(plan, "data")?)?;
    Ok((key_slices, operations, data))
}

fn parse_plan_header(plan: &Bound<'_, PyDict>) -> PyResult<PlanHeader> {
    Ok(PlanHeader {
        schema_version: require_u32(plan, "schema_version")?,
        instance_digest: require_string(plan, "instance_digest")?,
        key_dimension: require_usize(plan, "key_dimension")?,
        result_slot: require_usize(plan, "result_slot")?,
    })
}

pub(super) fn require_item<'py>(
    mapping: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
    mapping
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required IR field '{key}'")))
}

fn reject_bool(item: &Bound<'_, PyAny>, key: &str) -> PyResult<()> {
    if item.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "'{key}' cannot be a boolean value"
        )));
    }
    Ok(())
}

pub(super) fn require_usize(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<usize> {
    let item = require_item(mapping, key)?;
    reject_bool(&item, key)?;
    item.extract()
}

pub(super) fn optional_usize(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<usize>> {
    let Some(item) = mapping.get_item(key)? else {
        return Ok(None);
    };
    if item.is_none() {
        return Ok(None);
    }
    reject_bool(&item, key)?;
    Ok(Some(item.extract()?))
}

pub(super) fn require_u32(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<u32> {
    let item = require_item(mapping, key)?;
    reject_bool(&item, key)?;
    item.extract()
}

pub(super) fn require_u64(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<u64> {
    let item = require_item(mapping, key)?;
    reject_bool(&item, key)?;
    item.extract()
}

pub(super) fn require_i64(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<i64> {
    let item = require_item(mapping, key)?;
    reject_bool(&item, key)?;
    item.extract()
}

pub(super) fn require_f64(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    let item = require_item(mapping, key)?;
    reject_bool(&item, key)?;
    item.extract()
}

pub(super) fn optional_f64(mapping: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    let Some(item) = mapping.get_item(key)? else {
        return Ok(default);
    };
    if item.is_none() {
        return Ok(default);
    }
    reject_bool(&item, key)?;
    item.extract()
}

pub(super) fn require_bool(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    let item = require_item(mapping, key)?;
    if !item.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!("'{key}' must be a boolean")));
    }
    item.extract()
}

pub(super) fn require_string(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    require_item(mapping, key)?.extract()
}

pub(super) fn require_list<'py>(
    mapping: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Bound<'py, PyList>> {
    Ok(require_item(mapping, key)?.cast::<PyList>()?.clone())
}

pub(super) fn require_dict<'py>(
    mapping: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Bound<'py, PyDict>> {
    Ok(require_item(mapping, key)?.cast::<PyDict>()?.clone())
}

fn parse_key_slices(items: &Bound<'_, PyList>) -> PyResult<Vec<KeySlice>> {
    items
        .iter()
        .map(|item| {
            let entry = item.cast::<PyDict>()?;
            Ok(KeySlice {
                name: require_string(entry, "name")?,
                offset: require_usize(entry, "offset")?,
                length: require_usize(entry, "length")?,
            })
        })
        .collect()
}

fn parse_operations(items: &Bound<'_, PyList>) -> PyResult<Vec<DecoderOp>> {
    items
        .iter()
        .map(|item| {
            let entry = item.cast::<PyDict>()?;
            let op_name = require_string(entry, "op")?;
            let output = require_usize(entry, "output")?;
            parse_operation(entry, &op_name, output)
        })
        .collect()
}

fn parse_operation(entry: &Bound<'_, PyDict>, op_name: &str, output: usize) -> PyResult<DecoderOp> {
    match op_name {
        "sort_entities" => Ok(DecoderOp::SortEntities {
            output,
            key_slice: require_usize(entry, "key_slice")?,
        }),
        "filter_candidates" => parse_filter_op(entry, output),
        "assign_first_feasible" => parse_assign_op(entry, output),
        _ => parse_stage_operation(entry, op_name, output),
    }
}

fn parse_stage_operation(
    entry: &Bound<'_, PyDict>,
    op_name: &str,
    output: usize,
) -> PyResult<DecoderOp> {
    match op_name {
        "group_compatible" => parse_group_op(entry, output),
        "split_by_capacity" => parse_split_op(entry, output),
        "reduce_cost" => parse_reduce_op(entry, output),
        other => Err(PyValueError::new_err(format!(
            "unsupported decoder operation {other:?}"
        ))),
    }
}

fn parse_filter_op(entry: &Bound<'_, PyDict>, output: usize) -> PyResult<DecoderOp> {
    Ok(DecoderOp::FilterCandidates {
        output,
        source: optional_usize(entry, "source")?,
        predicates: parse_predicates(&require_list(entry, "predicates")?)?,
    })
}

fn parse_assign_policy(entry: &Bound<'_, PyDict>) -> PyResult<AssignPolicy> {
    let policy_name = match entry.get_item("policy")? {
        Some(item) if !item.is_none() => item.extract::<String>()?,
        _ => "first_feasible".to_owned(),
    };
    match policy_name.as_str() {
        "first_feasible" => Ok(AssignPolicy::FirstFeasible),
        "first_feasible_soft_capacity" => Ok(AssignPolicy::FirstFeasibleSoftCapacity),
        other => Err(PyValueError::new_err(format!(
            "unsupported assignment policy {other:?}"
        ))),
    }
}

fn parse_assign_op(entry: &Bound<'_, PyDict>, output: usize) -> PyResult<DecoderOp> {
    Ok(DecoderOp::AssignFirstFeasible {
        output,
        order: require_usize(entry, "order")?,
        candidates: optional_usize(entry, "candidates")?,
        capacity_slot: optional_usize(entry, "capacity_slot")?.unwrap_or(0),
        policy: parse_assign_policy(entry)?,
    })
}

struct GroupTargets {
    order: usize,
    candidates: Option<usize>,
    capacity_slot: usize,
}

fn parse_group_targets(entry: &Bound<'_, PyDict>) -> PyResult<GroupTargets> {
    Ok(GroupTargets {
        order: require_usize(entry, "order")?,
        candidates: optional_usize(entry, "candidates")?,
        capacity_slot: require_usize(entry, "capacity_slot")?,
    })
}

fn parse_group_op(entry: &Bound<'_, PyDict>, output: usize) -> PyResult<DecoderOp> {
    let targets = parse_group_targets(entry)?;
    Ok(DecoderOp::GroupCompatible {
        output,
        order: targets.order,
        candidates: targets.candidates,
        capacity_slot: targets.capacity_slot,
        max_groups_slot: optional_usize(entry, "max_groups_slot")?,
        allow_capacity_overflow: require_bool(entry, "allow_capacity_overflow")?,
        predicates: parse_predicates(&require_list(entry, "predicates")?)?,
    })
}

fn parse_split_op(entry: &Bound<'_, PyDict>, output: usize) -> PyResult<DecoderOp> {
    Ok(DecoderOp::SplitByCapacity {
        output,
        groups: require_usize(entry, "groups")?,
        sub_capacity_slot: require_usize(entry, "sub_capacity_slot")?,
        max_splits_slot: optional_usize(entry, "max_splits_slot")?,
    })
}

fn parse_cost_mode(entry: &Bound<'_, PyDict>) -> PyResult<CostMode> {
    match require_string(entry, "cost_mode")?.as_str() {
        "per_assignment" => Ok(CostMode::PerAssignment),
        "fixed_activation" => Ok(CostMode::FixedActivation),
        "composite" => parse_composite_mode(entry),
        other => Err(PyValueError::new_err(format!(
            "unsupported decoder cost_mode {other:?}"
        ))),
    }
}

fn parse_composite_mode(entry: &Bound<'_, PyDict>) -> PyResult<CostMode> {
    Ok(CostMode::Composite {
        per_assignment: optional_usize(entry, "per_assignment_slot")?,
        activation: optional_usize(entry, "activation_slot")?,
        split_activation: optional_usize(entry, "split_activation_slot")?,
    })
}

fn parse_reduce_op(entry: &Bound<'_, PyDict>, output: usize) -> PyResult<DecoderOp> {
    Ok(DecoderOp::ReduceCost {
        output,
        assignments: require_usize(entry, "assignments")?,
        cost_mode: parse_cost_mode(entry)?,
    })
}

fn extract_seq_with<'py, T>(
    obj: &Bound<'py, PyAny>,
    field: &str,
    kind: &str,
    convert: impl Fn(&Bound<'py, PyAny>, &str) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    let iter = obj
        .try_iter()
        .map_err(|_| PyValueError::new_err(format!("'{field}' must be a 1-D {kind} sequence")))?;
    let mut values = Vec::new();
    for item in iter {
        values.push(convert(&item?, field)?);
    }
    Ok(values)
}

fn extract_seq<'py, T>(obj: &Bound<'py, PyAny>, field: &str, kind: &str) -> PyResult<Vec<T>>
where
    T: for<'a> pyo3::FromPyObject<'a, 'py>,
{
    extract_seq_with(obj, field, kind, extract_seq_item)
}

fn extract_seq_item<'py, T>(entry: &Bound<'py, PyAny>, field: &str) -> PyResult<T>
where
    T: for<'a> pyo3::FromPyObject<'a, 'py>,
{
    if entry.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "'{field}' cannot contain boolean values"
        )));
    }
    entry.extract::<T>().map_err(Into::into)
}

fn extract_usize_item(entry: &Bound<'_, PyAny>, field: &str) -> PyResult<usize> {
    let parsed: i64 = extract_seq_item(entry, field)?;
    usize::try_from(parsed).map_err(|_| {
        PyValueError::new_err(format!("'{field}' entries must be non-negative integers"))
    })
}

fn extract_bool_item(entry: &Bound<'_, PyAny>, field: &str) -> PyResult<bool> {
    if !entry.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "'{field}' must contain booleans"
        )));
    }
    entry.extract::<bool>()
}

pub(super) fn extract_usize_vec(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<usize>> {
    extract_seq_with(obj, field, "integer", extract_usize_item)
}

pub(super) fn extract_bool_vec(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<bool>> {
    extract_seq_with(obj, field, "boolean", extract_bool_item)
}

pub(super) fn field_f64_vec(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    extract_f64_vec(&require_item(dict, key)?, key)
}

pub(super) fn field_usize_vec(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<usize>> {
    extract_usize_vec(&require_item(dict, key)?, key)
}

pub(super) fn field_bool_vec(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<bool>> {
    extract_bool_vec(&require_item(dict, key)?, key)
}

pub(super) fn with_f64_slice<R>(
    obj: &Bound<'_, PyAny>,
    field: &str,
    call: impl FnOnce(&[f64]) -> PyResult<R>,
) -> PyResult<R> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<f64>>()
        && let Ok(slice) = array.as_slice()
    {
        return call(slice);
    }
    let vector = extract_f64_vec(obj, field)?;
    call(&vector)
}

pub(super) fn extract_i64_vec(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<i64>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<i64>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    extract_seq(obj, field, "integer")
}

pub(super) fn extract_u32_vec(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<u32>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<u32>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    extract_seq(obj, field, "integer")
}

pub(super) fn extract_f64_vec(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<f64>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<f64>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    extract_seq(obj, field, "float")
}
