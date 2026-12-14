//! PyO3 wrapper exposing `rko_core::decoder::CompiledDecoder` to Python once per compile.
//!
//! Objective:
//! - Receive validated numeric buffers and typed IR v1 operation plans across the Python/Rust
//!   boundary once, returning a frozen `CompiledDecoderProblem` executed without the GIL.
//!
//! Technical approach:
//! - Parse strict typed fields from a single plan dictionary (`schema_version`, `key_slices`,
//!   `operations`, `result_slot`, and `data`), rejecting unsupported ops or domains with
//!   `ValueError`.
//! - Expose `CompiledDecoder::inner()` directly to `rko_py::run` so search runs inside
//!   `py.detach(...)` with zero per-evaluation Python conversion or GIL use.
//!
//! Flow (pseudocode):
//! 1. Validate plan metadata, key slices, operations, and numeric array buffers once in `new`.
//! 2. Compile into `rko_core::decoder::CompiledDecoder` and store in `CompiledDecoderProblem`.
//! 3. Expose `dimension`, `schema_version`, `instance_digest`, `evaluate`, and `decode`.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero `//` comments.
//! - Booleans are rejected explicitly in numeric sequence extraction.
//!
//! Inputs/Outputs:
//! - Input: validated plan dictionary from `rko_solver.declarative`.
//! - Output: frozen `CompiledDecoderProblem` compatible with `rko_py::run`.

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use rko_core::decoder::{
    CompiledDecoder, CostMode, DecodedAssignment, DecoderError, DecoderOp, DecoderPlan,
    InstanceData, KeySlice,
};

/// Frozen native declarative decoder compiled once from typed IR v1 buffers.
#[pyclass(frozen, module = "rko_solver._native")]
pub struct CompiledDecoderProblem {
    inner: CompiledDecoder,
    instance_digest: String,
    schema_version: u32,
}

#[pymethods]
impl CompiledDecoderProblem {
    #[new]
    fn new(plan: &Bound<'_, PyDict>) -> PyResult<Self> {
        let (instance_digest, parsed) = parse_plan(plan)?;
        let schema_version = parsed.schema_version;
        let inner = CompiledDecoder::compile(parsed).map_err(decoder_error)?;
        Ok(Self {
            inner,
            instance_digest,
            schema_version,
        })
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.inner.plan().key_dimension
    }

    #[getter]
    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[getter]
    fn instance_digest(&self) -> &str {
        &self.instance_digest
    }

    fn evaluate(&self, keys: &Bound<'_, PyAny>) -> PyResult<f64> {
        if let Ok(array) = keys.extract::<PyReadonlyArray1<f64>>()
            && let Ok(slice) = array.as_slice()
        {
            return self.inner.evaluate_checked(slice).map_err(decoder_error);
        }
        let vector = extract_f64_vec(keys, "keys")?;
        self.inner.evaluate_checked(&vector).map_err(decoder_error)
    }

    fn decode<'py>(
        &self,
        py: Python<'py>,
        keys: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let outcome = self.decode_keys(keys)?;
        let out = PyDict::new(py);
        write_outcome_vectors(&out, &outcome)?;
        write_outcome_scalars(&out, &outcome)?;
        Ok(out)
    }
}

impl CompiledDecoderProblem {
    /// Return the underlying lock-free compiled decoder implementing `Problem`.
    pub(crate) fn inner(&self) -> &CompiledDecoder {
        &self.inner
    }

    fn decode_keys(&self, keys: &Bound<'_, PyAny>) -> PyResult<DecodedAssignment> {
        if let Ok(array) = keys.extract::<PyReadonlyArray1<f64>>()
            && let Ok(slice) = array.as_slice()
        {
            return self.inner.decode(slice).map_err(decoder_error);
        }
        let vector = extract_f64_vec(keys, "keys")?;
        self.inner.decode(&vector).map_err(decoder_error)
    }
}

fn decoder_error(error: DecoderError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn write_outcome_vectors(out: &Bound<'_, PyDict>, outcome: &DecodedAssignment) -> PyResult<()> {
    out.set_item("order", &outcome.order)?;
    out.set_item("assignments", &outcome.assignments)?;
    out.set_item("remaining_capacity", &outcome.remaining_capacity)
}

fn write_outcome_scalars(out: &Bound<'_, PyDict>, outcome: &DecodedAssignment) -> PyResult<()> {
    out.set_item("unassigned_count", outcome.unassigned_count)?;
    out.set_item("feasible", outcome.feasible)?;
    out.set_item("objective", outcome.objective)?;
    out.set_item("score", outcome.score)
}

fn require_item<'py>(mapping: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    mapping
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required IR field '{key}'")))
}

fn require_usize(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<usize> {
    require_item(mapping, key)?.extract()
}

fn require_u32(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<u32> {
    require_item(mapping, key)?.extract()
}

fn require_string(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    require_item(mapping, key)?.extract()
}

fn require_f64(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    require_item(mapping, key)?.extract()
}

fn require_list<'py>(mapping: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyList>> {
    let item = require_item(mapping, key)?;
    Ok(item.cast::<PyList>()?.clone())
}

fn require_dict<'py>(mapping: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyDict>> {
    let item = require_item(mapping, key)?;
    Ok(item.cast::<PyDict>()?.clone())
}

fn require_i64_field(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<i64>> {
    let item = require_item(mapping, key)?;
    extract_i64_vec(&item, key)
}

fn require_u32_field(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<u32>> {
    let item = require_item(mapping, key)?;
    extract_u32_vec(&item, key)
}

fn require_f64_field(mapping: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let item = require_item(mapping, key)?;
    extract_f64_vec(&item, key)
}

fn parse_plan(plan: &Bound<'_, PyDict>) -> PyResult<(String, DecoderPlan)> {
    let (schema_version, instance_digest, key_dimension, result_slot) = parse_plan_header(plan)?;
    let (key_slices, operations) = parse_plan_graph(plan)?;
    let data = parse_instance_data(&require_dict(plan, "data")?)?;
    Ok((
        instance_digest,
        DecoderPlan {
            schema_version,
            key_dimension,
            key_slices,
            operations,
            result_slot,
            data,
        },
    ))
}

fn parse_plan_header(plan: &Bound<'_, PyDict>) -> PyResult<(u32, String, usize, usize)> {
    let schema_version = require_u32(plan, "schema_version")?;
    let instance_digest = require_string(plan, "instance_digest")?;
    let key_dimension = require_usize(plan, "key_dimension")?;
    let result_slot = require_usize(plan, "result_slot")?;
    Ok((schema_version, instance_digest, key_dimension, result_slot))
}

fn parse_plan_graph(plan: &Bound<'_, PyDict>) -> PyResult<(Vec<KeySlice>, Vec<DecoderOp>)> {
    let key_slices = parse_key_slices(&require_list(plan, "key_slices")?)?;
    let operations = parse_operations(&require_list(plan, "operations")?)?;
    Ok((key_slices, operations))
}

fn parse_key_slices(items: &Bound<'_, PyList>) -> PyResult<Vec<KeySlice>> {
    let mut slices = Vec::with_capacity(items.len());
    for item in items.iter() {
        slices.push(parse_key_slice(&item)?);
    }
    Ok(slices)
}

fn parse_key_slice(item: &Bound<'_, PyAny>) -> PyResult<KeySlice> {
    let entry = item.cast::<PyDict>()?;
    Ok(KeySlice {
        name: require_string(entry, "name")?,
        offset: require_usize(entry, "offset")?,
        length: require_usize(entry, "length")?,
    })
}

fn parse_operations(items: &Bound<'_, PyList>) -> PyResult<Vec<DecoderOp>> {
    let mut ops = Vec::with_capacity(items.len());
    for item in items.iter() {
        ops.push(parse_op_item(&item)?);
    }
    Ok(ops)
}

fn parse_op_item(item: &Bound<'_, PyAny>) -> PyResult<DecoderOp> {
    let entry = item.cast::<PyDict>()?;
    let op_name = require_string(entry, "op")?;
    let output = require_usize(entry, "output")?;
    parse_operation(entry, &op_name, output)
}

fn parse_operation(entry: &Bound<'_, PyDict>, op_name: &str, output: usize) -> PyResult<DecoderOp> {
    match op_name {
        "sort_entities" => parse_sort_op(entry, output),
        "assign_first_feasible" => parse_assign_op(entry, output),
        "reduce_cost" => parse_reduce_op(entry, output),
        other => Err(PyValueError::new_err(format!(
            "unsupported decoder operation {other:?}"
        ))),
    }
}

fn parse_sort_op(entry: &Bound<'_, PyDict>, output: usize) -> PyResult<DecoderOp> {
    Ok(DecoderOp::SortEntities {
        output,
        key_slice: require_usize(entry, "key_slice")?,
    })
}

fn parse_assign_op(entry: &Bound<'_, PyDict>, output: usize) -> PyResult<DecoderOp> {
    Ok(DecoderOp::AssignFirstFeasible {
        output,
        order: require_usize(entry, "order")?,
    })
}

fn parse_reduce_op(entry: &Bound<'_, PyDict>, output: usize) -> PyResult<DecoderOp> {
    let mode_name = require_string(entry, "cost_mode")?;
    let cost_mode = parse_cost_mode(&mode_name)?;
    Ok(DecoderOp::ReduceCost {
        output,
        assignments: require_usize(entry, "assignments")?,
        cost_mode,
    })
}

fn parse_cost_mode(name: &str) -> PyResult<CostMode> {
    match name {
        "per_assignment" => Ok(CostMode::PerAssignment),
        "fixed_activation" => Ok(CostMode::FixedActivation),
        other => Err(PyValueError::new_err(format!(
            "unsupported decoder cost_mode {other:?}"
        ))),
    }
}

struct InstanceCounts {
    entity_count: usize,
    resource_count: usize,
    demands: Vec<i64>,
    capacities: Vec<i64>,
}

struct InstanceCsrCosts {
    offsets: Vec<u32>,
    targets: Vec<u32>,
    resource_costs: Vec<f64>,
    penalty: f64,
}

fn parse_instance_data(data: &Bound<'_, PyDict>) -> PyResult<InstanceData> {
    let counts = parse_instance_counts_and_demands(data)?;
    let csr_costs = parse_instance_csr_and_costs(data)?;
    Ok(InstanceData {
        entity_count: counts.entity_count,
        resource_count: counts.resource_count,
        demands: counts.demands,
        capacities: counts.capacities,
        eligibility_offsets: csr_costs.offsets,
        eligibility_targets: csr_costs.targets,
        resource_costs: csr_costs.resource_costs,
        infeasibility_penalty: csr_costs.penalty,
    })
}

fn parse_instance_counts_and_demands(data: &Bound<'_, PyDict>) -> PyResult<InstanceCounts> {
    Ok(InstanceCounts {
        entity_count: require_usize(data, "entity_count")?,
        resource_count: require_usize(data, "resource_count")?,
        demands: require_i64_field(data, "demands")?,
        capacities: require_i64_field(data, "capacities")?,
    })
}

fn parse_instance_csr_and_costs(data: &Bound<'_, PyDict>) -> PyResult<InstanceCsrCosts> {
    Ok(InstanceCsrCosts {
        offsets: require_u32_field(data, "eligibility_offsets")?,
        targets: require_u32_field(data, "eligibility_targets")?,
        resource_costs: require_f64_field(data, "resource_costs")?,
        penalty: require_f64(data, "infeasibility_penalty")?,
    })
}

fn extract_i64_vec(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<i64>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<i64>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyValueError::new_err(format!("'{field}' must be a 1-D integer sequence")))?;
    let mut values = Vec::new();
    for item in iter {
        let entry = item?;
        if entry.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "'{field}' cannot contain boolean values"
            )));
        }
        values.push(entry.extract::<i64>()?);
    }
    Ok(values)
}

fn extract_u32_vec(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<u32>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<u32>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyValueError::new_err(format!("'{field}' must be a 1-D integer sequence")))?;
    let mut values = Vec::new();
    for item in iter {
        let entry = item?;
        if entry.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "'{field}' cannot contain boolean values"
            )));
        }
        values.push(entry.extract::<u32>()?);
    }
    Ok(values)
}

fn extract_f64_vec(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<f64>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<f64>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyValueError::new_err(format!("'{field}' must be a 1-D float sequence")))?;
    let mut values = Vec::new();
    for item in iter {
        let entry = item?;
        if entry.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "'{field}' cannot contain boolean values"
            )));
        }
        values.push(entry.extract::<f64>()?);
    }
    Ok(values)
}
