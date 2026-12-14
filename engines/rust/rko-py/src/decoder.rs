//! PyO3 wrapper exposing `rko_core::decoder::CompiledDecoder` to Python once per compile.
//!
//! Objective:
//! - Receive validated numeric buffers and typed IR v1/v2 operation plans across the
//!   Python/Rust boundary once, returning a frozen `CompiledDecoderProblem` executed without
//!   the GIL.
//!
//! Technical approach:
//! - Delegate strict dictionary parsing to `decoder_parse::parse_plan`, compile once via
//!   `CompiledDecoder::compile`, and serialize separated Slice 1/2 outcome witnesses on `decode`.
//! - Expose `CompiledDecoder::inner()` directly to `rko_py::run` so search runs inside
//!   `py.detach(...)` with zero per-evaluation Python conversion or GIL use.
//!
//! Flow (pseudocode):
//! 1. Parse and validate IR plan and instance tables once in `CompiledDecoderProblem::new`.
//! 2. Execute lock-free evaluation through `inner()` during search.
//! 3. Expose `dimension`, `schema_version`, `instance_digest`, `evaluate`, and `decode`.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero `//` comments.
//! - Booleans are rejected explicitly in scalar and sequence extraction.
//!
//! Inputs/Outputs:
//! - Input: Validated plan dictionary from `rko_solver.declarative`.
//! - Output: Frozen `CompiledDecoderProblem` compatible with `rko_py::run`.

use crate::decoder_parse::{extract_f64_vec, parse_plan};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rko_core::decoder::{CompiledDecoder, DecodedAssignment, DecoderError};

/// Frozen native declarative decoder compiled once from typed IR v1/v2 buffers.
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
    out.set_item("remaining_capacity", &outcome.remaining_capacity)?;
    out.set_item("group_assignments", &outcome.group_assignments)?;
    out.set_item("group_resources", &outcome.group_resources)?;
    out.set_item("split_assignments", &outcome.split_assignments)
}

fn write_outcome_scalars(out: &Bound<'_, PyDict>, outcome: &DecodedAssignment) -> PyResult<()> {
    write_outcome_floats(out, outcome)?;
    out.set_item("feasible", outcome.feasible)?;
    out.set_item("unassigned_count", outcome.unassigned_count)?;
    out.set_item("capacity_violation", outcome.capacity_violation)?;
    out.set_item("active_group_count", outcome.active_group_count)?;
    out.set_item("active_split_count", outcome.active_split_count)
}

fn write_outcome_floats(out: &Bound<'_, PyDict>, outcome: &DecodedAssignment) -> PyResult<()> {
    for (key, value) in [
        ("per_assignment_cost", outcome.per_assignment_cost),
        ("activation_cost", outcome.activation_cost),
        ("objective", outcome.objective),
        ("score", outcome.score),
    ] {
        out.set_item(key, value)?;
    }
    Ok(())
}
