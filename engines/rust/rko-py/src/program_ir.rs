//! PyO3 wrapper exposing `rko_core::program_ir::CompiledDecoderProgram` to Python.
//!
//! Objective:
//! - Parse a validated programmable decoder IR dictionary once into Rust and expose
//!   a frozen `CompiledDecoderProgramProblem` that executes lock-free during search.
//!
//! Technical approach:
//! - Recursively parse typed `ExprF64`, `ExprI64`, `ExprBool`, `PureFunction`, `NativeOp`,
//!   and `Stmt` trees from plain Python dicts/lists once in `new`.
//! - Delegate static validation and compilation to `CompiledDecoderProgram::compile`.
//! - Expose `inner()` to `rko_py::dispatch_problem` for native multi-worker execution.
//!
//! Flow (pseudocode):
//! 1. Extract metadata, numeric tables, scratch dimensions, pure functions, and body.
//! 2. Compile and freeze `CompiledDecoderProgram` inside `CompiledDecoderProgramProblem`.
//! 3. Execute `evaluate`, `decode`, or full native portfolio search without Python callbacks.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero `//` comments.
//! - Booleans are rejected where numeric arrays are expected; malformed IR fails with `ValueError`.
//!
//! Inputs/Outputs:
//! - Input: serialized `DecoderProgramIR` dictionary from `rko_solver.modeling.program_ir`.
//! - Output: frozen `CompiledDecoderProgramProblem` compatible with `rko_py::run`.

use crate::decoder_parse::extract_f64_vec;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rko_core::problem::Problem;
use rko_core::program_ir::{CompiledDecoderProgram, DecodedProgramOutcome, ProgramError};

mod parse;
use parse::{get_required, parse_program_plan};

/// Frozen native programmable decoder compiled once from a typed IR dictionary.
#[pyclass(frozen, module = "rko_solver._native")]
pub struct CompiledDecoderProgramProblem {
    inner: CompiledDecoderProgram,
    program_digest: String,
    schema_version: u32,
}

#[pymethods]
impl CompiledDecoderProgramProblem {
    #[new]
    fn new(plan: &Bound<'_, PyDict>) -> PyResult<Self> {
        let schema_version: u32 = get_required(plan, "schema_version")?.extract()?;
        let program_digest: String = get_required(plan, "program_digest")?.extract()?;
        let parsed = parse_program_plan(plan, schema_version)?;
        let inner = CompiledDecoderProgram::compile(parsed).map_err(program_error)?;
        Ok(Self {
            inner,
            program_digest,
            schema_version,
        })
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    #[getter]
    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[getter]
    fn program_digest(&self) -> &str {
        &self.program_digest
    }

    fn evaluate(&self, keys: &Bound<'_, PyAny>) -> PyResult<f64> {
        if let Ok(array) = keys.extract::<PyReadonlyArray1<f64>>()
            && let Ok(slice) = array.as_slice()
        {
            return self.inner.evaluate_checked(slice).map_err(program_error);
        }
        let vector = extract_f64_vec(keys, "keys")?;
        self.inner.evaluate_checked(&vector).map_err(program_error)
    }

    fn decode<'py>(
        &self,
        py: Python<'py>,
        keys: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = if let Ok(array) = keys.extract::<PyReadonlyArray1<f64>>()
            && let Ok(slice) = array.as_slice()
        {
            self.inner.decode(slice).map_err(program_error)?
        } else {
            let vector = extract_f64_vec(keys, "keys")?;
            self.inner.decode(&vector).map_err(program_error)?
        };
        outcome_to_dict(py, &out)
    }
}

impl CompiledDecoderProgramProblem {
    /// Return the underlying lock-free compiled decoder program implementing `Problem`.
    pub(crate) fn inner(&self) -> &CompiledDecoderProgram {
        &self.inner
    }
}

fn program_error(error: ProgramError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn outcome_to_dict<'py>(
    py: Python<'py>,
    out: &DecodedProgramOutcome,
) -> PyResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    entry.set_item("objective", out.objective)?;
    entry.set_item("score", out.score)?;
    entry.set_item("feasible", out.feasible)?;
    entry.set_item("max_violation", out.max_violation)?;
    entry.set_item("total_violation", out.total_violation)?;
    entry.set_item("fuel_used", out.fuel_used)?;
    entry.set_item("output_i64", out.output_i64.clone())?;
    entry.set_item("output_f64", out.output_f64.clone())?;
    Ok(entry)
}
