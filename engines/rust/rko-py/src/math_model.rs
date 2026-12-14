//! PyO3 wrapper exposing `rko_core::math_model::CompiledMathModel` to Python.
//!
//! Objective:
//! - Transfer validated bounded linear and mixed-integer model buffers into Rust once
//!   and expose a frozen `CompiledMathModelProblem` executed without the GIL during search.
//!
//! Technical approach:
//! - Parse and validate all numeric arrays from a Python dictionary once in `new`.
//! - Expose `inner()` directly to `rko_py::run` so portfolio search executes lock-free
//!   through `rko_core::problem::Problem`.
//! - Support zero-copy `PyReadonlyArray1<f64>` in `evaluate` and full witness dicts in
//!   `decode` and `evaluate_assignment`.
//!
//! Flow (pseudocode):
//! 1. Extract validated variable bounds, objective arrays, CSR rows, and scoring mode.
//! 2. Freeze `CompiledMathModel` inside `CompiledMathModelProblem`.
//! 3. Execute lock-free search via `Problem` or return detailed witnesses on demand.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero `//` comments.
//! - Booleans are rejected in numeric vectors; malformed plans fail with `ValueError`.
//!
//! Inputs/Outputs:
//! - Input: compiled model plan dictionary from `rko_solver.modeling`.
//! - Output: frozen `CompiledMathModelProblem` compatible with `rko_py::run`.

use crate::decoder_parse::extract_f64_vec;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use rko_core::math_model::{
    CompiledMathModel, MathModelError, MathModelEvaluation, MathModelPlan, MathScoring,
};
use rko_core::problem::Problem;

/// Frozen native mathematical model problem compiled once from validated model buffers.
#[pyclass(frozen, module = "rko_solver._native")]
pub struct CompiledMathModelProblem {
    inner: CompiledMathModel,
    model_digest: String,
    schema_version: u32,
}

#[pymethods]
impl CompiledMathModelProblem {
    #[new]
    fn new(plan: &Bound<'_, PyDict>) -> PyResult<Self> {
        let schema_version: u32 = get_required(plan, "schema_version")?.extract()?;
        let model_digest: String = get_required(plan, "model_digest")?.extract()?;
        let parsed = parse_math_plan(plan)?;
        let inner = CompiledMathModel::new(parsed).map_err(math_error)?;
        Ok(Self {
            inner,
            model_digest,
            schema_version,
        })
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    #[getter]
    fn n_vars(&self) -> usize {
        self.inner.n_vars()
    }

    #[getter]
    fn n_rows(&self) -> usize {
        self.inner.n_rows()
    }

    #[getter]
    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[getter]
    fn model_digest(&self) -> &str {
        &self.model_digest
    }

    fn evaluate(&self, keys: &Bound<'_, PyAny>) -> PyResult<f64> {
        if let Ok(array) = keys.extract::<PyReadonlyArray1<f64>>()
            && let Ok(slice) = array.as_slice()
        {
            return self.inner.evaluate_checked(slice).map_err(math_error);
        }
        let vector = extract_f64_vec(keys, "keys")?;
        self.inner.evaluate_checked(&vector).map_err(math_error)
    }

    fn decode<'py>(
        &self,
        py: Python<'py>,
        keys: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let eval = if let Ok(array) = keys.extract::<PyReadonlyArray1<f64>>()
            && let Ok(slice) = array.as_slice()
        {
            self.inner.decode(slice).map_err(math_error)?
        } else {
            let vector = extract_f64_vec(keys, "keys")?;
            self.inner.decode(&vector).map_err(math_error)?
        };
        evaluation_to_dict(py, &eval)
    }

    fn evaluate_assignment<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let eval = if let Ok(array) = values.extract::<PyReadonlyArray1<f64>>()
            && let Ok(slice) = array.as_slice()
        {
            self.inner.evaluate_assignment(slice).map_err(math_error)?
        } else {
            let vector = extract_f64_vec(values, "values")?;
            self.inner
                .evaluate_assignment(&vector)
                .map_err(math_error)?
        };
        evaluation_to_dict(py, &eval)
    }
}

impl CompiledMathModelProblem {
    /// Return the underlying lock-free compiled mathematical model implementing `Problem`.
    pub(crate) fn inner(&self) -> &CompiledMathModel {
        &self.inner
    }
}

fn math_error(error: MathModelError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn get_required<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))
}

fn extract_usize_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let value = item?;
        if value.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "'{name}' must contain non-negative integers, not bool"
            )));
        }
        let parsed: i64 = value.extract()?;
        let converted = usize::try_from(parsed).map_err(|_| {
            PyValueError::new_err(format!("'{name}' entries must be non-negative integers"))
        })?;
        out.push(converted);
    }
    Ok(out)
}

fn extract_bool_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<bool>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let value = item?;
        if !value.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "'{name}' must contain booleans"
            )));
        }
        out.push(value.extract::<bool>()?);
    }
    Ok(out)
}

fn extract_f64_allow_inf_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let value = item?;
        if value.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "'{name}' must contain real numbers, not bool"
            )));
        }
        out.push(value.extract::<f64>()?);
    }
    Ok(out)
}

fn parse_math_plan(plan: &Bound<'_, PyDict>) -> PyResult<MathModelPlan> {
    let n_vars: usize = get_required(plan, "n_vars")?.extract()?;
    let free_indices = extract_usize_vec(&get_required(plan, "free_indices")?, "free_indices")?;
    let base_values = extract_f64_vec(&get_required(plan, "base_values")?, "base_values")?;
    let lower = extract_f64_vec(&get_required(plan, "lower")?, "lower")?;
    let upper = extract_f64_vec(&get_required(plan, "upper")?, "upper")?;
    let is_integer = extract_bool_vec(&get_required(plan, "is_integer")?, "is_integer")?;
    let maximize: bool = get_required(plan, "maximize")?.extract()?;
    let obj_coeffs = extract_f64_vec(&get_required(plan, "obj_coeffs")?, "obj_coeffs")?;
    let obj_constant: f64 = get_required(plan, "obj_constant")?.extract()?;
    let quad_i = extract_usize_vec(&get_required(plan, "quad_i")?, "quad_i")?;
    let quad_j = extract_usize_vec(&get_required(plan, "quad_j")?, "quad_j")?;
    let quad_coeffs = extract_f64_vec(&get_required(plan, "quad_coeffs")?, "quad_coeffs")?;
    let obj_lower: f64 = get_required(plan, "obj_lower")?.extract()?;
    let obj_upper: f64 = get_required(plan, "obj_upper")?.extract()?;
    let row_offsets = extract_usize_vec(&get_required(plan, "row_offsets")?, "row_offsets")?;
    let row_cols = extract_usize_vec(&get_required(plan, "row_cols")?, "row_cols")?;
    let row_coeffs = extract_f64_vec(&get_required(plan, "row_coeffs")?, "row_coeffs")?;
    let row_constants = extract_f64_vec(&get_required(plan, "row_constants")?, "row_constants")?;
    let row_lower = extract_f64_allow_inf_vec(&get_required(plan, "row_lower")?, "row_lower")?;
    let row_upper = extract_f64_allow_inf_vec(&get_required(plan, "row_upper")?, "row_upper")?;
    let row_lower_tol = extract_f64_vec(&get_required(plan, "row_lower_tol")?, "row_lower_tol")?;
    let row_upper_tol = extract_f64_vec(&get_required(plan, "row_upper_tol")?, "row_upper_tol")?;
    let row_scales = extract_f64_vec(&get_required(plan, "row_scales")?, "row_scales")?;
    let scoring_mode: String = get_required(plan, "scoring")?.extract()?;
    let scoring = match scoring_mode.as_str() {
        "feasibility_first" => MathScoring::FeasibilityFirst,
        "weighted_penalty" => {
            let weight: f64 = get_required(plan, "penalty_weight")?.extract()?;
            MathScoring::WeightedPenalty(weight)
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported scoring mode: '{other}'"
            )));
        }
    };
    Ok(MathModelPlan {
        n_vars,
        free_indices,
        base_values,
        lower,
        upper,
        is_integer,
        maximize,
        obj_coeffs,
        obj_constant,
        quad_i,
        quad_j,
        quad_coeffs,
        obj_lower,
        obj_upper,
        row_offsets,
        row_cols,
        row_coeffs,
        row_constants,
        row_lower,
        row_upper,
        row_lower_tol,
        row_upper_tol,
        row_scales,
        scoring,
    })
}

fn evaluation_to_dict<'py>(
    py: Python<'py>,
    eval: &MathModelEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("values", &eval.values)?;
    out.set_item("objective", eval.objective)?;
    out.set_item("score", eval.score)?;
    out.set_item("feasible", eval.feasible)?;
    out.set_item("max_violation", eval.max_violation)?;
    out.set_item("total_violation", eval.total_violation)?;
    Ok(out)
}
