//! PyO3 wrapper exposing `rko_core::math_model::CompiledMathModel` to Python.
//!
//! Objective:
//! - Transfer validated bounded linear and mixed-integer model buffers into Rust once
//!   and expose a frozen `CompiledMathModelProblem` for native search without Python callbacks.
//!
//! Technical approach:
//! - Parse and validate all numeric arrays from a Python dictionary once in `new`.
//! - Expose `inner()` directly to `rko_py::run` so portfolio search executes natively
//!   through `rko_core::problem::Problem`.
//! - Support zero-copy `PyReadonlyArray1<f64>` in `evaluate` and full witness dicts in
//!   `decode` and `evaluate_assignment`.
//!
//! Flow (pseudocode):
//! 1. Extract validated variable bounds, objective arrays, CSR rows, and scoring mode.
//! 2. Freeze `CompiledMathModel` inside `CompiledMathModelProblem`.
//! 3. Execute native search via `Problem` or return detailed witnesses on demand.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero `//` comments.
//! - Booleans are rejected in numeric vectors; malformed plans fail with `ValueError`.
//!
//! Inputs/Outputs:
//! - Input: compiled model plan dictionary from `rko_solver.modeling`.
//! - Output: frozen `CompiledMathModelProblem` compatible with `rko_py::run`.

use crate::decoder_parse::{
    field_bool_vec, field_f64_vec, field_usize_vec, require_bool, require_f64, require_string,
    require_u32, require_usize, with_f64_slice,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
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
        let schema_version = require_u32(plan, "schema_version")?;
        let model_digest = require_string(plan, "model_digest")?;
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
        with_f64_slice(keys, "keys", |slice| {
            self.inner.evaluate_checked(slice).map_err(math_error)
        })
    }

    fn decode<'py>(
        &self,
        py: Python<'py>,
        keys: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let eval = with_f64_slice(keys, "keys", |slice| {
            self.inner.decode(slice).map_err(math_error)
        })?;
        evaluation_to_dict(py, &eval)
    }

    fn evaluate_assignment<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let eval = with_f64_slice(values, "values", |slice| {
            self.inner.evaluate_assignment(slice).map_err(math_error)
        })?;
        evaluation_to_dict(py, &eval)
    }
}

impl CompiledMathModelProblem {
    /// Return the underlying compiled mathematical model implementing `Problem`.
    pub(crate) fn inner(&self) -> &CompiledMathModel {
        &self.inner
    }
}

fn math_error(error: MathModelError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

struct VarLayout {
    n_vars: usize,
    free_indices: Vec<usize>,
    base_values: Vec<f64>,
}

struct VarBounds {
    lower: Vec<f64>,
    upper: Vec<f64>,
    is_integer: Vec<bool>,
}

struct LinearObjective {
    maximize: bool,
    obj_coeffs: Vec<f64>,
    obj_constant: f64,
    obj_lower: f64,
    obj_upper: f64,
}

struct QuadObjective {
    quad_i: Vec<usize>,
    quad_j: Vec<usize>,
    quad_coeffs: Vec<f64>,
}

struct RowStructure {
    row_offsets: Vec<usize>,
    row_cols: Vec<usize>,
    row_coeffs: Vec<f64>,
    row_constants: Vec<f64>,
}

struct RowBounds {
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    row_lower_tol: Vec<f64>,
    row_upper_tol: Vec<f64>,
    row_scales: Vec<f64>,
}

fn parse_var_layout(plan: &Bound<'_, PyDict>) -> PyResult<VarLayout> {
    Ok(VarLayout {
        n_vars: require_usize(plan, "n_vars")?,
        free_indices: field_usize_vec(plan, "free_indices")?,
        base_values: field_f64_vec(plan, "base_values")?,
    })
}

fn parse_var_bounds(plan: &Bound<'_, PyDict>) -> PyResult<VarBounds> {
    Ok(VarBounds {
        lower: field_f64_vec(plan, "lower")?,
        upper: field_f64_vec(plan, "upper")?,
        is_integer: field_bool_vec(plan, "is_integer")?,
    })
}

fn parse_linear_objective(plan: &Bound<'_, PyDict>) -> PyResult<LinearObjective> {
    Ok(LinearObjective {
        maximize: require_bool(plan, "maximize")?,
        obj_coeffs: field_f64_vec(plan, "obj_coeffs")?,
        obj_constant: require_f64(plan, "obj_constant")?,
        obj_lower: require_f64(plan, "obj_lower")?,
        obj_upper: require_f64(plan, "obj_upper")?,
    })
}

fn parse_quad_objective(plan: &Bound<'_, PyDict>) -> PyResult<QuadObjective> {
    Ok(QuadObjective {
        quad_i: field_usize_vec(plan, "quad_i")?,
        quad_j: field_usize_vec(plan, "quad_j")?,
        quad_coeffs: field_f64_vec(plan, "quad_coeffs")?,
    })
}

fn parse_row_structure(plan: &Bound<'_, PyDict>) -> PyResult<RowStructure> {
    Ok(RowStructure {
        row_offsets: field_usize_vec(plan, "row_offsets")?,
        row_cols: field_usize_vec(plan, "row_cols")?,
        row_coeffs: field_f64_vec(plan, "row_coeffs")?,
        row_constants: field_f64_vec(plan, "row_constants")?,
    })
}

fn parse_row_bounds(plan: &Bound<'_, PyDict>) -> PyResult<RowBounds> {
    Ok(RowBounds {
        row_lower: field_f64_vec(plan, "row_lower")?,
        row_upper: field_f64_vec(plan, "row_upper")?,
        row_lower_tol: field_f64_vec(plan, "row_lower_tol")?,
        row_upper_tol: field_f64_vec(plan, "row_upper_tol")?,
        row_scales: field_f64_vec(plan, "row_scales")?,
    })
}

fn parse_scoring(plan: &Bound<'_, PyDict>) -> PyResult<MathScoring> {
    let scoring_mode = require_string(plan, "scoring")?;
    match scoring_mode.as_str() {
        "feasibility_first" => Ok(MathScoring::FeasibilityFirst),
        "weighted_penalty" => Ok(MathScoring::WeightedPenalty(require_f64(
            plan,
            "penalty_weight",
        )?)),
        other => Err(PyValueError::new_err(format!(
            "unsupported scoring mode: '{other}'"
        ))),
    }
}

fn parse_var_group(plan: &Bound<'_, PyDict>) -> PyResult<(VarLayout, VarBounds)> {
    Ok((parse_var_layout(plan)?, parse_var_bounds(plan)?))
}

fn parse_objective_group(plan: &Bound<'_, PyDict>) -> PyResult<(LinearObjective, QuadObjective)> {
    Ok((parse_linear_objective(plan)?, parse_quad_objective(plan)?))
}

fn parse_row_group(plan: &Bound<'_, PyDict>) -> PyResult<(RowStructure, RowBounds)> {
    Ok((parse_row_structure(plan)?, parse_row_bounds(plan)?))
}

fn parse_math_plan(plan: &Bound<'_, PyDict>) -> PyResult<MathModelPlan> {
    let (vars, bounds) = parse_var_group(plan)?;
    let (linear, quad) = parse_objective_group(plan)?;
    let (rows, row_bounds) = parse_row_group(plan)?;
    let scoring = parse_scoring(plan)?;
    Ok(MathModelPlan {
        n_vars: vars.n_vars,
        free_indices: vars.free_indices,
        base_values: vars.base_values,
        lower: bounds.lower,
        upper: bounds.upper,
        is_integer: bounds.is_integer,
        maximize: linear.maximize,
        obj_coeffs: linear.obj_coeffs,
        obj_constant: linear.obj_constant,
        quad_i: quad.quad_i,
        quad_j: quad.quad_j,
        quad_coeffs: quad.quad_coeffs,
        obj_lower: linear.obj_lower,
        obj_upper: linear.obj_upper,
        row_offsets: rows.row_offsets,
        row_cols: rows.row_cols,
        row_coeffs: rows.row_coeffs,
        row_constants: rows.row_constants,
        row_lower: row_bounds.row_lower,
        row_upper: row_bounds.row_upper,
        row_lower_tol: row_bounds.row_lower_tol,
        row_upper_tol: row_bounds.row_upper_tol,
        row_scales: row_bounds.row_scales,
        scoring,
    })
}

fn evaluation_to_dict<'py>(
    py: Python<'py>,
    eval: &MathModelEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("values", &eval.values)?;
    out.set_item("feasible", eval.feasible)?;
    for (key, value) in [
        ("objective", eval.objective),
        ("score", eval.score),
        ("max_violation", eval.max_violation),
        ("total_violation", eval.total_violation),
    ] {
        out.set_item(key, value)?;
    }
    Ok(out)
}
