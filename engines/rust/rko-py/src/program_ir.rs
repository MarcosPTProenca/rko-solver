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
//! - Expose `inner()` to `rko_py::dispatch_problem` for GIL-free multi-worker execution.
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
use pyo3::types::{PyBool, PyDict, PyList};
use rko_core::problem::Problem;
use rko_core::program_ir::{
    BinOpF64, BinOpI64, CmpOp, CompiledDecoderProgram, DecodedProgramOutcome, ExprBool, ExprF64,
    ExprI64, LogicOp, NativeOp, ProgramError, ProgramPlan, PureBody, PureFunction, Stmt,
};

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

fn get_required<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))
}

fn as_dict<'py>(obj: &Bound<'py, PyAny>, ctx: &str) -> PyResult<Bound<'py, PyDict>> {
    obj.cast::<PyDict>()
        .cloned()
        .map_err(|_| PyValueError::new_err(format!("'{ctx}' must be a dict")))
}

fn as_list<'py>(obj: &Bound<'py, PyAny>, ctx: &str) -> PyResult<Bound<'py, PyList>> {
    obj.cast::<PyList>()
        .cloned()
        .map_err(|_| PyValueError::new_err(format!("'{ctx}' must be a list")))
}

fn extract_i64_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i64>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let value = item?;
        if value.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "'{name}' must contain integers, not bool"
            )));
        }
        out.push(value.extract::<i64>()?);
    }
    Ok(out)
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

fn extract_optional_usize(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<usize>> {
    let val = get_required(dict, key)?;
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "'{key}' must be a non-negative integer or None"
        )));
    }
    let parsed: i64 = val.extract()?;
    let converted = usize::try_from(parsed).map_err(|_| {
        PyValueError::new_err(format!("'{key}' must be a non-negative integer or None"))
    })?;
    Ok(Some(converted))
}

fn parse_program_plan(plan: &Bound<'_, PyDict>, schema_version: u32) -> PyResult<ProgramPlan> {
    let key_dimension: usize = get_required(plan, "key_dimension")?.extract()?;
    let max_fuel: u64 = get_required(plan, "max_fuel")?.extract()?;
    let infeasibility_penalty: f64 = get_required(plan, "infeasibility_penalty")?.extract()?;

    let mut data_f64 = Vec::new();
    for item in as_list(&get_required(plan, "data_f64")?, "data_f64")?.iter() {
        data_f64.push(extract_f64_vec(&item, "data_f64[]")?);
    }
    let mut data_i64 = Vec::new();
    for item in as_list(&get_required(plan, "data_i64")?, "data_i64")?.iter() {
        data_i64.push(extract_i64_vec(&item, "data_i64[]")?);
    }

    let n_vars_f64: usize = get_required(plan, "n_vars_f64")?.extract()?;
    let n_vars_i64: usize = get_required(plan, "n_vars_i64")?.extract()?;
    let n_vars_bool: usize = get_required(plan, "n_vars_bool")?.extract()?;
    let scratch_f64_lens =
        extract_usize_vec(&get_required(plan, "scratch_f64_lens")?, "scratch_f64_lens")?;
    let scratch_i64_lens =
        extract_usize_vec(&get_required(plan, "scratch_i64_lens")?, "scratch_i64_lens")?;
    let output_i64_array = extract_optional_usize(plan, "output_i64_array")?;
    let output_f64_array = extract_optional_usize(plan, "output_f64_array")?;

    let mut functions = Vec::new();
    for item in as_list(&get_required(plan, "functions")?, "functions")?.iter() {
        functions.push(parse_pure_function(&as_dict(&item, "function")?)?);
    }
    let body = parse_stmt_list(&get_required(plan, "body")?, "body")?;

    Ok(ProgramPlan {
        schema_version,
        key_dimension,
        max_fuel,
        infeasibility_penalty,
        data_f64,
        data_i64,
        n_vars_f64,
        n_vars_i64,
        n_vars_bool,
        scratch_f64_lens,
        scratch_i64_lens,
        output_i64_array,
        output_f64_array,
        functions,
        body,
    })
}

fn parse_pure_function(dict: &Bound<'_, PyDict>) -> PyResult<PureFunction> {
    let name: String = get_required(dict, "name")?.extract()?;
    let n_f64_params: usize = get_required(dict, "n_f64_params")?.extract()?;
    let n_i64_params: usize = get_required(dict, "n_i64_params")?.extract()?;
    let return_type: String = get_required(dict, "return_type")?.extract()?;
    let body_dict = as_dict(&get_required(dict, "body")?, "function.body")?;
    let body = match return_type.as_str() {
        "f64" => PureBody::F64(parse_expr_f64(&body_dict)?),
        "i64" => PureBody::I64(parse_expr_i64(&body_dict)?),
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported pure function return_type '{other}'"
            )));
        }
    };
    Ok(PureFunction {
        name,
        n_f64_params,
        n_i64_params,
        body,
    })
}

fn parse_binop_f64(op: &str) -> PyResult<BinOpF64> {
    match op {
        "add" => Ok(BinOpF64::Add),
        "sub" => Ok(BinOpF64::Sub),
        "mul" => Ok(BinOpF64::Mul),
        "div" => Ok(BinOpF64::Div),
        "min" => Ok(BinOpF64::Min),
        "max" => Ok(BinOpF64::Max),
        other => Err(PyValueError::new_err(format!(
            "unsupported f64 op '{other}'"
        ))),
    }
}

fn parse_binop_i64(op: &str) -> PyResult<BinOpI64> {
    match op {
        "add" => Ok(BinOpI64::Add),
        "sub" => Ok(BinOpI64::Sub),
        "mul" => Ok(BinOpI64::Mul),
        "div" => Ok(BinOpI64::Div),
        "mod" => Ok(BinOpI64::Mod),
        "min" => Ok(BinOpI64::Min),
        "max" => Ok(BinOpI64::Max),
        other => Err(PyValueError::new_err(format!(
            "unsupported i64 op '{other}'"
        ))),
    }
}

fn parse_cmp_op(op: &str) -> PyResult<CmpOp> {
    match op {
        "eq" => Ok(CmpOp::Eq),
        "ne" => Ok(CmpOp::Ne),
        "lt" => Ok(CmpOp::Lt),
        "le" => Ok(CmpOp::Le),
        "gt" => Ok(CmpOp::Gt),
        "ge" => Ok(CmpOp::Ge),
        other => Err(PyValueError::new_err(format!(
            "unsupported cmp op '{other}'"
        ))),
    }
}

fn parse_logic_op(op: &str) -> PyResult<LogicOp> {
    match op {
        "and" => Ok(LogicOp::And),
        "or" => Ok(LogicOp::Or),
        other => Err(PyValueError::new_err(format!(
            "unsupported logic op '{other}'"
        ))),
    }
}

fn parse_expr_f64_list(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<ExprF64>> {
    let mut out = Vec::new();
    for item in as_list(obj, ctx)?.iter() {
        out.push(parse_expr_f64(&as_dict(&item, ctx)?)?);
    }
    Ok(out)
}

fn parse_expr_i64_list(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<ExprI64>> {
    let mut out = Vec::new();
    for item in as_list(obj, ctx)?.iter() {
        out.push(parse_expr_i64(&as_dict(&item, ctx)?)?);
    }
    Ok(out)
}

fn parse_expr_f64(dict: &Bound<'_, PyDict>) -> PyResult<ExprF64> {
    let kind: String = get_required(dict, "kind")?.extract()?;
    match kind.as_str() {
        "const" => Ok(ExprF64::Const(get_required(dict, "value")?.extract()?)),
        "var" => Ok(ExprF64::Var(get_required(dict, "slot")?.extract()?)),
        "param" => Ok(ExprF64::Param(get_required(dict, "slot")?.extract()?)),
        "key_at" => Ok(ExprF64::KeyAt(Box::new(parse_expr_i64(&as_dict(
            &get_required(dict, "index")?,
            "key_at.index",
        )?)?))),
        "data_at" => Ok(ExprF64::DataAt {
            array: get_required(dict, "array")?.extract()?,
            index: Box::new(parse_expr_i64(&as_dict(
                &get_required(dict, "index")?,
                "data_at.index",
            )?)?),
        }),
        "scratch_at" => Ok(ExprF64::ScratchAt {
            array: get_required(dict, "array")?.extract()?,
            index: Box::new(parse_expr_i64(&as_dict(
                &get_required(dict, "index")?,
                "scratch_at.index",
            )?)?),
        }),
        "neg" => Ok(ExprF64::Neg(Box::new(parse_expr_f64(&as_dict(
            &get_required(dict, "arg")?,
            "neg.arg",
        )?)?))),
        "abs" => Ok(ExprF64::Abs(Box::new(parse_expr_f64(&as_dict(
            &get_required(dict, "arg")?,
            "abs.arg",
        )?)?))),
        "from_i64" => Ok(ExprF64::FromI64(Box::new(parse_expr_i64(&as_dict(
            &get_required(dict, "arg")?,
            "from_i64.arg",
        )?)?))),
        "binary" => {
            let op_name: String = get_required(dict, "op")?.extract()?;
            Ok(ExprF64::Binary {
                op: parse_binop_f64(&op_name)?,
                lhs: Box::new(parse_expr_f64(&as_dict(
                    &get_required(dict, "lhs")?,
                    "binary.lhs",
                )?)?),
                rhs: Box::new(parse_expr_f64(&as_dict(
                    &get_required(dict, "rhs")?,
                    "binary.rhs",
                )?)?),
            })
        }
        "select" => Ok(ExprF64::Select {
            cond: Box::new(parse_expr_bool(&as_dict(
                &get_required(dict, "cond")?,
                "select.cond",
            )?)?),
            then_val: Box::new(parse_expr_f64(&as_dict(
                &get_required(dict, "then_val")?,
                "select.then_val",
            )?)?),
            else_val: Box::new(parse_expr_f64(&as_dict(
                &get_required(dict, "else_val")?,
                "select.else_val",
            )?)?),
        }),
        "call_pure" => Ok(ExprF64::CallPure {
            func_id: get_required(dict, "func_id")?.extract()?,
            f64_args: parse_expr_f64_list(&get_required(dict, "f64_args")?, "call_pure.f64_args")?,
            i64_args: parse_expr_i64_list(&get_required(dict, "i64_args")?, "call_pure.i64_args")?,
        }),
        other => Err(PyValueError::new_err(format!(
            "unsupported f64 expr kind '{other}'"
        ))),
    }
}

fn parse_expr_i64(dict: &Bound<'_, PyDict>) -> PyResult<ExprI64> {
    let kind: String = get_required(dict, "kind")?.extract()?;
    match kind.as_str() {
        "const" => Ok(ExprI64::Const(get_required(dict, "value")?.extract()?)),
        "var" => Ok(ExprI64::Var(get_required(dict, "slot")?.extract()?)),
        "param" => Ok(ExprI64::Param(get_required(dict, "slot")?.extract()?)),
        "data_at" => Ok(ExprI64::DataAt {
            array: get_required(dict, "array")?.extract()?,
            index: Box::new(parse_expr_i64(&as_dict(
                &get_required(dict, "index")?,
                "data_at.index",
            )?)?),
        }),
        "scratch_at" => Ok(ExprI64::ScratchAt {
            array: get_required(dict, "array")?.extract()?,
            index: Box::new(parse_expr_i64(&as_dict(
                &get_required(dict, "index")?,
                "scratch_at.index",
            )?)?),
        }),
        "neg" => Ok(ExprI64::Neg(Box::new(parse_expr_i64(&as_dict(
            &get_required(dict, "arg")?,
            "neg.arg",
        )?)?))),
        "abs" => Ok(ExprI64::Abs(Box::new(parse_expr_i64(&as_dict(
            &get_required(dict, "arg")?,
            "abs.arg",
        )?)?))),
        "floor_f64" => Ok(ExprI64::FloorF64(Box::new(parse_expr_f64(&as_dict(
            &get_required(dict, "arg")?,
            "floor_f64.arg",
        )?)?))),
        "binary" => {
            let op_name: String = get_required(dict, "op")?.extract()?;
            Ok(ExprI64::Binary {
                op: parse_binop_i64(&op_name)?,
                lhs: Box::new(parse_expr_i64(&as_dict(
                    &get_required(dict, "lhs")?,
                    "binary.lhs",
                )?)?),
                rhs: Box::new(parse_expr_i64(&as_dict(
                    &get_required(dict, "rhs")?,
                    "binary.rhs",
                )?)?),
            })
        }
        "select" => Ok(ExprI64::Select {
            cond: Box::new(parse_expr_bool(&as_dict(
                &get_required(dict, "cond")?,
                "select.cond",
            )?)?),
            then_val: Box::new(parse_expr_i64(&as_dict(
                &get_required(dict, "then_val")?,
                "select.then_val",
            )?)?),
            else_val: Box::new(parse_expr_i64(&as_dict(
                &get_required(dict, "else_val")?,
                "select.else_val",
            )?)?),
        }),
        "call_pure" => Ok(ExprI64::CallPure {
            func_id: get_required(dict, "func_id")?.extract()?,
            f64_args: parse_expr_f64_list(&get_required(dict, "f64_args")?, "call_pure.f64_args")?,
            i64_args: parse_expr_i64_list(&get_required(dict, "i64_args")?, "call_pure.i64_args")?,
        }),
        other => Err(PyValueError::new_err(format!(
            "unsupported i64 expr kind '{other}'"
        ))),
    }
}

fn parse_expr_bool(dict: &Bound<'_, PyDict>) -> PyResult<ExprBool> {
    let kind: String = get_required(dict, "kind")?.extract()?;
    match kind.as_str() {
        "const" => Ok(ExprBool::Const(get_required(dict, "value")?.extract()?)),
        "var" => Ok(ExprBool::Var(get_required(dict, "slot")?.extract()?)),
        "not" => Ok(ExprBool::Not(Box::new(parse_expr_bool(&as_dict(
            &get_required(dict, "arg")?,
            "not.arg",
        )?)?))),
        "logic" => {
            let op_name: String = get_required(dict, "op")?.extract()?;
            Ok(ExprBool::Logic {
                op: parse_logic_op(&op_name)?,
                lhs: Box::new(parse_expr_bool(&as_dict(
                    &get_required(dict, "lhs")?,
                    "logic.lhs",
                )?)?),
                rhs: Box::new(parse_expr_bool(&as_dict(
                    &get_required(dict, "rhs")?,
                    "logic.rhs",
                )?)?),
            })
        }
        "cmp_f64" => {
            let op_name: String = get_required(dict, "op")?.extract()?;
            Ok(ExprBool::CmpF64 {
                op: parse_cmp_op(&op_name)?,
                lhs: Box::new(parse_expr_f64(&as_dict(
                    &get_required(dict, "lhs")?,
                    "cmp_f64.lhs",
                )?)?),
                rhs: Box::new(parse_expr_f64(&as_dict(
                    &get_required(dict, "rhs")?,
                    "cmp_f64.rhs",
                )?)?),
            })
        }
        "cmp_i64" => {
            let op_name: String = get_required(dict, "op")?.extract()?;
            Ok(ExprBool::CmpI64 {
                op: parse_cmp_op(&op_name)?,
                lhs: Box::new(parse_expr_i64(&as_dict(
                    &get_required(dict, "lhs")?,
                    "cmp_i64.lhs",
                )?)?),
                rhs: Box::new(parse_expr_i64(&as_dict(
                    &get_required(dict, "rhs")?,
                    "cmp_i64.rhs",
                )?)?),
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported bool expr kind '{other}'"
        ))),
    }
}

fn parse_native_op(dict: &Bound<'_, PyDict>) -> PyResult<NativeOp> {
    let op: String = get_required(dict, "op")?.extract()?;
    match op.as_str() {
        "sort_key_indices" => Ok(NativeOp::SortKeyIndices {
            key_offset: get_required(dict, "key_offset")?.extract()?,
            len: get_required(dict, "len")?.extract()?,
            out_scratch_i64: get_required(dict, "out_scratch_i64")?.extract()?,
        }),
        "sort_by_score" => Ok(NativeOp::SortByScore {
            len: get_required(dict, "len")?.extract()?,
            score_scratch_f64: get_required(dict, "score_scratch_f64")?.extract()?,
            out_scratch_i64: get_required(dict, "out_scratch_i64")?.extract()?,
        }),
        "argmin_masked" => Ok(NativeOp::ArgMinMasked {
            len: get_required(dict, "len")?.extract()?,
            score_scratch_f64: get_required(dict, "score_scratch_f64")?.extract()?,
            mask_scratch_i64: get_required(dict, "mask_scratch_i64")?.extract()?,
            out_var_i64: get_required(dict, "out_var_i64")?.extract()?,
        }),
        other => Err(PyValueError::new_err(format!(
            "unsupported native op '{other}'"
        ))),
    }
}

fn parse_stmt_list(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<Stmt>> {
    let mut out = Vec::new();
    for item in as_list(obj, ctx)?.iter() {
        out.push(parse_stmt(&as_dict(&item, ctx)?)?);
    }
    Ok(out)
}

fn parse_stmt(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    let kind: String = get_required(dict, "kind")?.extract()?;
    match kind.as_str() {
        "set_f64" => Ok(Stmt::SetF64 {
            slot: get_required(dict, "slot")?.extract()?,
            value: parse_expr_f64(&as_dict(&get_required(dict, "value")?, "set_f64.value")?)?,
        }),
        "set_i64" => Ok(Stmt::SetI64 {
            slot: get_required(dict, "slot")?.extract()?,
            value: parse_expr_i64(&as_dict(&get_required(dict, "value")?, "set_i64.value")?)?,
        }),
        "set_bool" => Ok(Stmt::SetBool {
            slot: get_required(dict, "slot")?.extract()?,
            value: parse_expr_bool(&as_dict(&get_required(dict, "value")?, "set_bool.value")?)?,
        }),
        "scratch_set_f64" => Ok(Stmt::ScratchSetF64 {
            array: get_required(dict, "array")?.extract()?,
            index: parse_expr_i64(&as_dict(
                &get_required(dict, "index")?,
                "scratch_set_f64.index",
            )?)?,
            value: parse_expr_f64(&as_dict(
                &get_required(dict, "value")?,
                "scratch_set_f64.value",
            )?)?,
        }),
        "scratch_set_i64" => Ok(Stmt::ScratchSetI64 {
            array: get_required(dict, "array")?.extract()?,
            index: parse_expr_i64(&as_dict(
                &get_required(dict, "index")?,
                "scratch_set_i64.index",
            )?)?,
            value: parse_expr_i64(&as_dict(
                &get_required(dict, "value")?,
                "scratch_set_i64.value",
            )?)?,
        }),
        "if" => Ok(Stmt::If {
            cond: parse_expr_bool(&as_dict(&get_required(dict, "cond")?, "if.cond")?)?,
            then_body: parse_stmt_list(&get_required(dict, "then_body")?, "if.then_body")?,
            else_body: parse_stmt_list(&get_required(dict, "else_body")?, "if.else_body")?,
        }),
        "for_range" => Ok(Stmt::ForRange {
            var_slot: get_required(dict, "var_slot")?.extract()?,
            start: parse_expr_i64(&as_dict(&get_required(dict, "start")?, "for_range.start")?)?,
            end: parse_expr_i64(&as_dict(&get_required(dict, "end")?, "for_range.end")?)?,
            max_steps: get_required(dict, "max_steps")?.extract()?,
            body: parse_stmt_list(&get_required(dict, "body")?, "for_range.body")?,
        }),
        "while_bounded" => Ok(Stmt::WhileBounded {
            cond: parse_expr_bool(&as_dict(
                &get_required(dict, "cond")?,
                "while_bounded.cond",
            )?)?,
            max_steps: get_required(dict, "max_steps")?.extract()?,
            body: parse_stmt_list(&get_required(dict, "body")?, "while_bounded.body")?,
        }),
        "native" => Ok(Stmt::Native(parse_native_op(dict)?)),
        "record_violation" => Ok(Stmt::RecordViolation {
            amount: parse_expr_f64(&as_dict(
                &get_required(dict, "amount")?,
                "record_violation.amount",
            )?)?,
        }),
        "set_objective" => Ok(Stmt::SetObjective {
            value: parse_expr_f64(&as_dict(
                &get_required(dict, "value")?,
                "set_objective.value",
            )?)?,
        }),
        "set_score" => Ok(Stmt::SetScore {
            value: parse_expr_f64(&as_dict(&get_required(dict, "value")?, "set_score.value")?)?,
        }),
        other => Err(PyValueError::new_err(format!(
            "unsupported stmt kind '{other}'"
        ))),
    }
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
