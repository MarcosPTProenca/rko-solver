//! Decoder program payload parsing.
//!
//! Objective:
//! - Convert the decoder payload at the Python boundary into typed Rust values.
//!
//! Technical approach:
//! - Parse plans and statements, delegating expression nodes to the expression parser.
//!
//! Flow (pseudocode):
//! 1. Read the serialized fields.
//! 2. Construct ordered arrays, functions, and statements.
//! 3. Return the parsed value or the original field error.
//!
//! Important criteria:
//! - Preserve parsing order and reject missing or malformed fields.
//!
//! Inputs/Outputs:
//! - Input: Python dictionaries and lists.
//! - Output: Typed decoder program plans and statements.

use crate::decoder_parse::extract_f64_vec;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use rko_core::program_ir::{NativeOp, ProgramPlan, PureBody, PureFunction, Stmt};

mod expressions;
use expressions::{parse_expr_bool, parse_expr_f64, parse_expr_i64};

/// Read a required payload field without substituting a default.
pub(super) fn get_required<'py>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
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

/// Parse the serialized plan before native validation.
pub(super) fn parse_program_plan(
    plan: &Bound<'_, PyDict>,
    schema_version: u32,
) -> PyResult<ProgramPlan> {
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
