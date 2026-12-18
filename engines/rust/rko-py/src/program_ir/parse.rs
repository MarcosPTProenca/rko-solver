//! Decoder program payload parsing.
//!
//! Objective:
//! - Convert the decoder payload at the Python boundary into typed Rust values.
//!
//! Technical approach:
//! - Parse header, table, slot, function, and statement sections in focused helpers.
//!
//! Flow (pseudocode):
//! 1. Read limits, tables, slot counts, and output handles.
//! 2. Parse pure helper functions and statement trees via sibling modules.
//! 3. Return the assembled `ProgramPlan` or `PyValueError`.
//!
//! Important criteria:
//! - Preserve parsing order and reject missing or malformed fields.
//!
//! Inputs/Outputs:
//! - Input: Python dictionaries and lists.
//! - Output: Typed decoder program plans.

use crate::decoder_parse::{
    extract_f64_vec, extract_i64_vec, extract_usize_vec, optional_usize, require_f64, require_item,
    require_string, require_u64, require_usize,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rko_core::program_ir::{NativeOp, ProgramPlan, PureBody, PureFunction};

mod expressions;
mod stmts;

use expressions::{parse_expr_f64, parse_expr_i64};
use stmts::parse_stmt_list;

type PlanTables = (Vec<Vec<f64>>, Vec<Vec<i64>>);

struct PlanHeader {
    key_dimension: usize,
    max_fuel: u64,
    infeasibility_penalty: f64,
}

struct PlanStorage {
    n_vars_f64: usize,
    n_vars_i64: usize,
    n_vars_bool: usize,
    scratch_f64_lens: Vec<usize>,
    scratch_i64_lens: Vec<usize>,
    output_i64_array: Option<usize>,
    output_f64_array: Option<usize>,
}

pub(super) fn as_dict<'py>(obj: &Bound<'py, PyAny>, ctx: &str) -> PyResult<Bound<'py, PyDict>> {
    obj.cast::<PyDict>()
        .cloned()
        .map_err(|_| PyValueError::new_err(format!("'{ctx}' must be a dict")))
}

pub(super) fn as_list<'py>(obj: &Bound<'py, PyAny>, ctx: &str) -> PyResult<Bound<'py, PyList>> {
    obj.cast::<PyList>()
        .cloned()
        .map_err(|_| PyValueError::new_err(format!("'{ctx}' must be a list")))
}

/// Parse the serialized plan before native validation.
pub(super) fn parse_program_plan(
    plan: &Bound<'_, PyDict>,
    schema_version: u32,
) -> PyResult<ProgramPlan> {
    let header = parse_plan_header(plan)?;
    let (data_f64, data_i64) = parse_plan_tables(plan)?;
    let storage = parse_plan_storage(plan)?;
    let (functions, body) = parse_plan_code(plan)?;
    Ok(ProgramPlan {
        schema_version,
        key_dimension: header.key_dimension,
        max_fuel: header.max_fuel,
        infeasibility_penalty: header.infeasibility_penalty,
        data_f64,
        data_i64,
        n_vars_f64: storage.n_vars_f64,
        n_vars_i64: storage.n_vars_i64,
        n_vars_bool: storage.n_vars_bool,
        scratch_f64_lens: storage.scratch_f64_lens,
        scratch_i64_lens: storage.scratch_i64_lens,
        output_i64_array: storage.output_i64_array,
        output_f64_array: storage.output_f64_array,
        functions,
        body,
    })
}

fn parse_plan_header(plan: &Bound<'_, PyDict>) -> PyResult<PlanHeader> {
    Ok(PlanHeader {
        key_dimension: require_usize(plan, "key_dimension")?,
        max_fuel: require_u64(plan, "max_fuel")?,
        infeasibility_penalty: require_f64(plan, "infeasibility_penalty")?,
    })
}

fn parse_plan_tables(plan: &Bound<'_, PyDict>) -> PyResult<PlanTables> {
    Ok((parse_f64_tables(plan)?, parse_i64_tables(plan)?))
}

fn parse_f64_tables(plan: &Bound<'_, PyDict>) -> PyResult<Vec<Vec<f64>>> {
    let mut tables = Vec::new();
    for item in as_list(&require_item(plan, "data_f64")?, "data_f64")?.iter() {
        tables.push(extract_f64_vec(&item, "data_f64[]")?);
    }
    Ok(tables)
}

fn parse_i64_tables(plan: &Bound<'_, PyDict>) -> PyResult<Vec<Vec<i64>>> {
    let mut tables = Vec::new();
    for item in as_list(&require_item(plan, "data_i64")?, "data_i64")?.iter() {
        tables.push(extract_i64_vec(&item, "data_i64[]")?);
    }
    Ok(tables)
}

fn parse_plan_storage(plan: &Bound<'_, PyDict>) -> PyResult<PlanStorage> {
    let (scratch_f64_lens, scratch_i64_lens) = parse_scratch_lens(plan)?;
    let (output_i64_array, output_f64_array) = parse_plan_outputs(plan)?;
    Ok(PlanStorage {
        n_vars_f64: require_usize(plan, "n_vars_f64")?,
        n_vars_i64: require_usize(plan, "n_vars_i64")?,
        n_vars_bool: require_usize(plan, "n_vars_bool")?,
        scratch_f64_lens,
        scratch_i64_lens,
        output_i64_array,
        output_f64_array,
    })
}

fn parse_scratch_lens(plan: &Bound<'_, PyDict>) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let f64_lens = extract_usize_vec(&require_item(plan, "scratch_f64_lens")?, "scratch_f64_lens")?;
    let i64_lens = extract_usize_vec(&require_item(plan, "scratch_i64_lens")?, "scratch_i64_lens")?;
    Ok((f64_lens, i64_lens))
}

fn parse_plan_outputs(plan: &Bound<'_, PyDict>) -> PyResult<(Option<usize>, Option<usize>)> {
    Ok((
        optional_usize(plan, "output_i64_array")?,
        optional_usize(plan, "output_f64_array")?,
    ))
}

fn parse_plan_code(
    plan: &Bound<'_, PyDict>,
) -> PyResult<(Vec<PureFunction>, Vec<rko_core::program_ir::Stmt>)> {
    let functions = parse_plan_functions(plan)?;
    let body = parse_stmt_list(&require_item(plan, "body")?, "body")?;
    Ok((functions, body))
}

fn parse_plan_functions(plan: &Bound<'_, PyDict>) -> PyResult<Vec<PureFunction>> {
    let mut functions = Vec::new();
    for item in as_list(&require_item(plan, "functions")?, "functions")?.iter() {
        functions.push(parse_pure_function(&as_dict(&item, "function")?)?);
    }
    Ok(functions)
}

fn parse_pure_header(dict: &Bound<'_, PyDict>) -> PyResult<(String, usize, usize, String)> {
    Ok((
        require_string(dict, "name")?,
        require_usize(dict, "n_f64_params")?,
        require_usize(dict, "n_i64_params")?,
        require_string(dict, "return_type")?,
    ))
}

fn parse_pure_function(dict: &Bound<'_, PyDict>) -> PyResult<PureFunction> {
    let (name, n_f64_params, n_i64_params, return_type) = parse_pure_header(dict)?;
    let body_dict = as_dict(&require_item(dict, "body")?, "function.body")?;
    Ok(PureFunction {
        name,
        n_f64_params,
        n_i64_params,
        body: parse_pure_body(&body_dict, &return_type)?,
    })
}

fn parse_pure_body(body_dict: &Bound<'_, PyDict>, return_type: &str) -> PyResult<PureBody> {
    match return_type {
        "f64" => Ok(PureBody::F64(parse_expr_f64(body_dict)?)),
        "i64" => Ok(PureBody::I64(parse_expr_i64(body_dict)?)),
        other => Err(PyValueError::new_err(format!(
            "unsupported pure function return_type '{other}'"
        ))),
    }
}

pub(super) fn parse_native_op(dict: &Bound<'_, PyDict>) -> PyResult<NativeOp> {
    let op = require_string(dict, "op")?;
    match op.as_str() {
        "sort_key_indices" => parse_sort_key_indices(dict),
        "sort_by_score" => parse_sort_by_score(dict),
        "argmin_masked" => parse_argmin_masked(dict),
        other => Err(PyValueError::new_err(format!(
            "unsupported native op '{other}'"
        ))),
    }
}

fn parse_sort_key_indices(dict: &Bound<'_, PyDict>) -> PyResult<NativeOp> {
    Ok(NativeOp::SortKeyIndices {
        key_offset: require_usize(dict, "key_offset")?,
        len: require_usize(dict, "len")?,
        out_scratch_i64: require_usize(dict, "out_scratch_i64")?,
    })
}

fn parse_sort_by_score(dict: &Bound<'_, PyDict>) -> PyResult<NativeOp> {
    Ok(NativeOp::SortByScore {
        len: require_usize(dict, "len")?,
        score_scratch_f64: require_usize(dict, "score_scratch_f64")?,
        out_scratch_i64: require_usize(dict, "out_scratch_i64")?,
    })
}

fn parse_argmin_masked(dict: &Bound<'_, PyDict>) -> PyResult<NativeOp> {
    Ok(NativeOp::ArgMinMasked {
        len: require_usize(dict, "len")?,
        score_scratch_f64: require_usize(dict, "score_scratch_f64")?,
        mask_scratch_i64: require_usize(dict, "mask_scratch_i64")?,
        out_var_i64: require_usize(dict, "out_var_i64")?,
    })
}
