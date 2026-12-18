//! Decoder program statement parsing.
//!
//! Objective:
//! - Convert serialized decoder statement dictionaries into typed `Stmt` AST nodes.
//!
//! Technical approach:
//! - Dispatch by statement family and delegate multi-field extraction to focused helpers.
//!
//! Flow (pseudocode):
//! 1. Read the statement kind tag.
//! 2. Match against assignment, control-flow, or outcome statements.
//! 3. Parse child blocks and expressions recursively.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero `//` comments; malformed kinds raise `PyValueError`.
//!
//! Inputs/Outputs:
//! - Input: Python list or dict representing statement nodes.
//! - Output: Validated `Stmt` values or `PyValueError`.

use super::expressions::{bool_field, f64_field, i64_field};
use super::{as_dict, as_list, parse_native_op};
use crate::decoder_parse::{require_item, require_string, require_usize};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rko_core::program_ir::Stmt;

/// Parse a Python list of statement dictionaries.
pub(super) fn parse_stmt_list(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<Stmt>> {
    let mut out = Vec::new();
    for item in as_list(obj, ctx)?.iter() {
        out.push(parse_stmt(&as_dict(&item, ctx)?)?);
    }
    Ok(out)
}

fn parse_stmt(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    let kind = require_string(dict, "kind")?;
    if let Some(res) = parse_assign_stmt(dict, &kind) {
        return res;
    }
    if let Some(res) = parse_control_stmt(dict, &kind) {
        return res;
    }
    parse_outcome_stmt(dict, &kind)
}

fn parse_assign_stmt(dict: &Bound<'_, PyDict>, kind: &str) -> Option<PyResult<Stmt>> {
    match kind {
        "set_f64" => Some(parse_set_f64(dict)),
        "set_i64" => Some(parse_set_i64(dict)),
        "set_bool" => Some(parse_set_bool(dict)),
        "scratch_set_f64" => Some(parse_scratch_set_f64(dict)),
        "scratch_set_i64" => Some(parse_scratch_set_i64(dict)),
        _ => None,
    }
}

fn parse_control_stmt(dict: &Bound<'_, PyDict>, kind: &str) -> Option<PyResult<Stmt>> {
    match kind {
        "if" => Some(parse_if_stmt(dict)),
        "for_range" => Some(parse_for_range_stmt(dict)),
        "while_bounded" => Some(parse_while_bounded_stmt(dict)),
        "native" => Some(parse_native_op(dict).map(Stmt::Native)),
        _ => None,
    }
}

fn parse_outcome_stmt(dict: &Bound<'_, PyDict>, kind: &str) -> PyResult<Stmt> {
    match kind {
        "record_violation" => Ok(Stmt::RecordViolation {
            amount: f64_field(dict, "amount", "record_violation.amount")?,
        }),
        "set_objective" => Ok(Stmt::SetObjective {
            value: f64_field(dict, "value", "set_objective.value")?,
        }),
        "set_score" => Ok(Stmt::SetScore {
            value: f64_field(dict, "value", "set_score.value")?,
        }),
        other => Err(PyValueError::new_err(format!(
            "unsupported stmt kind '{other}'"
        ))),
    }
}

fn parse_set_f64(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    Ok(Stmt::SetF64 {
        slot: require_usize(dict, "slot")?,
        value: f64_field(dict, "value", "set_f64.value")?,
    })
}

fn parse_set_i64(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    Ok(Stmt::SetI64 {
        slot: require_usize(dict, "slot")?,
        value: i64_field(dict, "value", "set_i64.value")?,
    })
}

fn parse_set_bool(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    Ok(Stmt::SetBool {
        slot: require_usize(dict, "slot")?,
        value: bool_field(dict, "value", "set_bool.value")?,
    })
}

fn parse_scratch_set_f64(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    Ok(Stmt::ScratchSetF64 {
        array: require_usize(dict, "array")?,
        index: i64_field(dict, "index", "scratch_set_f64.index")?,
        value: f64_field(dict, "value", "scratch_set_f64.value")?,
    })
}

fn parse_scratch_set_i64(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    Ok(Stmt::ScratchSetI64 {
        array: require_usize(dict, "array")?,
        index: i64_field(dict, "index", "scratch_set_i64.index")?,
        value: i64_field(dict, "value", "scratch_set_i64.value")?,
    })
}

fn parse_if_stmt(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    Ok(Stmt::If {
        cond: bool_field(dict, "cond", "if.cond")?,
        then_body: parse_stmt_list(&require_item(dict, "then_body")?, "if.then_body")?,
        else_body: parse_stmt_list(&require_item(dict, "else_body")?, "if.else_body")?,
    })
}

fn parse_for_range_stmt(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    Ok(Stmt::ForRange {
        var_slot: require_usize(dict, "var_slot")?,
        start: i64_field(dict, "start", "for_range.start")?,
        end: i64_field(dict, "end", "for_range.end")?,
        max_steps: require_usize(dict, "max_steps")?,
        body: parse_stmt_list(&require_item(dict, "body")?, "for_range.body")?,
    })
}

fn parse_while_bounded_stmt(dict: &Bound<'_, PyDict>) -> PyResult<Stmt> {
    Ok(Stmt::WhileBounded {
        cond: bool_field(dict, "cond", "while_bounded.cond")?,
        max_steps: require_usize(dict, "max_steps")?,
        body: parse_stmt_list(&require_item(dict, "body")?, "while_bounded.body")?,
    })
}
