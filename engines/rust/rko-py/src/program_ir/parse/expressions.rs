//! Decoder program expression parsing.
//!
//! Objective:
//! - Convert Python expression dictionaries into typed `ExprF64`, `ExprI64`, and `ExprBool`.
//!
//! Technical approach:
//! - Use operator lookup tables and small node-group dispatchers with shared field readers.
//!
//! Flow (pseudocode):
//! 1. Read the expression kind and dispatch by operand family.
//! 2. Recursively parse child expressions and pure-call argument lists.
//! 3. Reject unknown operators or expression kinds with `PyValueError`.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero `//` comments; preserve Python `bool`-rejection rules.
//!
//! Inputs/Outputs:
//! - Input: Python dictionary nodes describing typed expressions.
//! - Output: `ExprF64`, `ExprI64`, or `ExprBool` AST nodes.

use super::{as_dict, as_list};
use crate::decoder_parse::{require_f64, require_i64, require_item, require_string, require_usize};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rko_core::program_ir::{BinOpF64, BinOpI64, CmpOp, ExprBool, ExprF64, ExprI64, LogicOp};

const BINOP_F64: &[(&str, BinOpF64)] = &[
    ("add", BinOpF64::Add),
    ("sub", BinOpF64::Sub),
    ("mul", BinOpF64::Mul),
    ("div", BinOpF64::Div),
    ("min", BinOpF64::Min),
    ("max", BinOpF64::Max),
];

const BINOP_I64: &[(&str, BinOpI64)] = &[
    ("add", BinOpI64::Add),
    ("sub", BinOpI64::Sub),
    ("mul", BinOpI64::Mul),
    ("div", BinOpI64::Div),
    ("mod", BinOpI64::Mod),
    ("min", BinOpI64::Min),
    ("max", BinOpI64::Max),
];

const CMP_OPS: &[(&str, CmpOp)] = &[
    ("eq", CmpOp::Eq),
    ("ne", CmpOp::Ne),
    ("lt", CmpOp::Lt),
    ("le", CmpOp::Le),
    ("gt", CmpOp::Gt),
    ("ge", CmpOp::Ge),
];

const LOGIC_OPS: &[(&str, LogicOp)] = &[("and", LogicOp::And), ("or", LogicOp::Or)];

fn lookup_op<T: Copy>(table: &[(&str, T)], op: &str, kind: &str) -> PyResult<T> {
    table
        .iter()
        .find(|(name, _)| *name == op)
        .map(|(_, value)| *value)
        .ok_or_else(|| PyValueError::new_err(format!("unsupported {kind} op '{op}'")))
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

pub(super) fn f64_field(dict: &Bound<'_, PyDict>, key: &str, ctx: &str) -> PyResult<ExprF64> {
    parse_expr_f64(&as_dict(&require_item(dict, key)?, ctx)?)
}

pub(super) fn i64_field(dict: &Bound<'_, PyDict>, key: &str, ctx: &str) -> PyResult<ExprI64> {
    parse_expr_i64(&as_dict(&require_item(dict, key)?, ctx)?)
}

pub(super) fn bool_field(dict: &Bound<'_, PyDict>, key: &str, ctx: &str) -> PyResult<ExprBool> {
    parse_expr_bool(&as_dict(&require_item(dict, key)?, ctx)?)
}

fn parse_array_index(dict: &Bound<'_, PyDict>, ctx: &str) -> PyResult<(usize, Box<ExprI64>)> {
    let array = require_usize(dict, "array")?;
    let index = Box::new(i64_field(dict, "index", ctx)?);
    Ok((array, index))
}

fn parse_call_args(dict: &Bound<'_, PyDict>) -> PyResult<(usize, Vec<ExprF64>, Vec<ExprI64>)> {
    let func_id = require_usize(dict, "func_id")?;
    let f64_args = parse_expr_f64_list(&require_item(dict, "f64_args")?, "call_pure.f64_args")?;
    let i64_args = parse_expr_i64_list(&require_item(dict, "i64_args")?, "call_pure.i64_args")?;
    Ok((func_id, f64_args, i64_args))
}

/// Parse a floating-point expression and its operands.
pub(super) fn parse_expr_f64(dict: &Bound<'_, PyDict>) -> PyResult<ExprF64> {
    let kind = require_string(dict, "kind")?;
    if let Some(res) = parse_f64_leaf(dict, &kind) {
        return res;
    }
    if let Some(res) = parse_f64_lookup_or_unary(dict, &kind) {
        return res;
    }
    parse_f64_compound(dict, &kind)
}

fn parse_f64_leaf(dict: &Bound<'_, PyDict>, kind: &str) -> Option<PyResult<ExprF64>> {
    match kind {
        "const" => Some(require_f64(dict, "value").map(ExprF64::Const)),
        "var" => Some(require_usize(dict, "slot").map(ExprF64::Var)),
        "param" => Some(require_usize(dict, "slot").map(ExprF64::Param)),
        "key_at" => {
            Some(i64_field(dict, "index", "key_at.index").map(|e| ExprF64::KeyAt(Box::new(e))))
        }
        _ => None,
    }
}

fn parse_f64_lookup_or_unary(dict: &Bound<'_, PyDict>, kind: &str) -> Option<PyResult<ExprF64>> {
    match kind {
        "data_at" => Some(
            parse_array_index(dict, "data_at.index")
                .map(|(array, index)| ExprF64::DataAt { array, index }),
        ),
        "scratch_at" => Some(
            parse_array_index(dict, "scratch_at.index")
                .map(|(array, index)| ExprF64::ScratchAt { array, index }),
        ),
        "neg" => Some(f64_field(dict, "arg", "neg.arg").map(|e| ExprF64::Neg(Box::new(e)))),
        "abs" => Some(f64_field(dict, "arg", "abs.arg").map(|e| ExprF64::Abs(Box::new(e)))),
        _ => None,
    }
}

fn parse_f64_compound(dict: &Bound<'_, PyDict>, kind: &str) -> PyResult<ExprF64> {
    match kind {
        "from_i64" => Ok(ExprF64::FromI64(Box::new(i64_field(
            dict,
            "arg",
            "from_i64.arg",
        )?))),
        "binary" => parse_f64_binary(dict),
        "select" => parse_f64_select(dict),
        "call_pure" => {
            parse_call_args(dict).map(|(func_id, f64_args, i64_args)| ExprF64::CallPure {
                func_id,
                f64_args,
                i64_args,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported f64 expr kind '{other}'"
        ))),
    }
}

fn parse_f64_binary(dict: &Bound<'_, PyDict>) -> PyResult<ExprF64> {
    let op_name = require_string(dict, "op")?;
    Ok(ExprF64::Binary {
        op: lookup_op(BINOP_F64, &op_name, "f64")?,
        lhs: Box::new(f64_field(dict, "lhs", "binary.lhs")?),
        rhs: Box::new(f64_field(dict, "rhs", "binary.rhs")?),
    })
}

fn parse_f64_select(dict: &Bound<'_, PyDict>) -> PyResult<ExprF64> {
    Ok(ExprF64::Select {
        cond: Box::new(bool_field(dict, "cond", "select.cond")?),
        then_val: Box::new(f64_field(dict, "then_val", "select.then_val")?),
        else_val: Box::new(f64_field(dict, "else_val", "select.else_val")?),
    })
}

/// Parse an integer expression and its operands.
pub(super) fn parse_expr_i64(dict: &Bound<'_, PyDict>) -> PyResult<ExprI64> {
    let kind = require_string(dict, "kind")?;
    if let Some(res) = parse_i64_leaf(dict, &kind) {
        return res;
    }
    if let Some(res) = parse_i64_lookup_or_unary(dict, &kind) {
        return res;
    }
    parse_i64_compound(dict, &kind)
}

fn parse_i64_leaf(dict: &Bound<'_, PyDict>, kind: &str) -> Option<PyResult<ExprI64>> {
    match kind {
        "const" => Some(require_i64(dict, "value").map(ExprI64::Const)),
        "var" => Some(require_usize(dict, "slot").map(ExprI64::Var)),
        "param" => Some(require_usize(dict, "slot").map(ExprI64::Param)),
        _ => None,
    }
}

fn parse_i64_lookup_or_unary(dict: &Bound<'_, PyDict>, kind: &str) -> Option<PyResult<ExprI64>> {
    match kind {
        "data_at" => Some(
            parse_array_index(dict, "data_at.index")
                .map(|(array, index)| ExprI64::DataAt { array, index }),
        ),
        "scratch_at" => Some(
            parse_array_index(dict, "scratch_at.index")
                .map(|(array, index)| ExprI64::ScratchAt { array, index }),
        ),
        "neg" => Some(i64_field(dict, "arg", "neg.arg").map(|e| ExprI64::Neg(Box::new(e)))),
        "abs" => Some(i64_field(dict, "arg", "abs.arg").map(|e| ExprI64::Abs(Box::new(e)))),
        "floor_f64" => {
            Some(f64_field(dict, "arg", "floor_f64.arg").map(|e| ExprI64::FloorF64(Box::new(e))))
        }
        _ => None,
    }
}

fn parse_i64_compound(dict: &Bound<'_, PyDict>, kind: &str) -> PyResult<ExprI64> {
    match kind {
        "binary" => parse_i64_binary(dict),
        "select" => parse_i64_select(dict),
        "call_pure" => {
            parse_call_args(dict).map(|(func_id, f64_args, i64_args)| ExprI64::CallPure {
                func_id,
                f64_args,
                i64_args,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported i64 expr kind '{other}'"
        ))),
    }
}

fn parse_i64_binary(dict: &Bound<'_, PyDict>) -> PyResult<ExprI64> {
    let op_name = require_string(dict, "op")?;
    Ok(ExprI64::Binary {
        op: lookup_op(BINOP_I64, &op_name, "i64")?,
        lhs: Box::new(i64_field(dict, "lhs", "binary.lhs")?),
        rhs: Box::new(i64_field(dict, "rhs", "binary.rhs")?),
    })
}

fn parse_i64_select(dict: &Bound<'_, PyDict>) -> PyResult<ExprI64> {
    Ok(ExprI64::Select {
        cond: Box::new(bool_field(dict, "cond", "select.cond")?),
        then_val: Box::new(i64_field(dict, "then_val", "select.then_val")?),
        else_val: Box::new(i64_field(dict, "else_val", "select.else_val")?),
    })
}

/// Parse a Boolean expression and its operands.
pub(super) fn parse_expr_bool(dict: &Bound<'_, PyDict>) -> PyResult<ExprBool> {
    let kind = require_string(dict, "kind")?;
    if let Some(res) = parse_bool_leaf(dict, &kind) {
        return res;
    }
    parse_bool_compound(dict, &kind)
}

fn parse_bool_leaf(dict: &Bound<'_, PyDict>, kind: &str) -> Option<PyResult<ExprBool>> {
    match kind {
        "const" => Some(require_item(dict, "value").and_then(|v| v.extract().map(ExprBool::Const))),
        "var" => Some(require_usize(dict, "slot").map(ExprBool::Var)),
        "not" => Some(bool_field(dict, "arg", "not.arg").map(|e| ExprBool::Not(Box::new(e)))),
        _ => None,
    }
}

fn parse_bool_compound(dict: &Bound<'_, PyDict>, kind: &str) -> PyResult<ExprBool> {
    match kind {
        "logic" => parse_bool_logic(dict),
        "cmp_f64" => parse_cmp_f64(dict),
        "cmp_i64" => parse_cmp_i64(dict),
        other => Err(PyValueError::new_err(format!(
            "unsupported bool expr kind '{other}'"
        ))),
    }
}

fn parse_bool_logic(dict: &Bound<'_, PyDict>) -> PyResult<ExprBool> {
    let op_name = require_string(dict, "op")?;
    Ok(ExprBool::Logic {
        op: lookup_op(LOGIC_OPS, &op_name, "logic")?,
        lhs: Box::new(bool_field(dict, "lhs", "logic.lhs")?),
        rhs: Box::new(bool_field(dict, "rhs", "logic.rhs")?),
    })
}

fn parse_cmp_f64(dict: &Bound<'_, PyDict>) -> PyResult<ExprBool> {
    let op_name = require_string(dict, "op")?;
    Ok(ExprBool::CmpF64 {
        op: lookup_op(CMP_OPS, &op_name, "cmp")?,
        lhs: Box::new(f64_field(dict, "lhs", "cmp_f64.lhs")?),
        rhs: Box::new(f64_field(dict, "rhs", "cmp_f64.rhs")?),
    })
}

fn parse_cmp_i64(dict: &Bound<'_, PyDict>) -> PyResult<ExprBool> {
    let op_name = require_string(dict, "op")?;
    Ok(ExprBool::CmpI64 {
        op: lookup_op(CMP_OPS, &op_name, "cmp")?,
        lhs: Box::new(i64_field(dict, "lhs", "cmp_i64.lhs")?),
        rhs: Box::new(i64_field(dict, "rhs", "cmp_i64.rhs")?),
    })
}
