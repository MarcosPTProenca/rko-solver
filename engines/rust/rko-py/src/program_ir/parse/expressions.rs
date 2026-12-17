//! Typed decoder expression parsing.
//!
//! Objective:
//! - Convert the decoder payload at the Python boundary into typed Rust values.
//!
//! Technical approach:
//! - Dispatch on the expression kind and recursively parse typed operands.
//!
//! Flow (pseudocode):
//! 1. Read the serialized fields.
//! 2. Build the floating-point, integer, or Boolean expression tree.
//! 3. Return the parsed value or the original field error.
//!
//! Important criteria:
//! - Preserve operator order and reject unknown expression kinds.
//!
//! Inputs/Outputs:
//! - Input: Python dictionaries and lists.
//! - Output: Typed expression nodes and argument lists.

use super::{as_dict, as_list, get_required};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rko_core::program_ir::{BinOpF64, BinOpI64, CmpOp, ExprBool, ExprF64, ExprI64, LogicOp};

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

/// Parse a floating-point expression and its operands.
pub(super) fn parse_expr_f64(dict: &Bound<'_, PyDict>) -> PyResult<ExprF64> {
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

/// Parse a integer expression and its operands.
pub(super) fn parse_expr_i64(dict: &Bound<'_, PyDict>) -> PyResult<ExprI64> {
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

/// Parse a Boolean expression and its operands.
pub(super) fn parse_expr_bool(dict: &Bound<'_, PyDict>) -> PyResult<ExprBool> {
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
