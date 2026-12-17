//! Typed expression evaluation for native decoder programs.
//!
//! Objective:
//! - Evaluate scalar expressions and pure functions against a prepared worker state.
//!
//! Technical approach:
//! - Traverse typed nodes recursively, using slices and reusable argument buffers.
//!
//! Flow (pseudocode):
//! 1. Evaluate node operands in source order and short-circuit conditional branches.
//! 2. Check indices, arithmetic, and conversions before returning values.
//! 3. Restore argument buffers when a pure call ends.
//!
//! Important criteria:
//! - Overflow and invalid indices yield named diagnostics rather than saturated values.
//!
//! Inputs/Outputs:
//! - Input: A compiled plan, candidate keys, and the current worker state.
//! - Output: A typed scalar value or a diagnostic.

use super::{CallFrame, VmScratch, to_index};
use crate::program_ir::ir::{
    BinOpF64, BinOpI64, CmpOp, ExprBool, ExprF64, ExprI64, LogicOp, ProgramError, ProgramPlan,
    PureBody,
};

/// Evaluate a floating-point node in the current call frame.
pub(super) fn eval_f64(
    plan: &ProgramPlan,
    keys: &[f64],
    expr: &ExprF64,
    scratch: &mut VmScratch,
    frame: CallFrame,
) -> Result<f64, ProgramError> {
    let val = match expr {
        ExprF64::Const(v) => *v,
        ExprF64::Var(slot) => scratch.vars_f64[*slot],
        ExprF64::Param(slot) => scratch.arg_f64[frame.f64_base + *slot],
        ExprF64::KeyAt(idx_expr) => {
            let idx = to_index(
                eval_i64(plan, keys, idx_expr, scratch, frame)?,
                keys.len(),
                "keys",
            )?;
            keys[idx]
        }
        ExprF64::DataAt { array, index } => {
            let idx = to_index(
                eval_i64(plan, keys, index, scratch, frame)?,
                plan.data_f64[*array].len(),
                "data_f64",
            )?;
            plan.data_f64[*array][idx]
        }
        ExprF64::ScratchAt { array, index } => {
            let idx = to_index(
                eval_i64(plan, keys, index, scratch, frame)?,
                plan.scratch_f64_lens[*array],
                "scratch_f64",
            )?;
            scratch.scratch_f64[*array][idx]
        }
        ExprF64::Neg(inner) => -eval_f64(plan, keys, inner, scratch, frame)?,
        ExprF64::Abs(inner) => eval_f64(plan, keys, inner, scratch, frame)?.abs(),
        ExprF64::FromI64(inner) => eval_i64(plan, keys, inner, scratch, frame)? as f64,
        ExprF64::Binary { op, lhs, rhs } => {
            let a = eval_f64(plan, keys, lhs, scratch, frame)?;
            let b = eval_f64(plan, keys, rhs, scratch, frame)?;
            match op {
                BinOpF64::Add => a + b,
                BinOpF64::Sub => a - b,
                BinOpF64::Mul => a * b,
                BinOpF64::Div => {
                    if b == 0.0 {
                        return Err(ProgramError::new("DIV_BY_ZERO", "f64 division by zero"));
                    }
                    a / b
                }
                BinOpF64::Min => a.min(b),
                BinOpF64::Max => a.max(b),
            }
        }
        ExprF64::Select {
            cond,
            then_val,
            else_val,
        } => {
            if eval_bool(plan, keys, cond, scratch, frame)? {
                eval_f64(plan, keys, then_val, scratch, frame)?
            } else {
                eval_f64(plan, keys, else_val, scratch, frame)?
            }
        }
        ExprF64::CallPure {
            func_id,
            f64_args,
            i64_args,
        } => eval_pure_f64(plan, keys, *func_id, f64_args, i64_args, scratch, frame)?,
    };
    if !val.is_finite() {
        return Err(ProgramError::new(
            "UNSUPPORTED_NON_FINITE",
            "f64 expression evaluated to non-finite value",
        ));
    }
    Ok(val)
}

/// Evaluate a integer node in the current call frame.
pub(super) fn eval_i64(
    plan: &ProgramPlan,
    keys: &[f64],
    expr: &ExprI64,
    scratch: &mut VmScratch,
    frame: CallFrame,
) -> Result<i64, ProgramError> {
    match expr {
        ExprI64::Const(v) => Ok(*v),
        ExprI64::Var(slot) => Ok(scratch.vars_i64[*slot]),
        ExprI64::Param(slot) => Ok(scratch.arg_i64[frame.i64_base + *slot]),
        ExprI64::DataAt { array, index } => {
            let idx = to_index(
                eval_i64(plan, keys, index, scratch, frame)?,
                plan.data_i64[*array].len(),
                "data_i64",
            )?;
            Ok(plan.data_i64[*array][idx])
        }
        ExprI64::ScratchAt { array, index } => {
            let idx = to_index(
                eval_i64(plan, keys, index, scratch, frame)?,
                plan.scratch_i64_lens[*array],
                "scratch_i64",
            )?;
            Ok(scratch.scratch_i64[*array][idx])
        }
        ExprI64::Neg(inner) => {
            checked_integer(eval_i64(plan, keys, inner, scratch, frame)?.checked_neg())
        }
        ExprI64::Abs(inner) => {
            checked_integer(eval_i64(plan, keys, inner, scratch, frame)?.checked_abs())
        }
        ExprI64::FloorF64(inner) => checked_floor(eval_f64(plan, keys, inner, scratch, frame)?),
        ExprI64::Binary { op, lhs, rhs } => {
            let a = eval_i64(plan, keys, lhs, scratch, frame)?;
            let b = eval_i64(plan, keys, rhs, scratch, frame)?;
            eval_integer_binary(*op, a, b)
        }
        ExprI64::Select {
            cond,
            then_val,
            else_val,
        } => {
            if eval_bool(plan, keys, cond, scratch, frame)? {
                eval_i64(plan, keys, then_val, scratch, frame)
            } else {
                eval_i64(plan, keys, else_val, scratch, frame)
            }
        }
        ExprI64::CallPure {
            func_id,
            f64_args,
            i64_args,
        } => eval_pure_i64(plan, keys, *func_id, f64_args, i64_args, scratch, frame),
    }
}

fn checked_integer(value: Option<i64>) -> Result<i64, ProgramError> {
    value.ok_or_else(|| ProgramError::new("INTEGER_OVERFLOW", "i64 expression is out of range"))
}

fn checked_floor(value: f64) -> Result<i64, ProgramError> {
    let floored = value.floor();
    let lower = i64::MIN as f64;
    if (lower..-lower).contains(&floored) {
        Ok(floored as i64)
    } else {
        checked_integer(None)
    }
}

fn eval_integer_binary(op: BinOpI64, lhs: i64, rhs: i64) -> Result<i64, ProgramError> {
    if rhs == 0 && matches!(op, BinOpI64::Div | BinOpI64::Mod) {
        return Err(ProgramError::new(
            "DIV_BY_ZERO",
            "i64 division or remainder by zero",
        ));
    }
    let result = match op {
        BinOpI64::Add => lhs.checked_add(rhs),
        BinOpI64::Sub => lhs.checked_sub(rhs),
        BinOpI64::Mul => lhs.checked_mul(rhs),
        BinOpI64::Div => lhs.checked_div(rhs),
        BinOpI64::Mod => lhs.checked_rem(rhs),
        BinOpI64::Min => Some(lhs.min(rhs)),
        BinOpI64::Max => Some(lhs.max(rhs)),
    };
    checked_integer(result)
}

/// Evaluate a Boolean node in the current call frame.
pub(super) fn eval_bool(
    plan: &ProgramPlan,
    keys: &[f64],
    expr: &ExprBool,
    scratch: &mut VmScratch,
    frame: CallFrame,
) -> Result<bool, ProgramError> {
    match expr {
        ExprBool::Const(v) => Ok(*v),
        ExprBool::Var(slot) => Ok(scratch.vars_bool[*slot]),
        ExprBool::Not(inner) => Ok(!eval_bool(plan, keys, inner, scratch, frame)?),
        ExprBool::Logic { op, lhs, rhs } => {
            let a = eval_bool(plan, keys, lhs, scratch, frame)?;
            match op {
                LogicOp::And => {
                    if !a {
                        Ok(false)
                    } else {
                        eval_bool(plan, keys, rhs, scratch, frame)
                    }
                }
                LogicOp::Or => {
                    if a {
                        Ok(true)
                    } else {
                        eval_bool(plan, keys, rhs, scratch, frame)
                    }
                }
            }
        }
        ExprBool::CmpF64 { op, lhs, rhs } => {
            let a = eval_f64(plan, keys, lhs, scratch, frame)?;
            let b = eval_f64(plan, keys, rhs, scratch, frame)?;
            Ok(match op {
                CmpOp::Eq => a == b,
                CmpOp::Ne => a != b,
                CmpOp::Lt => a < b,
                CmpOp::Le => a <= b,
                CmpOp::Gt => a > b,
                CmpOp::Ge => a >= b,
            })
        }
        ExprBool::CmpI64 { op, lhs, rhs } => {
            let a = eval_i64(plan, keys, lhs, scratch, frame)?;
            let b = eval_i64(plan, keys, rhs, scratch, frame)?;
            Ok(match op {
                CmpOp::Eq => a == b,
                CmpOp::Ne => a != b,
                CmpOp::Lt => a < b,
                CmpOp::Le => a <= b,
                CmpOp::Gt => a > b,
                CmpOp::Ge => a >= b,
            })
        }
    }
}

fn eval_pure_f64(
    plan: &ProgramPlan,
    keys: &[f64],
    func_id: usize,
    f64_args: &[ExprF64],
    i64_args: &[ExprI64],
    scratch: &mut VmScratch,
    caller_frame: CallFrame,
) -> Result<f64, ProgramError> {
    let new_frame = push_args(plan, keys, f64_args, i64_args, scratch, caller_frame)?;
    let res = match &plan.functions[func_id].body {
        PureBody::F64(body) => eval_f64(plan, keys, body, scratch, new_frame),
        PureBody::I64(_) => Err(ProgramError::new("TYPE_MISMATCH", "expected f64 pure fn")),
    };
    scratch.arg_f64.truncate(new_frame.f64_base);
    scratch.arg_i64.truncate(new_frame.i64_base);
    res
}

fn eval_pure_i64(
    plan: &ProgramPlan,
    keys: &[f64],
    func_id: usize,
    f64_args: &[ExprF64],
    i64_args: &[ExprI64],
    scratch: &mut VmScratch,
    caller_frame: CallFrame,
) -> Result<i64, ProgramError> {
    let new_frame = push_args(plan, keys, f64_args, i64_args, scratch, caller_frame)?;
    let res = match &plan.functions[func_id].body {
        PureBody::I64(body) => eval_i64(plan, keys, body, scratch, new_frame),
        PureBody::F64(_) => Err(ProgramError::new("TYPE_MISMATCH", "expected i64 pure fn")),
    };
    scratch.arg_f64.truncate(new_frame.f64_base);
    scratch.arg_i64.truncate(new_frame.i64_base);
    res
}

fn push_args(
    plan: &ProgramPlan,
    keys: &[f64],
    f64_args: &[ExprF64],
    i64_args: &[ExprI64],
    scratch: &mut VmScratch,
    caller_frame: CallFrame,
) -> Result<CallFrame, ProgramError> {
    let f64_base = scratch.arg_f64.len();
    let i64_base = scratch.arg_i64.len();
    for arg in f64_args {
        let val = eval_f64(plan, keys, arg, scratch, caller_frame)?;
        scratch.arg_f64.push(val);
    }
    for arg in i64_args {
        let val = eval_i64(plan, keys, arg, scratch, caller_frame)?;
        scratch.arg_i64.push(val);
    }
    Ok(CallFrame { f64_base, i64_base })
}
