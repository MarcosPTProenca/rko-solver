//! Typed expression evaluation for native decoder programs.
//!
//! Objective:
//! - Evaluate scalar expressions and pure functions against a prepared worker state.
//!
//! Technical approach:
//! - Traverse typed nodes recursively with a stack-only `EvalEnv` and reusable call stacks.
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
//! - Input: `EvalEnv` context, expression node, and mutable worker scratch.
//! - Output: A typed scalar value or a diagnostic.

use super::{CallFrame, VmScratch, to_index};
use crate::program_ir::ir::{
    BinOpF64, BinOpI64, CmpOp, ExprBool, ExprF64, ExprI64, LogicOp, ProgramError, ProgramPlan,
    PureBody,
};

/// Stack-only execution frame passed during expression evaluation.
#[derive(Clone, Copy)]
pub(super) struct EvalEnv<'a> {
    pub(super) plan: &'a ProgramPlan,
    pub(super) keys: &'a [f64],
    pub(super) frame: CallFrame,
}

impl<'a> EvalEnv<'a> {
    fn with_frame(self, frame: CallFrame) -> Self {
        Self { frame, ..self }
    }
}

struct PureCall<'a> {
    func_id: usize,
    f64_args: &'a [ExprF64],
    i64_args: &'a [ExprI64],
}

/// Evaluate a floating-point node in the current call frame.
pub(super) fn eval_f64(
    env: EvalEnv<'_>,
    expr: &ExprF64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    let val = match expr {
        ExprF64::Const(v) => *v,
        ExprF64::Var(slot) => scratch.vars_f64[*slot],
        ExprF64::Param(slot) => scratch.arg_f64[env.frame.f64_base + *slot],
        ExprF64::KeyAt(_) | ExprF64::DataAt { .. } | ExprF64::ScratchAt { .. } => {
            eval_f64_lookup(env, expr, scratch)?
        }
        _ => eval_f64_compound(env, expr, scratch)?,
    };
    ensure_finite(val)
}

fn ensure_finite(val: f64) -> Result<f64, ProgramError> {
    if !val.is_finite() {
        return Err(ProgramError::new(
            "UNSUPPORTED_NON_FINITE",
            "f64 expression evaluated to non-finite value",
        ));
    }
    Ok(val)
}

fn eval_f64_lookup(
    env: EvalEnv<'_>,
    expr: &ExprF64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    match expr {
        ExprF64::KeyAt(idx_expr) => eval_key_f64(env, idx_expr, scratch),
        ExprF64::DataAt { array, index } => eval_data_f64(env, *array, index, scratch),
        ExprF64::ScratchAt { array, index } => eval_scratch_f64(env, *array, index, scratch),
        _ => Ok(0.0),
    }
}

fn eval_key_f64(
    env: EvalEnv<'_>,
    idx_expr: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    let idx = to_index(eval_i64(env, idx_expr, scratch)?, env.keys.len(), "keys")?;
    Ok(env.keys[idx])
}

fn eval_data_f64(
    env: EvalEnv<'_>,
    array: usize,
    index: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    let table = &env.plan.data_f64[array];
    let idx = to_index(eval_i64(env, index, scratch)?, table.len(), "data_f64")?;
    Ok(table[idx])
}

fn eval_scratch_f64(
    env: EvalEnv<'_>,
    array: usize,
    index: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    let len = env.plan.scratch_f64_lens[array];
    let idx = to_index(eval_i64(env, index, scratch)?, len, "scratch_f64")?;
    Ok(scratch.scratch_f64[array][idx])
}

fn eval_f64_compound(
    env: EvalEnv<'_>,
    expr: &ExprF64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    match expr {
        ExprF64::Neg(_) | ExprF64::Abs(_) | ExprF64::FromI64(_) => {
            eval_f64_unary(env, expr, scratch)
        }
        ExprF64::Binary { op, lhs, rhs } => eval_f64_binary(env, *op, lhs, rhs, scratch),
        ExprF64::Select {
            cond,
            then_val,
            else_val,
        } => eval_f64_select(env, cond, then_val, else_val, scratch),
        ExprF64::CallPure {
            func_id,
            f64_args,
            i64_args,
        } => eval_pure_f64(
            env,
            PureCall {
                func_id: *func_id,
                f64_args,
                i64_args,
            },
            scratch,
        ),
        _ => Ok(0.0),
    }
}

fn eval_f64_unary(
    env: EvalEnv<'_>,
    expr: &ExprF64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    match expr {
        ExprF64::Neg(inner) => Ok(-eval_f64(env, inner, scratch)?),
        ExprF64::Abs(inner) => Ok(eval_f64(env, inner, scratch)?.abs()),
        ExprF64::FromI64(inner) => Ok(eval_i64(env, inner, scratch)? as f64),
        _ => Ok(0.0),
    }
}

fn eval_f64_select(
    env: EvalEnv<'_>,
    cond: &ExprBool,
    then_val: &ExprF64,
    else_val: &ExprF64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    let branch = if eval_bool(env, cond, scratch)? {
        then_val
    } else {
        else_val
    };
    eval_f64(env, branch, scratch)
}

fn eval_f64_binary(
    env: EvalEnv<'_>,
    op: BinOpF64,
    lhs: &ExprF64,
    rhs: &ExprF64,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    let a = eval_f64(env, lhs, scratch)?;
    let b = eval_f64(env, rhs, scratch)?;
    eval_f64_op(op, a, b)
}

fn eval_f64_op(op: BinOpF64, a: f64, b: f64) -> Result<f64, ProgramError> {
    match op {
        BinOpF64::Add => Ok(a + b),
        BinOpF64::Sub => Ok(a - b),
        BinOpF64::Mul => Ok(a * b),
        BinOpF64::Div => checked_f64_div(a, b),
        BinOpF64::Min => Ok(a.min(b)),
        BinOpF64::Max => Ok(a.max(b)),
    }
}

fn checked_f64_div(a: f64, b: f64) -> Result<f64, ProgramError> {
    if b == 0.0 {
        return Err(ProgramError::new("DIV_BY_ZERO", "f64 division by zero"));
    }
    Ok(a / b)
}

/// Evaluate an integer node in the current call frame.
pub(super) fn eval_i64(
    env: EvalEnv<'_>,
    expr: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<i64, ProgramError> {
    match expr {
        ExprI64::Const(v) => Ok(*v),
        ExprI64::Var(slot) => Ok(scratch.vars_i64[*slot]),
        ExprI64::Param(slot) => Ok(scratch.arg_i64[env.frame.i64_base + *slot]),
        ExprI64::DataAt { .. } | ExprI64::ScratchAt { .. } => eval_i64_lookup(env, expr, scratch),
        _ => eval_i64_compound(env, expr, scratch),
    }
}

fn eval_i64_lookup(
    env: EvalEnv<'_>,
    expr: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<i64, ProgramError> {
    match expr {
        ExprI64::DataAt { array, index } => {
            let table = &env.plan.data_i64[*array];
            let idx = to_index(eval_i64(env, index, scratch)?, table.len(), "data_i64")?;
            Ok(table[idx])
        }
        ExprI64::ScratchAt { array, index } => {
            let len = env.plan.scratch_i64_lens[*array];
            let idx = to_index(eval_i64(env, index, scratch)?, len, "scratch_i64")?;
            Ok(scratch.scratch_i64[*array][idx])
        }
        _ => Ok(0),
    }
}

fn eval_i64_compound(
    env: EvalEnv<'_>,
    expr: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<i64, ProgramError> {
    match expr {
        ExprI64::Neg(_) | ExprI64::Abs(_) | ExprI64::FloorF64(_) => {
            eval_i64_unary(env, expr, scratch)
        }
        ExprI64::Binary { op, lhs, rhs } => eval_i64_binary(env, *op, lhs, rhs, scratch),
        ExprI64::Select {
            cond,
            then_val,
            else_val,
        } => eval_i64_select(env, cond, then_val, else_val, scratch),
        ExprI64::CallPure {
            func_id,
            f64_args,
            i64_args,
        } => eval_pure_i64(
            env,
            PureCall {
                func_id: *func_id,
                f64_args,
                i64_args,
            },
            scratch,
        ),
        _ => Ok(0),
    }
}

fn eval_i64_unary(
    env: EvalEnv<'_>,
    expr: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<i64, ProgramError> {
    match expr {
        ExprI64::Neg(inner) => checked_integer(eval_i64(env, inner, scratch)?.checked_neg()),
        ExprI64::Abs(inner) => checked_integer(eval_i64(env, inner, scratch)?.checked_abs()),
        ExprI64::FloorF64(inner) => checked_floor(eval_f64(env, inner, scratch)?),
        _ => Ok(0),
    }
}

fn eval_i64_select(
    env: EvalEnv<'_>,
    cond: &ExprBool,
    then_val: &ExprI64,
    else_val: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<i64, ProgramError> {
    let branch = if eval_bool(env, cond, scratch)? {
        then_val
    } else {
        else_val
    };
    eval_i64(env, branch, scratch)
}

fn eval_i64_binary(
    env: EvalEnv<'_>,
    op: BinOpI64,
    lhs: &ExprI64,
    rhs: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<i64, ProgramError> {
    let a = eval_i64(env, lhs, scratch)?;
    let b = eval_i64(env, rhs, scratch)?;
    eval_integer_binary(op, a, b)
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
    match op {
        BinOpI64::Div | BinOpI64::Mod => checked_div_rem(op, lhs, rhs),
        BinOpI64::Add => checked_integer(lhs.checked_add(rhs)),
        BinOpI64::Sub => checked_integer(lhs.checked_sub(rhs)),
        BinOpI64::Mul => checked_integer(lhs.checked_mul(rhs)),
        BinOpI64::Min => Ok(lhs.min(rhs)),
        BinOpI64::Max => Ok(lhs.max(rhs)),
    }
}

fn checked_div_rem(op: BinOpI64, lhs: i64, rhs: i64) -> Result<i64, ProgramError> {
    if rhs == 0 {
        return Err(ProgramError::new(
            "DIV_BY_ZERO",
            "i64 division or remainder by zero",
        ));
    }
    let out = match op {
        BinOpI64::Div => lhs.checked_div(rhs),
        BinOpI64::Mod => lhs.checked_rem(rhs),
        _ => None,
    };
    checked_integer(out)
}

/// Evaluate a Boolean node in the current call frame.
pub(super) fn eval_bool(
    env: EvalEnv<'_>,
    expr: &ExprBool,
    scratch: &mut VmScratch,
) -> Result<bool, ProgramError> {
    match expr {
        ExprBool::Const(v) => Ok(*v),
        ExprBool::Var(slot) => Ok(scratch.vars_bool[*slot]),
        ExprBool::Not(inner) => Ok(!eval_bool(env, inner, scratch)?),
        ExprBool::Logic { op, lhs, rhs } => eval_logic_op(env, *op, lhs, rhs, scratch),
        ExprBool::CmpF64 { .. } | ExprBool::CmpI64 { .. } => eval_bool_cmp(env, expr, scratch),
    }
}

fn eval_bool_cmp(
    env: EvalEnv<'_>,
    expr: &ExprBool,
    scratch: &mut VmScratch,
) -> Result<bool, ProgramError> {
    match expr {
        ExprBool::CmpF64 { op, lhs, rhs } => {
            let a = eval_f64(env, lhs, scratch)?;
            let b = eval_f64(env, rhs, scratch)?;
            Ok(compare_values(*op, a, b))
        }
        ExprBool::CmpI64 { op, lhs, rhs } => {
            let a = eval_i64(env, lhs, scratch)?;
            let b = eval_i64(env, rhs, scratch)?;
            Ok(compare_values(*op, a, b))
        }
        _ => Ok(false),
    }
}

fn eval_logic_op(
    env: EvalEnv<'_>,
    op: LogicOp,
    lhs: &ExprBool,
    rhs: &ExprBool,
    scratch: &mut VmScratch,
) -> Result<bool, ProgramError> {
    let a = eval_bool(env, lhs, scratch)?;
    match op {
        LogicOp::And if !a => Ok(false),
        LogicOp::Or if a => Ok(true),
        LogicOp::And | LogicOp::Or => eval_bool(env, rhs, scratch),
    }
}

fn compare_values<T: PartialOrd>(op: CmpOp, a: T, b: T) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

fn eval_pure_f64(
    env: EvalEnv<'_>,
    call: PureCall<'_>,
    scratch: &mut VmScratch,
) -> Result<f64, ProgramError> {
    let new_frame = push_args(env, call.f64_args, call.i64_args, scratch)?;
    let res = match &env.plan.functions[call.func_id].body {
        PureBody::F64(body) => eval_f64(env.with_frame(new_frame), body, scratch),
        PureBody::I64(_) => Err(ProgramError::new("TYPE_MISMATCH", "expected f64 pure fn")),
    };
    pop_frame(scratch, new_frame);
    res
}

fn eval_pure_i64(
    env: EvalEnv<'_>,
    call: PureCall<'_>,
    scratch: &mut VmScratch,
) -> Result<i64, ProgramError> {
    let new_frame = push_args(env, call.f64_args, call.i64_args, scratch)?;
    let res = match &env.plan.functions[call.func_id].body {
        PureBody::I64(body) => eval_i64(env.with_frame(new_frame), body, scratch),
        PureBody::F64(_) => Err(ProgramError::new("TYPE_MISMATCH", "expected i64 pure fn")),
    };
    pop_frame(scratch, new_frame);
    res
}

fn pop_frame(scratch: &mut VmScratch, frame: CallFrame) {
    scratch.arg_f64.truncate(frame.f64_base);
    scratch.arg_i64.truncate(frame.i64_base);
}

fn push_args(
    env: EvalEnv<'_>,
    f64_args: &[ExprF64],
    i64_args: &[ExprI64],
    scratch: &mut VmScratch,
) -> Result<CallFrame, ProgramError> {
    let f64_base = scratch.arg_f64.len();
    let i64_base = scratch.arg_i64.len();
    for arg in f64_args {
        let val = eval_f64(env, arg, scratch)?;
        scratch.arg_f64.push(val);
    }
    for arg in i64_args {
        let val = eval_i64(env, arg, scratch)?;
        scratch.arg_i64.push(val);
    }
    Ok(CallFrame { f64_base, i64_base })
}
