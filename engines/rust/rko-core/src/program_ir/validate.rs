//! Compile-time static validation for `DecoderProgramIR`.
//!
//! Objective:
//! - Reject malformed plans, out-of-range variable/array/function slots, non-finite
//!   constants, unbounded loops, recursive pure functions, and excessive resource limits
//!   once at compile time before native search begins.
//!
//! Technical approach:
//! - Run 3-color DFS on the pure-function call graph to reject direct or mutual cycles
//!   with `UNSUPPORTED_RECURSION`.
//! - Walk every expression and statement to validate slot indices, parameter arity,
//!   finite numeric constants, positive loop bounds, and valid native op layouts.
//!
//! Flow (pseudocode):
//! 1. Validate schema version, dimensions, finite data arrays, and resource limits.
//! 2. Validate pure function bodies and check call graph acyclicity.
//! 3. Validate all top-level statements and nested blocks.
//!
//! Important criteria:
//! - Zero `unsafe` code; zero `//` comments.
//! - Every rejection carries a stable diagnostic code.
//!
//! Inputs/Outputs:
//! - Input: `&ProgramPlan`.
//! - Output: `Ok(())` or coded `ProgramError`.

use crate::program_ir::ir::{
    ExprBool, ExprF64, ExprI64, NativeOp, PROGRAM_IR_SCHEMA_VERSION, ProgramError, ProgramPlan,
    PureBody, Stmt,
};

/// Maximum permitted pure-function call depth to guarantee bounded stack usage.
pub const MAX_CALL_DEPTH: usize = 16;

/// Validate all static invariants of a `ProgramPlan`.
pub fn validate_plan(plan: &ProgramPlan) -> Result<(), ProgramError> {
    validate_limits(plan)?;
    validate_arrays(plan)?;
    validate_functions(plan)?;
    validate_stmts(plan, &plan.body)
}

fn validate_limits(plan: &ProgramPlan) -> Result<(), ProgramError> {
    if plan.schema_version != PROGRAM_IR_SCHEMA_VERSION {
        return Err(ProgramError::new(
            "UNSUPPORTED_SCHEMA_VERSION",
            format!(
                "expected schema_version={PROGRAM_IR_SCHEMA_VERSION}, got {}",
                plan.schema_version
            ),
        ));
    }
    if plan.key_dimension == 0 {
        return Err(ProgramError::new(
            "INVALID_DIMENSION",
            "key_dimension must be positive",
        ));
    }
    if plan.max_fuel == 0 {
        return Err(ProgramError::new(
            "INVALID_FUEL",
            "max_fuel must be positive",
        ));
    }
    if !plan.infeasibility_penalty.is_finite() || plan.infeasibility_penalty < 0.0 {
        return Err(ProgramError::new(
            "UNSUPPORTED_NON_FINITE",
            "infeasibility_penalty must be finite and non-negative",
        ));
    }
    Ok(())
}

fn validate_arrays(plan: &ProgramPlan) -> Result<(), ProgramError> {
    for (idx, arr) in plan.data_f64.iter().enumerate() {
        if !arr.iter().all(|v| v.is_finite()) {
            return Err(ProgramError::new(
                "UNSUPPORTED_NON_FINITE",
                format!("data_f64[{idx}] contains non-finite value"),
            ));
        }
    }
    if let Some(arr) = plan.output_i64_array
        && arr >= plan.scratch_i64_lens.len()
    {
        return Err(ProgramError::new(
            "INVALID_SLOT",
            "output_i64_array index out of range",
        ));
    }
    if let Some(arr) = plan.output_f64_array
        && arr >= plan.scratch_f64_lens.len()
    {
        return Err(ProgramError::new(
            "INVALID_SLOT",
            "output_f64_array index out of range",
        ));
    }
    Ok(())
}

fn validate_functions(plan: &ProgramPlan) -> Result<(), ProgramError> {
    let n_funcs = plan.functions.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_funcs];
    for (fid, func) in plan.functions.iter().enumerate() {
        let ctx = FnContext {
            in_func: true,
            n_f64_params: func.n_f64_params,
            n_i64_params: func.n_i64_params,
        };
        match &func.body {
            PureBody::F64(expr) => {
                validate_f64(plan, expr, ctx, Some(&mut adj[fid]))?;
            }
            PureBody::I64(expr) => {
                validate_i64(plan, expr, ctx, Some(&mut adj[fid]))?;
            }
        }
    }
    let mut color = vec![0u8; n_funcs];
    for start in 0..n_funcs {
        if color[start] == 0 {
            dfs_cycle(start, &adj, &mut color, 0)?;
        }
    }
    Ok(())
}

fn dfs_cycle(
    node: usize,
    adj: &[Vec<usize>],
    color: &mut [u8],
    depth: usize,
) -> Result<(), ProgramError> {
    if depth > MAX_CALL_DEPTH {
        return Err(ProgramError::new(
            "CALL_DEPTH_EXCEEDED",
            "pure function call depth exceeds maximum limit",
        ));
    }
    color[node] = 1;
    for &next in &adj[node] {
        if color[next] == 1 {
            return Err(ProgramError::new(
                "UNSUPPORTED_RECURSION",
                "recursive pure function call cycle detected",
            ));
        }
        if color[next] == 0 {
            dfs_cycle(next, adj, color, depth + 1)?;
        }
    }
    color[node] = 2;
    Ok(())
}

#[derive(Clone, Copy)]
struct FnContext {
    in_func: bool,
    n_f64_params: usize,
    n_i64_params: usize,
}

const TOP_LEVEL_CTX: FnContext = FnContext {
    in_func: false,
    n_f64_params: 0,
    n_i64_params: 0,
};

fn validate_stmts(plan: &ProgramPlan, stmts: &[Stmt]) -> Result<(), ProgramError> {
    for stmt in stmts {
        validate_stmt(plan, stmt)?;
    }
    Ok(())
}

fn validate_stmt(plan: &ProgramPlan, stmt: &Stmt) -> Result<(), ProgramError> {
    match stmt {
        Stmt::SetF64 { slot, value } => {
            check_slot(*slot, plan.n_vars_f64, "f64 variable")?;
            validate_f64(plan, value, TOP_LEVEL_CTX, None)
        }
        Stmt::SetI64 { slot, value } => {
            check_slot(*slot, plan.n_vars_i64, "i64 variable")?;
            validate_i64(plan, value, TOP_LEVEL_CTX, None)
        }
        Stmt::SetBool { slot, value } => {
            check_slot(*slot, plan.n_vars_bool, "bool variable")?;
            validate_bool(plan, value, TOP_LEVEL_CTX, None)
        }
        Stmt::ScratchSetF64 {
            array,
            index,
            value,
        } => {
            check_slot(*array, plan.scratch_f64_lens.len(), "scratch f64 array")?;
            validate_i64(plan, index, TOP_LEVEL_CTX, None)?;
            validate_f64(plan, value, TOP_LEVEL_CTX, None)
        }
        Stmt::ScratchSetI64 {
            array,
            index,
            value,
        } => {
            check_slot(*array, plan.scratch_i64_lens.len(), "scratch i64 array")?;
            validate_i64(plan, index, TOP_LEVEL_CTX, None)?;
            validate_i64(plan, value, TOP_LEVEL_CTX, None)
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => {
            validate_bool(plan, cond, TOP_LEVEL_CTX, None)?;
            validate_stmts(plan, then_body)?;
            validate_stmts(plan, else_body)
        }
        Stmt::ForRange {
            var_slot,
            start,
            end,
            max_steps,
            body,
        } => {
            check_slot(*var_slot, plan.n_vars_i64, "loop i64 variable")?;
            if *max_steps == 0 {
                return Err(ProgramError::new(
                    "UNSUPPORTED_UNBOUNDED_LOOP",
                    "for_range max_steps must be positive",
                ));
            }
            validate_i64(plan, start, TOP_LEVEL_CTX, None)?;
            validate_i64(plan, end, TOP_LEVEL_CTX, None)?;
            validate_stmts(plan, body)
        }
        Stmt::WhileBounded {
            cond,
            max_steps,
            body,
        } => {
            if *max_steps == 0 {
                return Err(ProgramError::new(
                    "UNSUPPORTED_UNBOUNDED_LOOP",
                    "while_bounded max_steps must be positive",
                ));
            }
            validate_bool(plan, cond, TOP_LEVEL_CTX, None)?;
            validate_stmts(plan, body)
        }
        Stmt::Native(op) => validate_native_op(plan, op),
        Stmt::RecordViolation { amount } => validate_f64(plan, amount, TOP_LEVEL_CTX, None),
        Stmt::SetObjective { value } | Stmt::SetScore { value } => {
            validate_f64(plan, value, TOP_LEVEL_CTX, None)
        }
    }
}

fn validate_native_op(plan: &ProgramPlan, op: &NativeOp) -> Result<(), ProgramError> {
    match op {
        NativeOp::SortKeyIndices {
            key_offset,
            len,
            out_scratch_i64,
        } => {
            if *len == 0 || key_offset.saturating_add(*len) > plan.key_dimension {
                return Err(ProgramError::new(
                    "INVALID_KEY_SLICE",
                    "SortKeyIndices slice exceeds key_dimension",
                ));
            }
            check_slot(
                *out_scratch_i64,
                plan.scratch_i64_lens.len(),
                "scratch i64 array",
            )?;
            if plan.scratch_i64_lens[*out_scratch_i64] < *len {
                return Err(ProgramError::new(
                    "INVALID_SCRATCH_LEN",
                    "SortKeyIndices target scratch array is shorter than len",
                ));
            }
            Ok(())
        }
        NativeOp::SortByScore {
            len,
            score_scratch_f64,
            out_scratch_i64,
        } => {
            check_slot(
                *score_scratch_f64,
                plan.scratch_f64_lens.len(),
                "scratch f64 array",
            )?;
            check_slot(
                *out_scratch_i64,
                plan.scratch_i64_lens.len(),
                "scratch i64 array",
            )?;
            if *len == 0
                || plan.scratch_f64_lens[*score_scratch_f64] < *len
                || plan.scratch_i64_lens[*out_scratch_i64] < *len
            {
                return Err(ProgramError::new(
                    "INVALID_SCRATCH_LEN",
                    "SortByScore scratch arrays are shorter than len",
                ));
            }
            Ok(())
        }
        NativeOp::ArgMinMasked {
            len,
            score_scratch_f64,
            mask_scratch_i64,
            out_var_i64,
        } => {
            check_slot(
                *score_scratch_f64,
                plan.scratch_f64_lens.len(),
                "scratch f64 array",
            )?;
            check_slot(
                *mask_scratch_i64,
                plan.scratch_i64_lens.len(),
                "scratch i64 array",
            )?;
            check_slot(*out_var_i64, plan.n_vars_i64, "i64 variable")?;
            if *len == 0
                || plan.scratch_f64_lens[*score_scratch_f64] < *len
                || plan.scratch_i64_lens[*mask_scratch_i64] < *len
            {
                return Err(ProgramError::new(
                    "INVALID_SCRATCH_LEN",
                    "ArgMinMasked scratch arrays are shorter than len",
                ));
            }
            Ok(())
        }
    }
}

fn validate_f64(
    plan: &ProgramPlan,
    expr: &ExprF64,
    ctx: FnContext,
    mut edges: Option<&mut Vec<usize>>,
) -> Result<(), ProgramError> {
    match expr {
        ExprF64::Const(v) => {
            if !v.is_finite() {
                return Err(ProgramError::new(
                    "UNSUPPORTED_NON_FINITE",
                    "non-finite f64 constant in expression",
                ));
            }
            Ok(())
        }
        ExprF64::Var(slot) => {
            if ctx.in_func {
                return Err(ProgramError::new(
                    "IMPURE_FUNCTION",
                    "pure functions cannot read top-level mutable variables",
                ));
            }
            check_slot(*slot, plan.n_vars_f64, "f64 variable")
        }
        ExprF64::Param(slot) => {
            if !ctx.in_func {
                return Err(ProgramError::new(
                    "INVALID_PARAM",
                    "Param expression used outside a pure function",
                ));
            }
            check_slot(*slot, ctx.n_f64_params, "f64 parameter")
        }
        ExprF64::KeyAt(idx) => validate_i64(plan, idx, ctx, edges),
        ExprF64::DataAt { array, index } => {
            check_slot(*array, plan.data_f64.len(), "data f64 array")?;
            validate_i64(plan, index, ctx, edges)
        }
        ExprF64::ScratchAt { array, index } => {
            if ctx.in_func {
                return Err(ProgramError::new(
                    "IMPURE_FUNCTION",
                    "pure functions cannot read mutable scratch arrays",
                ));
            }
            check_slot(*array, plan.scratch_f64_lens.len(), "scratch f64 array")?;
            validate_i64(plan, index, ctx, edges)
        }
        ExprF64::Neg(inner) | ExprF64::Abs(inner) => validate_f64(plan, inner, ctx, edges),
        ExprF64::FromI64(inner) => validate_i64(plan, inner, ctx, edges),
        ExprF64::Binary { lhs, rhs, .. } => {
            validate_f64(plan, lhs, ctx, edges.as_deref_mut())?;
            validate_f64(plan, rhs, ctx, edges)
        }
        ExprF64::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_bool(plan, cond, ctx, edges.as_deref_mut())?;
            validate_f64(plan, then_val, ctx, edges.as_deref_mut())?;
            validate_f64(plan, else_val, ctx, edges)
        }
        ExprF64::CallPure {
            func_id,
            f64_args,
            i64_args,
        } => validate_call(plan, *func_id, true, f64_args, i64_args, ctx, edges),
    }
}

fn validate_i64(
    plan: &ProgramPlan,
    expr: &ExprI64,
    ctx: FnContext,
    mut edges: Option<&mut Vec<usize>>,
) -> Result<(), ProgramError> {
    match expr {
        ExprI64::Const(_) => Ok(()),
        ExprI64::Var(slot) => {
            if ctx.in_func {
                return Err(ProgramError::new(
                    "IMPURE_FUNCTION",
                    "pure functions cannot read top-level mutable variables",
                ));
            }
            check_slot(*slot, plan.n_vars_i64, "i64 variable")
        }
        ExprI64::Param(slot) => {
            if !ctx.in_func {
                return Err(ProgramError::new(
                    "INVALID_PARAM",
                    "Param expression used outside a pure function",
                ));
            }
            check_slot(*slot, ctx.n_i64_params, "i64 parameter")
        }
        ExprI64::DataAt { array, index } => {
            check_slot(*array, plan.data_i64.len(), "data i64 array")?;
            validate_i64(plan, index, ctx, edges)
        }
        ExprI64::ScratchAt { array, index } => {
            if ctx.in_func {
                return Err(ProgramError::new(
                    "IMPURE_FUNCTION",
                    "pure functions cannot read mutable scratch arrays",
                ));
            }
            check_slot(*array, plan.scratch_i64_lens.len(), "scratch i64 array")?;
            validate_i64(plan, index, ctx, edges)
        }
        ExprI64::Neg(inner) | ExprI64::Abs(inner) => validate_i64(plan, inner, ctx, edges),
        ExprI64::FloorF64(inner) => validate_f64(plan, inner, ctx, edges),
        ExprI64::Binary { lhs, rhs, .. } => {
            validate_i64(plan, lhs, ctx, edges.as_deref_mut())?;
            validate_i64(plan, rhs, ctx, edges)
        }
        ExprI64::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_bool(plan, cond, ctx, edges.as_deref_mut())?;
            validate_i64(plan, then_val, ctx, edges.as_deref_mut())?;
            validate_i64(plan, else_val, ctx, edges)
        }
        ExprI64::CallPure {
            func_id,
            f64_args,
            i64_args,
        } => validate_call(plan, *func_id, false, f64_args, i64_args, ctx, edges),
    }
}

fn validate_bool(
    plan: &ProgramPlan,
    expr: &ExprBool,
    ctx: FnContext,
    mut edges: Option<&mut Vec<usize>>,
) -> Result<(), ProgramError> {
    match expr {
        ExprBool::Const(_) => Ok(()),
        ExprBool::Var(slot) => {
            if ctx.in_func {
                return Err(ProgramError::new(
                    "IMPURE_FUNCTION",
                    "pure functions cannot read top-level mutable variables",
                ));
            }
            check_slot(*slot, plan.n_vars_bool, "bool variable")
        }
        ExprBool::Not(inner) => validate_bool(plan, inner, ctx, edges),
        ExprBool::Logic { lhs, rhs, .. } => {
            validate_bool(plan, lhs, ctx, edges.as_deref_mut())?;
            validate_bool(plan, rhs, ctx, edges)
        }
        ExprBool::CmpF64 { lhs, rhs, .. } => {
            validate_f64(plan, lhs, ctx, edges.as_deref_mut())?;
            validate_f64(plan, rhs, ctx, edges)
        }
        ExprBool::CmpI64 { lhs, rhs, .. } => {
            validate_i64(plan, lhs, ctx, edges.as_deref_mut())?;
            validate_i64(plan, rhs, ctx, edges)
        }
    }
}

fn validate_call(
    plan: &ProgramPlan,
    func_id: usize,
    expect_f64: bool,
    f64_args: &[ExprF64],
    i64_args: &[ExprI64],
    ctx: FnContext,
    mut edges: Option<&mut Vec<usize>>,
) -> Result<(), ProgramError> {
    let func = plan
        .functions
        .get(func_id)
        .ok_or_else(|| ProgramError::new("INVALID_FUNCTION", "pure function index out of range"))?;
    let returns_f64 = matches!(func.body, PureBody::F64(_));
    if returns_f64 != expect_f64 {
        return Err(ProgramError::new(
            "TYPE_MISMATCH",
            format!("pure function '{}' return type mismatch", func.name),
        ));
    }
    if f64_args.len() != func.n_f64_params || i64_args.len() != func.n_i64_params {
        return Err(ProgramError::new(
            "ARITY_MISMATCH",
            format!("pure function '{}' argument count mismatch", func.name),
        ));
    }
    if let Some(list) = edges.as_deref_mut() {
        list.push(func_id);
    }
    for arg in f64_args {
        validate_f64(plan, arg, ctx, edges.as_deref_mut())?;
    }
    for arg in i64_args {
        validate_i64(plan, arg, ctx, edges.as_deref_mut())?;
    }
    Ok(())
}

fn check_slot(slot: usize, limit: usize, kind: &str) -> Result<(), ProgramError> {
    if slot >= limit {
        return Err(ProgramError::new(
            "INVALID_SLOT",
            format!("{kind} slot {slot} out of range (limit {limit})"),
        ));
    }
    Ok(())
}
