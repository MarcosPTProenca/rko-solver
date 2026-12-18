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
//! - Walk every statement and expression to validate slot indices, parameter arity,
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
    PureBody, PureFunction, Stmt,
};

mod expressions;

use expressions::Validator;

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
    validate_output_slots(plan)
}

fn validate_output_slots(plan: &ProgramPlan) -> Result<(), ProgramError> {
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
        validate_function_decl(plan, func, &mut adj[fid])?;
    }
    let mut color = vec![0u8; n_funcs];
    for start in 0..n_funcs {
        if color[start] == 0 {
            dfs_cycle(start, &adj, &mut color, 0)?;
        }
    }
    Ok(())
}

fn validate_function_decl(
    plan: &ProgramPlan,
    func: &PureFunction,
    edges: &mut Vec<usize>,
) -> Result<(), ProgramError> {
    let ctx = FnContext {
        in_func: true,
        n_f64_params: func.n_f64_params,
        n_i64_params: func.n_i64_params,
    };
    let mut validator = Validator {
        plan,
        ctx,
        edges: Some(edges),
    };
    match &func.body {
        PureBody::F64(expr) => validator.validate_f64(expr),
        PureBody::I64(expr) => validator.validate_i64(expr),
    }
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

fn validate_stmts(plan: &ProgramPlan, stmts: &[Stmt]) -> Result<(), ProgramError> {
    for stmt in stmts {
        validate_stmt(plan, stmt)?;
    }
    Ok(())
}

fn validate_stmt(plan: &ProgramPlan, stmt: &Stmt) -> Result<(), ProgramError> {
    match stmt {
        Stmt::SetF64 { .. }
        | Stmt::SetI64 { .. }
        | Stmt::SetBool { .. }
        | Stmt::ScratchSetF64 { .. }
        | Stmt::ScratchSetI64 { .. } => validate_assign_stmt(plan, stmt),
        Stmt::If { .. } | Stmt::ForRange { .. } | Stmt::WhileBounded { .. } => {
            validate_control_stmt(plan, stmt)
        }
        Stmt::Native(op) => validate_native_op(plan, op),
        Stmt::RecordViolation { amount }
        | Stmt::SetObjective { value: amount }
        | Stmt::SetScore { value: amount } => Validator::top_level(plan).validate_f64(amount),
    }
}

fn validate_assign_stmt(plan: &ProgramPlan, stmt: &Stmt) -> Result<(), ProgramError> {
    match stmt {
        Stmt::SetF64 { .. } | Stmt::SetI64 { .. } | Stmt::SetBool { .. } => {
            validate_scalar_assign(plan, stmt)
        }
        Stmt::ScratchSetF64 { .. } | Stmt::ScratchSetI64 { .. } => {
            validate_scratch_assign(plan, stmt)
        }
        _ => Ok(()),
    }
}

fn validate_scalar_assign(plan: &ProgramPlan, stmt: &Stmt) -> Result<(), ProgramError> {
    let mut v = Validator::top_level(plan);
    match stmt {
        Stmt::SetF64 { slot, value } => {
            check_slot(*slot, plan.n_vars_f64, "f64 variable")?;
            v.validate_f64(value)
        }
        Stmt::SetI64 { slot, value } => {
            check_slot(*slot, plan.n_vars_i64, "i64 variable")?;
            v.validate_i64(value)
        }
        Stmt::SetBool { slot, value } => {
            check_slot(*slot, plan.n_vars_bool, "bool variable")?;
            v.validate_bool(value)
        }
        _ => Ok(()),
    }
}

fn validate_scratch_assign(plan: &ProgramPlan, stmt: &Stmt) -> Result<(), ProgramError> {
    let mut v = Validator::top_level(plan);
    match stmt {
        Stmt::ScratchSetF64 {
            array,
            index,
            value,
        } => validate_scratch_set_f64(plan, &mut v, *array, index, value),
        Stmt::ScratchSetI64 {
            array,
            index,
            value,
        } => validate_scratch_set_i64(plan, &mut v, *array, index, value),
        _ => Ok(()),
    }
}

fn validate_scratch_set_f64(
    plan: &ProgramPlan,
    v: &mut Validator<'_>,
    array: usize,
    index: &ExprI64,
    value: &ExprF64,
) -> Result<(), ProgramError> {
    check_slot(array, plan.scratch_f64_lens.len(), "scratch f64 array")?;
    v.validate_i64(index)?;
    v.validate_f64(value)
}

fn validate_scratch_set_i64(
    plan: &ProgramPlan,
    v: &mut Validator<'_>,
    array: usize,
    index: &ExprI64,
    value: &ExprI64,
) -> Result<(), ProgramError> {
    check_slot(array, plan.scratch_i64_lens.len(), "scratch i64 array")?;
    v.validate_i64(index)?;
    v.validate_i64(value)
}

fn validate_control_stmt(plan: &ProgramPlan, stmt: &Stmt) -> Result<(), ProgramError> {
    match stmt {
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => validate_if_stmt(plan, cond, then_body, else_body),
        Stmt::ForRange {
            var_slot,
            start,
            end,
            max_steps,
            body,
        } => validate_for_stmt(plan, *var_slot, start, end, *max_steps, body),
        Stmt::WhileBounded {
            cond,
            max_steps,
            body,
        } => validate_while_stmt(plan, cond, *max_steps, body),
        _ => Ok(()),
    }
}

fn validate_if_stmt(
    plan: &ProgramPlan,
    cond: &ExprBool,
    then_body: &[Stmt],
    else_body: &[Stmt],
) -> Result<(), ProgramError> {
    Validator::top_level(plan).validate_bool(cond)?;
    validate_stmts(plan, then_body)?;
    validate_stmts(plan, else_body)
}

fn validate_for_stmt(
    plan: &ProgramPlan,
    var_slot: usize,
    start: &ExprI64,
    end: &ExprI64,
    max_steps: usize,
    body: &[Stmt],
) -> Result<(), ProgramError> {
    check_slot(var_slot, plan.n_vars_i64, "loop i64 variable")?;
    check_positive_steps(max_steps, "for_range")?;
    let mut v = Validator::top_level(plan);
    v.validate_i64(start)?;
    v.validate_i64(end)?;
    validate_stmts(plan, body)
}

fn validate_while_stmt(
    plan: &ProgramPlan,
    cond: &ExprBool,
    max_steps: usize,
    body: &[Stmt],
) -> Result<(), ProgramError> {
    check_positive_steps(max_steps, "while_bounded")?;
    Validator::top_level(plan).validate_bool(cond)?;
    validate_stmts(plan, body)
}

fn check_positive_steps(max_steps: usize, kind: &str) -> Result<(), ProgramError> {
    if max_steps == 0 {
        return Err(ProgramError::new(
            "UNSUPPORTED_UNBOUNDED_LOOP",
            format!("{kind} max_steps must be positive"),
        ));
    }
    Ok(())
}

fn validate_native_op(plan: &ProgramPlan, op: &NativeOp) -> Result<(), ProgramError> {
    match op {
        NativeOp::SortKeyIndices {
            key_offset,
            len,
            out_scratch_i64,
        } => validate_sort_key_indices(plan, *key_offset, *len, *out_scratch_i64),
        NativeOp::SortByScore {
            len,
            score_scratch_f64,
            out_scratch_i64,
        } => validate_sort_by_score(plan, *len, *score_scratch_f64, *out_scratch_i64),
        NativeOp::ArgMinMasked {
            len,
            score_scratch_f64,
            mask_scratch_i64,
            out_var_i64,
        } => validate_argmin_masked(
            plan,
            *len,
            *score_scratch_f64,
            *mask_scratch_i64,
            *out_var_i64,
        ),
    }
}

fn validate_sort_key_indices(
    plan: &ProgramPlan,
    key_offset: usize,
    len: usize,
    out_scratch_i64: usize,
) -> Result<(), ProgramError> {
    if len == 0 || key_offset.saturating_add(len) > plan.key_dimension {
        return Err(ProgramError::new(
            "INVALID_KEY_SLICE",
            "SortKeyIndices slice exceeds key_dimension",
        ));
    }
    check_slot(
        out_scratch_i64,
        plan.scratch_i64_lens.len(),
        "scratch i64 array",
    )?;
    if plan.scratch_i64_lens[out_scratch_i64] < len {
        return Err(ProgramError::new(
            "INVALID_SCRATCH_LEN",
            "SortKeyIndices target scratch array is shorter than len",
        ));
    }
    Ok(())
}

fn validate_sort_by_score(
    plan: &ProgramPlan,
    len: usize,
    score_scratch_f64: usize,
    out_scratch_i64: usize,
) -> Result<(), ProgramError> {
    check_slot(
        score_scratch_f64,
        plan.scratch_f64_lens.len(),
        "scratch f64 array",
    )?;
    check_slot(
        out_scratch_i64,
        plan.scratch_i64_lens.len(),
        "scratch i64 array",
    )?;
    if len == 0
        || plan.scratch_f64_lens[score_scratch_f64] < len
        || plan.scratch_i64_lens[out_scratch_i64] < len
    {
        return Err(ProgramError::new(
            "INVALID_SCRATCH_LEN",
            "SortByScore scratch arrays are shorter than len",
        ));
    }
    Ok(())
}

fn validate_argmin_masked(
    plan: &ProgramPlan,
    len: usize,
    score_scratch_f64: usize,
    mask_scratch_i64: usize,
    out_var_i64: usize,
) -> Result<(), ProgramError> {
    check_slot(
        score_scratch_f64,
        plan.scratch_f64_lens.len(),
        "scratch f64 array",
    )?;
    check_slot(
        mask_scratch_i64,
        plan.scratch_i64_lens.len(),
        "scratch i64 array",
    )?;
    check_slot(out_var_i64, plan.n_vars_i64, "i64 variable")?;
    if len == 0
        || plan.scratch_f64_lens[score_scratch_f64] < len
        || plan.scratch_i64_lens[mask_scratch_i64] < len
    {
        return Err(ProgramError::new(
            "INVALID_SCRATCH_LEN",
            "ArgMinMasked scratch arrays are shorter than len",
        ));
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
