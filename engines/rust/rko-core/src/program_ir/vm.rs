//! Thread-local VM executing validated `ProgramPlan` instances in Rust.
//!
//! Objective:
//! - Execute typed `DecoderProgramIR` programs natively under `rko_core::problem::Problem`
//!   with deterministic tie-breaking and bounded fuel.
//!
//! Technical approach:
//! - Maintain a thread-local `VmScratch` holding local scalar slots, mutable scratch arrays,
//!   a reusable sort buffer, and flat argument stacks for pure-function calls.
//! - Reset reusable scratch buffers, execute the
//!   validated AST while decrementing the fuel budget, and return the scalar score or full
//!   `DecodedProgramOutcome` witness.
//!
//! Flow (pseudocode):
//! 1. Compile and validate `ProgramPlan` once in `CompiledDecoderProgram::compile`.
//! 2. On `Problem::evaluate(keys)`, borrow thread-local `VmScratch`, reset slots in place,
//!    run statements under `max_fuel`, and return the finite minimization score.
//! 3. On `decode(keys)`, return objective, score, feasibility, violations, fuel, and outputs.
//!
//! Important criteria:
//! - `unsafe` code is forbidden; zero `//` comments.
//! - Deterministic across concurrent worker threads because scratch is thread-local.
//! - Runtime bounds, division-by-zero, non-finite arithmetic, and fuel exhaustion fail cleanly.
//!
//! Inputs/Outputs:
//! - Input: validated `ProgramPlan` and finite random-key slices.
//! - Output: finite scalar score or `DecodedProgramOutcome`.

use crate::problem::Problem;
use crate::program_ir::ir::{
    DecodedProgramOutcome, ExprBool, ExprF64, ExprI64, ProgramError, ProgramPlan, Stmt,
};
use crate::program_ir::validate::validate_plan;
use std::cell::RefCell;

mod expressions;
mod native;

use expressions::{EvalEnv, eval_bool, eval_f64, eval_i64};
use native::exec_native;

fn reset_slice<T: Copy>(buf: &mut Vec<T>, len: usize, zero: T) {
    if buf.len() < len {
        buf.resize(len, zero);
    }
    buf[..len].fill(zero);
}

fn reset_matrix<T: Copy>(rows: &mut Vec<Vec<T>>, lens: &[usize], zero: T) {
    if rows.len() < lens.len() {
        rows.resize_with(lens.len(), Vec::new);
    }
    for (buf, &len) in rows.iter_mut().zip(lens.iter()) {
        reset_slice(buf, len, zero);
    }
}

#[derive(Default)]
struct VmScratch {
    vars_f64: Vec<f64>,
    vars_i64: Vec<i64>,
    vars_bool: Vec<bool>,
    scratch_f64: Vec<Vec<f64>>,
    scratch_i64: Vec<Vec<i64>>,
    sort_buf: Vec<(u64, u32)>,
    arg_f64: Vec<f64>,
    arg_i64: Vec<i64>,
}

impl VmScratch {
    fn prepare(&mut self, plan: &ProgramPlan) {
        reset_slice(&mut self.vars_f64, plan.n_vars_f64, 0.0);
        reset_slice(&mut self.vars_i64, plan.n_vars_i64, 0);
        reset_slice(&mut self.vars_bool, plan.n_vars_bool, false);
        reset_matrix(&mut self.scratch_f64, &plan.scratch_f64_lens, 0.0);
        reset_matrix(&mut self.scratch_i64, &plan.scratch_i64_lens, 0);
        self.arg_f64.clear();
        self.arg_i64.clear();
    }
}

thread_local! {
    static VM_SCRATCH: RefCell<VmScratch> = RefCell::new(VmScratch::default());
}

struct ExecState {
    fuel_used: u64,
    objective: f64,
    explicit_score: Option<f64>,
    feasible: bool,
    max_violation: f64,
    total_violation: f64,
}

impl ExecState {
    fn new() -> Self {
        Self {
            fuel_used: 0,
            objective: 0.0,
            explicit_score: None,
            feasible: true,
            max_violation: 0.0,
            total_violation: 0.0,
        }
    }

    fn consume(&mut self, max_fuel: u64) -> Result<(), ProgramError> {
        self.fuel_used = self.fuel_used.saturating_add(1);
        if self.fuel_used > max_fuel {
            return Err(ProgramError::new(
                "FUEL_EXCEEDED",
                format!("program exceeded max_fuel={max_fuel}"),
            ));
        }
        Ok(())
    }

    fn record_violation(&mut self, amount: f64) -> Result<(), ProgramError> {
        if amount < 0.0 {
            return Err(ProgramError::new(
                "NEGATIVE_VIOLATION",
                "violation amount must be non-negative",
            ));
        }
        if amount > 0.0 {
            self.feasible = false;
            self.max_violation = self.max_violation.max(amount);
            self.total_violation += amount;
        }
        Ok(())
    }

    fn final_score(&self, penalty: f64) -> Result<f64, ProgramError> {
        let score = self
            .explicit_score
            .unwrap_or(self.objective + penalty * self.total_violation);
        if !score.is_finite() || !self.objective.is_finite() {
            return Err(ProgramError::new(
                "UNSUPPORTED_NON_FINITE",
                "program produced a non-finite objective or score",
            ));
        }
        Ok(score)
    }
}

#[derive(Clone, Copy)]
struct CallFrame {
    f64_base: usize,
    i64_base: usize,
}

const EMPTY_FRAME: CallFrame = CallFrame {
    f64_base: 0,
    i64_base: 0,
};

/// Compiled, immutable programmable decoder implementing `rko_core::problem::Problem`.
#[derive(Clone, Debug)]
pub struct CompiledDecoderProgram {
    plan: ProgramPlan,
}

impl CompiledDecoderProgram {
    /// Validate and compile a `ProgramPlan` into a thread-safe native `Problem`.
    pub fn compile(plan: ProgramPlan) -> Result<Self, ProgramError> {
        validate_plan(&plan)?;
        Ok(Self { plan })
    }

    /// Return the immutable validated `ProgramPlan`.
    #[must_use]
    pub fn plan(&self) -> &ProgramPlan {
        &self.plan
    }

    /// Checked scalar evaluation for direct Python or API callers.
    pub fn evaluate_checked(&self, keys: &[f64]) -> Result<f64, ProgramError> {
        validate_keys(keys, self.plan.key_dimension)?;
        VM_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let state = self.run_in_scratch(keys, &mut scratch)?;
            state.final_score(self.plan.infeasibility_penalty)
        })
    }

    /// Execute `keys` and return the complete `DecodedProgramOutcome` witness.
    pub fn decode(&self, keys: &[f64]) -> Result<DecodedProgramOutcome, ProgramError> {
        validate_keys(keys, self.plan.key_dimension)?;
        VM_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let state = self.run_in_scratch(keys, &mut scratch)?;
            let score = state.final_score(self.plan.infeasibility_penalty)?;
            let output_i64 = match self.plan.output_i64_array {
                Some(idx) => scratch.scratch_i64[idx][..self.plan.scratch_i64_lens[idx]].to_vec(),
                None => Vec::new(),
            };
            let output_f64 = match self.plan.output_f64_array {
                Some(idx) => scratch.scratch_f64[idx][..self.plan.scratch_f64_lens[idx]].to_vec(),
                None => Vec::new(),
            };
            Ok(DecodedProgramOutcome {
                objective: state.objective,
                score,
                feasible: state.feasible,
                max_violation: state.max_violation,
                total_violation: state.total_violation,
                fuel_used: state.fuel_used,
                output_i64,
                output_f64,
            })
        })
    }

    /// Execute `keys` and pass the float phenotype slice to a caller-supplied closure directly from thread-local scratch.
    pub fn run_with_output_f64<F>(&self, keys: &[f64], mut consumer: F) -> Result<f64, ProgramError>
    where
        F: FnMut(&[f64], f64, bool) -> f64,
    {
        validate_keys(keys, self.plan.key_dimension)?;
        VM_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let state = self.run_in_scratch(keys, &mut scratch)?;
            let arr_idx = self.plan.output_f64_array.ok_or_else(|| {
                ProgramError::new(
                    "MISSING_OUTPUT_F64",
                    "decoder program does not declare an output_f64_array",
                )
            })?;
            let len = self.plan.scratch_f64_lens[arr_idx];
            let slice = &scratch.scratch_f64[arr_idx][..len];
            Ok(consumer(slice, state.total_violation, state.feasible))
        })
    }

    fn run_in_scratch(
        &self,
        keys: &[f64],
        scratch: &mut VmScratch,
    ) -> Result<ExecState, ProgramError> {
        scratch.prepare(&self.plan);
        let mut state = ExecState::new();
        exec_stmts(&self.plan, keys, &self.plan.body, scratch, &mut state)?;
        Ok(state)
    }
}

impl Problem for CompiledDecoderProgram {
    fn dimension(&self) -> usize {
        self.plan.key_dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.evaluate_checked(keys).unwrap_or(f64::NAN)
    }
}

fn validate_keys(keys: &[f64], expected: usize) -> Result<(), ProgramError> {
    if keys.len() != expected {
        return Err(ProgramError::new(
            "INVALID_DIMENSION",
            format!("expected {expected} keys, got {}", keys.len()),
        ));
    }
    if !keys.iter().all(|v| v.is_finite()) {
        return Err(ProgramError::new(
            "UNSUPPORTED_NON_FINITE",
            "all keys must be finite floats",
        ));
    }
    Ok(())
}

fn to_index(raw: i64, len: usize, label: &str) -> Result<usize, ProgramError> {
    if raw < 0 {
        return Err(ProgramError::new(
            "INDEX_OUT_OF_BOUNDS",
            format!("{label} index {raw} is negative"),
        ));
    }
    let idx = raw as usize;
    if idx >= len {
        return Err(ProgramError::new(
            "INDEX_OUT_OF_BOUNDS",
            format!("{label} index {idx} >= length {len}"),
        ));
    }
    Ok(idx)
}

fn exec_stmts(
    plan: &ProgramPlan,
    keys: &[f64],
    stmts: &[Stmt],
    scratch: &mut VmScratch,
    state: &mut ExecState,
) -> Result<(), ProgramError> {
    for stmt in stmts {
        state.consume(plan.max_fuel)?;
        exec_stmt(plan, keys, stmt, scratch, state)?;
    }
    Ok(())
}

fn exec_stmt(
    plan: &ProgramPlan,
    keys: &[f64],
    stmt: &Stmt,
    scratch: &mut VmScratch,
    state: &mut ExecState,
) -> Result<(), ProgramError> {
    let env = EvalEnv {
        plan,
        keys,
        frame: EMPTY_FRAME,
    };
    match stmt {
        Stmt::SetF64 { .. }
        | Stmt::SetI64 { .. }
        | Stmt::SetBool { .. }
        | Stmt::ScratchSetF64 { .. }
        | Stmt::ScratchSetI64 { .. } => exec_assign_stmt(env, stmt, scratch),
        Stmt::If { .. } | Stmt::ForRange { .. } | Stmt::WhileBounded { .. } => {
            exec_control_stmt(env, stmt, scratch, state)
        }
        Stmt::Native(op) => exec_native(keys, op, scratch),
        Stmt::RecordViolation { .. } | Stmt::SetObjective { .. } | Stmt::SetScore { .. } => {
            exec_outcome_stmt(env, stmt, scratch, state)
        }
    }
}

fn exec_assign_stmt(
    env: EvalEnv<'_>,
    stmt: &Stmt,
    scratch: &mut VmScratch,
) -> Result<(), ProgramError> {
    match stmt {
        Stmt::SetF64 { .. } | Stmt::SetI64 { .. } | Stmt::SetBool { .. } => {
            exec_scalar_stmt(env, stmt, scratch)
        }
        Stmt::ScratchSetF64 { .. } | Stmt::ScratchSetI64 { .. } => {
            exec_scratch_stmt(env, stmt, scratch)
        }
        _ => Ok(()),
    }
}

fn exec_scalar_stmt(
    env: EvalEnv<'_>,
    stmt: &Stmt,
    scratch: &mut VmScratch,
) -> Result<(), ProgramError> {
    match stmt {
        Stmt::SetF64 { slot, value } => {
            scratch.vars_f64[*slot] = eval_f64(env, value, scratch)?;
            Ok(())
        }
        Stmt::SetI64 { slot, value } => {
            scratch.vars_i64[*slot] = eval_i64(env, value, scratch)?;
            Ok(())
        }
        Stmt::SetBool { slot, value } => {
            scratch.vars_bool[*slot] = eval_bool(env, value, scratch)?;
            Ok(())
        }
        _ => Ok(()),
    }
}

fn exec_scratch_stmt(
    env: EvalEnv<'_>,
    stmt: &Stmt,
    scratch: &mut VmScratch,
) -> Result<(), ProgramError> {
    match stmt {
        Stmt::ScratchSetF64 {
            array,
            index,
            value,
        } => exec_scratch_set_f64(env, *array, index, value, scratch),
        Stmt::ScratchSetI64 {
            array,
            index,
            value,
        } => exec_scratch_set_i64(env, *array, index, value, scratch),
        _ => Ok(()),
    }
}

fn exec_scratch_set_f64(
    env: EvalEnv<'_>,
    array: usize,
    index: &ExprI64,
    value: &ExprF64,
    scratch: &mut VmScratch,
) -> Result<(), ProgramError> {
    let idx_raw = eval_i64(env, index, scratch)?;
    let idx = to_index(idx_raw, env.plan.scratch_f64_lens[array], "scratch_f64")?;
    let v = eval_f64(env, value, scratch)?;
    scratch.scratch_f64[array][idx] = v;
    Ok(())
}

fn exec_scratch_set_i64(
    env: EvalEnv<'_>,
    array: usize,
    index: &ExprI64,
    value: &ExprI64,
    scratch: &mut VmScratch,
) -> Result<(), ProgramError> {
    let idx_raw = eval_i64(env, index, scratch)?;
    let idx = to_index(idx_raw, env.plan.scratch_i64_lens[array], "scratch_i64")?;
    let v = eval_i64(env, value, scratch)?;
    scratch.scratch_i64[array][idx] = v;
    Ok(())
}

fn exec_control_stmt(
    env: EvalEnv<'_>,
    stmt: &Stmt,
    scratch: &mut VmScratch,
    state: &mut ExecState,
) -> Result<(), ProgramError> {
    match stmt {
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => exec_if(env, cond, then_body, else_body, scratch, state),
        Stmt::ForRange {
            var_slot,
            start,
            end,
            max_steps,
            body,
        } => exec_for_range(
            env,
            ForRangeSpec {
                var_slot: *var_slot,
                start: eval_i64(env, start, scratch)?,
                stop: eval_i64(env, end, scratch)?,
                max_steps: *max_steps,
                body,
            },
            scratch,
            state,
        ),
        Stmt::WhileBounded {
            cond,
            max_steps,
            body,
        } => exec_while_bounded(env, cond, *max_steps, body, scratch, state),
        _ => Ok(()),
    }
}

fn exec_if(
    env: EvalEnv<'_>,
    cond: &ExprBool,
    then_body: &[Stmt],
    else_body: &[Stmt],
    scratch: &mut VmScratch,
    state: &mut ExecState,
) -> Result<(), ProgramError> {
    let branch = if eval_bool(env, cond, scratch)? {
        then_body
    } else {
        else_body
    };
    exec_stmts(env.plan, env.keys, branch, scratch, state)
}

struct ForRangeSpec<'a> {
    var_slot: usize,
    start: i64,
    stop: i64,
    max_steps: usize,
    body: &'a [Stmt],
}

fn exec_for_range(
    env: EvalEnv<'_>,
    spec: ForRangeSpec<'_>,
    scratch: &mut VmScratch,
    state: &mut ExecState,
) -> Result<(), ProgramError> {
    let mut cur = spec.start;
    let mut steps = 0usize;
    while cur < spec.stop && steps < spec.max_steps {
        state.consume(env.plan.max_fuel)?;
        scratch.vars_i64[spec.var_slot] = cur;
        exec_stmts(env.plan, env.keys, spec.body, scratch, state)?;
        cur += 1;
        steps += 1;
    }
    if cur < spec.stop {
        return Err(ProgramError::new(
            "LOOP_LIMIT_EXCEEDED",
            "for_range requires more than max_steps iterations.",
        ));
    }
    Ok(())
}

fn step_while_body(
    env: EvalEnv<'_>,
    cond: &ExprBool,
    body: &[Stmt],
    scratch: &mut VmScratch,
    state: &mut ExecState,
) -> Result<bool, ProgramError> {
    if !eval_bool(env, cond, scratch)? {
        return Ok(false);
    }
    state.consume(env.plan.max_fuel)?;
    exec_stmts(env.plan, env.keys, body, scratch, state)?;
    Ok(true)
}

fn exec_while_bounded(
    env: EvalEnv<'_>,
    cond: &ExprBool,
    max_steps: usize,
    body: &[Stmt],
    scratch: &mut VmScratch,
    state: &mut ExecState,
) -> Result<(), ProgramError> {
    for _ in 0..max_steps {
        if !step_while_body(env, cond, body, scratch, state)? {
            return Ok(());
        }
    }
    if eval_bool(env, cond, scratch)? {
        return Err(ProgramError::new(
            "LOOP_LIMIT_EXCEEDED",
            "while_bounded requires more than max_steps iterations.",
        ));
    }
    Ok(())
}

fn exec_outcome_stmt(
    env: EvalEnv<'_>,
    stmt: &Stmt,
    scratch: &mut VmScratch,
    state: &mut ExecState,
) -> Result<(), ProgramError> {
    match stmt {
        Stmt::RecordViolation { amount } => {
            let raw = eval_f64(env, amount, scratch)?;
            state.record_violation(raw)
        }
        Stmt::SetObjective { value } => {
            state.objective = eval_f64(env, value, scratch)?;
            Ok(())
        }
        Stmt::SetScore { value } => {
            state.explicit_score = Some(eval_f64(env, value, scratch)?);
            Ok(())
        }
        _ => Ok(()),
    }
}
