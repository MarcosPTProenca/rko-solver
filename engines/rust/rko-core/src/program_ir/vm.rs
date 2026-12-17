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
use crate::program_ir::ir::{DecodedProgramOutcome, NativeOp, ProgramError, ProgramPlan, Stmt};
use crate::program_ir::validate::validate_plan;
use std::cell::RefCell;

mod expressions;

use expressions::{eval_bool, eval_f64, eval_i64};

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
        if self.vars_f64.len() < plan.n_vars_f64 {
            self.vars_f64.resize(plan.n_vars_f64, 0.0);
        }
        self.vars_f64[..plan.n_vars_f64].fill(0.0);

        if self.vars_i64.len() < plan.n_vars_i64 {
            self.vars_i64.resize(plan.n_vars_i64, 0);
        }
        self.vars_i64[..plan.n_vars_i64].fill(0);

        if self.vars_bool.len() < plan.n_vars_bool {
            self.vars_bool.resize(plan.n_vars_bool, false);
        }
        self.vars_bool[..plan.n_vars_bool].fill(false);

        if self.scratch_f64.len() < plan.scratch_f64_lens.len() {
            self.scratch_f64
                .resize_with(plan.scratch_f64_lens.len(), Vec::new);
        }
        for (buf, &len) in self
            .scratch_f64
            .iter_mut()
            .zip(plan.scratch_f64_lens.iter())
        {
            if buf.len() < len {
                buf.resize(len, 0.0);
            }
            buf[..len].fill(0.0);
        }

        if self.scratch_i64.len() < plan.scratch_i64_lens.len() {
            self.scratch_i64
                .resize_with(plan.scratch_i64_lens.len(), Vec::new);
        }
        for (buf, &len) in self
            .scratch_i64
            .iter_mut()
            .zip(plan.scratch_i64_lens.iter())
        {
            if buf.len() < len {
                buf.resize(len, 0);
            }
            buf[..len].fill(0);
        }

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

    /// Execute `keys` and pass the float phenotype slice to a caller-supplied closure without allocating.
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

fn sortable_key(value: f64) -> u64 {
    let bits = (value + 0.0).to_bits();
    if bits & (1_u64 << 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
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
    match stmt {
        Stmt::SetF64 { slot, value } => {
            let v = eval_f64(plan, keys, value, scratch, EMPTY_FRAME)?;
            scratch.vars_f64[*slot] = v;
        }
        Stmt::SetI64 { slot, value } => {
            let v = eval_i64(plan, keys, value, scratch, EMPTY_FRAME)?;
            scratch.vars_i64[*slot] = v;
        }
        Stmt::SetBool { slot, value } => {
            let v = eval_bool(plan, keys, value, scratch, EMPTY_FRAME)?;
            scratch.vars_bool[*slot] = v;
        }
        Stmt::ScratchSetF64 {
            array,
            index,
            value,
        } => {
            let idx_raw = eval_i64(plan, keys, index, scratch, EMPTY_FRAME)?;
            let idx = to_index(idx_raw, plan.scratch_f64_lens[*array], "scratch_f64")?;
            let v = eval_f64(plan, keys, value, scratch, EMPTY_FRAME)?;
            scratch.scratch_f64[*array][idx] = v;
        }
        Stmt::ScratchSetI64 {
            array,
            index,
            value,
        } => {
            let idx_raw = eval_i64(plan, keys, index, scratch, EMPTY_FRAME)?;
            let idx = to_index(idx_raw, plan.scratch_i64_lens[*array], "scratch_i64")?;
            let v = eval_i64(plan, keys, value, scratch, EMPTY_FRAME)?;
            scratch.scratch_i64[*array][idx] = v;
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => {
            if eval_bool(plan, keys, cond, scratch, EMPTY_FRAME)? {
                exec_stmts(plan, keys, then_body, scratch, state)?;
            } else {
                exec_stmts(plan, keys, else_body, scratch, state)?;
            }
        }
        Stmt::ForRange {
            var_slot,
            start,
            end,
            max_steps,
            body,
        } => {
            let mut cur = eval_i64(plan, keys, start, scratch, EMPTY_FRAME)?;
            let stop = eval_i64(plan, keys, end, scratch, EMPTY_FRAME)?;
            let mut steps = 0usize;
            while cur < stop && steps < *max_steps {
                state.consume(plan.max_fuel)?;
                scratch.vars_i64[*var_slot] = cur;
                exec_stmts(plan, keys, body, scratch, state)?;
                cur += 1;
                steps += 1;
            }
            if cur < stop {
                return Err(ProgramError::new(
                    "LOOP_LIMIT_EXCEEDED",
                    "for_range requires more than max_steps iterations.",
                ));
            }
        }
        Stmt::WhileBounded {
            cond,
            max_steps,
            body,
        } => {
            for _ in 0..*max_steps {
                if !eval_bool(plan, keys, cond, scratch, EMPTY_FRAME)? {
                    return Ok(());
                }
                state.consume(plan.max_fuel)?;
                exec_stmts(plan, keys, body, scratch, state)?;
            }
            if eval_bool(plan, keys, cond, scratch, EMPTY_FRAME)? {
                return Err(ProgramError::new(
                    "LOOP_LIMIT_EXCEEDED",
                    "while_bounded requires more than max_steps iterations.",
                ));
            }
        }
        Stmt::Native(op) => exec_native(keys, op, scratch)?,
        Stmt::RecordViolation { amount } => {
            let raw = eval_f64(plan, keys, amount, scratch, EMPTY_FRAME)?;
            state.record_violation(raw)?;
        }
        Stmt::SetObjective { value } => {
            state.objective = eval_f64(plan, keys, value, scratch, EMPTY_FRAME)?;
        }
        Stmt::SetScore { value } => {
            state.explicit_score = Some(eval_f64(plan, keys, value, scratch, EMPTY_FRAME)?);
        }
    }
    Ok(())
}

fn exec_native(keys: &[f64], op: &NativeOp, scratch: &mut VmScratch) -> Result<(), ProgramError> {
    match op {
        NativeOp::SortKeyIndices {
            key_offset,
            len,
            out_scratch_i64,
        } => {
            scratch.sort_buf.clear();
            for i in 0..*len {
                scratch
                    .sort_buf
                    .push((sortable_key(keys[*key_offset + i]), i as u32));
            }
            scratch.sort_buf.sort_unstable();
            let dst = &mut scratch.scratch_i64[*out_scratch_i64][..*len];
            for (slot, &(_, id)) in dst.iter_mut().zip(scratch.sort_buf.iter()) {
                *slot = id as i64;
            }
        }
        NativeOp::SortByScore {
            len,
            score_scratch_f64,
            out_scratch_i64,
        } => {
            scratch.sort_buf.clear();
            let scores = &scratch.scratch_f64[*score_scratch_f64][..*len];
            for (i, &val) in scores.iter().enumerate() {
                if !val.is_finite() {
                    return Err(ProgramError::new(
                        "UNSUPPORTED_NON_FINITE",
                        "SortByScore encountered non-finite score",
                    ));
                }
                scratch.sort_buf.push((sortable_key(val), i as u32));
            }
            scratch.sort_buf.sort_unstable();
            let dst = &mut scratch.scratch_i64[*out_scratch_i64][..*len];
            for (slot, &(_, id)) in dst.iter_mut().zip(scratch.sort_buf.iter()) {
                *slot = id as i64;
            }
        }
        NativeOp::ArgMinMasked {
            len,
            score_scratch_f64,
            mask_scratch_i64,
            out_var_i64,
        } => {
            let scores = &scratch.scratch_f64[*score_scratch_f64][..*len];
            let mask = &scratch.scratch_i64[*mask_scratch_i64][..*len];
            let mut best_idx: i64 = -1;
            let mut best_val = f64::INFINITY;
            for i in 0..*len {
                if mask[i] != 0 {
                    let v = scores[i];
                    if !v.is_finite() {
                        return Err(ProgramError::new(
                            "UNSUPPORTED_NON_FINITE",
                            "ArgMinMasked encountered non-finite score",
                        ));
                    }
                    if best_idx == -1 || v < best_val {
                        best_idx = i as i64;
                        best_val = v;
                    }
                }
            }
            scratch.vars_i64[*out_var_i64] = best_idx;
        }
    }
    Ok(())
}
