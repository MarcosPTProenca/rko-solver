//! Static expression validation helpers for `DecoderProgramIR`.
//!
//! Objective:
//! - Check expression slot bounds, finite constants, parameter scopes, and pure-call types.
//!
//! Technical approach:
//! - Walk typed expression trees through a scoped `Validator` context.
//!
//! Flow (pseudocode):
//! 1. Verify constants and variable/parameter/array slot bounds.
//! 2. Recurse through unary, binary, and conditional child nodes.
//! 3. Validate pure-function existence, return type, arity, and call-graph edges.
//!
//! Important criteria:
//! - Zero `unsafe` code and zero `//` comments; pure functions cannot read mutable state.
//!
//! Inputs/Outputs:
//! - Input: `Validator` scope and typed expression node.
//! - Output: `Ok(())` or coded `ProgramError`.

use super::{FnContext, check_slot};
use crate::program_ir::ir::{ExprBool, ExprF64, ExprI64, ProgramError, ProgramPlan, PureBody};

pub(super) struct Validator<'a> {
    pub(super) plan: &'a ProgramPlan,
    pub(super) ctx: FnContext,
    pub(super) edges: Option<&'a mut Vec<usize>>,
}

struct CallArgs<'a> {
    func_id: usize,
    expect_f64: bool,
    f64_args: &'a [ExprF64],
    i64_args: &'a [ExprI64],
}

impl<'a> Validator<'a> {
    pub(super) fn top_level(plan: &'a ProgramPlan) -> Self {
        Self {
            plan,
            ctx: FnContext {
                in_func: false,
                n_f64_params: 0,
                n_i64_params: 0,
            },
            edges: None,
        }
    }

    fn require_top_level(&self, what: &str) -> Result<(), ProgramError> {
        if self.ctx.in_func {
            return Err(ProgramError::new(
                "IMPURE_FUNCTION",
                format!("pure functions cannot read {what}"),
            ));
        }
        Ok(())
    }

    fn require_in_func(&self) -> Result<(), ProgramError> {
        if !self.ctx.in_func {
            return Err(ProgramError::new(
                "INVALID_PARAM",
                "Param expression used outside a pure function",
            ));
        }
        Ok(())
    }

    pub(super) fn validate_f64(&mut self, expr: &ExprF64) -> Result<(), ProgramError> {
        match expr {
            ExprF64::Const(v) => check_finite(*v),
            ExprF64::Var(slot) => self.check_var_slot(*slot, self.plan.n_vars_f64, "f64 variable"),
            ExprF64::Param(slot) => self.check_param_slot(*slot, self.ctx.n_f64_params, "f64"),
            ExprF64::KeyAt(idx) | ExprF64::FromI64(idx) => self.validate_i64(idx),
            _ => self.validate_f64_compound(expr),
        }
    }

    fn validate_f64_compound(&mut self, expr: &ExprF64) -> Result<(), ProgramError> {
        match expr {
            ExprF64::DataAt { .. } | ExprF64::ScratchAt { .. } => self.validate_f64_array(expr),
            ExprF64::Neg(inner) | ExprF64::Abs(inner) => self.validate_f64(inner),
            ExprF64::Binary { lhs, rhs, .. } => self.validate_f64_pair(lhs, rhs),
            ExprF64::Select {
                cond,
                then_val,
                else_val,
            } => self.validate_f64_select(cond, then_val, else_val),
            ExprF64::CallPure {
                func_id,
                f64_args,
                i64_args,
            } => self.validate_call(CallArgs {
                func_id: *func_id,
                expect_f64: true,
                f64_args,
                i64_args,
            }),
            _ => Ok(()),
        }
    }

    fn validate_f64_array(&mut self, expr: &ExprF64) -> Result<(), ProgramError> {
        match expr {
            ExprF64::DataAt { array, index } => {
                check_slot(*array, self.plan.data_f64.len(), "data f64 array")?;
                self.validate_i64(index)
            }
            ExprF64::ScratchAt { array, index } => {
                self.check_scratch_slot(*array, self.plan.scratch_f64_lens.len(), "f64")?;
                self.validate_i64(index)
            }
            _ => Ok(()),
        }
    }

    fn validate_f64_pair(&mut self, lhs: &ExprF64, rhs: &ExprF64) -> Result<(), ProgramError> {
        self.validate_f64(lhs)?;
        self.validate_f64(rhs)
    }

    fn validate_f64_select(
        &mut self,
        cond: &ExprBool,
        then_val: &ExprF64,
        else_val: &ExprF64,
    ) -> Result<(), ProgramError> {
        self.validate_bool(cond)?;
        self.validate_f64(then_val)?;
        self.validate_f64(else_val)
    }

    pub(super) fn validate_i64(&mut self, expr: &ExprI64) -> Result<(), ProgramError> {
        match expr {
            ExprI64::Const(_) => Ok(()),
            ExprI64::Var(slot) => self.check_var_slot(*slot, self.plan.n_vars_i64, "i64 variable"),
            ExprI64::Param(slot) => self.check_param_slot(*slot, self.ctx.n_i64_params, "i64"),
            ExprI64::Neg(inner) | ExprI64::Abs(inner) => self.validate_i64(inner),
            ExprI64::FloorF64(inner) => self.validate_f64(inner),
            _ => self.validate_i64_compound(expr),
        }
    }

    fn validate_i64_compound(&mut self, expr: &ExprI64) -> Result<(), ProgramError> {
        match expr {
            ExprI64::DataAt { .. } | ExprI64::ScratchAt { .. } => self.validate_i64_array(expr),
            ExprI64::Binary { lhs, rhs, .. } => self.validate_i64_pair(lhs, rhs),
            ExprI64::Select {
                cond,
                then_val,
                else_val,
            } => self.validate_i64_select(cond, then_val, else_val),
            ExprI64::CallPure {
                func_id,
                f64_args,
                i64_args,
            } => self.validate_call(CallArgs {
                func_id: *func_id,
                expect_f64: false,
                f64_args,
                i64_args,
            }),
            _ => Ok(()),
        }
    }

    fn validate_i64_array(&mut self, expr: &ExprI64) -> Result<(), ProgramError> {
        match expr {
            ExprI64::DataAt { array, index } => {
                check_slot(*array, self.plan.data_i64.len(), "data i64 array")?;
                self.validate_i64(index)
            }
            ExprI64::ScratchAt { array, index } => {
                self.check_scratch_slot(*array, self.plan.scratch_i64_lens.len(), "i64")?;
                self.validate_i64(index)
            }
            _ => Ok(()),
        }
    }

    fn validate_i64_pair(&mut self, lhs: &ExprI64, rhs: &ExprI64) -> Result<(), ProgramError> {
        self.validate_i64(lhs)?;
        self.validate_i64(rhs)
    }

    fn validate_i64_select(
        &mut self,
        cond: &ExprBool,
        then_val: &ExprI64,
        else_val: &ExprI64,
    ) -> Result<(), ProgramError> {
        self.validate_bool(cond)?;
        self.validate_i64(then_val)?;
        self.validate_i64(else_val)
    }

    pub(super) fn validate_bool(&mut self, expr: &ExprBool) -> Result<(), ProgramError> {
        match expr {
            ExprBool::Const(_) => Ok(()),
            ExprBool::Var(slot) => {
                self.check_var_slot(*slot, self.plan.n_vars_bool, "bool variable")
            }
            ExprBool::Not(inner) => self.validate_bool(inner),
            ExprBool::Logic { lhs, rhs, .. } => {
                self.validate_bool(lhs)?;
                self.validate_bool(rhs)
            }
            ExprBool::CmpF64 { lhs, rhs, .. } => self.validate_f64_pair(lhs, rhs),
            ExprBool::CmpI64 { lhs, rhs, .. } => self.validate_i64_pair(lhs, rhs),
        }
    }

    fn check_var_slot(&self, slot: usize, limit: usize, label: &str) -> Result<(), ProgramError> {
        self.require_top_level("top-level mutable variables")?;
        check_slot(slot, limit, label)
    }

    fn check_param_slot(&self, slot: usize, limit: usize, kind: &str) -> Result<(), ProgramError> {
        self.require_in_func()?;
        check_slot(slot, limit, &format!("{kind} parameter"))
    }

    fn check_scratch_slot(
        &self,
        array: usize,
        limit: usize,
        kind: &str,
    ) -> Result<(), ProgramError> {
        self.require_top_level("mutable scratch arrays")?;
        check_slot(array, limit, &format!("scratch {kind} array"))
    }

    fn validate_call(&mut self, call: CallArgs<'_>) -> Result<(), ProgramError> {
        let func = self.plan.functions.get(call.func_id).ok_or_else(|| {
            ProgramError::new("INVALID_FUNCTION", "pure function index out of range")
        })?;
        check_call_signature(
            func,
            call.expect_f64,
            call.f64_args.len(),
            call.i64_args.len(),
        )?;
        if let Some(list) = self.edges.as_deref_mut() {
            list.push(call.func_id);
        }
        self.validate_call_args(call.f64_args, call.i64_args)
    }

    fn validate_call_args(
        &mut self,
        f64_args: &[ExprF64],
        i64_args: &[ExprI64],
    ) -> Result<(), ProgramError> {
        for arg in f64_args {
            self.validate_f64(arg)?;
        }
        for arg in i64_args {
            self.validate_i64(arg)?;
        }
        Ok(())
    }
}

fn check_finite(value: f64) -> Result<(), ProgramError> {
    if !value.is_finite() {
        return Err(ProgramError::new(
            "UNSUPPORTED_NON_FINITE",
            "non-finite f64 constant in expression",
        ));
    }
    Ok(())
}

fn check_call_signature(
    func: &crate::program_ir::ir::PureFunction,
    expect_f64: bool,
    n_f64: usize,
    n_i64: usize,
) -> Result<(), ProgramError> {
    let returns_f64 = matches!(func.body, PureBody::F64(_));
    if returns_f64 != expect_f64 {
        return Err(ProgramError::new(
            "TYPE_MISMATCH",
            format!("pure function '{}' return type mismatch", func.name),
        ));
    }
    if n_f64 != func.n_f64_params || n_i64 != func.n_i64_params {
        return Err(ProgramError::new(
            "ARITY_MISMATCH",
            format!("pure function '{}' argument count mismatch", func.name),
        ));
    }
    Ok(())
}
