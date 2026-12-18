//! Runtime conformance tests for bounded decoder execution.
//!
//! Objective:
//! - Check loop limits, mutable state, and the native output consumer.
//!
//! Technical approach:
//! - Run a small program and compute its output and fuel count by hand.
//!
//! Flow (pseudocode):
//! 1. Declare output and mutable slots.
//! 2. Run a capped loop and write the result through a conditional.
//! 3. Decode and consume the output, checking both paths.
//!
//! Important criteria:
//! - A loop that completes on its final allowed iteration retains its full output.
//!
//! Inputs/Outputs:
//! - Input: A bounded plan and candidate keys.
//! - Output: Assertions on objective, output, fuel, and feasibility.

use super::*;

/// Check hand-computed fuel, violations, and output consumer on a bounded while loop.
///
/// Fuel breakdown: 5 top-level statements (`SetI64`, `WhileBounded`, `If`, `ScratchSetF64`,
/// `SetScore`), plus 2 loop iterations each charging 1 iteration step and 2 body statements
/// (`RecordViolation`, `SetI64`), plus 1 `else_body` statement (`SetObjective`), totaling
/// `5 + 2 * (1 + 2) + 1 = 12`. Two `RecordViolation(1.0)` steps produce `total_violation = 2.0`,
/// and the consumer computes `output[0] + total_violation = 2.5 + 2.0 = 4.5`.
#[test]
fn bounded_loop_caps_work_and_exports_float_witness() {
    let mut plan = tour_decoder().plan().clone();
    plan.n_vars_i64 = 1;
    plan.scratch_f64_lens = vec![1];
    plan.output_f64_array = Some(0);
    plan.body = vec![
        Stmt::SetI64 {
            slot: 0,
            value: ExprI64::Const(2),
        },
        Stmt::WhileBounded {
            cond: ExprBool::CmpI64 {
                op: CmpOp::Gt,
                lhs: Box::new(ExprI64::Var(0)),
                rhs: Box::new(ExprI64::Const(0)),
            },
            max_steps: 2,
            body: vec![
                Stmt::RecordViolation {
                    amount: ExprF64::Const(1.0),
                },
                Stmt::SetI64 {
                    slot: 0,
                    value: ExprI64::Binary {
                        op: BinOpI64::Sub,
                        lhs: Box::new(ExprI64::Var(0)),
                        rhs: Box::new(ExprI64::Const(1)),
                    },
                },
            ],
        },
        Stmt::If {
            cond: ExprBool::Not(Box::new(ExprBool::Const(true))),
            then_body: vec![Stmt::SetObjective {
                value: ExprF64::Const(99.0),
            }],
            else_body: vec![Stmt::SetObjective {
                value: ExprF64::Const(5.0),
            }],
        },
        Stmt::ScratchSetF64 {
            array: 0,
            index: ExprI64::Const(0),
            value: ExprF64::Const(2.5),
        },
        Stmt::SetScore {
            value: ExprF64::ScratchAt {
                array: 0,
                index: Box::new(ExprI64::Const(0)),
            },
        },
    ];
    let program = CompiledDecoderProgram::compile(plan).unwrap();
    let keys = [0.0; 4];
    let result = program.decode(&keys).unwrap();
    assert_eq!(result.objective, 5.0);
    assert_eq!(result.score, 2.5);
    assert_eq!(result.fuel_used, 12);
    assert_eq!(result.max_violation, 1.0);
    assert_eq!(result.total_violation, 2.0);
    assert_eq!(result.output_f64, [2.5]);
    assert!(!result.feasible);
    let consumed = program.run_with_output_f64(&keys, |output, violation, feasible| {
        assert!(!feasible);
        output[0] + violation
    });
    assert_eq!(consumed.unwrap(), 4.5);
}

/// Reject both loop forms before they can publish a truncated score.
#[test]
fn rejects_loops_that_need_an_extra_iteration() {
    for stmt in [
        Stmt::ForRange {
            var_slot: 0,
            start: ExprI64::Const(0),
            end: ExprI64::Const(3),
            max_steps: 2,
            body: Vec::new(),
        },
        Stmt::WhileBounded {
            cond: ExprBool::Const(true),
            max_steps: 2,
            body: Vec::new(),
        },
    ] {
        let mut plan = tour_decoder().plan().clone();
        plan.n_vars_i64 = 1;
        plan.body = vec![stmt];
        let program = CompiledDecoderProgram::compile(plan).unwrap();
        assert_eq!(
            program.decode(&[0.0; 4]).unwrap_err().code,
            "LOOP_LIMIT_EXCEEDED"
        );
    }
}

#[test]
fn reports_negative_and_upper_bound_array_indices() {
    let valid = tour_decoder();
    for index in [-1, 4] {
        let mut plan = valid.plan().clone();
        plan.body = vec![Stmt::ScratchSetI64 {
            array: 0,
            index: ExprI64::Const(index),
            value: ExprI64::Const(0),
        }];
        let program = CompiledDecoderProgram::compile(plan).unwrap();
        assert_eq!(
            program.decode(&[0.0; 4]).unwrap_err().code,
            "INDEX_OUT_OF_BOUNDS"
        );
    }
}

/// Exercise SortByScore, ArgMinMasked, logic short-circuiting, and float division errors.
#[test]
fn native_kernels_and_checked_float_diagnostics_work_end_to_end() {
    let mut plan = tour_decoder().plan().clone();
    plan.functions.clear();
    plan.n_vars_f64 = 1;
    plan.n_vars_i64 = 1;
    plan.scratch_f64_lens = vec![3];
    plan.scratch_i64_lens = vec![3, 3];
    plan.output_i64_array = Some(0);
    plan.output_f64_array = Some(0);
    plan.body = vec![
        Stmt::ScratchSetF64 {
            array: 0,
            index: ExprI64::Const(0),
            value: ExprF64::FromI64(Box::new(ExprI64::Const(5))),
        },
        Stmt::ScratchSetF64 {
            array: 0,
            index: ExprI64::Const(1),
            value: ExprF64::Const(1.5),
        },
        Stmt::ScratchSetF64 {
            array: 0,
            index: ExprI64::Const(2),
            value: ExprF64::Neg(Box::new(ExprF64::Abs(Box::new(ExprF64::Const(-2.0))))),
        },
        Stmt::ScratchSetI64 {
            array: 1,
            index: ExprI64::Const(0),
            value: ExprI64::Const(1),
        },
        Stmt::ScratchSetI64 {
            array: 1,
            index: ExprI64::Const(1),
            value: ExprI64::Const(1),
        },
        Stmt::Native(NativeOp::SortByScore {
            len: 3,
            score_scratch_f64: 0,
            out_scratch_i64: 0,
        }),
        Stmt::Native(NativeOp::ArgMinMasked {
            len: 3,
            score_scratch_f64: 0,
            mask_scratch_i64: 1,
            out_var_i64: 0,
        }),
        Stmt::SetObjective {
            value: ExprF64::Select {
                cond: Box::new(ExprBool::Logic {
                    op: LogicOp::And,
                    lhs: Box::new(ExprBool::CmpF64 {
                        op: CmpOp::Eq,
                        lhs: Box::new(ExprF64::KeyAt(Box::new(ExprI64::Const(0)))),
                        rhs: Box::new(ExprF64::Const(0.5)),
                    }),
                    rhs: Box::new(ExprBool::CmpF64 {
                        op: CmpOp::Le,
                        lhs: Box::new(ExprF64::Const(1.0)),
                        rhs: Box::new(ExprF64::Const(2.0)),
                    }),
                }),
                then_val: Box::new(ExprF64::FromI64(Box::new(ExprI64::Var(0)))),
                else_val: Box::new(ExprF64::Const(99.0)),
            },
        },
    ];
    let compiled = CompiledDecoderProgram::compile(plan.clone()).unwrap();
    let out = compiled.decode(&[0.5, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(out.output_i64, vec![2, 1, 0]);
    assert_eq!(out.objective, 1.0);

    let mut div_zero = plan.clone();
    div_zero.body = vec![Stmt::SetObjective {
        value: ExprF64::Binary {
            op: BinOpF64::Div,
            lhs: Box::new(ExprF64::Const(1.0)),
            rhs: Box::new(ExprF64::Const(0.0)),
        },
    }];
    let err = CompiledDecoderProgram::compile(div_zero)
        .unwrap()
        .decode(&[0.0; 4])
        .unwrap_err();
    assert_eq!(err.code, "DIV_BY_ZERO");

    let mut bad_score = plan;
    bad_score.body = vec![
        Stmt::ScratchSetF64 {
            array: 0,
            index: ExprI64::Const(0),
            value: ExprF64::Binary {
                op: BinOpF64::Mul,
                lhs: Box::new(ExprF64::Const(1e308)),
                rhs: Box::new(ExprF64::Const(10.0)),
            },
        },
        Stmt::Native(NativeOp::SortByScore {
            len: 3,
            score_scratch_f64: 0,
            out_scratch_i64: 0,
        }),
    ];
    let overflow_err = CompiledDecoderProgram::compile(bad_score)
        .unwrap()
        .decode(&[0.0; 4])
        .unwrap_err();
    assert_eq!(overflow_err.code, "UNSUPPORTED_NON_FINITE");
}

/// Check that scratch written before a runtime error is cleared before reuse.
#[test]
fn clears_decoder_scratch_after_runtime_error() {
    let mut plan = tour_decoder().plan().clone();
    plan.n_vars_f64 = 1;
    plan.scratch_f64_lens = vec![1];
    plan.body = vec![
        Stmt::SetObjective {
            value: ExprF64::ScratchAt {
                array: 0,
                index: Box::new(ExprI64::Const(0)),
            },
        },
        Stmt::ScratchSetF64 {
            array: 0,
            index: ExprI64::Const(0),
            value: ExprF64::Const(42.0),
        },
        Stmt::SetF64 {
            slot: 0,
            value: ExprF64::Binary {
                op: BinOpF64::Div,
                lhs: Box::new(ExprF64::Const(1.0)),
                rhs: Box::new(ExprF64::KeyAt(Box::new(ExprI64::Const(0)))),
            },
        },
    ];
    let program = CompiledDecoderProgram::compile(plan).unwrap();
    assert_eq!(
        program.evaluate_checked(&[0.0; 4]).unwrap_err().code,
        "DIV_BY_ZERO"
    );
    assert_eq!(program.evaluate_checked(&[0.5; 4]).unwrap(), 0.0);
}
