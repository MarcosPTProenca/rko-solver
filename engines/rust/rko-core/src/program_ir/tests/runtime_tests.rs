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
//! - An explicit iteration cap is normal termination, independent of fuel exhaustion.
//!
//! Inputs/Outputs:
//! - Input: A bounded plan and candidate keys.
//! - Output: Assertions on objective, output, fuel, and feasibility.

use super::*;

#[test]
fn bounded_loop_caps_work_and_exports_float_witness() {
    let mut plan = tour_decoder().plan().clone();
    plan.n_vars_bool = 1;
    plan.scratch_f64_lens = vec![1];
    plan.output_f64_array = Some(0);
    plan.body = vec![
        Stmt::SetBool {
            slot: 0,
            value: ExprBool::Const(true),
        },
        Stmt::WhileBounded {
            cond: ExprBool::Var(0),
            max_steps: 2,
            body: vec![Stmt::RecordViolation {
                amount: ExprF64::Const(1.0),
            }],
        },
        Stmt::If {
            cond: ExprBool::Not(Box::new(ExprBool::Var(0))),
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
    assert_eq!(result.fuel_used, 10);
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
