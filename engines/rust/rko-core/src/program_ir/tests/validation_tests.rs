//! Native decoder plan validation tests.
//!
//! Objective:
//! - Verify that invalid plans fail compilation with stable diagnostic codes.
//!
//! Technical approach:
//! - Modify individual limits and statements in a known valid tour program.
//!
//! Flow (pseudocode):
//! 1. Clone the valid plan.
//! 2. Apply a malformed limit, output, or statement.
//! 3. Compile and verify the diagnostic.
//!
//! Important criteria:
//! - Cover malformed payloads at the public compiler boundary.
//!
//! Inputs/Outputs:
//! - Input: Plan mutations and invalid statement trees.
//! - Output: Assertions on named diagnostics.

use super::*;

type PlanCase = (fn(&mut ProgramPlan), &'static str);

#[test]
fn rejects_invalid_metadata_with_named_diagnostics() {
    let cases: &[PlanCase] = &[
        (|p| p.schema_version += 1, "UNSUPPORTED_SCHEMA_VERSION"),
        (|p| p.key_dimension = 0, "INVALID_DIMENSION"),
        (|p| p.max_fuel = 0, "INVALID_FUEL"),
        (|p| p.infeasibility_penalty = -1.0, "INVALID_PENALTY"),
        (|p| p.infeasibility_penalty = f64::NAN, "INVALID_PENALTY"),
        (|p| p.data_f64[0][0] = f64::NAN, "UNSUPPORTED_NON_FINITE"),
        (|p| p.output_i64_array = Some(1), "INVALID_SLOT"),
        (|p| p.output_f64_array = Some(0), "INVALID_SLOT"),
    ];
    let valid = tour_decoder();
    for (mutate, diagnostic) in cases {
        let mut plan = valid.plan().clone();
        mutate(&mut plan);
        assert_eq!(
            CompiledDecoderProgram::compile(plan).unwrap_err().code,
            *diagnostic
        );
    }
}

#[test]
fn rejects_invalid_statements_even_when_unreachable() {
    let cases = [
        (
            Stmt::SetF64 {
                slot: 1,
                value: ExprF64::Const(0.0),
            },
            "INVALID_SLOT",
        ),
        (
            Stmt::SetI64 {
                slot: 3,
                value: ExprI64::Const(0),
            },
            "INVALID_SLOT",
        ),
        (
            Stmt::SetBool {
                slot: 0,
                value: ExprBool::Const(false),
            },
            "INVALID_SLOT",
        ),
        (
            Stmt::SetScore {
                value: ExprF64::Const(f64::NAN),
            },
            "UNSUPPORTED_NON_FINITE",
        ),
        (
            Stmt::ScratchSetF64 {
                array: 0,
                index: ExprI64::Const(0),
                value: ExprF64::Const(0.0),
            },
            "INVALID_SLOT",
        ),
        (
            Stmt::ScratchSetI64 {
                array: 1,
                index: ExprI64::Const(0),
                value: ExprI64::Const(0),
            },
            "INVALID_SLOT",
        ),
        (
            Stmt::ForRange {
                var_slot: 0,
                start: ExprI64::Const(0),
                end: ExprI64::Const(1),
                max_steps: 0,
                body: vec![],
            },
            "UNSUPPORTED_UNBOUNDED_LOOP",
        ),
        (
            Stmt::Native(NativeOp::SortKeyIndices {
                key_offset: 3,
                len: 2,
                out_scratch_i64: 0,
            }),
            "INVALID_KEY_SLICE",
        ),
    ];
    let valid = tour_decoder();
    for (stmt, diagnostic) in cases {
        let mut plan = valid.plan().clone();
        plan.body.push(Stmt::If {
            cond: ExprBool::Const(false),
            then_body: vec![stmt],
            else_body: vec![],
        });
        assert_eq!(
            CompiledDecoderProgram::compile(plan).unwrap_err().code,
            diagnostic
        );
    }
}

#[test]
fn rejects_missing_output_bad_keys_and_exhausted_fuel() {
    let valid = tour_decoder();
    let keys = [0.0; 4];
    assert_eq!(
        valid.decode(&keys[..3]).unwrap_err().code,
        "INVALID_DIMENSION"
    );
    assert!(valid.decode(&[0.0, 0.0, 0.0, f64::NAN]).is_err());
    assert_eq!(
        valid
            .run_with_output_f64(&keys, |_, _, _| 0.0)
            .unwrap_err()
            .code,
        "MISSING_OUTPUT_F64"
    );
    let mut plan = valid.plan().clone();
    plan.max_fuel = 1;
    let low_fuel = CompiledDecoderProgram::compile(plan).unwrap();
    assert_eq!(low_fuel.decode(&keys).unwrap_err().code, "FUEL_EXCEEDED");
}
