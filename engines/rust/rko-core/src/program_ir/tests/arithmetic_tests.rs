//! Native decoder arithmetic conformance tests.
//!
//! Objective:
//! - Verify integer boundary behavior through public program evaluation.
//!
//! Technical approach:
//! - Replace the tour body with a single arithmetic expression and read its integer output.
//!
//! Flow (pseudocode):
//! 1. Compile a program containing one typed integer expression.
//! 2. Decode a candidate and inspect its integer output or diagnostic.
//! 3. Compare with the expected result.
//!
//! Important criteria:
//! - Integer results remain exact and overflow does not silently saturate.
//!
//! Inputs/Outputs:
//! - Input: Typed integer expressions near arithmetic bounds.
//! - Output: Assertions on exact values and diagnostic codes.

use super::*;

fn binary(op: BinOpI64, lhs: i64, rhs: i64) -> ExprI64 {
    ExprI64::Binary {
        op,
        lhs: Box::new(ExprI64::Const(lhs)),
        rhs: Box::new(ExprI64::Const(rhs)),
    }
}

fn evaluate(expression: ExprI64) -> Result<i64, ProgramError> {
    let mut plan = tour_decoder().plan().clone();
    plan.body = vec![Stmt::ScratchSetI64 {
        array: 0,
        index: ExprI64::Const(0),
        value: expression,
    }];
    Ok(CompiledDecoderProgram::compile(plan)?
        .decode(&[0.0; 4])?
        .output_i64[0])
}

#[test]
fn evaluates_checked_signed_arithmetic() {
    let cases = [
        (BinOpI64::Add, i64::MAX - 1, 1, i64::MAX),
        (BinOpI64::Sub, i64::MIN + 1, 1, i64::MIN),
        (BinOpI64::Mul, -2, 3, -6),
        (BinOpI64::Div, -7, 3, -2),
        (BinOpI64::Mod, -7, 3, -1),
        (BinOpI64::Min, -7, 3, -7),
        (BinOpI64::Max, -7, 3, 3),
    ];
    for (op, lhs, rhs, expected) in cases {
        assert_eq!(evaluate(binary(op, lhs, rhs)).unwrap(), expected);
    }
    assert_eq!(
        evaluate(ExprI64::FloorF64(Box::new(ExprF64::Const(i64::MIN as f64)))).unwrap(),
        i64::MIN
    );
}

#[test]
fn rejects_negative_violation_without_publishing_a_score() {
    let mut plan = tour_decoder().plan().clone();
    plan.body = vec![Stmt::RecordViolation {
        amount: ExprF64::Const(-1.0),
    }];
    let program = CompiledDecoderProgram::compile(plan).unwrap();
    assert_eq!(
        program.decode(&[0.0; 4]).unwrap_err().code,
        "NEGATIVE_VIOLATION"
    );
    assert!(program.evaluate(&[0.0; 4]).is_nan());
}

#[test]
fn rejects_integer_overflow_and_zero_divisors() {
    for (op, lhs, rhs) in [
        (BinOpI64::Add, i64::MAX, 1),
        (BinOpI64::Sub, i64::MIN, 1),
        (BinOpI64::Mul, i64::MAX, 2),
        (BinOpI64::Div, i64::MIN, -1),
        (BinOpI64::Mod, i64::MIN, -1),
    ] {
        assert_eq!(
            evaluate(binary(op, lhs, rhs)).unwrap_err().code,
            "INTEGER_OVERFLOW"
        );
    }
    for op in [BinOpI64::Div, BinOpI64::Mod] {
        assert_eq!(evaluate(binary(op, 1, 0)).unwrap_err().code, "DIV_BY_ZERO");
    }
    let minimum = Box::new(ExprI64::Const(i64::MIN));
    for expr in [
        ExprI64::Neg(minimum.clone()),
        ExprI64::Abs(minimum),
        ExprI64::FloorF64(Box::new(ExprF64::Const(-(i64::MIN as f64)))),
    ] {
        assert_eq!(evaluate(expr).unwrap_err().code, "INTEGER_OVERFLOW");
    }
}
