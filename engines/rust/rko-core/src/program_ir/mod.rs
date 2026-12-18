//! Programmable Decoder Language IR, static validator, and Rust VM.
//!
//! Objective:
//! - Provide a general typed, bounded decoder programming language executed natively in
//!   Rust through `rko_core::problem::Problem`.
//!
//! Technical approach:
//! - Split into `ir` (typed AST and plan), `validate` (compile-time checks and cycle
//!   detection), and `vm` (thread-local scratch interpreter implementing `Problem`).
//!
//! Flow (pseudocode):
//! 1. Build a `ProgramPlan` from Python or Rust.
//! 2. Validate types, bounds, fuel limits, and acyclic pure functions in `compile`.
//! 3. Execute deterministically in `Problem::evaluate` or `decode`.
//!
//! Important criteria:
//! - Pure Rust with `unsafe` forbidden and scratch buffers reused within each thread.
//!
//! Inputs/Outputs:
//! - Input: `ProgramPlan` and finite random-key slices.
//! - Output: `CompiledDecoderProgram`, scalar scores, and `DecodedProgramOutcome`.

pub mod ir;
pub mod validate;
pub mod vm;

pub use ir::{
    BinOpF64, BinOpI64, CmpOp, DecodedProgramOutcome, ExprBool, ExprF64, ExprI64, LogicOp,
    NativeOp, PROGRAM_IR_SCHEMA_VERSION, ProgramError, ProgramPlan, PureBody, PureFunction, Stmt,
};
pub use vm::CompiledDecoderProgram;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::Problem;

    mod arithmetic_tests;
    mod runtime_tests;
    mod validation_tests;

    /// Construct the tour decoder used by execution and worker-isolation tests.
    fn tour_decoder() -> CompiledDecoderProgram {
        let dist = vec![
            0.0, 2.0, 9.0, 10.0, 1.0, 0.0, 6.0, 4.0, 15.0, 7.0, 0.0, 8.0, 6.0, 3.0, 12.0, 0.0,
        ];
        let edge_fn = PureFunction {
            name: "edge_cost".to_owned(),
            n_f64_params: 0,
            n_i64_params: 2,
            body: PureBody::F64(ExprF64::DataAt {
                array: 0,
                index: Box::new(ExprI64::Binary {
                    op: BinOpI64::Add,
                    lhs: Box::new(ExprI64::Binary {
                        op: BinOpI64::Mul,
                        lhs: Box::new(ExprI64::Param(0)),
                        rhs: Box::new(ExprI64::Const(4)),
                    }),
                    rhs: Box::new(ExprI64::Param(1)),
                }),
            }),
        };
        let plan = ProgramPlan {
            schema_version: PROGRAM_IR_SCHEMA_VERSION,
            key_dimension: 4,
            max_fuel: 200,
            infeasibility_penalty: 1000.0,
            data_f64: vec![dist],
            data_i64: vec![],
            n_vars_f64: 1,
            n_vars_i64: 3,
            n_vars_bool: 0,
            scratch_f64_lens: vec![],
            scratch_i64_lens: vec![4],
            output_i64_array: Some(0),
            output_f64_array: None,
            functions: vec![edge_fn],
            body: vec![
                Stmt::Native(NativeOp::SortKeyIndices {
                    key_offset: 0,
                    len: 4,
                    out_scratch_i64: 0,
                }),
                Stmt::SetF64 {
                    slot: 0,
                    value: ExprF64::Const(0.0),
                },
                Stmt::ForRange {
                    var_slot: 0,
                    start: ExprI64::Const(0),
                    end: ExprI64::Const(4),
                    max_steps: 4,
                    body: vec![
                        Stmt::SetI64 {
                            slot: 1,
                            value: ExprI64::ScratchAt {
                                array: 0,
                                index: Box::new(ExprI64::Var(0)),
                            },
                        },
                        Stmt::SetI64 {
                            slot: 2,
                            value: ExprI64::ScratchAt {
                                array: 0,
                                index: Box::new(ExprI64::Binary {
                                    op: BinOpI64::Mod,
                                    lhs: Box::new(ExprI64::Binary {
                                        op: BinOpI64::Add,
                                        lhs: Box::new(ExprI64::Var(0)),
                                        rhs: Box::new(ExprI64::Const(1)),
                                    }),
                                    rhs: Box::new(ExprI64::Const(4)),
                                }),
                            },
                        },
                        Stmt::SetF64 {
                            slot: 0,
                            value: ExprF64::Binary {
                                op: BinOpF64::Add,
                                lhs: Box::new(ExprF64::Var(0)),
                                rhs: Box::new(ExprF64::CallPure {
                                    func_id: 0,
                                    f64_args: vec![],
                                    i64_args: vec![ExprI64::Var(1), ExprI64::Var(2)],
                                }),
                            },
                        },
                    ],
                },
                Stmt::SetObjective {
                    value: ExprF64::Var(0),
                },
            ],
        };
        CompiledDecoderProgram::compile(plan).unwrap()
    }

    /// Verify tie ordering and tour cost against a hand-computed result.
    #[test]
    fn executes_tsp_with_pure_function_and_bounded_loop() {
        let prog = tour_decoder();
        let out = prog.decode(&[0.0, 0.9, -0.0, 0.5]).unwrap();
        assert!(out.feasible);
        assert_eq!(out.output_i64, vec![0, 2, 3, 1]);
        assert!((out.objective - 21.0).abs() < 1e-12);
        assert!((prog.evaluate(&[0.0, 0.9, -0.0, 0.5]) - 21.0).abs() < 1e-12);
    }

    /// Check that different tours can run concurrently on the same decoder.
    ///
    /// - `[0.0, 0.9, -0.0, 0.5]` sorts `-0.0` as `0.0` (stable index tie-break), yielding
    ///   tour `[0, 2, 3, 1]` with cost `9.0 + 8.0 + 3.0 + 1.0 = 21.0`.
    /// - `[0.0, 0.2, 0.4, 0.6]` yields tour `[0, 1, 2, 3]` with cost `2.0 + 6.0 + 8.0 + 6.0 = 22.0`.
    #[test]
    fn shared_decoder_keeps_worker_scratch_isolated() {
        let prog = tour_decoder();
        let cases = [([0.0, 0.9, -0.0, 0.5], 21.0), ([0.0, 0.2, 0.4, 0.6], 22.0)];
        for workers in [1, 2, 4] {
            let barrier = std::sync::Barrier::new(workers);
            std::thread::scope(|scope| {
                for worker in 0..workers {
                    let (prog, barrier) = (&prog, &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        for iteration in 0..64 {
                            let (keys, expected) = cases[(worker + iteration) % cases.len()];
                            assert_eq!(prog.evaluate(&keys), expected);
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn rejects_recursive_functions_and_unbounded_loops() {
        let rec_fn = PureFunction {
            name: "rec".to_owned(),
            n_f64_params: 0,
            n_i64_params: 1,
            body: PureBody::I64(ExprI64::CallPure {
                func_id: 0,
                f64_args: vec![],
                i64_args: vec![ExprI64::Param(0)],
            }),
        };
        let bad_rec = ProgramPlan {
            schema_version: PROGRAM_IR_SCHEMA_VERSION,
            key_dimension: 2,
            max_fuel: 100,
            infeasibility_penalty: 100.0,
            data_f64: vec![],
            data_i64: vec![],
            n_vars_f64: 0,
            n_vars_i64: 0,
            n_vars_bool: 0,
            scratch_f64_lens: vec![],
            scratch_i64_lens: vec![],
            output_i64_array: None,
            output_f64_array: None,
            functions: vec![rec_fn],
            body: vec![],
        };
        assert_eq!(
            CompiledDecoderProgram::compile(bad_rec).unwrap_err().code,
            "UNSUPPORTED_RECURSION"
        );

        let bad_loop = ProgramPlan {
            schema_version: PROGRAM_IR_SCHEMA_VERSION,
            key_dimension: 2,
            max_fuel: 100,
            infeasibility_penalty: 100.0,
            data_f64: vec![],
            data_i64: vec![],
            n_vars_f64: 0,
            n_vars_i64: 1,
            n_vars_bool: 0,
            scratch_f64_lens: vec![],
            scratch_i64_lens: vec![],
            output_i64_array: None,
            output_f64_array: None,
            functions: vec![],
            body: vec![Stmt::WhileBounded {
                cond: ExprBool::Const(true),
                max_steps: 0,
                body: vec![],
            }],
        };
        assert_eq!(
            CompiledDecoderProgram::compile(bad_loop).unwrap_err().code,
            "UNSUPPORTED_UNBOUNDED_LOOP"
        );
    }
}
