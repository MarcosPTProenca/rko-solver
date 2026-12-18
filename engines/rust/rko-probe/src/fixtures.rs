/// Build the four-variable facility plan used by the core worker-isolation tests.
fn sample_facility_plan() -> MathModelPlan {
    MathModelPlan {
        n_vars: 4,
        free_indices: vec![0, 1, 2, 3],
        base_values: vec![0.0; 4],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        is_integer: vec![true; 4],
        maximize: false,
        obj_coeffs: vec![10.0, 20.0, 2.0, 3.0],
        obj_constant: 0.0,
        quad_i: Vec::new(),
        quad_j: Vec::new(),
        quad_coeffs: Vec::new(),
        obj_lower: 0.0,
        obj_upper: 35.0,
        row_offsets: vec![0, 2, 4, 6],
        row_cols: vec![2, 3, 2, 0, 3, 1],
        row_coeffs: vec![1.0, 1.0, 1.0, -1.0, 1.0, -1.0],
        row_constants: vec![0.0, 0.0, 0.0],
        row_lower: vec![1.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
        row_upper: vec![1.0, 0.0, 0.0],
        row_lower_tol: vec![1e-9, 0.0, 0.0],
        row_upper_tol: vec![1e-9, 1e-9, 1e-9],
        row_scales: vec![2.0, 2.0, 2.0],
        scoring: MathScoring::WeightedPenalty(1000.0),
    }
}

/// Compile the four-city tour decoder used by the core worker-isolation tests.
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
