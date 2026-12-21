//! Unit, invariant, thread-safety, and portfolio tests for `rko_core::decoder`.
//!
//! Objective:
//! - Verify compile-time IR validation, exact Slice 0 reference parity, deterministic `-0.0`
//!   tie-breaking, thread-local scratch reuse, concurrent execution, and portfolio solving.
//!
//! Technical approach:
//! - Construct canonical and adversarial plans in pure Rust and drive both direct evaluation
//!   and `engine::run_portfolio`.
//!
//! Flow (pseudocode):
//! 1. Test `DecoderPlan::validate` error paths across all `DecoderError` variants.
//! 2. Verify all 5 Slice 0 pinned vectors across `PerAssignment` and `FixedActivation`.
//! 3. Check `-0.0`/`+0.0` ties, multi-slice offsets, invalid keys, scratch pointer stability,
//!    multi-thread isolation, and end-to-end `run_portfolio`.
//!
//! Important criteria:
//! - Every test stays deterministic and asserts exact phenotype, feasibility, and score.
//!
//! Inputs/Outputs:
//! - Input: synthetic decoder plans and key vectors.
//! - Output: test assertions across `ir` and `runtime`.

use super::*;
use crate::engine::{Config, run_portfolio};
use crate::mh::{Algorithm, Spec};
use crate::problem::Problem;

fn canonical_data() -> InstanceData {
    InstanceData {
        entity_count: 3,
        resource_count: 2,
        demands: vec![1, 1, 1],
        capacities: vec![2, 1],
        eligibility_offsets: vec![0, 2, 3, 4],
        eligibility_targets: vec![1, 0, 1, 0],
        resource_costs: vec![10.0, 25.0],
        infeasibility_penalty: 1000.0,
        entity_attributes: vec![],
        resource_attributes: vec![],
        extra_capacities: vec![],
        extra_costs: vec![],
        relations: vec![],
        intervals: vec![],
        capacity_violation_penalty: 0.0,
    }
}

fn canonical_plan(cost_mode: CostMode) -> DecoderPlan {
    DecoderPlan {
        schema_version: SCHEMA_VERSION,
        key_dimension: 3,
        key_slices: vec![KeySlice {
            name: "priority".to_owned(),
            offset: 0,
            length: 3,
        }],
        operations: vec![
            DecoderOp::SortEntities {
                output: 0,
                key_slice: 0,
            },
            DecoderOp::AssignFirstFeasible {
                output: 1,
                order: 0,
                candidates: None,
                capacity_slot: 0,
                policy: AssignPolicy::FirstFeasible,
            },
            DecoderOp::ReduceCost {
                output: 2,
                assignments: 1,
                cost_mode,
            },
        ],
        result_slot: 2,
        data: canonical_data(),
    }
}

#[test]
fn canonical_pinned_cases_match_slice0_oracle() {
    let cases = [
        (
            [0.8, 0.2, 0.5],
            [1, 2, 0],
            [0, 1, 0],
            [0, 0],
            true,
            45.0,
            45.0,
            35.0,
            35.0,
        ),
        (
            [0.1, 0.5, 0.9],
            [0, 1, 2],
            [1, -1, 0],
            [1, 0],
            false,
            35.0,
            1035.0,
            35.0,
            1035.0,
        ),
        (
            [0.5, 0.5, 0.5],
            [0, 1, 2],
            [1, -1, 0],
            [1, 0],
            false,
            35.0,
            1035.0,
            35.0,
            1035.0,
        ),
        (
            [0.5, 0.5, 0.1],
            [2, 0, 1],
            [1, -1, 0],
            [1, 0],
            false,
            35.0,
            1035.0,
            35.0,
            1035.0,
        ),
        (
            [0.5, 0.2, 0.5],
            [1, 0, 2],
            [0, 1, 0],
            [0, 0],
            true,
            45.0,
            45.0,
            35.0,
            35.0,
        ),
    ];
    let per_assign = CompiledDecoder::compile(canonical_plan(CostMode::PerAssignment)).unwrap();
    let fixed_act = CompiledDecoder::compile(canonical_plan(CostMode::FixedActivation)).unwrap();
    for (keys, exp_order, exp_assign, exp_rem, exp_feas, pa_obj, pa_score, fa_obj, fa_score) in
        cases
    {
        let out_pa = per_assign.decode(&keys).unwrap();
        assert_eq!(out_pa.order, exp_order);
        assert_eq!(out_pa.assignments, exp_assign);
        assert_eq!(out_pa.remaining_capacity, exp_rem);
        assert_eq!(out_pa.feasible, exp_feas);
        assert_eq!(out_pa.objective, pa_obj);
        assert_eq!(out_pa.score, pa_score);
        assert_eq!(per_assign.evaluate(&keys), pa_score);

        let out_fa = fixed_act.decode(&keys).unwrap();
        assert_eq!(out_fa.order, exp_order);
        assert_eq!(out_fa.assignments, exp_assign);
        assert_eq!(out_fa.remaining_capacity, exp_rem);
        assert_eq!(out_fa.feasible, exp_feas);
        assert_eq!(out_fa.objective, fa_obj);
        assert_eq!(out_fa.score, fa_score);
        assert_eq!(fixed_act.evaluate(&keys), fa_score);
    }
}

#[test]
fn signed_zero_ties_break_by_stable_entity_id() {
    let decoder = CompiledDecoder::compile(canonical_plan(CostMode::PerAssignment)).unwrap();
    let neg_zero = decoder.decode(&[0.5, -0.0, 0.0]).unwrap();
    let pos_zero = decoder.decode(&[0.5, 0.0, 0.0]).unwrap();
    assert_eq!(neg_zero.order, vec![1, 2, 0]);
    assert_eq!(neg_zero, pos_zero);

    let flipped = decoder.decode(&[0.5, 0.0, -0.0]).unwrap();
    assert_eq!(flipped.order, vec![1, 2, 0]);
    assert_eq!(flipped, pos_zero);
}

#[test]
fn multi_slice_layout_uses_declared_offset() {
    let mut plan = canonical_plan(CostMode::PerAssignment);
    plan.key_dimension = 5;
    plan.key_slices = vec![
        KeySlice {
            name: "prefix".to_owned(),
            offset: 0,
            length: 2,
        },
        KeySlice {
            name: "priority".to_owned(),
            offset: 2,
            length: 3,
        },
    ];
    plan.operations[0] = DecoderOp::SortEntities {
        output: 0,
        key_slice: 1,
    };
    let decoder = CompiledDecoder::compile(plan).unwrap();
    assert_eq!(decoder.dimension(), 5);
    assert_eq!(decoder.plan().key_slices.len(), 2);
    let outcome = decoder.decode(&[0.9, 0.9, 0.8, 0.2, 0.5]).unwrap();
    assert_eq!(outcome.order, vec![1, 2, 0]);
    assert_eq!(outcome.score, 45.0);
}

#[test]
fn rejects_invalid_plans_and_formats_errors() {
    let mut bad_version = canonical_plan(CostMode::PerAssignment);
    bad_version.schema_version = 99;
    let err = CompiledDecoder::compile(bad_version).unwrap_err();
    assert!(matches!(err, DecoderError::UnsupportedSchemaVersion(99)));
    assert!(err.to_string().contains("schema version 99"));

    let mut zero_entities = canonical_plan(CostMode::PerAssignment);
    zero_entities.data.entity_count = 0;
    let err = CompiledDecoder::compile(zero_entities).unwrap_err();
    assert!(matches!(err, DecoderError::InvalidDimension(_)));
    assert!(err.to_string().contains("invalid dimension"));

    let mut bad_demands_len = canonical_plan(CostMode::PerAssignment);
    bad_demands_len.data.demands.push(1);
    let err = CompiledDecoder::compile(bad_demands_len).unwrap_err();
    assert!(matches!(err, DecoderError::InvalidBufferLength { .. }));
    assert!(err.to_string().contains("demands"));

    let mut neg_cap = canonical_plan(CostMode::PerAssignment);
    neg_cap.data.capacities[1] = -1;
    let err = CompiledDecoder::compile(neg_cap).unwrap_err();
    assert!(matches!(err, DecoderError::NegativeValue { .. }));
    assert!(err.to_string().contains("capacities"));

    let mut nan_cost = canonical_plan(CostMode::PerAssignment);
    nan_cost.data.resource_costs[0] = f64::NAN;
    let err = CompiledDecoder::compile(nan_cost).unwrap_err();
    assert!(matches!(err, DecoderError::NonFiniteValue { .. }));
    assert!(err.to_string().contains("resource_costs"));

    let mut bad_csr = canonical_plan(CostMode::PerAssignment);
    bad_csr.data.eligibility_targets[2] = 9;
    let err = CompiledDecoder::compile(bad_csr).unwrap_err();
    assert!(matches!(err, DecoderError::InvalidCsr(_)));
    assert!(err.to_string().contains("CSR"));

    let mut bad_slice = canonical_plan(CostMode::PerAssignment);
    bad_slice.key_slices[0].offset = 1;
    let err = CompiledDecoder::compile(bad_slice).unwrap_err();
    assert!(matches!(err, DecoderError::InvalidKeyLayout(_)));
    assert!(err.to_string().contains("key layout"));

    let mut bad_dag = canonical_plan(CostMode::PerAssignment);
    bad_dag.operations.swap(0, 1);
    let err = CompiledDecoder::compile(bad_dag).unwrap_err();
    assert!(matches!(err, DecoderError::InvalidPlan(_)));
    assert!(err.to_string().contains("decoder plan"));

    let err_unsupported = DecoderError::UnsupportedOperation("split".to_owned());
    assert!(err_unsupported.to_string().contains("split"));
}

#[test]
fn rejects_additional_csr_and_dag_malformations() {
    let mut bad_offsets_start = canonical_plan(CostMode::PerAssignment);
    bad_offsets_start.data.eligibility_offsets[0] = 1;
    assert!(matches!(
        CompiledDecoder::compile(bad_offsets_start),
        Err(DecoderError::InvalidCsr(_))
    ));

    let mut non_mono = canonical_plan(CostMode::PerAssignment);
    non_mono.data.eligibility_offsets = vec![0, 3, 2, 4];
    assert!(matches!(
        CompiledDecoder::compile(non_mono),
        Err(DecoderError::InvalidCsr(_))
    ));

    let mut wrong_end = canonical_plan(CostMode::PerAssignment);
    wrong_end.data.eligibility_offsets[3] = 3;
    assert!(matches!(
        CompiledDecoder::compile(wrong_end),
        Err(DecoderError::InvalidCsr(_))
    ));

    let mut bad_penalty = canonical_plan(CostMode::PerAssignment);
    bad_penalty.data.infeasibility_penalty = f64::INFINITY;
    assert!(matches!(
        CompiledDecoder::compile(bad_penalty),
        Err(DecoderError::NonFiniteValue { .. })
    ));

    let mut neg_penalty = canonical_plan(CostMode::PerAssignment);
    neg_penalty.data.infeasibility_penalty = -1.0;
    assert!(matches!(
        CompiledDecoder::compile(neg_penalty),
        Err(DecoderError::NegativeValue { .. })
    ));

    let mut empty_ops = canonical_plan(CostMode::PerAssignment);
    empty_ops.operations.clear();
    assert!(matches!(
        CompiledDecoder::compile(empty_ops),
        Err(DecoderError::InvalidPlan(_))
    ));

    let mut bad_result_slot = canonical_plan(CostMode::PerAssignment);
    bad_result_slot.result_slot = 0;
    assert!(matches!(
        CompiledDecoder::compile(bad_result_slot),
        Err(DecoderError::InvalidPlan(_))
    ));
}

#[test]
fn invalid_runtime_keys_fail_explicitly_and_return_nan_in_evaluate() {
    let decoder = CompiledDecoder::compile(canonical_plan(CostMode::PerAssignment)).unwrap();
    assert!(matches!(
        decoder.decode(&[0.1, 0.2]),
        Err(DecoderError::InvalidBufferLength { field: "keys", .. })
    ));
    assert!(matches!(
        decoder.decode(&[0.1, f64::NAN, 0.3]),
        Err(DecoderError::NonFiniteValue {
            field: "keys",
            index: 1
        })
    ));
    assert!(decoder.evaluate(&[0.1, 0.2]).is_nan());
    assert!(decoder.evaluate(&[0.1, f64::INFINITY, 0.3]).is_nan());
}

#[test]
fn hot_path_reuses_thread_local_scratch_without_reallocating() {
    let decoder = CompiledDecoder::compile(canonical_plan(CostMode::FixedActivation)).unwrap();
    let mut keys = [0.8, 0.2, 0.5];
    let mut before = (0usize, 0usize, 0usize, 0usize);
    let mut after = (0usize, 0usize, 0usize, 0usize);
    decoder.with_thread_context(&mut || {
        before = decoder.measure_scratch_after(|| {
            assert_eq!(decoder.evaluate(&keys), 35.0);
        });
        after = decoder.measure_scratch_after(|| {
            for step in 0..10_000 {
                keys[0] = f64::from((step % 97) as u32) / 100.0;
                assert!(decoder.evaluate(&keys).is_finite());
            }
        });
    });
    assert_eq!(before, after);
}

#[test]
fn concurrent_threads_evaluate_deterministically() {
    let decoder = CompiledDecoder::compile(canonical_plan(CostMode::PerAssignment)).unwrap();
    let probe = [0.8, 0.2, 0.5];
    let invalid = [0.1, 0.5, 0.9];
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let shared = &decoder;
            handles.push(scope.spawn(move || {
                for _ in 0..1_000 {
                    assert_eq!(shared.evaluate(&probe), 45.0);
                    assert_eq!(shared.evaluate(&invalid), 1035.0);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    });
}

pub(super) fn test_portfolio_specs() -> Vec<Spec> {
    vec![
        Spec {
            algorithm: Algorithm::Ils,
            offline: vec![0.1, 0.2],
            states: vec![],
            adaptive: false,
            action_space: crate::qlearning::ActionSpace::Unrestricted,
        },
        Spec {
            algorithm: Algorithm::Sa,
            offline: vec![100.0, 1e5, 0.98, 0.01, 0.05],
            states: vec![],
            adaptive: false,
            action_space: crate::qlearning::ActionSpace::Unrestricted,
        },
    ]
}

pub(super) fn test_portfolio_config(seed: u64, threads: Option<usize>) -> Config {
    Config {
        time_limit: 2.0,
        seed,
        pool_size: 20,
        threads,
        history_limit: 0,
        ls_strategy: 1,
        prefill: false,
        max_evaluations: Some(200),
        progress_schedule: false,
        binary_epoch_reward: false,
        sa_t0_auto: false,
        initial_keys: vec![],
        pool_replacement: crate::pool::ReplacementPolicy::Current,
        ..Config::default()
    }
}

#[test]
fn portfolio_solves_canonical_fixture_with_compiled_decoder() {
    let decoder = CompiledDecoder::compile(canonical_plan(CostMode::PerAssignment)).unwrap();
    let specs = test_portfolio_specs();
    let config = test_portfolio_config(42, Some(2));
    let result = run_portfolio(&decoder, &specs, &config).unwrap();
    let witness = decoder.decode(&result.best_keys).unwrap();
    assert!(witness.feasible);
    assert_eq!(result.best_cost, witness.score);
    assert_eq!(result.best_cost, 45.0);
}

#[test]
fn rejects_additional_data_bounds_and_domains() {
    let mut huge_entities = canonical_plan(CostMode::PerAssignment);
    huge_entities.data.entity_count = UNASSIGNED as usize;
    assert!(matches!(
        CompiledDecoder::compile(huge_entities),
        Err(DecoderError::InvalidDimension(_))
    ));

    let mut bad_cap_len = canonical_plan(CostMode::PerAssignment);
    bad_cap_len.data.capacities.pop();
    assert!(matches!(
        CompiledDecoder::compile(bad_cap_len),
        Err(DecoderError::InvalidBufferLength {
            field: "capacities",
            ..
        })
    ));

    let mut bad_cost_len = canonical_plan(CostMode::PerAssignment);
    bad_cost_len.data.resource_costs.pop();
    assert!(matches!(
        CompiledDecoder::compile(bad_cost_len),
        Err(DecoderError::InvalidBufferLength {
            field: "resource_costs",
            ..
        })
    ));

    let mut bad_offsets_len = canonical_plan(CostMode::PerAssignment);
    bad_offsets_len.data.eligibility_offsets.pop();
    assert!(matches!(
        CompiledDecoder::compile(bad_offsets_len),
        Err(DecoderError::InvalidBufferLength {
            field: "eligibility_offsets",
            ..
        })
    ));

    let mut neg_demand = canonical_plan(CostMode::PerAssignment);
    neg_demand.data.demands[0] = -1;
    assert!(matches!(
        CompiledDecoder::compile(neg_demand),
        Err(DecoderError::NegativeValue {
            field: "demands",
            ..
        })
    ));

    let mut neg_cost = canonical_plan(CostMode::PerAssignment);
    neg_cost.data.resource_costs[0] = -1.0;
    assert!(matches!(
        CompiledDecoder::compile(neg_cost),
        Err(DecoderError::NegativeValue {
            field: "resource_costs",
            ..
        })
    ));
}

#[test]
fn rejects_key_layout_slot_dag_and_nonfinite_score_overflow() {
    let mut plans = Vec::new();
    let mut zero_dim = canonical_plan(CostMode::PerAssignment);
    zero_dim.key_dimension = 0;
    plans.push(zero_dim);

    let mut empty_slices = canonical_plan(CostMode::PerAssignment);
    empty_slices.key_slices.clear();
    plans.push(empty_slices);

    let mut wrong_sum = canonical_plan(CostMode::PerAssignment);
    wrong_sum.key_dimension = 4;
    plans.push(wrong_sum);

    let mut blank_slice = canonical_plan(CostMode::PerAssignment);
    blank_slice.key_slices[0].name = "  ".to_owned();
    plans.push(blank_slice);

    let mut dup_slice = canonical_plan(CostMode::PerAssignment);
    dup_slice.key_slices = vec![
        KeySlice {
            name: "p".to_owned(),
            offset: 0,
            length: 1,
        },
        KeySlice {
            name: "p".to_owned(),
            offset: 1,
            length: 2,
        },
    ];
    plans.push(dup_slice);

    let mut zero_len_slice = canonical_plan(CostMode::PerAssignment);
    zero_len_slice.key_slices[0].length = 0;
    plans.push(zero_len_slice);

    let mut bad_slice_idx = canonical_plan(CostMode::PerAssignment);
    bad_slice_idx.operations[0] = DecoderOp::SortEntities {
        output: 0,
        key_slice: 9,
    };
    plans.push(bad_slice_idx);

    let mut wrong_slice_len = canonical_plan(CostMode::PerAssignment);
    wrong_slice_len.key_dimension = 2;
    wrong_slice_len.key_slices[0].length = 2;
    plans.push(wrong_slice_len);

    let mut bad_out_slot = canonical_plan(CostMode::PerAssignment);
    bad_out_slot.operations[0] = DecoderOp::SortEntities {
        output: 9,
        key_slice: 0,
    };
    plans.push(bad_out_slot);

    let mut dup_out_slot = canonical_plan(CostMode::PerAssignment);
    dup_out_slot.operations[1] = DecoderOp::AssignFirstFeasible {
        output: 0,
        order: 0,
        candidates: None,
        capacity_slot: 0,
        policy: AssignPolicy::FirstFeasible,
    };
    plans.push(dup_out_slot);

    let mut bad_reduce_ref = canonical_plan(CostMode::PerAssignment);
    bad_reduce_ref.operations[2] = DecoderOp::ReduceCost {
        output: 2,
        assignments: 0,
        cost_mode: CostMode::PerAssignment,
    };
    plans.push(bad_reduce_ref);

    for plan in plans {
        assert!(CompiledDecoder::compile(plan).is_err());
    }

    let mut overflow_plan = canonical_plan(CostMode::PerAssignment);
    overflow_plan.data.resource_costs = vec![f64::MAX, 0.0];
    let overflow = CompiledDecoder::compile(overflow_plan).unwrap();
    assert!(matches!(
        overflow.decode(&[0.8, 0.2, 0.5]),
        Err(DecoderError::NonFiniteValue {
            field: "score",
            index: 0
        })
    ));
    assert!(overflow.evaluate(&[0.8, 0.2, 0.5]).is_nan());
    assert!(overflow.evaluate_checked(&[0.8, 0.2, 0.5]).is_err());
}

#[test]
fn evaluate_checked_and_signed_float_ordering_match_decode() {
    let decoder = CompiledDecoder::compile(canonical_plan(CostMode::PerAssignment)).unwrap();
    let vectors: [[f64; 3]; 5] = [
        [-2.5, -0.0, 0.0],
        [0.0, -0.0, -1.0e-310],
        [f64::MIN, f64::MAX, -1.0],
        [-0.0, -0.0, -0.0],
        [1.0e-320, -1.0e-320, 0.0],
    ];
    for keys in vectors {
        let decoded = decoder.decode(&keys).unwrap();
        let checked = decoder.evaluate_checked(&keys).unwrap();
        assert_eq!(checked, decoded.score);
        assert_eq!(decoder.evaluate(&keys), decoded.score);
        let mut expected_order: Vec<u32> = vec![0, 1, 2];
        expected_order.sort_by(|&l, &r| {
            keys[l as usize]
                .partial_cmp(&keys[r as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| l.cmp(&r))
        });
        assert_eq!(decoded.order, expected_order);
    }
    assert!(decoder.evaluate_checked(&[0.1, f64::NAN, 0.2]).is_err());
    assert!(decoder.evaluate_checked(&[0.1, 0.2]).is_err());
}
