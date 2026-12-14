//! Comprehensive unit, pointer-stability, concurrency, and solver tests for IR v2.
//!
//! Objective:
//! - Verify Slice 2 predicates (`FilterCandidates`, `NoTimeConflict`, `Compatible`, `SameAttr`,
//!   `CapacityFits`), structured operators (`GroupCompatible`, `SplitByCapacity`), composite
//!   separated cost accounting, zero-allocation hot-path scratch reuse, and `run_portfolio`.
//!
//! Technical approach:
//! - Construct compact domain-neutral v2 `DecoderPlan` instances covering feasible, infeasible,
//!   overflow, tie-breaking, and invalid validation boundaries.
//!
//! Flow (pseudocode):
//! 1. Exercise static and chained candidate filters and soft capacity assignment.
//! 2. Verify global, entity-owner, and resource-owner time conflict resolution.
//! 3. Exercise `GroupCompatible`, `SplitByCapacity`, and separated `CostMode::Composite`.
//! 4. Prove validation errors, zero pointer movement over 10k evaluations, and portfolio solving.
//!
//! Important criteria:
//! - Keep every test function focused and every assertion deterministic.
//!
//! Inputs/Outputs:
//! - Input: Synthetic IR v2 `DecoderPlan` instances and random-key vectors.
//! - Output: Assertions verifying native execution parity and memory invariants.

use super::tests::{test_portfolio_config, test_portfolio_specs};
use super::*;
use crate::engine::run_portfolio;
use crate::problem::Problem;

fn base_v2_data() -> InstanceData {
    InstanceData {
        entity_count: 4,
        resource_count: 3,
        demands: vec![3, 3, 2, 2],
        capacities: vec![6, 6, 6],
        eligibility_offsets: vec![0, 3, 6, 9, 12],
        eligibility_targets: vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
        resource_costs: vec![1.0, 2.0, 3.0],
        infeasibility_penalty: 1000.0,
        entity_attributes: vec![vec![0, 0, 1, 1], vec![10, 20, 10, 30]],
        resource_attributes: vec![vec![0, 1, 0], vec![1, 1, 0]],
        extra_capacities: vec![vec![4, 4, 4], vec![2, 1, 2], vec![2, 1, 1]],
        extra_costs: vec![vec![10.0, 20.0, 30.0], vec![5.0, 7.0, 9.0]],
        relations: vec![
            RelationCsr {
                domain: RelationDomain::EntityResource,
                offsets: vec![0, 2, 4, 6, 8],
                targets: vec![0, 2, 0, 1, 0, 2, 1, 2],
            },
            RelationCsr {
                domain: RelationDomain::EntityEntity,
                offsets: vec![0, 1, 2, 2, 2],
                targets: vec![1, 0],
            },
        ],
        intervals: vec![IntervalTable {
            starts: vec![0, 0, 2],
            ends: vec![2, 0, 4],
        }],
        capacity_violation_penalty: 500.0,
    }
}

fn v2_plan(key_dim: usize, ops: Vec<DecoderOp>, data: InstanceData) -> DecoderPlan {
    let result_slot = ops.len() - 1;
    DecoderPlan {
        schema_version: SCHEMA_VERSION_V2,
        key_dimension: key_dim,
        key_slices: vec![KeySlice {
            name: "priority".to_owned(),
            offset: 0,
            length: key_dim,
        }],
        operations: ops,
        result_slot,
        data,
    }
}

fn pipeline_plan(allow_overflow: bool, max_splits_slot: Option<usize>) -> DecoderPlan {
    v2_plan(
        4,
        vec![
            DecoderOp::SortEntities {
                output: 0,
                key_slice: 0,
            },
            DecoderOp::FilterCandidates {
                output: 1,
                source: None,
                predicates: vec![
                    PredicateAtom::ResourceAttrEqConst { attr: 1, value: 1 },
                    PredicateAtom::EntityAttrInSet {
                        attr: 0,
                        values: vec![0, 1],
                    },
                    PredicateAtom::CompatibleEntityResource {
                        relation: 0,
                        forbid: false,
                    },
                ],
            },
            DecoderOp::GroupCompatible {
                output: 2,
                order: 0,
                candidates: Some(1),
                capacity_slot: 0,
                max_groups_slot: Some(2),
                allow_capacity_overflow: allow_overflow,
                predicates: vec![
                    PredicateAtom::CompatibleEntityEntity {
                        relation: 1,
                        forbid: true,
                    },
                    PredicateAtom::SameEntityAttr {
                        attr: 1,
                        resource_filter: vec![PredicateAtom::ResourceAttrInSet {
                            attr: 0,
                            values: vec![0, 1],
                        }],
                    },
                    PredicateAtom::NoTimeConflict {
                        interval_table: 0,
                        entity_owner_attr: Some(0),
                        resource_owner_attr: None,
                    },
                ],
            },
            DecoderOp::SplitByCapacity {
                output: 3,
                groups: 2,
                sub_capacity_slot: 1,
                max_splits_slot,
            },
            DecoderOp::ReduceCost {
                output: 4,
                assignments: 3,
                cost_mode: CostMode::Composite {
                    per_assignment: Some(0),
                    activation: Some(1),
                    split_activation: Some(2),
                },
            },
        ],
        base_v2_data(),
    )
}

#[test]
fn filter_predicates_and_chained_filters_work_natively() {
    let mut data = base_v2_data();
    data.demands = vec![1, 1, 1, 1];
    let plan = v2_plan(
        4,
        vec![
            DecoderOp::SortEntities {
                output: 0,
                key_slice: 0,
            },
            DecoderOp::FilterCandidates {
                output: 1,
                source: None,
                predicates: vec![PredicateAtom::EntityResourceAttrEq {
                    entity_attr: 0,
                    resource_attr: 0,
                }],
            },
            DecoderOp::FilterCandidates {
                output: 2,
                source: Some(1),
                predicates: vec![
                    PredicateAtom::CompatibleEntityResource {
                        relation: 0,
                        forbid: true,
                    },
                    PredicateAtom::EntityAttrEqConst { attr: 0, value: 0 },
                ],
            },
            DecoderOp::AssignFirstFeasible {
                output: 3,
                order: 0,
                candidates: Some(2),
                capacity_slot: 0,
                policy: AssignPolicy::FirstFeasible,
            },
            DecoderOp::ReduceCost {
                output: 4,
                assignments: 3,
                cost_mode: CostMode::PerAssignment,
            },
        ],
        data,
    );
    let compiled = CompiledDecoder::compile(plan).unwrap();
    let out = compiled.decode(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    assert_eq!(out.assignments, vec![-1, 2, -1, -1]);
    assert_eq!(out.unassigned_count, 3);
    assert!(!out.feasible);
    assert_eq!(out.per_assignment_cost, 3.0);
    assert_eq!(out.score, 3003.0);
}

#[test]
fn assign_soft_capacity_and_time_conflict_owners_behave_exact() {
    let mut data = base_v2_data();
    data.entity_count = 3;
    data.resource_count = 2;
    data.demands = vec![4, 4, 2];
    data.capacities = vec![5, 5];
    data.eligibility_offsets = vec![0, 2, 4, 6];
    data.eligibility_targets = vec![0, 1, 0, 1, 0, 1];
    data.resource_costs = vec![10.0, 25.0];
    data.entity_attributes = vec![vec![0, 0, 1]];
    data.resource_attributes = vec![vec![0, 0]];
    data.extra_capacities = vec![];
    data.extra_costs = vec![];
    data.relations = vec![];
    data.intervals = vec![IntervalTable {
        starts: vec![0, 0],
        ends: vec![2, 0],
    }];

    let plan = v2_plan(
        3,
        vec![
            DecoderOp::SortEntities {
                output: 0,
                key_slice: 0,
            },
            DecoderOp::FilterCandidates {
                output: 1,
                source: None,
                predicates: vec![PredicateAtom::NoTimeConflict {
                    interval_table: 0,
                    entity_owner_attr: Some(0),
                    resource_owner_attr: Some(0),
                }],
            },
            DecoderOp::AssignFirstFeasible {
                output: 2,
                order: 0,
                candidates: Some(1),
                capacity_slot: 0,
                policy: AssignPolicy::FirstFeasibleSoftCapacity,
            },
            DecoderOp::ReduceCost {
                output: 3,
                assignments: 2,
                cost_mode: CostMode::Composite {
                    per_assignment: Some(0),
                    activation: Some(0),
                    split_activation: None,
                },
            },
        ],
        data,
    );
    let compiled = CompiledDecoder::compile(plan).unwrap();
    let out = compiled.decode(&[0.1, 0.2, 0.3]).unwrap();
    assert_eq!(out.assignments, vec![0, 1, 1]);
    assert_eq!(out.remaining_capacity, vec![1, -1]);
    assert_eq!(out.unassigned_count, 0);
    assert_eq!(out.capacity_violation, 1);
    assert!(!out.feasible);
    assert_eq!(out.per_assignment_cost, 60.0);
    assert_eq!(out.activation_cost, 35.0);
    assert_eq!(out.objective, 95.0);
    assert_eq!(out.score, 595.0);
}

#[test]
fn group_split_and_composite_cost_separate_terms_without_double_counting() {
    let compiled = CompiledDecoder::compile(pipeline_plan(false, Some(3))).unwrap();
    let out = compiled.decode(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    assert_eq!(out.assignments, vec![0, 1, 0, -1]);
    assert_eq!(out.group_assignments, vec![0, 1, 0, -1]);
    assert_eq!(out.group_resources, vec![0, 1]);
    assert_eq!(out.active_group_count, 2);
    assert_eq!(out.split_assignments, vec![0, 2, 1, -1]);
    assert_eq!(out.active_split_count, 3);
    assert_eq!(out.unassigned_count, 1);
    assert_eq!(out.capacity_violation, 0);
    assert!(!out.feasible);
    assert_eq!(out.per_assignment_cost, 4.0);
    assert_eq!(out.activation_cost, 47.0);
    assert_eq!(out.objective, 51.0);
    assert_eq!(out.score, 1051.0);
}

#[test]
fn split_overflow_and_group_soft_overflow_record_exact_violations() {
    let mut plan = pipeline_plan(true, Some(3));
    plan.data.demands = vec![7, 3, 2, 2];
    let compiled = CompiledDecoder::compile(plan.clone()).unwrap();
    let out = compiled.decode(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    assert_eq!(out.capacity_violation, 4);
    assert!(!out.feasible);

    plan.data.entity_attributes[1][3] = 20;
    plan.data.capacities[1] = 4;
    let soft_compiled = CompiledDecoder::compile(plan).unwrap();
    let soft_out = soft_compiled.decode(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    assert_eq!(soft_out.assignments, vec![0, 1, 0, 1]);
    assert_eq!(soft_out.capacity_violation, 6);
    assert!(!soft_out.feasible);
}

#[test]
fn v2_validation_rejects_invalid_tables_contradictions_and_v1_leakage() {
    let mut v1_leak = pipeline_plan(false, None);
    v1_leak.schema_version = SCHEMA_VERSION;
    assert!(CompiledDecoder::compile(v1_leak).is_err());

    let mut bad_rel = pipeline_plan(false, None);
    bad_rel.data.relations[0].targets = vec![2, 0, 0, 1, 0, 2, 1, 2];
    assert!(CompiledDecoder::compile(bad_rel).is_err());

    let mut bad_interval = pipeline_plan(false, None);
    bad_interval.data.intervals[0].ends[0] = -1;
    assert!(CompiledDecoder::compile(bad_interval).is_err());

    let mut bad_max_splits = pipeline_plan(false, Some(3));
    bad_max_splits.data.extra_capacities[2][1] = 0;
    assert!(CompiledDecoder::compile(bad_max_splits).is_err());

    let mut soft_contradiction = pipeline_plan(true, None);
    if let DecoderOp::GroupCompatible { predicates, .. } = &mut soft_contradiction.operations[2] {
        predicates.push(PredicateAtom::CapacityFits { capacity_buffer: 0 });
    }
    assert!(CompiledDecoder::compile(soft_contradiction).is_err());

    let mut bad_split_cost = pipeline_plan(false, None);
    bad_split_cost.operations.remove(3);
    bad_split_cost.operations[3] = DecoderOp::ReduceCost {
        output: 3,
        assignments: 2,
        cost_mode: CostMode::Composite {
            per_assignment: Some(0),
            activation: None,
            split_activation: Some(2),
        },
    };
    bad_split_cost.result_slot = 3;
    assert!(CompiledDecoder::compile(bad_split_cost).is_err());
}

#[test]
fn slice2_hot_path_reuses_all_scratch_buffers_without_reallocating() {
    let compiled = CompiledDecoder::compile(pipeline_plan(true, Some(3))).unwrap();
    let mut keys = [0.4, 0.3, 0.2, 0.1];
    let mut before = Vec::new();
    let mut after = Vec::new();
    compiled.with_thread_context(&mut || {
        before = compiled.measure_all_scratch_ptrs(|| {
            assert!(compiled.evaluate(&keys).is_finite());
        });
        after = compiled.measure_all_scratch_ptrs(|| {
            for step in 0..10_000 {
                keys[0] = f64::from((step % 97) as u32) / 100.0;
                keys[2] = f64::from(((step * 7) % 89) as u32) / 100.0;
                assert!(compiled.evaluate(&keys).is_finite());
            }
        });
    });
    assert_eq!(before, after);
}

#[test]
fn slice2_concurrent_threads_and_portfolio_solve_remain_deterministic() {
    let mut plan = pipeline_plan(false, None);
    plan.data.extra_capacities[1] = vec![2, 2, 2];
    plan.data.relations[0].targets = vec![0, 1, 0, 1, 0, 1, 0, 1];
    plan.data.relations[0].offsets = vec![0, 2, 4, 6, 8];
    plan.data.intervals[0].ends = vec![1, 0, 4];
    let compiled = CompiledDecoder::compile(plan).unwrap();

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let shared = &compiled;
            handles.push(scope.spawn(move || {
                let first = shared.evaluate(&[0.4, 0.1, 0.2, 0.3]);
                for _ in 0..500 {
                    assert_eq!(shared.evaluate(&[0.4, 0.1, 0.2, 0.3]), first);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    });

    let specs = test_portfolio_specs();
    let config = test_portfolio_config(7, Some(2));
    let result = run_portfolio(&compiled, &specs, &config).unwrap();
    let witness = compiled.decode(&result.best_keys).unwrap();
    assert_eq!(result.best_cost, witness.score);
    assert!(witness.objective.is_finite());
}

fn assert_invalid(plan: DecoderPlan) {
    assert!(CompiledDecoder::compile(plan).is_err());
}

fn filter_plan(source: Option<usize>, predicates: Vec<PredicateAtom>) -> DecoderPlan {
    let mut plan = pipeline_plan(false, Some(3));
    plan.operations[1] = DecoderOp::FilterCandidates {
        output: 1,
        source,
        predicates,
    };
    plan
}

fn group_plan_with_atom(idx: usize, atom: PredicateAtom) -> DecoderPlan {
    let mut plan = pipeline_plan(false, Some(3));
    if let DecoderOp::GroupCompatible { predicates, .. } = &mut plan.operations[2] {
        predicates[idx] = atom;
    }
    plan
}

#[test]
fn v2_table_and_predicate_validation_errors_are_explicit() {
    let rel_muts: [fn(&mut InstanceData); 5] = [
        |d| {
            d.relations[0].offsets.pop();
        },
        |d| d.relations[0].offsets[0] = 1,
        |d| d.relations[0].offsets[4] = 99,
        |d| d.relations[0].offsets[2] = 0,
        |d| d.relations[0].targets[0] = 99,
    ];
    for mutate in rel_muts {
        let mut plan = pipeline_plan(false, None);
        mutate(&mut plan.data);
        assert_invalid(plan);
    }
    let int_muts: [fn(&mut InstanceData); 3] = [
        |d| {
            d.intervals[0].starts.pop();
        },
        |d| {
            d.intervals[0].ends.pop();
        },
        |d| d.intervals[0].starts[0] = -1,
    ];
    for mutate in int_muts {
        let mut plan = pipeline_plan(false, None);
        mutate(&mut plan.data);
        assert_invalid(plan);
    }
}

#[test]
fn v2_dag_and_predicate_slot_bounds_reject_malformed_plans() {
    let bad_filters = [
        filter_plan(Some(0), vec![]),
        filter_plan(
            None,
            vec![PredicateAtom::EntityAttrEqConst { attr: 9, value: 0 }],
        ),
        filter_plan(
            None,
            vec![PredicateAtom::ResourceAttrInSet {
                attr: 0,
                values: vec![],
            }],
        ),
        filter_plan(
            None,
            vec![PredicateAtom::ResourceAttrInSet {
                attr: 0,
                values: vec![1, 1],
            }],
        ),
        filter_plan(
            None,
            vec![PredicateAtom::CompatibleEntityResource {
                relation: 9,
                forbid: false,
            }],
        ),
        filter_plan(
            None,
            vec![PredicateAtom::CompatibleEntityEntity {
                relation: 1,
                forbid: true,
            }],
        ),
        filter_plan(
            None,
            vec![PredicateAtom::CapacityFits { capacity_buffer: 9 }],
        ),
        group_plan_with_atom(0, PredicateAtom::EntityAttrEqConst { attr: 0, value: 0 }),
        group_plan_with_atom(
            1,
            PredicateAtom::SameEntityAttr {
                attr: 1,
                resource_filter: vec![PredicateAtom::EntityAttrEqConst { attr: 0, value: 0 }],
            },
        ),
        group_plan_with_atom(
            2,
            PredicateAtom::NoTimeConflict {
                interval_table: 9,
                entity_owner_attr: None,
                resource_owner_attr: None,
            },
        ),
    ];
    for plan in bad_filters {
        assert_invalid(plan);
    }

    for mode in [
        CostMode::Composite {
            per_assignment: None,
            activation: None,
            split_activation: None,
        },
        CostMode::Composite {
            per_assignment: Some(9),
            activation: None,
            split_activation: None,
        },
    ] {
        let mut bad_cost = pipeline_plan(false, Some(3));
        bad_cost.operations[4] = DecoderOp::ReduceCost {
            output: 4,
            assignments: 3,
            cost_mode: mode,
        };
        assert_invalid(bad_cost);
    }
}

#[test]
fn group_compatible_allow_relation_and_soft_assign_v1_reject() {
    let mut plan = pipeline_plan(false, None);
    plan.data.intervals[0].ends[0] = 0;
    plan.data.entity_attributes[1][1] = 10;
    plan.data.extra_capacities[1][0] = 1;
    plan.operations.remove(3);
    plan.operations[3] = DecoderOp::ReduceCost {
        output: 3,
        assignments: 2,
        cost_mode: CostMode::FixedActivation,
    };
    plan.result_slot = 3;
    if let DecoderOp::GroupCompatible { predicates, .. } = &mut plan.operations[2] {
        predicates[0] = PredicateAtom::CompatibleEntityEntity {
            relation: 1,
            forbid: false,
        };
    }
    let out = CompiledDecoder::compile(plan)
        .unwrap()
        .decode(&[0.1, 0.2, 0.3, 0.4])
        .unwrap();
    assert_eq!(out.assignments, vec![0, 0, -1, 1]);
    assert_eq!(out.group_assignments, vec![0, 0, -1, 1]);

    let mut v1_soft = v2_plan(
        4,
        vec![
            DecoderOp::SortEntities {
                output: 0,
                key_slice: 0,
            },
            DecoderOp::AssignFirstFeasible {
                output: 1,
                order: 0,
                candidates: None,
                capacity_slot: 0,
                policy: AssignPolicy::FirstFeasibleSoftCapacity,
            },
            DecoderOp::ReduceCost {
                output: 2,
                assignments: 1,
                cost_mode: CostMode::PerAssignment,
            },
        ],
        base_v2_data(),
    );
    v1_soft.schema_version = SCHEMA_VERSION;
    v1_soft.data.entity_attributes.clear();
    v1_soft.data.resource_attributes.clear();
    v1_soft.data.extra_capacities.clear();
    v1_soft.data.extra_costs.clear();
    v1_soft.data.relations.clear();
    v1_soft.data.intervals.clear();
    v1_soft.data.capacity_violation_penalty = 0.0;
    assert_invalid(v1_soft);
}
