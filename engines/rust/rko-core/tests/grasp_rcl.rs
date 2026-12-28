//! Contract and oracle tests for the opt-in RKO 3.0 GRASP RCL construction.
//!
//! Objective:
//! - Verify oracle invariants from RKO 3.0 `Program/src/mh/GRASP.h`: `alpha = 0` and `alpha = 1`
//!   RCL thresholds, constant costs, `n = 1` and `n = 2`, rounded grid endpoint inclusion,
//!   exact partial randomization mask, and bounded construction subbudget.
//! - Verify end-to-end offline and adaptive GRASP runs preserve legacy defaults, honor exact
//!   evaluation budgets and cancellation, witness every returned objective, and reproduce under
//!   a fixed seed with one worker.
//!
//! Technical approach:
//! - Test `rcl_indices`, `keys_per_step`, `within_grid_end`, and `resample_subset` directly.
//! - Run `run_portfolio` with `Algorithm::Grasp` on Knapsack, `n = 1`, and `n = 2` problems.
//!
//! Flow (pseudocode):
//! 1. Oracle tests for RCL thresholds, constant costs, log-sample sizing, grid tolerance and mask.
//! 2. Dimension `n = 1` and `n = 2` end-to-end tests.
//! 3. Offline and adaptive runs verifying budgets, witnesses, reproducibility and cancellation.
//!
//! Important criteria:
//! - No speed or optimization-quality claim is made; tests verify correctness and invariants.
//!
//! Inputs/Outputs:
//! - Input: scripted cost slices, small problems, Knapsack instance and `Config`.
//! - Output: assertions on RCL membership, masks, budgets, witnesses and stop reasons.

use rko_core::engine::{Config, run_portfolio};
use rko_core::mh::grasp_rcl::{
    CONSTRUCTION_CAP_SHARE, GRID_ENDPOINT_TOLERANCE, GraspConstruction, keys_per_step, rcl_indices,
    resample_subset, within_grid_end,
};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::collections::HashSet;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..50).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..50).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 600)
}

fn grasp_spec(adaptive: bool) -> Spec {
    let axes = vec![
        vec![0.0, 0.5, 1.0],
        vec![0.125, 0.0625],
        vec![0.015625, 0.0078125],
    ];
    Spec {
        algorithm: Algorithm::Grasp,
        offline: vec![0.125, 0.015625],
        states: QLearning::grid_states(&axes, |_| true),
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

fn run_grasp(
    problem: &dyn Problem,
    adaptive: bool,
    policy: GraspConstruction,
    seed: u64,
    max_evaluations: u64,
) -> rko_core::engine::PortfolioResult {
    let config = Config {
        time_limit: 30.0,
        seed,
        pool_size: 8,
        threads: Some(1),
        history_limit: 64,
        max_evaluations: Some(max_evaluations),
        grasp_construction: policy,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        ..Config::default()
    };
    run_portfolio(problem, &[grasp_spec(adaptive)], &config).expect("GRASP run should succeed")
}

/// RCL membership oracle for alpha=0, alpha=1, intermediate alpha, constant costs and non-finite.
#[test]
fn rcl_oracle_covers_alpha_extremes_and_constant_costs() {
    let mut out = Vec::new();
    let costs = [10.0, 2.0, 6.0, 2.0, 14.0];

    rcl_indices(&costs, 0.0, &mut out);
    assert_eq!(out, vec![1, 3]);

    rcl_indices(&costs, 1.0, &mut out);
    assert_eq!(out, vec![0, 1, 2, 3, 4]);

    rcl_indices(&costs, 0.5, &mut out);
    assert_eq!(out, vec![1, 2, 3]);

    let constant = [5.0, 5.0, 5.0];
    rcl_indices(&constant, 0.0, &mut out);
    assert_eq!(out, vec![0, 1, 2]);

    let with_nan = [f64::INFINITY, 3.0, f64::NAN, 7.0];
    rcl_indices(&with_nan, 0.0, &mut out);
    assert_eq!(out, vec![1]);
    rcl_indices(&with_nan, 1.0, &mut out);
    assert_eq!(out, vec![1, 3]);
}

/// Log-size sample count and relative grid endpoint tolerance match GRASP.h.
#[test]
fn keys_per_step_and_rounded_grid_endpoint_match_v3() {
    assert_eq!(keys_per_step(1), 2);
    assert_eq!(keys_per_step(2), 2);
    assert_eq!(keys_per_step(3), 2);
    assert_eq!(keys_per_step(4), 2);
    assert_eq!(keys_per_step(5), 3);
    assert_eq!(keys_per_step(16), 4);
    assert_eq!(keys_per_step(100), 7);

    assert_eq!(CONSTRUCTION_CAP_SHARE, 0.10);
    assert_eq!(GRID_ENDPOINT_TOLERANCE, 1e-6);

    let rounded_end = 0.015625 * (1.0 + 5e-7);
    assert!(within_grid_end(0.015625, rounded_end));
    assert!(!within_grid_end(0.015625, 0.015625 * (1.0 + 1e-4)));
}

/// Partial randomization mutates only the unfixed mask and keeps fixed coordinates bitwise equal.
#[test]
fn resample_subset_respects_exact_randomization_mask() {
    let mut rng = Rng::new(42);
    let original: Vec<f64> = (0..20).map(|idx| (idx as f64 + 0.5) / 20.0).collect();
    let mut keys = original.clone();
    let mut unfixed = Vec::new();
    let count = resample_subset(&mut keys, &mut unfixed, &mut rng);
    assert_eq!(count, unfixed.len());
    assert!((6..=14).contains(&count), "count {count}");
    let mask: HashSet<usize> = unfixed.iter().copied().collect();
    assert_eq!(mask.len(), count);
    for (index, (&before, &after)) in original.iter().zip(&keys).enumerate() {
        assert!((0.0..1.0).contains(&after));
        if !mask.contains(&index) {
            assert_eq!(before.to_bits(), after.to_bits());
        }
    }
}

/// Dimensions n=1 and n=2 run safely to the exact budget under v3_rcl.
#[test]
fn small_dimensions_n1_and_n2_run_safely() {
    struct SumSq(usize);
    impl Problem for SumSq {
        fn dimension(&self) -> usize {
            self.0
        }

        fn evaluate(&self, keys: &[f64]) -> f64 {
            keys.iter().map(|key| (key - 0.35).powi(2)).sum()
        }
    }

    for dim in [1_usize, 2_usize] {
        let problem = SumSq(dim);
        let result = run_grasp(&problem, false, GraspConstruction::V3Rcl, 5, 120);
        assert_eq!(result.reports[0].evaluations, 120);
        assert_eq!(result.reports[0].stop, Stop::MaxEvaluations);
        assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
    }
}

/// Offline and adaptive v3_rcl runs respect budgets, witnesses, reproducibility and cancellation.
#[test]
fn offline_and_adaptive_v3_rcl_respect_budget_witness_and_cancellation() {
    let problem = knapsack();
    for adaptive in [false, true] {
        let legacy_default = run_grasp(&problem, adaptive, GraspConstruction::default(), 9, 800);
        let legacy_explicit = run_grasp(&problem, adaptive, GraspConstruction::Legacy, 9, 800);
        assert_eq!(legacy_default.best_cost, legacy_explicit.best_cost);
        assert_eq!(legacy_default.best_keys, legacy_explicit.best_keys);

        let first = run_grasp(&problem, adaptive, GraspConstruction::V3Rcl, 9, 800);
        let second = run_grasp(&problem, adaptive, GraspConstruction::V3Rcl, 9, 800);
        assert_eq!(first.reports[0].evaluations, 800);
        assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
        assert_eq!(first.best_cost, second.best_cost);
        assert_eq!(first.best_keys, second.best_keys);
        assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    }

    let cancel = AtomicBool::new(true);
    let pool = Pool::new(4);
    let mut rng = Rng::new(3);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
        .with_max_evaluations(200);
    let mut context = Context {
        search: &mut search,
        pool: &pool,
        rng: &mut rng,
        source: 0,
        strategy: 1,
        progress_schedule: false,
        binary_epoch_reward: false,
        improvement_schedule: false,
        pso_ring_topology: false,
        ga_generation: Default::default(),
        candidate_intensification: Default::default(),
        pso_motion: rko_core::mh::pso::PsoMotionOptions::default(),
        pso_stagnation_restart: false,
        sa_t0_auto: false,
        shaker: rko_core::operators::Shaker::new(rko_core::operators::ShakeMoves::Classic),
        boundary: rko_core::boundary::Boundary::Reject,
        ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
        vns_options: rko_core::mh::vns::VnsOptions::default(),
        grasp_construction: GraspConstruction::V3Rcl,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        relative_temperature: false,
        brkga_options: rko_core::mh::brkga::BrkgaOptions::default(),
        de_options: rko_core::mh::de::DeOptions::default(),
        ipr_options: rko_core::mh::ipr::IprOptions::default(),
        nm_exchange: rko_core::nm_exchange::NmExchangeGate::new(
            0,
            rko_core::nm_exchange::NmExchangeOptions::default(),
        ),
        sa_cycle: rko_core::mh::sa_cycle::SaCycleOptions::default(),
    };
    assert_eq!(grasp_spec(false).run(&mut context), Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}
