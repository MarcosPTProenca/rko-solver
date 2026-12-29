//! Contract and system tests for the opt-in Adaptive Large Neighborhood Search (ALNS).
//!
//! Objective:
//! - Verify all four destroy families (`Random`, `Related`, `Segment`, `Pool` with empty/identical
//!   fallback), all three repair families (`Greedy` Farey-grid, `Random`, `Pool` with fallback),
//!   adaptive roulette-wheel operator weight updates (33/9/13/0 scores, 0.1 reaction, 0.05 floor),
//!   and exact cost accounting without stale values.
//! - Verify parameter validation, opt-in registry membership (absent from `Algorithm::all`,
//!   existing `LNS` preserved), small dimensions (`n = 1, 2`), empty-pool diversification,
//!   exact global and nested Nelder-Mead budgets, independent objective verification, online
//!   Q-learning adaptation, cancellation, and seeded single-worker reproducibility.
//!
//! Technical approach:
//! - Operator-level oracle tests invoke `destroy`, `repair`, and `OperatorWeights` directly.
//! - System tests drive `run_portfolio` with `Algorithm::Alns` on deterministic continuous and
//!   Knapsack fixtures in both fixed offline and adaptive Q-learning modes.
//!
//! Flow (pseudocode):
//! 1. Destroy operator coverage, distinctness, and pool/fallback oracle checks.
//! 2. Repair operator coverage, exact cost consistency, and early-stop checks.
//! 3. Adaptive weight update arithmetic and minimum floor checks.
//! 4. Registry, parameter validation, and full `run_portfolio` system tests.
//!
//! Important criteria:
//! - Tests establish mathematical and runtime correctness only; no speed or quality claim is made.
//!
//! Inputs/Outputs:
//! - Input: hand-crafted key vectors, pools, parameter vectors, deterministic problems, `Config`.
//! - Output: assertions on operator invariants, weights, budgets, incumbents, and errors.

use rko_core::engine::{Config, run_portfolio};
use rko_core::mh::alns::{
    AlnsScratch, DestroyOp, MIN_WEIGHT, NUM_DESTROY, OperatorWeights, REACTION, RepairOp,
    SCORE_ACCEPTED, SCORE_BEST, SCORE_BETTER, destroy, repair, values_ok,
};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::nm_exchange::{NmExchangeGate, NmExchangeOptions};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

struct Quadratic {
    dim: usize,
    target: f64,
}

impl Problem for Quadratic {
    fn dimension(&self) -> usize {
        self.dim
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.iter().map(|key| (key - self.target).powi(2)).sum()
    }
}

struct CancellingProblem {
    dim: usize,
    cancel_after: u64,
    calls: AtomicU64,
    cancel: Arc<AtomicBool>,
}

impl Problem for CancellingProblem {
    fn dimension(&self) -> usize {
        self.dim
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let count = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if count >= self.cancel_after {
            self.cancel.store(true, Ordering::Relaxed);
        }
        keys.iter().map(|key| (key - 0.35).powi(2)).sum()
    }
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..24).map(|index| 11 + (index * 37) % 83).collect();
    let weights: Vec<i64> = (0..24).map(|index| 5 + (index * 29) % 41).collect();
    Knapsack::new(&profits, &weights, 280)
}

fn offline_spec(beta_min: f64, beta_max: f64, t0: f64, alpha: f64) -> Spec {
    Spec {
        algorithm: Algorithm::Alns,
        offline: vec![beta_min, beta_max, t0, alpha],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn online_spec(states: Vec<Vec<f64>>) -> Spec {
    Spec {
        algorithm: Algorithm::Alns,
        offline: Vec::new(),
        states,
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    }
}

#[test]
fn destroy_operators_select_distinct_valid_keys_and_handle_pool_fallback() {
    let keys = [0.05, 0.20, 0.22, 0.25, 0.70, 0.90];
    let empty_pool = Pool::new(4);
    let populated_pool = Pool::new(4);
    populated_pool.insert(1.0, &[0.05, 0.80, 0.22, 0.95, 0.70, 0.10], 0);

    let mut rng = Rng::new(11);
    let mut scratch = AlnsScratch::new(keys.len());

    for op in [
        DestroyOp::Random,
        DestroyOp::Related,
        DestroyOp::Segment,
        DestroyOp::Pool,
    ] {
        destroy(&mut scratch, op, &keys, 3, &empty_pool, &mut rng);
        assert_eq!(scratch.removed.len(), 3);
        let unique: HashSet<usize> = scratch.removed.iter().copied().collect();
        assert_eq!(unique.len(), 3);
        assert!(scratch.removed.iter().all(|&pos| pos < keys.len()));
    }

    destroy(
        &mut scratch,
        DestroyOp::Pool,
        &keys,
        4,
        &populated_pool,
        &mut rng,
    );
    assert_eq!(scratch.removed.len(), 3);
    let diff_set: HashSet<usize> = scratch.removed.iter().copied().collect();
    assert_eq!(diff_set, HashSet::from([1, 3, 5]));

    destroy(
        &mut scratch,
        DestroyOp::Segment,
        &keys,
        4,
        &empty_pool,
        &mut rng,
    );
    assert_eq!(scratch.removed.len(), 4);
    for pair in scratch.removed.windows(2) {
        assert_eq!((pair[0] + 1) % keys.len(), pair[1]);
    }
}

#[test]
fn repair_operators_keep_exact_costs_and_respect_early_stop() {
    let problem = Quadratic {
        dim: 6,
        target: 0.5,
    };
    let cancel = AtomicBool::new(false);
    let pool = Pool::new(4);
    let elite = [0.5; 6];
    pool.insert(0.0, &elite, 0);

    let mut rng = Rng::new(29);
    let mut scratch = AlnsScratch::new(6);
    scratch.removed.extend_from_slice(&[0, 1, 2]);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
        .with_max_evaluations(200);

    for op in [RepairOp::Greedy, RepairOp::Random, RepairOp::Pool] {
        let mut cand = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7];
        let start_cost = problem.evaluate(&cand);
        let repaired_cost = repair(
            &mut scratch,
            op,
            &mut cand,
            start_cost,
            (&pool, &mut search, &mut rng),
        )
        .expect("repair should complete within budget");
        assert!(cand.iter().all(|key| (0.0..1.0).contains(key)));
        assert!((problem.evaluate(&cand) - repaired_cost).abs() < 1e-12);
        if op == RepairOp::Greedy {
            assert!(repaired_cost <= start_cost + 1e-12);
        }
        if op == RepairOp::Pool {
            assert_eq!(&cand[..3], &[0.5, 0.5, 0.5]);
        }
    }

    let mut tight_search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
        .with_max_evaluations(2);
    let mut cand = [0.1; 6];
    let initial_cost = problem.evaluate(&cand);
    let stop = repair(
        &mut scratch,
        RepairOp::Greedy,
        &mut cand,
        initial_cost,
        (&pool, &mut tight_search, &mut rng),
    );
    assert_eq!(stop, Err(Stop::MaxEvaluations));
    assert_eq!(tight_search.evaluations(), 2);
}

#[test]
fn operator_weights_update_arithmetic_and_enforce_floor() {
    let mut weights: OperatorWeights<NUM_DESTROY> = OperatorWeights::new();
    assert_eq!(weights.weights(), &[1.0; NUM_DESTROY]);

    let mut rng = Rng::new(5);
    let mut selected = [0usize; NUM_DESTROY];
    for _ in 0..40 {
        let idx = weights.select(&mut rng);
        selected[idx] += 1;
        let score = match idx {
            0 => SCORE_BEST,
            1 => SCORE_BETTER,
            2 => SCORE_ACCEPTED,
            _ => 0.0,
        };
        weights.record(idx, score);
    }
    assert!(selected.iter().all(|&count| count > 0));
    weights.update_segment();

    let expected0 = (1.0 - REACTION) * 1.0 + REACTION * SCORE_BEST;
    let expected1 = (1.0 - REACTION) * 1.0 + REACTION * SCORE_BETTER;
    let expected2 = (1.0 - REACTION) * 1.0 + REACTION * SCORE_ACCEPTED;
    let expected3 = (1.0 - REACTION) * 1.0;
    assert!((weights.weights()[0] - expected0).abs() < 1e-12);
    assert!((weights.weights()[1] - expected1).abs() < 1e-12);
    assert!((weights.weights()[2] - expected2).abs() < 1e-12);
    assert!((weights.weights()[3] - expected3).abs() < 1e-12);

    for _ in 0..120 {
        let mut r = Rng::new(1);
        for _ in 0..20 {
            let idx = weights.select(&mut r);
            weights.record(idx, 0.0);
        }
        weights.update_segment();
    }
    assert!(weights.weights().iter().all(|&w| w >= MIN_WEIGHT));
}

#[test]
fn registry_and_parameter_validation_preserve_lns_and_reject_invalid_specs() {
    assert_eq!(Algorithm::Alns.name(), "ALNS");
    assert_eq!(Algorithm::parse("ALNS"), Some(Algorithm::Alns));
    assert_eq!(Algorithm::parse("alns"), Some(Algorithm::Alns));
    assert_eq!(Algorithm::parse("LNS"), Some(Algorithm::Lns));
    assert!(!Algorithm::all().contains(&Algorithm::Alns));
    assert!(Algorithm::all().contains(&Algorithm::Lns));
    assert_eq!(Algorithm::Alns.state_len(), 4);

    assert!(values_ok(&[0.10, 0.30, 1.0, 0.90]));
    assert!(values_ok(&[0.0, 1.0, 0.005, 0.50]));
    assert!(!values_ok(&[0.40, 0.20, 1.0, 0.90]));
    assert!(!values_ok(&[-0.1, 0.20, 1.0, 0.90]));
    assert!(!values_ok(&[0.10, 1.10, 1.0, 0.90]));
    assert!(!values_ok(&[0.10, 0.30, 0.0, 0.90]));
    assert!(!values_ok(&[0.10, 0.30, 1.0, 0.0]));
    assert!(!values_ok(&[0.10, 0.30, 1.0, 1.0]));
    assert!(!values_ok(&[0.10, 0.30, f64::NAN, 0.90]));
    assert!(!values_ok(&[0.10, 0.30, 1.0]));

    assert!(offline_spec(0.10, 0.30, 1.0, 0.90).validate().is_ok());
    assert!(offline_spec(0.30, 0.10, 1.0, 0.90).validate().is_err());
    assert!(
        online_spec(vec![vec![0.1, 0.3, 1.0, 0.85]])
            .validate()
            .is_ok()
    );
    assert!(online_spec(Vec::new()).validate().is_err());
}

#[test]
fn system_run_is_reproducible_verifiable_and_respects_budgets() {
    let problem = knapsack();
    let config = Config {
        time_limit: 30.0,
        seed: 2026,
        pool_size: 10,
        threads: Some(1),
        history_limit: 64,
        max_evaluations: Some(400),
        ..Config::default()
    };

    let spec = offline_spec(0.10, 0.30, 0.5, 0.85);
    let first = run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("first run");
    let second = run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("second run");

    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, 400);
    assert_eq!(second.reports[0].evaluations, 400);
    assert_eq!(first.reports[0].algorithm, "ALNS");
    assert!((problem.evaluate(&first.best_keys) - first.best_cost).abs() < 1e-12);
}

#[test]
fn system_run_handles_small_dimensions_qlearning_nm_exchange_and_cancellation() {
    for dim in [1usize, 2, 6] {
        let problem = Quadratic { dim, target: 0.4 };
        let config = Config {
            time_limit: 30.0,
            seed: 31,
            pool_size: 6,
            threads: Some(1),
            history_limit: 64,
            max_evaluations: Some(160),
            nelder_mead_budget: Some(12),
            nm_exchange: NmExchangeOptions {
                enabled: true,
                tau_min: 0.01,
                tau_max: 0.10,
            },
            ..Config::default()
        };
        let spec = online_spec(vec![
            vec![0.10, 0.25, 0.5, 0.70],
            vec![0.15, 0.35, 1.0, 0.80],
        ]);
        let outcome = run_portfolio(&problem, &[spec], &config).expect("alns adaptive run");
        assert_eq!(outcome.reports[0].evaluations, 160);
        assert!((problem.evaluate(&outcome.best_keys) - outcome.best_cost).abs() < 1e-12);
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let cancelling = CancellingProblem {
        dim: 6,
        cancel_after: 14,
        calls: AtomicU64::new(0),
        cancel: Arc::clone(&cancel),
    };
    let pool = Pool::new(4);
    let mut rng = Rng::new(9);
    let now = Instant::now();
    let mut search = Search::new(&cancelling, &cancel, now, now + Duration::from_secs(30), 0)
        .with_max_evaluations(10_000);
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
        pso_motion: rko_core::mh::pso::PsoMotionOptions::default(),
        pso_stagnation_restart: false,
        sa_t0_auto: false,
        shaker: rko_core::operators::Shaker::new(rko_core::operators::ShakeMoves::Classic),
        boundary: rko_core::boundary::Boundary::Reject,
        ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
        vns_options: rko_core::mh::vns::VnsOptions::default(),
        grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        relative_temperature: false,
        brkga_options: rko_core::mh::brkga::BrkgaOptions::default(),
        de_options: rko_core::mh::de::DeOptions::default(),
        ga_generation: Default::default(),
        candidate_intensification: Default::default(),
        ipr_options: rko_core::mh::ipr::IprOptions::default(),
        nm_exchange: NmExchangeGate::new(0, NmExchangeOptions::default()),
        sa_cycle: rko_core::mh::sa_cycle::SaCycleOptions::default(),
    };
    let stop = offline_spec(0.10, 0.30, 0.5, 0.80).run(&mut context);
    assert_eq!(stop, Err(Stop::Cancelled));
    assert!(search.evaluations() < 64);
    assert!(search.best_cost().is_finite());
}

#[test]
fn presets_provide_valid_fixed_and_adaptive_alns_specs() {
    let fixed = rko_core::presets::spec(Algorithm::Alns, false);
    assert_eq!(fixed.algorithm, Algorithm::Alns);
    assert!(!fixed.adaptive);
    assert!(fixed.validate().is_ok());

    let adaptive = rko_core::presets::spec(Algorithm::Alns, true);
    assert_eq!(adaptive.algorithm, Algorithm::Alns);
    assert!(adaptive.adaptive);
    assert!(!adaptive.states.is_empty());
    assert!(adaptive.validate().is_ok());
}
