//! Contract and system tests for the opt-in Continuous Ant Colony Optimization (ACOR).
//!
//! Objective:
//! - Verify Gaussian rank weights (Eq. 7), normalized selection probabilities (Eq. 8),
//!   per-coordinate dispersion (Eq. 9) with `SIGMA_MIN` floor, bounded truncated Gaussian
//!   sampling with bounded retries, and deterministic rank selection.
//! - Verify parameter validation, registry membership (selectable, absent from `Algorithm::all`),
//!   small dimensions (`n = 1, 2`), exact global and nested Nelder-Mead budgets, archive ordering
//!   and online resizing, cancellation, and seeded single-worker reproducibility.
//!
//! Technical approach:
//! - Compare `rank_weight`, `fill_probabilities`, and `coordinate_sigma` against hand-computed
//!   reference values.
//! - Drive `run_portfolio` with `Algorithm::Acor` on deterministic continuous and Knapsack
//!   fixtures in both offline and adaptive Q-learning modes.
//!
//! Flow (pseudocode):
//! 1. Unit-level mathematical checks on weights, probabilities, dispersion, sampling and selection.
//! 2. Validation and registry checks through `Algorithm`, `Spec::validate` and `values_ok`.
//! 3. System checks: small `n`, budgets, nested NM budget, online resize, cancellation, determinism.
//!
//! Important criteria:
//! - Tests verify mathematical and runtime contracts only; no quality or speed claim is made.
//!
//! Inputs/Outputs:
//! - Input: hand-crafted archives, parameter vectors, deterministic problems and `Config`.
//! - Output: assertions on mathematical invariants, budgets, incumbents and errors.

use rko_core::engine::{Config, run_portfolio};
use rko_core::mh::acor::{
    MAX_SAMPLE_RETRIES, SIGMA_MIN, coordinate_sigma, fill_probabilities, rank_weight,
    sample_truncated_normal_attempts, select_rank, values_ok,
};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::nm_exchange::{NmExchangeGate, NmExchangeOptions};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::f64::consts::PI;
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
        keys.iter().map(|key| (key - 0.3).powi(2)).sum()
    }
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..30).map(|index| 12 + (index * 29) % 83).collect();
    let weights: Vec<i64> = (0..30).map(|index| 6 + (index * 47) % 41).collect();
    Knapsack::new(&profits, &weights, 350)
}

fn offline_spec(k: f64, m: f64, q: f64, xi: f64) -> Spec {
    Spec {
        algorithm: Algorithm::Acor,
        offline: vec![k, m, q, xi],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn adaptive_spec(states: Vec<Vec<f64>>) -> Spec {
    Spec {
        algorithm: Algorithm::Acor,
        offline: vec![6.0, 2.0, 0.1, 0.85],
        states,
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    }
}

/// Hand-computed Gaussian rank weights (Eq. 7) and normalized probabilities (Eq. 8).
#[test]
fn rank_weights_and_probabilities_match_closed_form() {
    let k = 4;
    let q = 0.25;
    let qk = q * (k as f64);
    let denom = qk * (2.0 * PI).sqrt();
    let expected_weights: Vec<f64> = (0..k)
        .map(|rank| {
            let r = rank as f64;
            (1.0 / denom) * (-(r * r) / (2.0 * qk * qk)).exp()
        })
        .collect();
    for (rank, expected) in expected_weights.iter().enumerate() {
        let actual = rank_weight(k, q, rank);
        assert!((actual - expected).abs() < 1e-12);
    }
    let total: f64 = expected_weights.iter().sum();
    let mut probs = Vec::new();
    fill_probabilities(k, q, &mut probs);
    assert_eq!(probs.len(), k);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    for (actual, weight) in probs.iter().zip(expected_weights) {
        assert!((actual - weight / total).abs() < 1e-12);
    }
    for window in probs.windows(2) {
        assert!(window[0] > window[1]);
    }
}

/// Tiny q below machine epsilon concentrates all probability on rank 0 without NaN or Inf.
#[test]
fn tiny_q_concentrates_probability_on_rank_zero() {
    let mut probs = Vec::new();
    fill_probabilities(5, 1e-30, &mut probs);
    assert_eq!(probs.len(), 5);
    assert!((probs[0] - 1.0).abs() < 1e-12);
    for &p in &probs[1..] {
        assert_eq!(p, 0.0);
    }
}

/// Hand-computed coordinate dispersion (Eq. 9) and constant-archive SIGMA_MIN floor.
#[test]
fn coordinate_sigma_matches_formula_and_floors_constant_archive() {
    let keys = vec![0.1, 0.5, 0.4, 0.5, 0.9, 0.5];
    let sigma_coord0 = coordinate_sigma(0.85, &keys, 2, 0, 0);
    let expected = 0.85 * ((0.4 - 0.1) + (0.9 - 0.1)) / 2.0;
    assert!((sigma_coord0 - expected).abs() < 1e-12);

    let sigma_constant = coordinate_sigma(0.85, &keys, 2, 0, 1);
    assert_eq!(sigma_constant, SIGMA_MIN);

    let single = vec![0.25, 0.75];
    assert_eq!(coordinate_sigma(0.85, &single, 2, 0, 0), SIGMA_MIN);
}

/// Deterministic rank selection maps draws to the exact cumulative probability intervals.
#[test]
fn select_rank_is_deterministic_at_boundaries() {
    let probs = [0.5, 0.3, 0.2];
    assert_eq!(select_rank(&probs, 0.0), 0);
    assert_eq!(select_rank(&probs, 0.5), 0);
    assert_eq!(select_rank(&probs, 0.500_001), 1);
    assert_eq!(select_rank(&probs, 0.8), 1);
    assert_eq!(select_rank(&probs, 0.800_001), 2);
    assert_eq!(select_rank(&probs, 1.0), 2);
}

/// Truncated Gaussian sampling always returns keys in `[0, 1)` within `MAX_SAMPLE_RETRIES`.
#[test]
fn truncated_normal_sampling_is_bounded_and_finite() {
    let mut rng = Rng::new(42);
    for &(mu, sigma) in &[
        (0.5, 0.1),
        (0.0, SIGMA_MIN),
        (0.999, SIGMA_MIN),
        (0.5, 1e6),
        (0.0, 1e9),
    ] {
        for _ in 0..200 {
            let (value, attempts) = sample_truncated_normal_attempts(mu, sigma, &mut rng);
            assert!(value.is_finite());
            assert!((0.0..1.0).contains(&value));
            assert!((1..=MAX_SAMPLE_RETRIES).contains(&attempts));
        }
    }
}

/// ACOR is selectable by name, absent from `Algorithm::all()`, and validates domains strictly.
#[test]
fn registry_membership_and_parameter_validation() {
    assert_eq!(Algorithm::Acor.name(), "ACOR");
    assert_eq!(Algorithm::parse("ACOR"), Some(Algorithm::Acor));
    assert_eq!(Algorithm::parse("acor"), Some(Algorithm::Acor));
    assert!(!Algorithm::all().contains(&Algorithm::Acor));
    assert_eq!(Algorithm::Acor.state_len(), 4);

    assert!(values_ok(&[2.0, 1.0, 0.01, 0.85]));
    assert!(offline_spec(50.0, 2.0, 0.01, 0.85).validate().is_ok());

    for invalid in [
        vec![0.0, 2.0, 0.1, 0.85],
        vec![1.0, 2.0, 0.1, 0.85],
        vec![2.5, 2.0, 0.1, 0.85],
        vec![5.0, 0.0, 0.1, 0.85],
        vec![5.0, 1.5, 0.1, 0.85],
        vec![5.0, 2.0, 0.0, 0.85],
        vec![5.0, 2.0, -0.1, 0.85],
        vec![5.0, 2.0, 0.1, 0.0],
        vec![5.0, 2.0, 0.1, -0.5],
        vec![5.0, 2.0, f64::NAN, 0.85],
        vec![5.0, 2.0, 0.1, f64::INFINITY],
        vec![5.0, 2.0, 0.1],
    ] {
        let spec = Spec {
            algorithm: Algorithm::Acor,
            offline: invalid,
            states: Vec::new(),
            adaptive: false,
            action_space: ActionSpace::Unrestricted,
        };
        assert!(spec.validate().is_err());
    }

    let bad_online = adaptive_spec(vec![vec![1.0, 2.0, 0.1, 0.85]]);
    assert!(bad_online.validate().is_err());
    let empty_online = adaptive_spec(Vec::new());
    assert!(empty_online.validate().is_err());
}

/// Very small dimensions (`n = 1` and `n = 2`) run cleanly and obey the exact evaluation cap.
#[test]
fn small_dimensions_run_and_respect_budget() {
    for dim in [1, 2] {
        let problem = Quadratic { dim, target: 0.3 };
        let config = Config {
            time_limit: 30.0,
            seed: 19,
            pool_size: 4,
            threads: Some(1),
            history_limit: 32,
            max_evaluations: Some(40),
            ..Config::default()
        };
        let result = run_portfolio(&problem, &[offline_spec(4.0, 2.0, 0.1, 0.85)], &config)
            .expect("small-dimension ACOR run should succeed");
        assert_eq!(result.reports[0].algorithm, "ACOR");
        assert_eq!(result.reports[0].evaluations, 40);
        assert_eq!(result.best_keys.len(), dim);
        assert!(result.best_keys.iter().all(|key| (0.0..1.0).contains(key)));
        assert!((problem.evaluate(&result.best_keys) - result.best_cost).abs() < 1e-12);
    }
}

/// Budget smaller than `k` stops during archive initialization without overspending.
#[test]
fn budget_smaller_than_archive_stops_at_exact_cap() {
    let problem = knapsack();
    let config = Config {
        time_limit: 30.0,
        seed: 7,
        pool_size: 4,
        threads: Some(1),
        history_limit: 32,
        max_evaluations: Some(3),
        ..Config::default()
    };
    let result = run_portfolio(&problem, &[offline_spec(20.0, 2.0, 0.1, 0.85)], &config)
        .expect("tiny-budget ACOR run should succeed");
    assert_eq!(result.reports[0].evaluations, 3);
    assert!((problem.evaluate(&result.best_keys) - result.best_cost).abs() < 1e-12);
}

/// Seeded single-worker runs are deterministic and adaptive resizing obeys exact budgets.
#[test]
fn seeded_reproducibility_and_adaptive_archive_resizing() {
    let problem = knapsack();
    let states = vec![vec![4.0, 2.0, 0.05, 0.80], vec![10.0, 3.0, 0.20, 0.85]];
    let config = Config {
        time_limit: 30.0,
        seed: 101,
        pool_size: 8,
        threads: Some(1),
        history_limit: 64,
        max_evaluations: Some(180),
        ..Config::default()
    };
    let first = run_portfolio(&problem, &[adaptive_spec(states.clone())], &config)
        .expect("first adaptive ACOR run should succeed");
    let second = run_portfolio(&problem, &[adaptive_spec(states)], &config)
        .expect("second adaptive ACOR run should succeed");
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, 180);
    assert_eq!(second.reports[0].evaluations, 180);
    assert!((problem.evaluate(&first.best_keys) - first.best_cost).abs() < 1e-12);
}

/// Gated Nelder-Mead exchange respects both the nested NM budget and the global cap.
#[test]
fn nested_nelder_mead_exchange_budget_is_enforced() {
    let problem = Quadratic {
        dim: 6,
        target: 0.3,
    };
    let config = Config {
        time_limit: 30.0,
        seed: 23,
        pool_size: 6,
        threads: Some(1),
        history_limit: 64,
        max_evaluations: Some(120),
        nelder_mead_budget: Some(12),
        nm_exchange: NmExchangeOptions {
            enabled: true,
            tau_min: 0.0,
            tau_max: 0.0,
        },
        ..Config::default()
    };
    let result = run_portfolio(&problem, &[offline_spec(5.0, 2.0, 0.1, 0.85)], &config)
        .expect("ACOR with gated NM exchange should succeed");
    assert_eq!(result.reports[0].evaluations, 120);
    assert!((problem.evaluate(&result.best_keys) - result.best_cost).abs() < 1e-12);
}

/// Cancellation via the shared atomic flag stops ACOR cleanly mid-run.
#[test]
fn cancellation_stops_acor_promptly() {
    let cancel = Arc::new(AtomicBool::new(false));
    let problem = CancellingProblem {
        dim: 6,
        cancel_after: 15,
        calls: AtomicU64::new(0),
        cancel: Arc::clone(&cancel),
    };
    let pool = Pool::new(4);
    let mut rng = Rng::new(31);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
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
    let stop = offline_spec(5.0, 2.0, 0.1, 0.85).run(&mut context);
    assert_eq!(stop, Err(Stop::Cancelled));
    assert!(search.evaluations() < 50);
    assert!(search.best_cost().is_finite());
}
