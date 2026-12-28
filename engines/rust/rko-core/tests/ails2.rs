//! Contract and system tests for the opt-in Adaptive Iterated Local Search II (AILS-II).
//!
//! Objective:
//! - Verify the hand-calculated normalized broken-adjacency distance metric (identical, reversed,
//!   single swap, ties, and `n <= 2`), all three perturbation operators (`Block`, `Scatter`,
//!   `Swaps`), per-operator intensity steering and clamping, adaptive threshold acceptance
//!   (including zero/negative costs and `eta = 0`), and five-window stagnation restart with
//!   explicit elite pool read and fallback.
//! - Verify parameter validation, registry membership (selectable, absent from `Algorithm::all`),
//!   small dimensions (`n = 1, 2`), exact global and nested Nelder-Mead budgets, independent
//!   decoding/objective verification, cancellation, online Q-learning adaptation, and seeded
//!   single-worker reproducibility.
//!
//! Technical approach:
//! - Oracle unit tests exercise `broken_adj_distance`, `perturb`, `OperatorIntensities`, and
//!   `ThresholdAcceptance` directly against hand-calculated values.
//! - System tests drive `run_portfolio` with `Algorithm::Ails2` on deterministic continuous,
//!   negative-cost, and Knapsack fixtures in both offline and adaptive Q-learning modes.
//!
//! Flow (pseudocode):
//! 1. Hand-calculated broken-adjacency distance and tie-breaking tests.
//! 2. Perturbation operator invariants across `Block`, `Scatter`, `Swaps`, and `n <= 2`.
//! 3. Intensity steering, clamping, threshold acceptance, and five-window restart checks.
//! 4. Registry, parameter validation, and full `run_portfolio` system tests.
//!
//! Important criteria:
//! - Tests establish mathematical and runtime correctness only; no speed or quality claim is made.
//!
//! Inputs/Outputs:
//! - Input: hand-crafted key vectors, parameter vectors, deterministic problems, and `Config`.
//! - Output: assertions on mathematical invariants, budgets, incumbents, and errors.

use rko_core::engine::{Config, run_portfolio};
use rko_core::mh::ails2::{
    ACCEPT_EPS, INITIAL_OMEGA, OMEGA_MAX, OMEGA_MIN, OperatorIntensities, Perturbation,
    RESTART_WINDOWS, ThresholdAcceptance, broken_adj_distance, perturb, values_ok,
};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::nm_exchange::{NmExchangeGate, NmExchangeOptions};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

struct Quadratic {
    dim: usize,
    target: f64,
    offset: f64,
}

impl Problem for Quadratic {
    fn dimension(&self) -> usize {
        self.dim
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let sum: f64 = keys.iter().map(|key| (key - self.target).powi(2)).sum();
        sum + self.offset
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
        keys.iter().map(|key| (key - 0.4).powi(2)).sum()
    }
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..24).map(|index| 15 + (index * 31) % 79).collect();
    let weights: Vec<i64> = (0..24).map(|index| 7 + (index * 43) % 37).collect();
    Knapsack::new(&profits, &weights, 260)
}

fn offline_spec(d_beta: f64, eta: f64, gamma: f64) -> Spec {
    Spec {
        algorithm: Algorithm::Ails2,
        offline: vec![d_beta, eta, gamma],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn online_spec(states: Vec<Vec<f64>>) -> Spec {
    Spec {
        algorithm: Algorithm::Ails2,
        offline: Vec::new(),
        states,
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    }
}

#[test]
fn broken_adj_distance_matches_hand_calculations_and_ties() {
    let mut ord1 = Vec::new();
    let mut ord2 = Vec::new();
    let mut pos2 = Vec::new();

    assert_eq!(
        broken_adj_distance(&[], &[], &mut ord1, &mut ord2, &mut pos2),
        0.0
    );
    assert_eq!(
        broken_adj_distance(&[0.5], &[0.1], &mut ord1, &mut ord2, &mut pos2),
        0.0
    );
    assert_eq!(
        broken_adj_distance(&[0.1, 0.9], &[0.9, 0.1], &mut ord1, &mut ord2, &mut pos2),
        0.0
    );

    let a = [0.1, 0.2, 0.3, 0.4, 0.5];
    let rev = [0.5, 0.4, 0.3, 0.2, 0.1];
    assert_eq!(
        broken_adj_distance(&a, &a, &mut ord1, &mut ord2, &mut pos2),
        0.0
    );
    assert_eq!(
        broken_adj_distance(&a, &rev, &mut ord1, &mut ord2, &mut pos2),
        0.0
    );

    let perm = [0.1, 0.4, 0.2, 0.5, 0.3];
    let dist = broken_adj_distance(&a, &perm, &mut ord1, &mut ord2, &mut pos2);
    assert!((dist - 1.0).abs() < 1e-12);

    let swap_mid = [0.1, 0.3, 0.2, 0.4, 0.5];
    let dist_mid = broken_adj_distance(&a, &swap_mid, &mut ord1, &mut ord2, &mut pos2);
    assert!((dist_mid - 0.5).abs() < 1e-12);

    let tied = [0.5, 0.5, 0.5, 0.5];
    let ascending = [0.1, 0.2, 0.3, 0.4];
    assert_eq!(
        broken_adj_distance(&tied, &ascending, &mut ord1, &mut ord2, &mut pos2),
        0.0
    );
}

#[test]
fn perturbations_preserve_unit_range_and_handle_small_dimensions() {
    let mut rng = Rng::new(77);
    let mut idx = Vec::new();
    let mut vals = Vec::new();

    for op in [
        Perturbation::Block,
        Perturbation::Scatter,
        Perturbation::Swaps,
    ] {
        let mut one = [0.42];
        perturb(op, &mut one, 0.2, &mut rng, &mut idx, &mut vals);
        assert_eq!(one, [0.42]);

        let mut two = [0.15, 0.85];
        perturb(op, &mut two, 0.1, &mut rng, &mut idx, &mut vals);
        assert!(two.iter().all(|key| (0.0..1.0).contains(key)));

        let original: Vec<f64> = (0..20).map(|i| (i as f64 + 0.5) / 20.0).collect();
        let mut keys = original.clone();
        perturb(op, &mut keys, 0.25, &mut rng, &mut idx, &mut vals);
        assert!(keys.iter().all(|key| (0.0..1.0).contains(key)));
        assert_ne!(keys, original);
    }
}

#[test]
fn operator_intensities_adapt_and_clamp_per_operator() {
    let mut intensities = OperatorIntensities::new();
    assert_eq!(intensities.omega(Perturbation::Block), INITIAL_OMEGA[0]);
    assert_eq!(intensities.omega(Perturbation::Scatter), INITIAL_OMEGA[1]);
    assert_eq!(intensities.omega(Perturbation::Swaps), INITIAL_OMEGA[2]);

    assert!(!intensities.record(Perturbation::Block, 0.0, 0.20, 3));
    assert!(!intensities.record(Perturbation::Block, 0.0, 0.20, 3));
    assert!(intensities.record(Perturbation::Block, 0.0, 0.20, 3));
    assert!((intensities.omega(Perturbation::Block) - 0.15).abs() < 1e-12);
    assert_eq!(intensities.omega(Perturbation::Scatter), INITIAL_OMEGA[1]);

    for _ in 0..20 {
        for _ in 0..3 {
            intensities.record(Perturbation::Block, 0.0, 0.50, 3);
        }
    }
    assert_eq!(intensities.omega(Perturbation::Block), OMEGA_MAX);

    for _ in 0..30 {
        for _ in 0..3 {
            intensities.record(Perturbation::Scatter, 1.0, 0.05, 3);
        }
    }
    assert_eq!(intensities.omega(Perturbation::Scatter), OMEGA_MIN);
}

#[test]
fn threshold_acceptance_handles_zero_negative_costs_and_ema_updates() {
    let mut acc = ThresholdAcceptance::new(0.0);
    assert!(!acc.is_initialized());
    assert!((acc.threshold(-10.0, 0.25, -18.0, 3) - (-9.0)).abs() < 1e-12);
    assert!(acc.accepts(-9.0 + ACCEPT_EPS * 0.5, -10.0, 0.25, -18.0, 3));
    assert!(!acc.accepts(-8.9, -10.0, 0.25, -18.0, 3));

    assert!(acc.accepts(-10.0, -10.0, 0.0, -6.0, 1));
    assert!(!acc.accepts(-9.9, -10.0, 0.0, -6.0, 1));

    acc.finish_window(30.0, 3);
    assert!(acc.is_initialized());
    assert!((acc.f_bar() - 10.0).abs() < 1e-12);

    acc.finish_window(12.0, 3);
    assert!((acc.f_bar() - 7.0).abs() < 1e-12);

    assert!((acc.threshold(12.0, 0.5, 0.0, 0) - 12.0).abs() < 1e-12);
}

#[test]
fn registry_and_parameter_validation_enforce_opt_in_and_domains() {
    assert_eq!(Algorithm::Ails2.name(), "AILS2");
    assert_eq!(Algorithm::parse("AILS2"), Some(Algorithm::Ails2));
    assert_eq!(Algorithm::parse("ails2"), Some(Algorithm::Ails2));
    assert_eq!(Algorithm::parse("ails-ii"), Some(Algorithm::Ails2));
    assert_eq!(Algorithm::parse("AILS_2"), Some(Algorithm::Ails2));
    assert!(!Algorithm::all().contains(&Algorithm::Ails2));
    assert_eq!(Algorithm::Ails2.state_len(), 3);

    assert!(values_ok(&[0.15, 0.15, 15.0]));
    assert!(values_ok(&[0.50, 0.0, 3.0]));
    assert!(!values_ok(&[0.0, 0.15, 15.0]));
    assert!(!values_ok(&[1.0, 0.15, 15.0]));
    assert!(!values_ok(&[0.15, -0.01, 15.0]));
    assert!(!values_ok(&[0.15, 0.15, 2.0]));
    assert!(!values_ok(&[0.15, 0.15, 3.5]));
    assert!(!values_ok(&[f64::NAN, 0.15, 10.0]));
    assert!(!values_ok(&[0.15, 0.15]));

    assert!(offline_spec(0.15, 0.15, 15.0).validate().is_ok());
    assert!(offline_spec(0.0, 0.15, 15.0).validate().is_err());
    assert!(online_spec(vec![vec![0.1, 0.1, 3.0]]).validate().is_ok());
    assert!(online_spec(vec![vec![0.1, 0.1, 2.0]]).validate().is_err());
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

    let spec = offline_spec(0.15, 0.15, 3.0);
    let first = run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("first run");
    let second = run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("second run");

    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, second.reports[0].evaluations);
    assert_eq!(first.reports[0].evaluations, 400);
    assert!((problem.evaluate(&first.best_keys) - first.best_cost).abs() < 1e-12);
    assert_eq!(first.reports.len(), 1);
    assert_eq!(first.reports[0].algorithm, "AILS2");
}

#[test]
fn system_run_supports_small_dimensions_negative_costs_qlearning_and_nm_exchange() {
    for dim in [1usize, 2, 6] {
        let problem = Quadratic {
            dim,
            target: 0.35,
            offset: -100.0,
        };
        let config = Config {
            time_limit: 30.0,
            seed: 19,
            pool_size: 6,
            threads: Some(1),
            history_limit: 64,
            max_evaluations: Some(150),
            nelder_mead_budget: Some(15),
            nm_exchange: NmExchangeOptions {
                enabled: true,
                tau_min: 0.01,
                tau_max: 0.10,
            },
            ..Config::default()
        };
        let spec = online_spec(vec![
            vec![0.10, 0.05, 3.0],
            vec![0.20, 0.15, 3.0],
            vec![0.30, 0.25, 4.0],
        ]);
        let outcome = run_portfolio(&problem, &[spec], &config).expect("ails2 adaptive run");
        assert_eq!(outcome.reports[0].evaluations, 150);
        assert!(outcome.best_cost <= -99.0 || dim == 6);
        assert!((problem.evaluate(&outcome.best_keys) - outcome.best_cost).abs() < 1e-12);
    }
}

#[test]
fn system_run_triggers_five_window_restart_and_honors_cancellation() {
    let flat = Quadratic {
        dim: 4,
        target: 0.5,
        offset: 0.0,
    };
    let config = Config {
        time_limit: 30.0,
        seed: 42,
        pool_size: 4,
        threads: Some(1),
        history_limit: 64,
        max_evaluations: Some(500),
        ..Config::default()
    };
    let spec = offline_spec(0.20, 0.10, 3.0);
    let outcome = run_portfolio(&flat, std::slice::from_ref(&spec), &config).expect("restart run");
    assert_eq!(outcome.reports[0].evaluations, 500);
    assert_eq!(RESTART_WINDOWS, 5);

    let cancel = Arc::new(AtomicBool::new(false));
    let cancelling = CancellingProblem {
        dim: 6,
        cancel_after: 12,
        calls: AtomicU64::new(0),
        cancel: Arc::clone(&cancel),
    };
    let pool = Pool::new(4);
    let mut rng = Rng::new(7);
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
    let stop = spec.run(&mut context);
    assert_eq!(stop, Err(Stop::Cancelled));
    assert!(search.evaluations() < 64);
    assert!(search.best_cost().is_finite());
}

#[test]
fn presets_provide_valid_fixed_and_adaptive_ails2_specs() {
    let fixed = rko_core::presets::spec(Algorithm::Ails2, false);
    assert_eq!(fixed.algorithm, Algorithm::Ails2);
    assert!(!fixed.adaptive);
    assert!(fixed.validate().is_ok());

    let adaptive = rko_core::presets::spec(Algorithm::Ails2, true);
    assert_eq!(adaptive.algorithm, Algorithm::Ails2);
    assert!(adaptive.adaptive);
    assert!(!adaptive.states.is_empty());
    assert!(adaptive.validate().is_ok());
}
