//! Unit and integration tests for opt-in RKO 3.0 relative-temperature acceptance in SA and GRASP.
//!
//! Objective:
//! - Verify `RelativeScale` scale-invariance under positive affine objective transformations
//!   `a * f(x) + b` (`a > 0`), including negative and zero objectives.
//! - Verify exponent stability and safe handling of zero, tiny, huge and non-finite deltas.
//! - Verify SA and GRASP portfolio execution with `relative_temperature = true`, exact global
//!   and nested evaluation budgets, cancellation, seeded single-worker reproducibility and
//!   validation rejections.
//!
//! Technical approach:
//! - Compare `RelativeScale` sequences across positive affine rescalings `(a, b)`.
//! - Exercise edge deltas (`0.0`, `1e-300`, `1e300`, `NaN`, `Inf`) and verify probabilities stay
//!   finite in `[0.0, 1.0]`.
//! - Run `run_portfolio` with SA and GRASP under `relative_temperature = false` and `true`.
//!
//! Flow (pseudocode):
//! 1. Verify positive affine scale-invariance oracle on SA (`0.99`) and GRASP (`0.9`) EMAs.
//! 2. Verify zero/tiny/huge/non-finite stability.
//! 3. Verify `Config` validation rejects `relative_temperature` without SA/GRASP or with
//!    `sa_t0_auto`.
//! 4. Verify SA and GRASP runs, cancellation, exact budgets and reproducibility.
//!
//! Important criteria:
//! - Tests verify invariants, contracts and determinism only; no speed or quality claim is made.
//!
//! Inputs/Outputs:
//! - Input: synthetic delta sequences, affine transforms and Knapsack instances.
//! - Output: pass/fail assertions on probabilities, budgets, errors and reproducibility.

use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::mh::sa_temperature::{GRASP_SCALE_MEMORY, RelativeScale, SA_SCALE_MEMORY};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..28).map(|i| 10 + ((i * 37) % 91) as i64).collect();
    let weights: Vec<i64> = (0..28).map(|i| 5 + ((i * 53) % 47) as i64).collect();
    Knapsack::new(&profits, &weights, 360)
}

fn sa_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Sa,
        offline: vec![20.0, 1.0, 0.95, 0.05, 0.2],
        states: Vec::new(),
        adaptive: false,
        action_space: Default::default(),
    }
}

fn grasp_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Grasp,
        offline: vec![0.25, 0.0625],
        states: Vec::new(),
        adaptive: false,
        action_space: Default::default(),
    }
}

fn ils_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.1, 0.2],
        states: Vec::new(),
        adaptive: false,
        action_space: Default::default(),
    }
}

#[test]
fn relative_scale_is_invariant_under_positive_affine_transforms() {
    let base_costs: [f64; 7] = [100.0, 112.5, 95.0, 108.0, 108.0, 130.0, 90.0];
    let temperatures: [f64; 5] = [2.0, 1.0, 0.5, 0.25, 0.05];

    for memory in [SA_SCALE_MEMORY, GRASP_SCALE_MEMORY] {
        let mut baseline = RelativeScale::new(memory);
        for window in base_costs.windows(2) {
            let delta = window[1] - window[0];
            baseline.observe(delta.abs());
        }
        let probe_delta = 15.0;
        let expected: Vec<f64> = temperatures
            .iter()
            .map(|&t| baseline.acceptance_probability(probe_delta, t))
            .collect();

        for &(a, b) in &[
            (1.0e-5, -1000.0),
            (1.0, 0.0),
            (1.0e6, 50_000.0),
            (0.37, -42.5),
        ] {
            let mut transformed = RelativeScale::new(memory);
            for window in base_costs.windows(2) {
                let c0 = a * window[0] + b;
                let c1 = a * window[1] + b;
                transformed.observe((c1 - c0).abs());
            }
            for (&t, &exp_p) in temperatures.iter().zip(&expected) {
                let actual = transformed.acceptance_probability(a * probe_delta, t);
                assert!(
                    (actual - exp_p).abs() < 1e-9,
                    "affine ({a}, {b}) at T={t}: expected {exp_p}, got {actual}"
                );
            }
        }
    }
}

#[test]
fn relative_scale_handles_zero_tiny_huge_and_nonfinite_deltas_safely() {
    let mut scale = RelativeScale::new(SA_SCALE_MEMORY);
    assert_eq!(scale.value(), 0.0);
    assert_eq!(scale.acceptance_probability(1.0, 1.0), 0.0);
    assert_eq!(scale.acceptance_probability(0.0, 1.0), 1.0);
    assert_eq!(scale.acceptance_probability(-5.0, 1.0), 1.0);

    for ignored in [0.0, -3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        scale.observe(ignored);
        assert_eq!(scale.value(), 0.0);
    }

    scale.observe(1.0);
    for &(delta, temp) in &[
        (0.0, 1.0),
        (1.0e-300, 1.0),
        (1.0e300, 1.0),
        (1.0, 1.0e-300),
        (1.0, 1.0e300),
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (1.0, f64::NAN),
        (1.0, 0.0),
        (1.0, -1.0),
    ] {
        let prob = scale.acceptance_probability(delta, temp);
        assert!(
            prob.is_finite() && (0.0..=1.0).contains(&prob),
            "invalid prob {prob} for delta={delta}, T={temp}"
        );
    }
}

#[test]
fn validation_rejects_relative_temperature_without_sa_or_grasp_and_with_sa_t0_auto() {
    let problem = knapsack();

    let no_sa_grasp = Config {
        relative_temperature: true,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        ..Config::default()
    };
    match run_portfolio(&problem, &[ils_spec()], &no_sa_grasp) {
        Err(EngineError::Invalid(msg)) => assert!(msg.contains("SA or GRASP")),
        other => panic!("expected invalid error, got {other:?}"),
    }

    let conflict_auto = Config {
        relative_temperature: true,
        sa_t0_auto: true,
        ..Config::default()
    };
    match run_portfolio(&problem, &[sa_spec()], &conflict_auto) {
        Err(EngineError::Invalid(msg)) => assert!(msg.contains("sa_t0_auto")),
        other => panic!("expected invalid error, got {other:?}"),
    }
}

#[test]
fn sa_and_grasp_run_deterministically_with_exact_budgets_and_cancellation() {
    let problem = knapsack();
    for spec in [sa_spec(), grasp_spec()] {
        let config = Config {
            time_limit: 30.0,
            seed: 31,
            pool_size: 8,
            threads: Some(1),
            max_evaluations: Some(140),
            nelder_mead_budget: Some(12),
            relative_temperature: true,
            ..Config::default()
        };
        let first =
            run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("first run");
        let second =
            run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("second run");
        assert_eq!(first.best_cost, second.best_cost);
        assert_eq!(first.best_keys, second.best_keys);
        assert_eq!(first.reports[0].evaluations, 140);
        assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
        assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);

        let pool = Pool::new(4);
        let cancel = AtomicBool::new(true);
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
        let mut rng = Rng::new(7);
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
            grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
            relative_temperature: true,
            brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
            brkga_options: rko_core::mh::brkga::BrkgaOptions::default(),
            de_options: rko_core::mh::de::DeOptions::default(),
            ipr_options: rko_core::mh::ipr::IprOptions::default(),
            nm_exchange: rko_core::nm_exchange::NmExchangeGate::new(
                0,
                rko_core::nm_exchange::NmExchangeOptions::default(),
            ),
            sa_cycle: rko_core::mh::sa_cycle::SaCycleOptions::default(),
        };
        assert_eq!(spec.run(&mut context), Err(Stop::Cancelled));
        assert_eq!(search.evaluations(), 0);
    }
}
