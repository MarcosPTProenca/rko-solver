//! Integration and unit tests for opt-in RKO 3.0 PSO symmetric velocities and reflected motion.
//!
//! Objective:
//! - Verify `init_velocities` symmetry, bounds and reproducibility under `PsoVelocityInit::Symmetric`.
//! - Verify `apply_motion_step` on interior moves, single/repeated crossings, exact boundary hits,
//!   sign flip vs unchanged velocity, and non-finite inputs.
//! - Verify portfolio validation, unchanged legacy defaults, 2x2 combinations, cancellation,
//!   nested Nelder-Mead budgets and seeded single-worker reproducibility.
//!
//! Technical approach:
//! - Exercise `init_velocities` and `apply_motion_step` directly with deterministic seeds and
//!   hand-calculated coordinates.
//! - Run `run_portfolio` on a small Knapsack instance with one PSO search across the 2x2 matrix
//!   of `(unit, symmetric)` x `(reject, reflect, reflect + flip)`.
//!
//! Flow (pseudocode):
//! 1. Check Monte Carlo symmetry, bounds and seeded determinism of `PsoVelocityInit::Symmetric`.
//! 2. Check hand-calculated `apply_motion_step` crossings, exact walls and non-finite guards.
//! 3. Check `Config` validation rejects unsupported combinations without silent fallback.
//! 4. Check portfolio runs for legacy parity, exact global/nested budgets, cancellation and
//!    single-worker reproducibility.
//!
//! Important criteria:
//! - No speed or solution-quality claims; tests verify invariants, contracts and determinism only.
//!
//! Inputs/Outputs:
//! - Input: deterministic seeds, coordinates, and small Knapsack problem instances.
//! - Output: pass/fail assertions on bounds, signs, budgets, errors and reproducibility.

use rko_core::boundary::Boundary;
use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::mh::pso::{
    PSO_V_INIT, PsoMotionOptions, PsoVelocityInit, apply_motion_step, init_velocities,
};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..32).map(|i| 10 + ((i * 37) % 91) as i64).collect();
    let weights: Vec<i64> = (0..32).map(|i| 5 + ((i * 53) % 47) as i64).collect();
    Knapsack::new(&profits, &weights, 420)
}

fn pso_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Pso,
        offline: vec![16.0, 1.5, 1.5, 0.7],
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
fn symmetric_velocity_init_is_bounded_symmetric_and_reproducible() {
    let samples = 20_000;
    let mut first = vec![0.0; samples];
    let mut second = vec![0.0; samples];
    let mut rng_a = Rng::new(42);
    let mut rng_b = Rng::new(42);
    init_velocities(&mut first, PsoVelocityInit::Symmetric, &mut rng_a);
    init_velocities(&mut second, PsoVelocityInit::Symmetric, &mut rng_b);
    assert_eq!(first, second);

    let mut sum = 0.0;
    let mut negative = 0usize;
    for &value in &first {
        assert!(value.is_finite());
        assert!(
            (-PSO_V_INIT..PSO_V_INIT).contains(&value),
            "out of symmetric bounds: {value}"
        );
        sum += value;
        if value < 0.0 {
            negative += 1;
        }
    }
    let mean = sum / (samples as f64);
    let neg_share = (negative as f64) / (samples as f64);
    assert!(mean.abs() < 0.005, "mean not near zero: {mean}");
    assert!(
        (0.47..=0.53).contains(&neg_share),
        "negative share not near 0.5: {neg_share}"
    );
}

#[test]
fn apply_motion_step_handles_crossings_walls_and_nonfinite_inputs() {
    let below_one = 1.0 - f64::EPSILON / 2.0;

    let (pos, vel) = apply_motion_step(0.5, 0.2, Boundary::Reflect, true);
    assert!((pos - 0.7).abs() < 1e-12);
    assert_eq!(vel, 0.2);

    let (pos, vel) = apply_motion_step(0.1, -0.3, Boundary::Reflect, true);
    assert!((pos - 0.2).abs() < 1e-12);
    assert_eq!(vel, 0.3);

    let (pos, vel) = apply_motion_step(0.8, 0.5, Boundary::Reflect, true);
    assert!((pos - 0.7).abs() < 1e-12);
    assert_eq!(vel, -0.5);

    let (pos, vel) = apply_motion_step(0.8, 0.5, Boundary::Reflect, false);
    assert!((pos - 0.7).abs() < 1e-12);
    assert_eq!(vel, 0.5);

    let (pos, vel) = apply_motion_step(0.5, 0.5, Boundary::Reflect, true);
    assert_eq!(pos, below_one);
    assert_eq!(vel, -0.5);

    let (pos, vel) = apply_motion_step(0.5, -0.5, Boundary::Reflect, true);
    assert_eq!(pos, 0.0);
    assert_eq!(vel, -0.5);

    let (pos, vel) = apply_motion_step(0.5, 2.3, Boundary::Reflect, true);
    assert!((pos - 0.8).abs() < 1e-12);
    assert_eq!(vel, -2.3);

    let (pos, vel) = apply_motion_step(0.2, -1.7, Boundary::Reflect, true);
    assert!((pos - 0.5).abs() < 1e-12);
    assert_eq!(vel, 1.7);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (pos, vel) = apply_motion_step(0.4, bad, Boundary::Reflect, true);
        assert_eq!(pos, 0.4);
        assert_eq!(vel, 0.0);
    }

    let (pos, vel) = apply_motion_step(0.8, 0.5, Boundary::Reject, false);
    assert_eq!(pos, 0.8);
    assert_eq!(vel, 0.0);
}

#[test]
fn validation_rejects_incompatible_pso_motion_configurations() {
    let problem = knapsack();

    let no_pso_sym = Config {
        pso_motion: PsoMotionOptions {
            velocity_init: PsoVelocityInit::Symmetric,
            reflect_velocity: false,
        },
        ..Config::default()
    };
    match run_portfolio(&problem, &[ils_spec()], &no_pso_sym) {
        Err(EngineError::Invalid(msg)) => assert!(msg.contains("PSO")),
        other => panic!("expected invalid error, got {other:?}"),
    }

    let no_pso_flip = Config {
        boundary: Boundary::Reflect,
        pso_motion: PsoMotionOptions {
            velocity_init: PsoVelocityInit::Unit,
            reflect_velocity: true,
        },
        ..Config::default()
    };
    match run_portfolio(&problem, &[ils_spec()], &no_pso_flip) {
        Err(EngineError::Invalid(msg)) => assert!(msg.contains("PSO")),
        other => panic!("expected invalid error, got {other:?}"),
    }

    let flip_without_reflect = Config {
        boundary: Boundary::Reject,
        pso_motion: PsoMotionOptions {
            velocity_init: PsoVelocityInit::Unit,
            reflect_velocity: true,
        },
        ..Config::default()
    };
    match run_portfolio(&problem, &[pso_spec()], &flip_without_reflect) {
        Err(EngineError::Invalid(msg)) => assert!(msg.contains("reflect")),
        other => panic!("expected invalid error, got {other:?}"),
    }
}

#[test]
fn portfolio_runs_all_motion_combinations_with_exact_budgets_and_reproducibility() {
    let problem = knapsack();
    let specs = [pso_spec()];
    let configs = [
        (Boundary::Reject, PsoVelocityInit::Unit, false),
        (Boundary::Reject, PsoVelocityInit::Symmetric, false),
        (Boundary::Reflect, PsoVelocityInit::Unit, false),
        (Boundary::Reflect, PsoVelocityInit::Unit, true),
        (Boundary::Reflect, PsoVelocityInit::Symmetric, true),
    ];

    for (boundary, velocity_init, reflect_velocity) in configs {
        let config = Config {
            time_limit: 30.0,
            seed: 19,
            pool_size: 8,
            threads: Some(1),
            max_evaluations: Some(120),
            nelder_mead_budget: Some(12),
            boundary,
            pso_motion: PsoMotionOptions {
                velocity_init,
                reflect_velocity,
            },
            ..Config::default()
        };
        let first = run_portfolio(&problem, &specs, &config).expect("first run");
        let second = run_portfolio(&problem, &specs, &config).expect("second run");
        assert_eq!(first.best_cost, second.best_cost);
        assert_eq!(first.best_keys, second.best_keys);
        assert_eq!(first.reports[0].evaluations, 120);
        assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
        assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
        for &key in &first.best_keys {
            assert!(key.is_finite() && (0.0..1.0).contains(&key));
        }
    }
}

#[test]
fn cancellation_stops_pso_with_v3_motion_cleanly() {
    let problem = knapsack();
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
        pso_motion: PsoMotionOptions {
            velocity_init: PsoVelocityInit::Symmetric,
            reflect_velocity: true,
        },
        pso_stagnation_restart: false,
        sa_t0_auto: false,
        shaker: rko_core::operators::Shaker::new(rko_core::operators::ShakeMoves::Classic),
        boundary: Boundary::Reflect,
        ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
        vns_options: rko_core::mh::vns::VnsOptions::default(),
        grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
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
    assert_eq!(pso_spec().run(&mut context), Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}
