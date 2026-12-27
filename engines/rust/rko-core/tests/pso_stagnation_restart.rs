//! Integration and unit tests for opt-in RKO 3.0 PSO stagnation-triggered partial restart.
//!
//! Objective:
//! - Verify exact stagnation threshold (`PSO_STAGNATION = 20`), partial-restart subset sizing
//!   (`max(1, ceil(0.2 * swarm_size))`), equal-probability elite/random selection with empty-pool
//!   random fallback, velocity reset, and `pbest`/`gbest` retention.
//! - Verify legacy default parity, portfolio validation, small swarms, exact evaluation
//!   accounting, cancellation and seeded single-worker determinism.
//!
//! Technical approach:
//! - Drive `StagnationRestart` directly with synthetic swarms and controlled `Pool` occupancy to
//!   verify threshold counting, subset mutations, unchanged non-restarted particles, preserved
//!   `pbest`/`gbest`, empty-pool fallback, and 50/50 elite-vs-random distribution.
//! - Run `run_portfolio` with one PSO search on a small Knapsack instance and a constant-plateau
//!   problem to verify forced stagnation, exact budgets, cancellation and seeded determinism.
//!
//! Flow (pseudocode):
//! 1. Verify `restart_count` on edge and representative swarm sizes.
//! 2. Verify forced stagnation threshold, reset on improvement, subset changes, velocity reset,
//!    and `pbest`/`gbest` preservation with populated and empty pools.
//! 3. Verify 50/50 pool-vs-random sampling ratio and zero-evaluation pool reuse.
//! 4. Verify portfolio validation, legacy parity, small swarms, exact budgets, cancellation and
//!    seeded reproducibility.
//!
//! Important criteria:
//! - Tests verify contracts, invariants, budgets and determinism only; no quality or speed claim.
//!
//! Inputs/Outputs:
//! - Input: synthetic swarms, constant-plateau and Knapsack problems, deterministic seeds.
//! - Output: pass/fail assertions on restart counts, swarm state, budgets, errors and determinism.

use rko_core::boundary::Boundary;
use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::mh::pso::{PSO_V_INIT, PsoMotionOptions, PsoVelocityInit};
use rko_core::mh::pso_restart::{
    PSO_STAGNATION, RestartOutcome, StagnationRestart, SwarmState, restart_count,
};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

struct ConstantProblem {
    dim: usize,
    value: f64,
}

impl Problem for ConstantProblem {
    fn dimension(&self) -> usize {
        self.dim
    }

    fn evaluate(&self, _keys: &[f64]) -> f64 {
        self.value
    }
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..32).map(|i| 10 + ((i * 37) % 91) as i64).collect();
    let weights: Vec<i64> = (0..32).map(|i| 5 + ((i * 53) % 47) as i64).collect();
    Knapsack::new(&profits, &weights, 420)
}

fn pso_spec(swarm_size: f64) -> Spec {
    Spec {
        algorithm: Algorithm::Pso,
        offline: vec![swarm_size, 1.5, 1.5, 0.7],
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

fn make_context<'a, 'b>(
    search: &'a mut Search<'b>,
    pool: &'a Pool,
    rng: &'a mut Rng,
    velocity_init: PsoVelocityInit,
) -> Context<'a, 'b> {
    Context {
        search,
        pool,
        rng,
        source: 0,
        strategy: 1,
        progress_schedule: false,
        binary_epoch_reward: false,
        improvement_schedule: false,
        pso_ring_topology: false,
        ga_generation: Default::default(),
        candidate_intensification: Default::default(),
        pso_motion: PsoMotionOptions {
            velocity_init,
            reflect_velocity: false,
        },
        pso_stagnation_restart: true,
        sa_t0_auto: false,
        shaker: rko_core::operators::Shaker::new(rko_core::operators::ShakeMoves::Classic),
        boundary: Boundary::Reject,
        ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
        vns_options: rko_core::mh::vns::VnsOptions::default(),
        grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
        relative_temperature: false,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        brkga_options: rko_core::mh::brkga::BrkgaOptions::default(),
        de_options: rko_core::mh::de::DeOptions::default(),
        ipr_options: rko_core::mh::ipr::IprOptions::default(),
        nm_exchange: rko_core::nm_exchange::NmExchangeGate::new(
            0,
            rko_core::nm_exchange::NmExchangeOptions::default(),
        ),
        sa_cycle: rko_core::mh::sa_cycle::SaCycleOptions::default(),
    }
}

#[test]
fn restart_count_matches_v3_ceil_fraction_and_small_swarm_floor() {
    let cases = [
        (0, 0),
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 1),
        (5, 1),
        (6, 2),
        (10, 2),
        (11, 3),
        (20, 4),
        (30, 6),
    ];
    for (swarm_size, expected) in cases {
        assert_eq!(restart_count(swarm_size), expected, "swarm={swarm_size}");
    }
}

#[test]
fn forced_stagnation_restarts_subset_resets_velocity_and_preserves_bests() {
    let problem = ConstantProblem {
        dim: 4,
        value: 100.0,
    };
    let pool = Pool::new(4);
    pool.insert(50.0, &[0.25, 0.25, 0.25, 0.25], 0);
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
    let mut rng = Rng::new(7);
    let mut context = make_context(&mut search, &pool, &mut rng, PsoVelocityInit::Symmetric);

    let swarm_size = 10;
    let dim = 4;
    let sentinel_pos = 0.77;
    let sentinel_vel = 5.0;
    let mut positions = vec![sentinel_pos; swarm_size * dim];
    let mut velocities = vec![sentinel_vel; swarm_size * dim];
    let mut personal = vec![0.11; swarm_size * dim];
    let mut costs = vec![80.0; swarm_size];
    let mut personal_costs = vec![10.0; swarm_size];
    let mut global = vec![0.05; dim];
    let mut global_cost = 5.0;

    let mut tracker = StagnationRestart::new(true);
    let mut state = SwarmState {
        positions: &mut positions,
        velocities: &mut velocities,
        personal: &mut personal,
        costs: &mut costs,
        personal_costs: &mut personal_costs,
        global: &mut global,
        global_cost: &mut global_cost,
    };

    for step in 1..PSO_STAGNATION {
        let outcome = tracker.step(false, &mut state, &mut context).unwrap();
        assert_eq!(outcome, RestartOutcome::default());
        assert_eq!(tracker.no_improv(), step);
    }

    let reset = tracker.step(true, &mut state, &mut context).unwrap();
    assert_eq!(reset, RestartOutcome::default());
    assert_eq!(tracker.no_improv(), 0);

    for _ in 1..PSO_STAGNATION {
        let outcome = tracker.step(false, &mut state, &mut context).unwrap();
        assert!(!outcome.triggered);
    }

    let outcome = tracker.step(false, &mut state, &mut context).unwrap();
    assert!(outcome.triggered);
    assert_eq!(outcome.restarted, 2);
    assert_eq!(outcome.from_pool + outcome.from_random, 2);
    assert_eq!(tracker.no_improv(), 0);
    assert_eq!(context.search.evaluations(), outcome.from_random as u64);

    let mut changed = 0usize;
    for (particle, &personal_cost) in personal_costs.iter().enumerate().take(swarm_size) {
        let range = particle * dim..(particle + 1) * dim;
        let vel_changed = velocities[range.clone()].iter().any(|&v| v != sentinel_vel);
        if vel_changed {
            changed += 1;
            for &v in &velocities[range.clone()] {
                assert!((-PSO_V_INIT..PSO_V_INIT).contains(&v));
            }
            for &x in &positions[range.clone()] {
                assert!((0.0..1.0).contains(&x));
            }
        } else {
            assert!(positions[range.clone()].iter().all(|&x| x == sentinel_pos));
            assert!(velocities[range.clone()].iter().all(|&v| v == sentinel_vel));
        }
        assert!(personal[range].iter().all(|&x| x == 0.11));
        assert_eq!(personal_cost, 10.0);
    }
    assert_eq!(changed, 2);
    assert!(global.iter().all(|&x| x == 0.05));
    assert_eq!(global_cost, 5.0);
}

#[test]
fn empty_pool_falls_back_to_random_and_populated_pool_splits_evenly() {
    let problem = ConstantProblem { dim: 3, value: 1.0 };
    let empty_pool = Pool::new(4);
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
    let mut rng = Rng::new(13);
    let mut context = make_context(&mut search, &empty_pool, &mut rng, PsoVelocityInit::Unit);

    let mut positions = vec![0.5; 30];
    let mut velocities = vec![0.5; 30];
    let mut personal = vec![0.5; 30];
    let mut costs = vec![10.0; 10];
    let mut personal_costs = vec![10.0; 10];
    let mut global = vec![0.5; 3];
    let mut global_cost = 10.0;
    let mut tracker = StagnationRestart::new(true);
    let mut state = SwarmState {
        positions: &mut positions,
        velocities: &mut velocities,
        personal: &mut personal,
        costs: &mut costs,
        personal_costs: &mut personal_costs,
        global: &mut global,
        global_cost: &mut global_cost,
    };

    for _ in 1..PSO_STAGNATION {
        tracker.step(false, &mut state, &mut context).unwrap();
    }
    let empty_outcome = tracker.step(false, &mut state, &mut context).unwrap();
    assert!(empty_outcome.triggered);
    assert_eq!(empty_outcome.restarted, 2);
    assert_eq!(empty_outcome.from_pool, 0);
    assert_eq!(empty_outcome.from_random, 2);
    assert_eq!(context.search.evaluations(), 2);
    assert_eq!(*state.global_cost, 1.0);

    let full_pool = Pool::new(4);
    full_pool.insert(0.5, &[0.2, 0.3, 0.4], 0);
    full_pool.insert(0.6, &[0.4, 0.3, 0.2], 0);
    let mut search_full = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
    let mut rng_full = Rng::new(29);
    let mut ctx_full = make_context(
        &mut search_full,
        &full_pool,
        &mut rng_full,
        PsoVelocityInit::Unit,
    );

    let (mut total_pool, mut total_random) = (0usize, 0usize);
    let mut tracker_full = StagnationRestart::new(true);
    for _ in 0..200 {
        for _ in 1..PSO_STAGNATION {
            tracker_full.step(false, &mut state, &mut ctx_full).unwrap();
        }
        let outcome = tracker_full.step(false, &mut state, &mut ctx_full).unwrap();
        total_pool += outcome.from_pool;
        total_random += outcome.from_random;
    }
    let total = total_pool + total_random;
    assert_eq!(total, 400);
    assert_eq!(ctx_full.search.evaluations(), total_random as u64);
    let pool_share = (total_pool as f64) / (total as f64);
    assert!(
        (0.40..=0.60).contains(&pool_share),
        "pool share not near 0.5: {pool_share}"
    );
}

#[test]
fn validation_rejects_non_pso_and_default_preserves_legacy_trajectory() {
    let problem = knapsack();

    let invalid = Config {
        pso_stagnation_restart: true,
        ..Config::default()
    };
    match run_portfolio(&problem, &[ils_spec()], &invalid) {
        Err(EngineError::Invalid(msg)) => assert!(msg.contains("PSO")),
        other => panic!("expected invalid error, got {other:?}"),
    }

    let legacy = Config {
        time_limit: 30.0,
        seed: 21,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(150),
        ..Config::default()
    };
    let explicit_false = Config {
        pso_stagnation_restart: false,
        ..legacy.clone()
    };
    let first = run_portfolio(&problem, &[pso_spec(10.0)], &legacy).unwrap();
    let second = run_portfolio(&problem, &[pso_spec(10.0)], &explicit_false).unwrap();
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, second.reports[0].evaluations);
}

#[test]
fn portfolio_runs_small_and_stagnating_swarms_with_exact_budgets_and_determinism() {
    let plateau = ConstantProblem {
        dim: 6,
        value: 42.0,
    };
    let knapsack = knapsack();

    for (swarm_size, budget) in [(1.0, 60_u64), (2.0, 90_u64), (6.0, 220_u64)] {
        let config = Config {
            time_limit: 30.0,
            seed: 31,
            pool_size: 6,
            threads: Some(1),
            max_evaluations: Some(budget),
            nelder_mead_budget: Some(4),
            pso_stagnation_restart: true,
            ..Config::default()
        };
        let specs = [pso_spec(swarm_size)];
        let a = run_portfolio(&plateau, &specs, &config).unwrap();
        let b = run_portfolio(&plateau, &specs, &config).unwrap();
        assert_eq!(a.best_cost, 42.0);
        assert_eq!(a.best_keys, b.best_keys);
        assert_eq!(a.reports[0].evaluations, budget);
        assert_eq!(a.reports[0].stop, Stop::MaxEvaluations);

        let ka = run_portfolio(&knapsack, &specs, &config).unwrap();
        let kb = run_portfolio(&knapsack, &specs, &config).unwrap();
        assert_eq!(ka.best_cost, kb.best_cost);
        assert_eq!(ka.best_keys, kb.best_keys);
        assert_eq!(ka.reports[0].evaluations, budget);
        assert_eq!(knapsack.evaluate(&ka.best_keys), ka.best_cost);
    }
}

#[test]
fn cancellation_stops_restart_cleanly_even_with_populated_pool() {
    let problem = ConstantProblem { dim: 4, value: 1.0 };
    let pool = Pool::new(4);
    pool.insert(0.5, &[0.2, 0.2, 0.2, 0.2], 0);
    let cancel = AtomicBool::new(true);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
    let mut rng = Rng::new(9);
    let mut context = make_context(&mut search, &pool, &mut rng, PsoVelocityInit::Unit);

    let mut positions = vec![0.5; 20];
    let mut velocities = vec![0.5; 20];
    let mut personal = vec![0.5; 20];
    let mut costs = vec![10.0; 5];
    let mut personal_costs = vec![10.0; 5];
    let mut global = vec![0.5; 4];
    let mut global_cost = 10.0;
    let mut tracker = StagnationRestart::new(true);
    let mut state = SwarmState {
        positions: &mut positions,
        velocities: &mut velocities,
        personal: &mut personal,
        costs: &mut costs,
        personal_costs: &mut personal_costs,
        global: &mut global,
        global_cost: &mut global_cost,
    };

    for _ in 1..PSO_STAGNATION {
        tracker.step(false, &mut state, &mut context).unwrap();
    }
    assert_eq!(
        tracker.step(false, &mut state, &mut context),
        Err(Stop::Cancelled)
    );
    assert_eq!(context.search.evaluations(), 0);
}
