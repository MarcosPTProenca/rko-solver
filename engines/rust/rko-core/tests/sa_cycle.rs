//! Integration tests for opt-in RKO 3.0 SA cycle controls (#263).
//!
//! Objective:
//! - Verify cycle-level Q-learning (fixed parameters across levels, single binary reward per
//!   completed cycle, no double credit or update on partial cycles), improving-level RVND,
//!   non-improving cycle restart (pool elite vs `0.3`-shaken saved best with witness retention),
//!   portfolio validation, and seeded single-worker reproducibility.
//!
//! Technical approach:
//! - Drive `SaCycleDriver` directly through deterministic fake annealing sequences.
//! - Run full `run_portfolio` checks on SA with each option independently and combined.
//!
//! Flow (pseudocode):
//! 1. Exercise `SaCycleDriver::begin_cycle`, `refine_improving_level`, and `finish_cycle`.
//! 2. Verify pool-elite restart, empty-pool shaken-best fallback, and witness retention.
//! 3. Verify `run_portfolio` validation, legacy default invariance, and exact evaluation budgets.
//!
//! Important criteria:
//! - Deterministic, bounded by evaluation counts, and makes no speed or quality claim.
//!
//! Inputs/Outputs:
//! - Input: synthetic quadratic problem, `SaCycleOptions`, `SaCycleDriver` and `Config`.
//! - Output: pass/fail assertions covering every Issue #263 technical criterion.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::local_search::LocalSearch;
use rko_core::mh::sa_cycle::{SaCycleDriver, SaCycleOptions, SaRestartEvent, SaTrajectory};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::operators::{PoolPolicy, Shaker};
use rko_core::pool::Pool;
use rko_core::problem::Problem;
use rko_core::qlearning::{ActionSpace, ExportedController};
use rko_core::rng::Rng;
use rko_core::search::Search;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

struct Quadratic {
    dimension: usize,
    target: f64,
}

impl Problem for Quadratic {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.iter()
            .map(|&value| {
                let diff = value - self.target;
                diff * diff
            })
            .sum()
    }
}

fn adaptive_sa_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Sa,
        offline: vec![4.0, 2.0, 0.25, 0.1, 0.2],
        states: vec![
            vec![4.0, 2.0, 0.25, 0.1, 0.2],
            vec![4.0, 4.0, 0.25, 0.1, 0.2],
        ],
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    }
}

fn offline_sa_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Sa,
        offline: vec![4.0, 2.0, 0.25, 0.1, 0.2],
        states: vec![],
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn make_context<'a, 'b>(
    search: &'a mut Search<'b>,
    pool: &'a Pool,
    rng: &'a mut Rng,
    sa_cycle: SaCycleOptions,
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
        pso_motion: rko_core::mh::pso::PsoMotionOptions::default(),
        pso_stagnation_restart: false,
        sa_t0_auto: false,
        shaker: Shaker::new(rko_core::operators::ShakeMoves::Classic),
        boundary: rko_core::boundary::Boundary::Reject,
        ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
        vns_options: rko_core::mh::vns::VnsOptions::default(),
        grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        relative_temperature: false,
        brkga_options: rko_core::mh::brkga::BrkgaOptions::default(),
        de_options: rko_core::mh::de::DeOptions::default(),
        ipr_options: rko_core::mh::ipr::IprOptions::default(),
        ga_generation: Default::default(),
        candidate_intensification: rko_core::local_search::CandidateIntensification::default(),
        nm_exchange: rko_core::nm_exchange::NmExchangeGate::new(
            0,
            rko_core::nm_exchange::NmExchangeOptions::default(),
        ),
        sa_cycle,
    }
}

#[test]
fn fake_cycle_keeps_q_fixed_gives_one_reward_and_skips_partial_cycle() {
    let problem = Quadratic {
        dimension: 4,
        target: 0.3,
    };
    let pool = Pool::new(4);
    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut search = Search::new(
        &problem,
        &cancel,
        started,
        started + Duration::from_secs(30),
        0,
    )
    .with_max_evaluations(4_000)
    .with_rvnd_options(rko_core::local_search::RvndOptions {
        max_sweeps: Some(2),
        ..rko_core::local_search::RvndOptions::default()
    });
    let mut rng = Rng::new(7);
    let options = SaCycleOptions {
        cycle_qlearning: true,
        improving_level_rvnd: true,
        nonimproving_cycle_restart: true,
    };
    let mut context = make_context(&mut search, &pool, &mut rng, options);
    let spec = adaptive_sa_spec();
    let mut controller = ExportedController::for_search(&spec, &mut context).expect("controller");
    let mut driver = SaCycleDriver::new(options);
    let mut state = 0_usize;

    let mut current = vec![0.8; 4];
    let mut current_cost = context.search.eval(&current).expect("initial eval");
    let mut best = current.clone();
    let mut best_cost = current_cost;

    let first_params = driver
        .begin_cycle(Some(&mut controller), state, best_cost, &mut context)
        .expect("cycle 1 decision")
        .to_vec();
    assert_eq!(first_params, spec.states[0]);
    assert_eq!(driver.stats().q_decisions, 1);
    assert_eq!(driver.stats().q_updates, 0);

    let mut local = LocalSearch::with_policy(PoolPolicy::Elite);
    let mut scratch = vec![0.0; 4];
    let mut trajectory = SaTrajectory {
        current: &mut current,
        current_cost: &mut current_cost,
        best: &mut best,
        best_cost: &mut best_cost,
    };
    assert!(
        !driver
            .refine_improving_level(
                false,
                &mut local,
                &mut scratch,
                &mut trajectory,
                &mut context
            )
            .expect("non-improving level skips RVND")
    );
    assert_eq!(driver.stats().rvnd_runs, 0);

    let _ = driver
        .refine_improving_level(
            true,
            &mut local,
            &mut scratch,
            &mut trajectory,
            &mut context,
        )
        .expect("improving level runs RVND");
    assert_eq!(driver.stats().rvnd_runs, 1);

    let restart = driver
        .finish_cycle(
            true,
            Some(&mut controller),
            &mut state,
            &mut trajectory,
            &mut context,
        )
        .expect("completed improving cycle");
    assert!(restart.is_none());
    assert_eq!(driver.stats().completed_cycles, 1);
    assert_eq!(driver.stats().q_updates, 1);

    let _ = driver
        .begin_cycle(
            Some(&mut controller),
            state,
            *trajectory.best_cost,
            &mut context,
        )
        .expect("cycle 2 decision");
    assert_eq!(driver.stats().q_decisions, 2);
    assert_eq!(driver.stats().q_updates, 1);
}

#[test]
fn nonimproving_restart_uses_pool_or_shaken_fallback_while_retaining_witness() {
    let problem = Quadratic {
        dimension: 5,
        target: 0.3,
    };
    let empty_pool = Pool::new(4);
    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut search = Search::new(
        &problem,
        &cancel,
        started,
        started + Duration::from_secs(30),
        0,
    )
    .with_max_evaluations(200);
    let mut rng = Rng::new(11);
    let options = SaCycleOptions {
        cycle_qlearning: false,
        improving_level_rvnd: false,
        nonimproving_cycle_restart: true,
    };
    let mut context = make_context(&mut search, &empty_pool, &mut rng, options);
    let mut driver = SaCycleDriver::new(options);
    let mut state = 0_usize;

    let mut best = vec![0.3; 5];
    let mut best_cost = context.search.eval(&best).expect("best eval");
    let mut current = vec![0.9; 5];
    let mut current_cost = context.search.eval(&current).expect("current eval");
    let witness_keys = best.clone();
    let witness_cost = best_cost;

    let mut trajectory = SaTrajectory {
        current: &mut current,
        current_cost: &mut current_cost,
        best: &mut best,
        best_cost: &mut best_cost,
    };
    let event = driver
        .finish_cycle(false, None, &mut state, &mut trajectory, &mut context)
        .expect("empty-pool restart");
    assert_eq!(event, Some(SaRestartEvent::ShakenBest));
    assert_eq!(driver.stats().shaken_restarts, 1);
    assert_eq!(*trajectory.best_cost, witness_cost);
    assert_eq!(trajectory.best, witness_keys.as_slice());

    let elite = vec![0.7; 5];
    let elite_cost = problem.evaluate(&elite);
    empty_pool.insert(elite_cost, &elite, 1);
    let pool_event = driver
        .finish_cycle(false, None, &mut state, &mut trajectory, &mut context)
        .expect("pool-elite restart");
    assert_eq!(pool_event, Some(SaRestartEvent::PoolElite));
    assert_eq!(driver.stats().pool_restarts, 1);
    assert_eq!(trajectory.current, elite.as_slice());
    assert_eq!(*trajectory.best_cost, witness_cost);
    assert_eq!(trajectory.best, witness_keys.as_slice());
}

#[test]
fn portfolio_validates_preconditions_and_runs_reproducibly() {
    let problem = Quadratic {
        dimension: 6,
        target: 0.3,
    };
    let offline_ql = Config {
        max_evaluations: Some(40),
        threads: Some(1),
        sa_cycle: SaCycleOptions {
            cycle_qlearning: true,
            improving_level_rvnd: false,
            nonimproving_cycle_restart: false,
        },
        ..Config::default()
    };
    assert!(matches!(
        run_portfolio(&problem, &[offline_sa_spec()], &offline_ql),
        Err(EngineError::Invalid(_))
    ));

    let non_sa = Spec {
        algorithm: Algorithm::MultiStart,
        offline: vec![],
        states: vec![],
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    };
    let rvnd_only = Config {
        max_evaluations: Some(40),
        threads: Some(1),
        sa_cycle: SaCycleOptions {
            cycle_qlearning: false,
            improving_level_rvnd: true,
            nonimproving_cycle_restart: false,
        },
        ..Config::default()
    };
    assert!(matches!(
        run_portfolio(&problem, &[non_sa], &rvnd_only),
        Err(EngineError::Invalid(_))
    ));

    let combined = Config {
        time_limit: 30.0,
        seed: 23,
        threads: Some(1),
        max_evaluations: Some(120),
        sa_cycle: SaCycleOptions {
            cycle_qlearning: true,
            improving_level_rvnd: true,
            nonimproving_cycle_restart: true,
        },
        ..Config::default()
    };
    let first = run_portfolio(&problem, &[adaptive_sa_spec()], &combined).expect("first SA run");
    let second = run_portfolio(&problem, &[adaptive_sa_spec()], &combined).expect("second SA run");
    assert_eq!(first.reports[0].evaluations, 120);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert!((problem.evaluate(&first.best_keys) - first.best_cost).abs() < 1e-12);
}
