//! Contract and trajectory tests for the opt-in ILS stagnation acceptance policy.
//!
//! Objective:
//! - Verify `IlsTrajectory` acceptance, threshold, reset and equal-cost semantics against
//!   RKO 3.0 `Program/src/mh/ILS.h` (`ILS_ACCEPT_RESTART`, `ILS_MAX_NO_IMPROV = 10`).
//! - Verify end-to-end ILS runs preserve the strict baseline, diverge when stagnation triggers
//!   a non-improving move, never worsen the global incumbent, honor evaluation budgets and
//!   cancellation, and reproduce under a fixed seed with one worker.
//!
//! Technical approach:
//! - Exercise `IlsTrajectory` directly on scripted better, equal-cost (plateau), and worse
//!   sequences.
//! - Run `run_portfolio` with `Algorithm::Ils` on a deterministic Knapsack instance and a
//!   custom plateau-and-basin fixture.
//!
//! Flow (pseudocode):
//! 1. Scripted trajectory checks for `Strict` and `StagnationRestart`.
//! 2. Baseline regression check for `Strict` and seeded reproducibility for `StagnationRestart`.
//! 3. Budget, independent objective witness, global-best monotonicity and cancellation checks.
//!
//! Important criteria:
//! - No speed or optimization-quality claim is made; tests verify correctness and invariants.
//!
//! Inputs/Outputs:
//! - Input: scripted cost sequences, deterministic Knapsack and plateau problems, `Config`.
//! - Output: assertions on trajectory state, incumbents, budgets and stop reasons.

use rko_core::engine::{Config, run_portfolio};
use rko_core::mh::ils::{IlsAcceptance, IlsTrajectory, STAGNATION_THRESHOLD};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..60).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..60).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 700)
}

fn ils_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.25],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn run_with_policy(
    problem: &dyn Problem,
    policy: IlsAcceptance,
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
        ils_acceptance: policy,
        ..Config::default()
    };
    run_portfolio(problem, &[ils_spec()], &config).expect("ILS portfolio run should succeed")
}

/// Strict policy rejects equal-cost and worse moves even beyond ten iterations.
#[test]
fn strict_trajectory_rejects_plateau_and_worse_moves() {
    let mut trajectory = IlsTrajectory::new(IlsAcceptance::Strict);
    for _ in 0..15 {
        assert!(!trajectory.accept(10.0, 10.0));
        assert!(!trajectory.accept(12.0, 10.0));
    }
    assert!(trajectory.accept(9.5, 10.0));
    assert_eq!(trajectory.since_accept(), 0);
}

/// StagnationRestart accepts on the tenth non-improving step and resets the counter.
#[test]
fn stagnation_restart_threshold_and_counter_reset_match_v3() {
    assert_eq!(STAGNATION_THRESHOLD, 10);
    let mut trajectory = IlsTrajectory::new(IlsAcceptance::StagnationRestart);

    for step in 1..10 {
        let candidate = if step % 2 == 0 { 10.0 } else { 15.0 };
        assert!(
            !trajectory.accept(candidate, 10.0),
            "step {step} must not accept"
        );
        assert_eq!(trajectory.since_accept(), step);
    }

    assert!(trajectory.accept(25.0, 10.0));
    assert_eq!(trajectory.since_accept(), 0);

    for step in 1..5 {
        assert!(!trajectory.accept(25.0, 25.0));
        assert_eq!(trajectory.since_accept(), step);
    }

    assert!(trajectory.accept(24.0, 25.0));
    assert_eq!(trajectory.since_accept(), 0);

    for step in 1..10 {
        assert!(!trajectory.accept(24.0, 24.0));
        assert_eq!(trajectory.since_accept(), step);
    }
    assert!(trajectory.accept(24.0, 24.0));
    assert_eq!(trajectory.since_accept(), 0);
}

/// Parsing accepts the documented names and rejects unknown values.
#[test]
fn policy_parsing_matches_contract() {
    assert_eq!(IlsAcceptance::default(), IlsAcceptance::Strict);
    assert_eq!("strict".parse::<IlsAcceptance>(), Ok(IlsAcceptance::Strict));
    assert_eq!(
        "stagnation_restart".parse::<IlsAcceptance>(),
        Ok(IlsAcceptance::StagnationRestart)
    );
    assert!("random_walk".parse::<IlsAcceptance>().is_err());
}

/// Default config keeps strict acceptance and reproduces identical runs.
#[test]
fn strict_and_stagnation_runs_respect_budget_witness_and_reproducibility() {
    let problem = knapsack();
    let default_run = run_with_policy(&problem, IlsAcceptance::default(), 7, 1500);
    let strict_run = run_with_policy(&problem, IlsAcceptance::Strict, 7, 1500);
    assert_eq!(default_run.best_cost, strict_run.best_cost);
    assert_eq!(default_run.best_keys, strict_run.best_keys);

    let first = run_with_policy(&problem, IlsAcceptance::StagnationRestart, 7, 1500);
    let second = run_with_policy(&problem, IlsAcceptance::StagnationRestart, 7, 1500);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, 1500);
    assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);

    for window in first.reports[0].history.windows(2) {
        assert!(
            window[1].cost <= window[0].cost,
            "global incumbent worsened: {} -> {}",
            window[0].cost,
            window[1].cost
        );
    }
}

/// A piecewise-constant landscape exposes the behavioral gap between strict and stagnation ILS.
#[test]
fn stagnation_restart_diverges_from_strict_on_plateau_landscape() {
    use std::sync::Mutex;

    struct TracingStepBands {
        trace: Mutex<Vec<Vec<f64>>>,
    }
    impl Problem for TracingStepBands {
        fn dimension(&self) -> usize {
            4
        }

        fn evaluate(&self, keys: &[f64]) -> f64 {
            self.trace
                .lock()
                .expect("trace lock poisoned")
                .push(keys.to_vec());
            let sum: f64 = keys.iter().sum();
            (sum * 2.0).floor()
        }
    }

    let strict_problem = TracingStepBands {
        trace: Mutex::new(Vec::new()),
    };
    let restart_problem = TracingStepBands {
        trace: Mutex::new(Vec::new()),
    };
    let strict = run_with_policy(&strict_problem, IlsAcceptance::Strict, 19, 2500);
    let restart = run_with_policy(&restart_problem, IlsAcceptance::StagnationRestart, 19, 2500);
    assert_eq!(strict.reports[0].evaluations, 2500);
    assert_eq!(restart.reports[0].evaluations, 2500);
    assert_eq!(strict.best_cost, 0.0);
    assert_eq!(restart.best_cost, 0.0);
    assert_eq!(
        restart_problem.evaluate(&restart.best_keys),
        restart.best_cost
    );
    let strict_trace = strict_problem.trace.lock().expect("trace lock poisoned");
    let restart_trace = restart_problem.trace.lock().expect("trace lock poisoned");
    assert_ne!(
        *strict_trace, *restart_trace,
        "stagnation restart should diverge from strict ILS once ten non-improving iterations pass"
    );
}

/// Cancellation stops an ILS stagnation-restart run immediately and preserves the witness.
#[test]
fn cancellation_stops_stagnation_restart_cleanly() {
    let problem = knapsack();
    let cancel = AtomicBool::new(true);
    let pool = Pool::new(4);
    let mut rng = Rng::new(3);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
        .with_max_evaluations(500);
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
        ils_acceptance: IlsAcceptance::StagnationRestart,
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
    let stop = ils_spec().run(&mut context);
    assert_eq!(stop, Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);

    cancel.store(false, Ordering::Relaxed);
    let mut search_mid = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
        .with_max_evaluations(40);
    let mut context_mid = Context {
        search: &mut search_mid,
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
        ils_acceptance: IlsAcceptance::StagnationRestart,
        vns_options: rko_core::mh::vns::VnsOptions::default(),
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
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
    let stop_mid = ils_spec().run(&mut context_mid);
    assert_eq!(stop_mid, Err(Stop::MaxEvaluations));
    assert_eq!(search_mid.evaluations(), 40);
    assert_eq!(
        problem.evaluate(search_mid.best_keys()),
        search_mid.best_cost()
    );
}
