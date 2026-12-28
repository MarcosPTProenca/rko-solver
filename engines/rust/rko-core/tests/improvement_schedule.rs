//! Integration contract for the opt-in improvement-dependent Q-learning exploration schedule.
//!
//! Objective:
//! - Check through the public `run_portfolio` entry point that the improvement schedule is
//!   reproducible under one seeded worker, keeps the exact evaluation budget, returns witnessed
//!   solutions, is refused without an adaptive search or alongside the progress schedule, leaves
//!   the default run unchanged, keeps the exact budget across restart cycles and stays finite and
//!   budgeted for constant zero and negative objectives.
//!
//! Technical approach:
//! - Run one adaptive ILS search on a fixed Knapsack instance over a grid of online states built
//!   from `QLearning::grid_states`, and compare runs that differ only in the flag.
//! - Re-evaluate every returned key vector with the problem's objective to witness its cost.
//!
//! Flow (pseudocode):
//! 1. Build a Knapsack instance and an adaptive ILS specification over a fixed grid.
//! 2. Run the schedule twice with one worker and the same seed.
//! 3. Check the exact budget, reproducibility, objective witnesses and the default equivalence.
//! 4. Refuse the flag without adaptive search and alongside the progress schedule.
//!
//! Important criteria:
//! - The epsilon trajectory is validated by unit tests; this file checks only public behavior.
//! - Each restart cycle builds its own controller, so the schedule restarts from its ceiling per
//!   cycle while the evaluation budget of each search spans all cycles.
//! - No quality or speed claim is made; the scientific qualification is tracked in issue 279.
//! - `run_portfolio` owns its cancel flag, so the public entry point cannot be cancelled by a
//!   caller. Cancellation is tested through `Spec::run` with a caller-owned `Search` cancel flag,
//!   the same per-worker path the portfolio uses. Public-API cancellation is NOT covered.
//!
//! Inputs/Outputs:
//! - Input: fixed Knapsack instance, adaptive and offline specifications and seeds.
//! - Output: run results or refusal errors.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const EVALUATIONS: u64 = 400;

fn instance() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

fn ils_spec(adaptive: bool) -> Spec {
    let axes = vec![vec![0.05, 0.10, 0.15, 0.20], vec![0.10, 0.20, 0.30]];
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.20],
        states: QLearning::grid_states(&axes, |state: &[f64]| state[0] <= state[1]),
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

fn config(improvement_schedule: bool, progress_schedule: bool) -> Config {
    Config {
        time_limit: 30.0,
        seed: 17,
        pool_size: 8,
        threads: Some(1),
        history_limit: 0,
        ls_strategy: 1,
        prefill: false,
        max_evaluations: Some(EVALUATIONS),
        progress_schedule,
        improvement_schedule,
        sa_t0_auto: false,
        initial_keys: Vec::new(),
        ..Config::default()
    }
}

/// Two seeded single-worker runs with the schedule return the same witnessed result and spend
/// exactly the configured evaluation budget.
#[test]
fn improvement_schedule_run_is_reproducible_and_exactly_budgeted() {
    let problem = instance();
    let specs = vec![ils_spec(true)];
    let first = run_portfolio(&problem, &specs, &config(true, false)).unwrap();
    let second = run_portfolio(&problem, &specs, &config(true, false)).unwrap();
    assert_eq!(first.reports.len(), 1);
    assert_eq!(first.reports[0].evaluations, EVALUATIONS);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, second.reports[0].evaluations);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    for report in &first.reports {
        assert_eq!(problem.evaluate(&report.best_keys), report.best_cost);
        assert!(report.best_cost.is_finite());
    }
}

/// The default is the legacy schedule, and an explicit false yields the same seeded run.
#[test]
fn disabled_flag_is_the_default_and_matches_it_exactly() {
    assert!(!Config::default().improvement_schedule);
    let problem = instance();
    let specs = vec![ils_spec(true)];
    let default_built = Config {
        time_limit: 30.0,
        seed: 17,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(EVALUATIONS),
        progress_schedule: true,
        ..Config::default()
    };
    let explicit = run_portfolio(&problem, &specs, &config(false, true)).unwrap();
    let default = run_portfolio(&problem, &specs, &default_built).unwrap();
    assert_eq!(explicit.best_cost, default.best_cost);
    assert_eq!(explicit.best_keys, default.best_keys);
    assert_eq!(
        explicit.reports[0].evaluations,
        default.reports[0].evaluations
    );
}

/// The schedule has no meaning without adaptive Q-learning, so the run is refused.
#[test]
fn improvement_schedule_is_refused_without_an_adaptive_search() {
    let problem = instance();
    let specs = vec![ils_spec(false)];
    let error = run_portfolio(&problem, &specs, &config(true, false)).unwrap_err();
    assert!(matches!(
        error,
        EngineError::Invalid(ref message) if message.contains("improvement schedule")
    ));
}

/// The schedule owns epsilon and the learning factor, so it cannot be combined with the progress
/// schedule; the combination is refused rather than resolved silently.
#[test]
fn improvement_schedule_is_refused_with_the_progress_schedule() {
    let problem = instance();
    let specs = vec![ils_spec(true)];
    let error = run_portfolio(&problem, &specs, &config(true, true)).unwrap_err();
    assert!(matches!(
        error,
        EngineError::Invalid(ref message) if message.contains("improvement schedule")
    ));
}

/// Objective that returns one constant cost for every key vector.
struct Constant {
    dimension: usize,
    value: f64,
}

impl Problem for Constant {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&self, _keys: &[f64]) -> f64 {
        self.value
    }
}

/// Knapsack that delays every evaluation, so restart cycle boundaries are observable.
struct DelayedKnapsack {
    inner: Knapsack,
    delay: Duration,
}

impl Problem for DelayedKnapsack {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        std::thread::sleep(self.delay);
        self.inner.evaluate(keys)
    }
}

/// A constant zero or negative objective never improves, so epsilon keeps its ceiling; the run
/// stays finite, spends exactly the configured evaluations and returns a witnessed incumbent.
#[test]
fn zero_and_negative_constant_objectives_keep_the_schedule_finite_and_budgeted() {
    for value in [0.0, -7.5] {
        let problem = Constant {
            dimension: 40,
            value,
        };
        let specs = vec![ils_spec(true)];
        let result = run_portfolio(&problem, &specs, &config(true, false)).unwrap();
        assert_eq!(result.reports[0].evaluations, EVALUATIONS);
        assert_eq!(result.best_cost, value);
        assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
        assert!(result.reports[0].best_cost.is_finite());
    }
}

/// With restart cycles the schedule runs in every cycle while each search keeps the exact global
/// evaluation budget across them, and the returned incumbent is witnessed by the objective.
#[test]
fn improvement_schedule_keeps_the_exact_budget_across_restart_cycles() {
    let problem = DelayedKnapsack {
        inner: instance(),
        delay: Duration::from_millis(5),
    };
    let specs = vec![ils_spec(true)];
    let mut settings = config(true, false);
    settings.time_limit = 1.2;
    settings.restart_fraction = 0.5;
    settings.max_evaluations = Some(150);
    let result = run_portfolio(&problem, &specs, &settings).unwrap();
    assert_eq!(result.cycles, 2);
    assert_eq!(result.reports[0].evaluations, 150);
    assert_eq!(result.reports[0].stop, Stop::MaxEvaluations);
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
}

/// Knapsack that raises the caller's cancel flag once it has scored `after` vectors.
struct CancelAfter<'a> {
    inner: Knapsack,
    cancel: &'a AtomicBool,
    after: usize,
    seen: AtomicUsize,
}

impl Problem for CancelAfter<'_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        if self.seen.fetch_add(1, Ordering::Relaxed) + 1 >= self.after {
            self.cancel.store(true, Ordering::Relaxed);
        }
        self.inner.evaluate(keys)
    }
}

/// Runs one adaptive ILS search with the improvement schedule on a search that owns `cancel`.
///
/// Returns the stop result and the search so the caller can read its counters and incumbent.
fn schedule_run<'a>(
    problem: &'a dyn Problem,
    cancel: &'a AtomicBool,
) -> (Result<(), Stop>, Search<'a>) {
    let pool = Pool::new(8);
    let mut rng = Rng::new(17);
    let now = Instant::now();
    let mut search = Search::new(problem, cancel, now, now + Duration::from_secs(60), 0)
        .with_max_evaluations(EVALUATIONS);
    let result = {
        let mut context = Context {
            search: &mut search,
            pool: &pool,
            rng: &mut rng,
            source: 0,
            strategy: 1,
            progress_schedule: false,
            binary_epoch_reward: false,
            improvement_schedule: true,
            boundary: rko_core::boundary::Boundary::Reject,
            pso_ring_topology: false,
            ga_generation: Default::default(),
            candidate_intensification: Default::default(),
            pso_motion: rko_core::mh::pso::PsoMotionOptions::default(),
            pso_stagnation_restart: false,
            sa_t0_auto: false,
            shaker: rko_core::operators::Shaker::new(rko_core::operators::ShakeMoves::Classic),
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
        ils_spec(true).run(&mut context)
    };
    (result, search)
}

/// A cancel flag raised before the first evaluation stops the schedule run without any evaluation.
#[test]
fn cancellation_before_the_first_evaluation_stops_the_schedule() {
    let problem = instance();
    let cancel = AtomicBool::new(true);
    let (result, search) = schedule_run(&problem, &cancel);
    assert_eq!(result, Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}

/// A cancel raised mid-run stops the schedule run early and keeps a witnessed incumbent.
#[test]
fn mid_run_cancellation_keeps_a_witnessed_incumbent() {
    let cancel = AtomicBool::new(false);
    let problem = CancelAfter {
        inner: instance(),
        cancel: &cancel,
        after: 60,
        seen: AtomicUsize::new(0),
    };
    let (result, search) = schedule_run(&problem, &cancel);
    assert_eq!(result, Err(Stop::Cancelled));
    assert!(search.evaluations() >= 60);
    assert!(search.evaluations() < EVALUATIONS);
    assert!(search.best_cost().is_finite());
    assert_eq!(problem.evaluate(search.best_keys()), search.best_cost());
}

/// The per-call Nelder-Mead cap nests under the global limit: the schedule spends exactly the
/// global evaluations and stays reproducible for one seeded worker.
#[test]
fn nested_budget_under_the_improvement_schedule_spends_the_global_limit_exactly() {
    let problem = instance();
    let lns = vec![0.1, 0.3, 1.0, 0.95];
    let spec = Spec {
        algorithm: Algorithm::Lns,
        offline: lns.clone(),
        states: vec![lns],
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    };
    let config = Config {
        time_limit: 60.0,
        seed: 17,
        pool_size: 8,
        threads: Some(1),
        history_limit: 0,
        ls_strategy: 1,
        prefill: false,
        max_evaluations: Some(EVALUATIONS),
        nelder_mead_budget: Some(5),
        improvement_schedule: true,
        ..Config::default()
    };
    let first = run_portfolio(&problem, std::slice::from_ref(&spec), &config).unwrap();
    let second = run_portfolio(&problem, std::slice::from_ref(&spec), &config).unwrap();
    assert_eq!(first.reports[0].evaluations, EVALUATIONS);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
}

/// Pinned seeded baseline: the legacy and improvement schedules on the same instance and seed.
///
/// The best cost and the evaluation count are pinned for reproducibility across commits. The two
/// histories must differ, which shows the flag changes the seeded trajectory. Equal best costs
/// here are an instance property, not a quality claim.
#[test]
fn seeded_baseline_pins_the_legacy_and_schedule_trajectories() {
    let problem = instance();
    let specs = vec![ils_spec(true)];
    let mut legacy_config = config(false, false);
    legacy_config.history_limit = 64;
    let mut schedule_config = config(true, false);
    schedule_config.history_limit = 64;
    let legacy = run_portfolio(&problem, &specs, &legacy_config).unwrap();
    let schedule = run_portfolio(&problem, &specs, &schedule_config).unwrap();
    assert_eq!(legacy.best_cost, -814.0);
    assert_eq!(schedule.best_cost, -814.0);
    assert_eq!(legacy.reports[0].evaluations, EVALUATIONS);
    assert_eq!(schedule.reports[0].evaluations, EVALUATIONS);
    assert_eq!(legacy.reports[0].history.len(), 8);
    assert_eq!(schedule.reports[0].history.len(), 8);
    assert_ne!(legacy.reports[0].history, schedule.reports[0].history);
}
