//! System tests of the opt-in restart cycles through the public `run_portfolio` entry point.
//!
//! Objective:
//! - Verify that restart-fraction cycles keep the invocation deadline, the exact per-search
//!   completed-evaluation budget across cycles, the verified global incumbent and cumulative
//!   attribution, and that the default and a full fraction remain the legacy single cycle.
//!
//! Technical approach:
//! - Run `run_portfolio` on a Knapsack fixture with MultiStart and ILS, and on a delayed
//!   Knapsack whose evaluation cost makes cycle boundaries observable by wall-clock budgets.
//! - Recompute every reported cost with the problem objective and compare against the result.
//!
//! Flow (pseudocode):
//! 1. Legacy equivalence: default and `restart_fraction = 1.0` yield one identical cycle.
//! 2. A budget that ends the first cycle makes the restart run identical to the single cycle.
//! 3. Multi-cycle runs keep the deadline, the exact evaluation budget and the verified incumbent.
//! 4. Cancellation on a non-finite cost, tiny budgets and invalid restart settings are reported.
//!
//! Important criteria:
//! - Wall-clock assertions use generous slack; exact assertions use evaluation counts only.
//! - No speed or solution-quality claim is made.
//!
//! Inputs/Outputs:
//! - Input: Knapsack and delayed problems, MultiStart/ILS specifications and `Config` values.
//! - Output: assertions on cycles, budgets, incumbents, stop reasons and error variants.

use rko_core::engine::{Config, EngineError, PortfolioResult, run_portfolio};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};
use rko_core::search::Stop;
use std::time::{Duration, Instant};

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..60).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..60).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 700)
}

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

struct NonFinite;

impl Problem for NonFinite {
    fn dimension(&self) -> usize {
        4
    }

    fn evaluate(&self, _keys: &[f64]) -> f64 {
        f64::NAN
    }
}

fn multi_start() -> Spec {
    Spec {
        algorithm: Algorithm::MultiStart,
        offline: Vec::new(),
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn ils() -> Spec {
    let axes = vec![vec![0.05, 0.1], vec![0.1, 0.2]];
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.1, 0.2],
        states: QLearning::grid_states(&axes, |_| true),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn specs() -> Vec<Spec> {
    vec![multi_start(), ils()]
}

fn config(time_limit: f64, fraction: f64, threads: Option<usize>, budget: Option<u64>) -> Config {
    Config {
        time_limit,
        seed: 11,
        pool_size: 8,
        threads,
        history_limit: 32,
        max_evaluations: budget,
        restart_fraction: fraction,
        ..Config::default()
    }
}

#[test]
fn default_and_full_fraction_are_the_same_single_legacy_cycle() {
    let problem = knapsack();
    let legacy = Config {
        time_limit: 30.0,
        seed: 11,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(250),
        ..Config::default()
    };
    let explicit = Config {
        restart_fraction: 1.0,
        ..legacy.clone()
    };
    let first = run_portfolio(&problem, &specs(), &legacy).expect("legacy run");
    let second = run_portfolio(&problem, &specs(), &explicit).expect("explicit run");
    assert_eq!(first.cycles, 1);
    assert_eq!(second.cycles, 1);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    for (left, right) in first.reports.iter().zip(&second.reports) {
        assert_eq!(left.evaluations, right.evaluations, "{}", left.algorithm);
        assert_eq!(left.best_cost, right.best_cost, "{}", left.algorithm);
        assert_eq!(left.seed, right.seed, "{}", left.algorithm);
    }
}

#[test]
fn a_budget_that_ends_the_first_cycle_matches_the_single_cycle_run() {
    let problem = knapsack();
    let single = run_portfolio(&problem, &specs(), &config(30.0, 1.0, Some(1), Some(250)))
        .expect("single cycle");
    let restarted = run_portfolio(&problem, &specs(), &config(30.0, 0.5, Some(1), Some(250)))
        .expect("restart run");
    assert_eq!(restarted.cycles, 1);
    assert_eq!(single.best_cost, restarted.best_cost);
    assert_eq!(single.best_keys, restarted.best_keys);
    for report in &restarted.reports {
        assert_eq!(report.evaluations, 250, "{}", report.algorithm);
        assert_eq!(report.stop, Stop::MaxEvaluations, "{}", report.algorithm);
    }
}

#[test]
fn evaluation_budget_is_exact_for_each_search_across_cycles() {
    let problem = DelayedKnapsack {
        inner: knapsack(),
        delay: Duration::from_millis(5),
    };
    let started = Instant::now();
    let result = run_portfolio(&problem, &specs(), &config(1.2, 0.5, None, Some(150)))
        .expect("restart run with budget");
    assert_eq!(result.cycles, 2);
    assert!(started.elapsed() < Duration::from_secs(4));
    for report in &result.reports {
        assert_eq!(report.evaluations, 150, "{}", report.algorithm);
        assert_eq!(report.stop, Stop::MaxEvaluations, "{}", report.algorithm);
        assert_eq!(problem.evaluate(&report.best_keys), report.best_cost);
    }
}

#[test]
fn deadline_and_verified_incumbent_hold_across_several_cycles() {
    let problem = knapsack();
    let started = Instant::now();
    let result =
        run_portfolio(&problem, &specs(), &config(0.6, 0.25, None, None)).expect("multi-cycle run");
    assert_eq!(result.cycles, 4);
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
    for report in &result.reports {
        assert!(result.best_cost <= report.best_cost, "{}", report.algorithm);
        assert!(
            report.budget <= 0.6 + 1e-3,
            "{} {}",
            report.algorithm,
            report.budget
        );
        assert!(
            report.budget > 0.5,
            "{} {}",
            report.algorithm,
            report.budget
        );
        assert!(report.evaluations >= 1);
        assert!(
            report
                .history
                .windows(2)
                .all(|pair| pair[1].cost <= pair[0].cost)
        );
    }
}

#[test]
fn non_finite_cost_in_a_restart_run_is_reported_as_an_error() {
    let error = run_portfolio(&NonFinite, &specs(), &config(0.5, 0.5, None, None))
        .expect_err("non-finite cost must fail the run");
    assert!(
        matches!(error, EngineError::InvalidCost { .. }),
        "{error:?}"
    );
}

#[test]
fn tiny_budget_with_restarts_still_returns_a_verified_result() {
    let problem = knapsack();
    let started = Instant::now();
    let result: PortfolioResult =
        run_portfolio(&problem, &specs(), &config(0.01, 0.5, None, None)).expect("tiny budget run");
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(result.best_cost.is_finite());
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
    for report in &result.reports {
        assert!(report.evaluations >= 1, "{}", report.algorithm);
    }
}

#[test]
fn prefilled_restart_cycles_respect_the_invocation_deadline() {
    let problem = knapsack();
    let mut settings = config(0.4, 0.5, None, None);
    settings.prefill = true;
    settings.pool_size = 200;
    let started = Instant::now();
    let result = run_portfolio(&problem, &specs(), &settings).expect("prefilled restart run");
    assert_eq!(result.cycles, 2);
    assert!(result.initialization.is_some());
    assert!(started.elapsed() < Duration::from_secs(3));
}

#[test]
fn invalid_restart_settings_are_rejected_before_any_search() {
    let problem = knapsack();
    for fraction in [0.0, -0.5, 1.5, f64::NAN, 0.0005] {
        let error = run_portfolio(&problem, &specs(), &config(1.0, fraction, None, None))
            .expect_err("invalid fraction");
        assert!(
            matches!(&error, EngineError::Invalid(message) if message.contains("restart_fraction")),
            "{fraction}: {error:?}"
        );
    }
    let mut with_export = config(1.0, 0.5, None, None);
    with_export.qtable_export = true;
    let error = run_portfolio(&problem, &specs(), &with_export).expect_err("export rejected");
    assert!(
        matches!(&error, EngineError::Invalid(message) if message.contains("restart cycles")),
        "{error:?}"
    );
    let mut with_credit = config(1.0, 0.5, None, None);
    with_credit.pool_credit = true;
    let error = run_portfolio(&problem, &specs(), &with_credit).expect_err("credit rejected");
    assert!(
        matches!(&error, EngineError::Invalid(message) if message.contains("restart cycles")),
        "{error:?}"
    );
}
