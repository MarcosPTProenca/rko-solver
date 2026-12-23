//! Contract and system tests for the opt-in elite-pool improvement credit.
//!
//! Objective:
//! - Verify that the credit ledger reconstructs the run incumbent from publication events
//!   for a hand-calculated sequence, including zero and negative objectives, an initial
//!   incumbent, rejected insertions, simultaneous equal-cost updates and duplicate workers.
//! - Verify that the portfolio option reports credit consistent with its own result, stays
//!   absent when disabled, bounds its trajectory and reproduces under a fixed seed.
//!
//! Technical approach:
//! - Pool-level tests call `Pool::enable_credit` and `Pool::insert_stamped` with explicit
//!   stamps, so every expected value is computed by hand in the comments of each step.
//! - System tests run `run_portfolio` on a seeded Knapsack with `max_evaluations` budgets and
//!   check identities between the report, the reported incumbent and the search reports.
//! - Attribution is checked as bookkeeping only; no test asserts a causal effect.
//!
//! Flow (pseudocode):
//! 1. Hand-calculated sequence with duplicate labels, capacity two and a rejected candidate.
//! 2. Initial pool baseline and non-finite rejection.
//! 3. Trajectory cap with a long strictly improving run.
//! 4. Portfolio runs: enabled consistency, disabled absence, reproducibility and budgets.
//!
//! Important criteria:
//! - Gains sum to `initial - final` for every run; shares sum to one when there was an
//!   improvement; the trajectory length never exceeds `MAX_TRAJECTORY`.
//! - Recording must not change the search: the same seeded run with and without the option
//!   returns the same best keys and evaluation counts.
//!
//! Inputs/Outputs:
//! - Input: hand-written publication sequences, a Knapsack instance and `Config` values.
//! - Output: assertions on ledger rows, trajectory events and portfolio reports.

use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::mh::{Algorithm, Spec};
use rko_core::pool::Pool;
use rko_core::pool_credit::{MAX_TRAJECTORY, PublicationStamp};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn stamp(evaluations: u64) -> PublicationStamp {
    PublicationStamp {
        evaluations,
        elapsed: evaluations as f64 * 0.5,
    }
}

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-9
}

#[test]
fn hand_calculated_sequence_reconstructs_the_incumbent() {
    let mut pool = Pool::new(2);
    pool.enable_credit(&["A", "B", "A"]);
    let steps: [(f64, usize); 8] = [
        (5.0, 0),
        (3.0, 1),
        (4.0, 2),
        (6.0, 2),
        (3.0, 0),
        (-1.0, 0),
        (-1.0, 1),
        (-2.5, 1),
    ];
    let keys: Vec<Vec<f64>> = (1..=8).map(|index| vec![index as f64 / 10.0]).collect();
    let mut admitted = Vec::new();
    for (step, &(cost, worker)) in steps.iter().enumerate() {
        let (accepted, _) = pool.insert_stamped(cost, &keys[step], worker, stamp(step as u64 + 1));
        admitted.push(accepted);
    }
    assert_eq!(
        admitted,
        [true, true, true, false, true, true, true, true],
        "step four is rejected by the full pool; step seven ties the incumbent with new keys"
    );
    let report = pool.credit_report().expect("credit enabled");
    assert_eq!(report.initial_best, Some(5.0));
    assert_eq!(report.final_best, Some(-2.5));
    assert_eq!(report.trajectory_dropped, 0);
    let rows = &report.workers;
    assert_eq!(rows[0].admitted, 3);
    assert_eq!(rows[0].best_updates, 1);
    assert!(close(rows[0].gain, 4.0));
    assert_eq!(rows[1].admitted, 3);
    assert_eq!(rows[1].best_updates, 2);
    assert!(close(rows[1].gain, 3.5));
    assert_eq!(rows[2].admitted, 1);
    assert_eq!(rows[2].best_updates, 0);
    assert_eq!(rows[2].gain, 0.0);
    assert!(close(rows[0].share, 4.0 / 7.5));
    assert!(close(rows[1].share, 3.5 / 7.5));
    assert_eq!(rows[2].share, 0.0);
    let total_share: f64 = rows.iter().map(|row| row.share).sum();
    assert!(close(total_share, 1.0));
    let events = &report.trajectory;
    assert_eq!(events.len(), 3);
    assert_eq!(
        (events[0].worker, events[0].prior_best, events[0].new_best),
        (1, 5.0, 3.0)
    );
    assert_eq!(
        (events[1].worker, events[1].prior_best, events[1].new_best),
        (0, 3.0, -1.0)
    );
    assert_eq!(
        (events[2].worker, events[2].prior_best, events[2].new_best),
        (1, -1.0, -2.5)
    );
    assert_eq!(events[1].evaluations, 6);
    assert!(close(events[1].elapsed, 3.0));
    let reconstructed = events.iter().fold(5.0, |best, event| {
        assert!(close(event.prior_best, best));
        event.new_best
    });
    assert!(close(reconstructed, report.final_best.unwrap()));
}

#[test]
fn prefilled_pool_is_the_initial_incumbent_and_earns_no_credit() {
    let mut pool = Pool::new(4);
    pool.insert(4.0, &[0.1], 0);
    pool.insert(6.0, &[0.2], 0);
    pool.enable_credit(&["SA", "ILS"]);
    let (admitted, new_best) = pool.insert_stamped(3.0, &[0.3], 1, stamp(1));
    assert_eq!((admitted, new_best), (true, true));
    let report = pool.credit_report().expect("credit enabled");
    assert_eq!(report.initial_best, Some(4.0));
    assert_eq!(report.final_best, Some(3.0));
    assert_eq!(report.workers[0].admitted, 0);
    assert!(close(report.workers[1].gain, 1.0));
    assert!(close(report.workers[1].share, 1.0));
}

#[test]
fn non_finite_and_rejected_candidates_are_not_recorded() {
    let mut pool = Pool::new(1);
    pool.enable_credit(&["SA"]);
    assert_eq!(
        pool.insert_stamped(f64::NAN, &[0.1], 0, stamp(1)),
        (false, false)
    );
    assert_eq!(
        pool.insert_stamped(f64::INFINITY, &[0.1], 0, stamp(2)),
        (false, false)
    );
    assert_eq!(pool.insert_stamped(2.0, &[0.2], 0, stamp(3)), (true, true));
    assert_eq!(
        pool.insert_stamped(9.0, &[0.3], 0, stamp(4)),
        (false, false)
    );
    let report = pool.credit_report().expect("credit enabled");
    assert_eq!(report.workers[0].admitted, 1);
    assert_eq!(report.initial_best, Some(2.0));
    assert!(report.trajectory.is_empty());
}

#[test]
fn disabled_pool_reports_nothing() {
    let pool = Pool::new(2);
    assert!(!pool.records_credit());
    assert!(pool.credit_report().is_none());
    pool.insert_stamped(1.0, &[0.1], 0, stamp(1));
    assert!(pool.credit_report().is_none());
}

#[test]
fn trajectory_is_capped_and_gains_still_sum_to_the_total() {
    let steps = MAX_TRAJECTORY as u64 + 904;
    let mut pool = Pool::new(8);
    pool.enable_credit(&["SA", "ILS"]);
    for step in 0..=steps {
        let cost = 10_000.0 - step as f64;
        let worker = (step % 2) as usize;
        pool.insert_stamped(cost, &[step as f64], worker, stamp(step));
    }
    let report = pool.credit_report().expect("credit enabled");
    assert_eq!(report.trajectory.len(), MAX_TRAJECTORY);
    assert_eq!(report.trajectory_dropped, steps - MAX_TRAJECTORY as u64);
    let total: f64 = report.workers.iter().map(|row| row.gain).sum();
    assert!(close(
        total,
        report.initial_best.unwrap() - report.final_best.unwrap()
    ));
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

fn sa_spec() -> Spec {
    let axes = vec![
        vec![100.0, 250.0],
        vec![1e5],
        vec![0.97, 0.99],
        vec![0.01],
        vec![0.05],
    ];
    Spec {
        algorithm: Algorithm::Sa,
        offline: vec![250.0, 1e6, 0.99, 0.01, 0.05],
        states: QLearning::grid_states(&axes, |_| true),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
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

fn budgeted(pool_credit: bool) -> Config {
    Config {
        time_limit: 20.0,
        seed: 11,
        threads: Some(1),
        pool_size: 8,
        max_evaluations: Some(300),
        pool_credit,
        ..Config::default()
    }
}

#[test]
fn portfolio_credit_is_consistent_with_its_result() {
    let _guard = serial();
    let problem = knapsack();
    let specs = vec![sa_spec(), sa_spec(), ils_spec()];
    let result = run_portfolio(&problem, &specs, &budgeted(true)).unwrap();
    let report = result.pool_credit.clone().expect("credit enabled");
    assert_eq!(report.workers.len(), 3);
    assert_eq!(report.workers[0].algorithm, "SA");
    assert_eq!(report.workers[1].algorithm, "SA");
    assert_eq!(report.workers[2].algorithm, "ILS");
    let initial = report.initial_best.expect("an admitted publication exists");
    let final_best = report.final_best.expect("an admitted publication exists");
    let total_gain: f64 = report.workers.iter().map(|row| row.gain).sum();
    assert!(close(total_gain, initial - final_best));
    if initial > final_best {
        let total_share: f64 = report.workers.iter().map(|row| row.share).sum();
        assert!(close(total_share, 1.0));
    }
    assert!(report.final_best.unwrap() >= result.best_cost - 1e-9);
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
    for event in &report.trajectory {
        assert!(event.new_best < event.prior_best);
        assert!(event.worker < 3);
    }
    for search in &result.reports {
        assert!(search.evaluations <= 300);
    }
}

#[test]
fn enabled_and_disabled_runs_match_for_a_single_seeded_worker() {
    let _guard = serial();
    let problem = knapsack();
    let specs = vec![sa_spec(), ils_spec()];
    let plain = run_portfolio(&problem, &specs, &budgeted(false)).unwrap();
    let credited = run_portfolio(&problem, &specs, &budgeted(true)).unwrap();
    assert!(plain.pool_credit.is_none());
    assert!(credited.pool_credit.is_some());
    assert_eq!(plain.best_keys, credited.best_keys);
    assert_eq!(plain.best_cost, credited.best_cost);
    for (left, right) in plain.reports.iter().zip(&credited.reports) {
        assert_eq!(left.evaluations, right.evaluations);
        assert_eq!(left.best_keys, right.best_keys);
        assert_eq!(left.seed, right.seed);
    }
}

#[test]
fn credit_repeats_under_a_fixed_seed_with_one_worker() {
    let _guard = serial();
    let problem = knapsack();
    let specs = vec![sa_spec(), sa_spec()];
    let first = run_portfolio(&problem, &specs, &budgeted(true)).unwrap();
    let second = run_portfolio(&problem, &specs, &budgeted(true)).unwrap();
    let (left, right) = (first.pool_credit.unwrap(), second.pool_credit.unwrap());
    assert_eq!(left.initial_best, right.initial_best);
    assert_eq!(left.final_best, right.final_best);
    for (a, b) in left.workers.iter().zip(&right.workers) {
        assert_eq!(a.admitted, b.admitted);
        assert_eq!(a.best_updates, b.best_updates);
        assert_eq!(a.gain, b.gain);
    }
    let pairs = |events: &[rko_core::pool_credit::BestEvent]| {
        events
            .iter()
            .map(|event| (event.worker, event.evaluations, event.new_best))
            .collect::<Vec<_>>()
    };
    assert_eq!(pairs(&left.trajectory), pairs(&right.trajectory));
}

struct FailingAfter {
    inner: Knapsack,
    limit: u64,
    calls: AtomicU64,
}

impl Problem for FailingAfter {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        if self.calls.fetch_add(1, Ordering::Relaxed) >= self.limit {
            f64::NAN
        } else {
            self.inner.evaluate(keys)
        }
    }
}

#[test]
fn final_best_is_the_published_minimum_and_bounds_the_result_from_above() {
    let _guard = serial();
    let problem = knapsack();
    let specs = vec![sa_spec(), ils_spec()];
    let result = run_portfolio(&problem, &specs, &budgeted(true)).unwrap();
    let report = result.pool_credit.expect("credit enabled");
    let published = report.final_best.expect("an admitted publication exists");
    let trajectory_min = report
        .trajectory
        .iter()
        .map(|event| event.new_best)
        .fold(report.initial_best.unwrap(), f64::min);
    assert!(close(trajectory_min, published));
    assert!(published >= result.best_cost - 1e-9);
}

#[test]
fn trajectory_elapsed_is_run_relative_and_non_decreasing_across_sequential_searches() {
    let _guard = serial();
    let problem = knapsack();
    let specs = vec![sa_spec(), ils_spec()];
    let result = run_portfolio(&problem, &specs, &budgeted(true)).unwrap();
    let report = result.pool_credit.expect("credit enabled");
    let mut previous = 0.0;
    for event in &report.trajectory {
        assert!(
            event.elapsed >= previous,
            "{} < {}",
            event.elapsed,
            previous
        );
        previous = event.elapsed;
    }
    let first_search = result.reports[0].elapsed;
    for event in report.trajectory.iter().filter(|event| event.worker == 1) {
        assert!(
            event.elapsed >= first_search - 1e-9,
            "second search published at {} before the first ended after {}",
            event.elapsed,
            first_search
        );
    }
}

#[test]
fn failing_objective_stops_the_portfolio_with_credit_enabled() {
    let _guard = serial();
    let problem = FailingAfter {
        inner: knapsack(),
        limit: 50,
        calls: AtomicU64::new(0),
    };
    let specs = vec![sa_spec(), sa_spec(), ils_spec()];
    let mut settings = budgeted(true);
    settings.time_limit = 20.0;
    settings.max_evaluations = None;
    let started = Instant::now();
    let outcome = run_portfolio(&problem, &specs, &settings);
    assert!(matches!(outcome, Err(EngineError::InvalidCost { .. })));
    assert!(
        started.elapsed().as_secs_f64() < 10.0,
        "peers were not cancelled promptly"
    );
}
