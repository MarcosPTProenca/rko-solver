use super::*;
use crate::mh::Algorithm;
use crate::problem::Knapsack;
use crate::qlearning::QLearning;
use std::sync::{Mutex, MutexGuard, PoisonError};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn instance() -> Knapsack {
    let profits: Vec<i64> = (0..80).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..80).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 900)
}

fn specs(adaptive: bool) -> Vec<Spec> {
    let brkga_axes = vec![
        vec![30.0, 50.0],
        vec![0.10, 0.20],
        vec![0.05, 0.10],
        vec![0.6, 0.7],
    ];
    let sa_axes = vec![
        vec![100.0, 250.0],
        vec![1e5],
        vec![0.97, 0.99],
        vec![0.01],
        vec![0.05],
    ];
    vec![
        Spec {
            algorithm: Algorithm::Brkga,
            offline: vec![50.0, 0.15, 0.10, 0.70],
            states: QLearning::grid_states(&brkga_axes, |_| true),
            adaptive,
            action_space: crate::qlearning::ActionSpace::Unrestricted,
        },
        Spec {
            algorithm: Algorithm::Sa,
            offline: vec![250.0, 1e6, 0.99, 0.01, 0.05],
            states: QLearning::grid_states(&sa_axes, |_| true),
            adaptive,
            action_space: crate::qlearning::ActionSpace::Unrestricted,
        },
    ]
}

fn config(threads: Option<usize>) -> Config {
    Config {
        time_limit: 0.4,
        seed: 5,
        threads,
        history_limit: 16,
        ..Config::default()
    }
}

#[test]
fn portfolio_improves_over_random_and_reports_everything() {
    let _guard = serial();
    let problem = instance();
    for adaptive in [false, true] {
        let result = run_portfolio(&problem, &specs(adaptive), &config(None)).unwrap();
        assert_eq!(result.reports.len(), 2);
        assert_eq!(result.workers, 2);
        assert!(result.best_cost < -300.0, "cost {}", result.best_cost);
        assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
        for report in &result.reports {
            assert!(report.evaluations >= 1);
            assert_eq!(report.stop, Stop::TimeLimit);
            assert!(report.elapsed < 3.0);
            assert!(!report.history.is_empty());
            assert_eq!(problem.evaluate(&report.best_keys), report.best_cost);
        }
    }
}

/// Offline values and online axes of the population-based algorithms in the small fixture.
///
/// # Arguments
///
/// * `algorithm` - Population-based algorithm; any other variant gets empty axes.
///
/// # Returns
///
/// `(offline, axes)` in the axis order of the packaged parameter files.
fn population_axes(algorithm: Algorithm) -> (Vec<f64>, Vec<Vec<f64>>) {
    let (offline, axes): (&[f64], &[&[f64]]) = match algorithm {
        Algorithm::Brkga => (
            &[30.0, 0.15, 0.10, 0.7],
            &[&[20.0, 30.0], &[0.1, 0.2], &[0.05, 0.1], &[0.6, 0.7]],
        ),
        Algorithm::BrkgaCs => (
            &[30.0, 0.2, 0.05, 0.7, 0.6],
            &[&[20.0, 30.0], &[0.1, 0.2], &[0.05, 0.1], &[0.6, 0.7]],
        ),
        Algorithm::Pso => (
            &[15.0, 2.0, 2.0, 0.7],
            &[&[10.0, 15.0], &[1.5, 2.0], &[1.5, 2.0], &[0.4, 0.7]],
        ),
        Algorithm::Ga => (
            &[20.0, 0.8, 0.02],
            &[&[10.0, 20.0], &[0.6, 0.8], &[0.01, 0.02]],
        ),
        Algorithm::De => (
            &[20.0, 0.5, 0.6],
            &[&[10.0, 20.0], &[0.4, 0.6], &[0.5, 0.6]],
        ),
        Algorithm::Grasp => (
            &[0.125, 0.01],
            &[&[0.1, 0.5], &[0.125, 0.0625], &[0.01, 0.005]],
        ),
        _ => (&[], &[]),
    };
    (
        offline.to_vec(),
        axes.iter().map(|axis| axis.to_vec()).collect(),
    )
}

fn small_spec(algorithm: Algorithm, adaptive: bool) -> Spec {
    let (offline, axes): (Vec<f64>, Vec<Vec<f64>>) = match algorithm {
        Algorithm::Sa => (
            vec![100.0, 1e5, 0.98, 0.01, 0.05],
            vec![
                vec![50.0, 100.0],
                vec![1e5],
                vec![0.97, 0.99],
                vec![0.01],
                vec![0.05],
            ],
        ),
        Algorithm::Ils => (vec![0.1, 0.2], vec![vec![0.05, 0.1], vec![0.1, 0.2]]),
        Algorithm::Vns => (vec![3.0, 0.05], vec![vec![2.0, 3.0], vec![0.05, 0.1]]),
        Algorithm::Lns => (
            vec![0.1, 0.3, 1000.0, 0.95],
            vec![
                vec![0.05, 0.1],
                vec![0.15, 0.2],
                vec![1000.0],
                vec![0.95, 0.96],
            ],
        ),
        Algorithm::Ipr | Algorithm::MultiStart => (Vec::new(), Vec::new()),
        _ => population_axes(algorithm),
    };
    Spec {
        algorithm,
        offline,
        states: QLearning::grid_states(&axes, |_| true),
        adaptive: adaptive && !axes.is_empty(),
        action_space: crate::qlearning::ActionSpace::Unrestricted,
    }
}

#[test]
fn every_algorithm_runs_fixed_and_adaptive_with_consistent_results() {
    let _guard = serial();
    let problem = instance();
    for adaptive in [false, true] {
        for strategy in [1, 2] {
            let specs: Vec<Spec> = Algorithm::all()
                .into_iter()
                .map(|algorithm| small_spec(algorithm, adaptive))
                .collect();
            let mut settings = config(None);
            settings.time_limit = 0.5;
            settings.ls_strategy = strategy;
            let result = run_portfolio(&problem, &specs, &settings).unwrap();
            assert_eq!(result.reports.len(), 12);
            assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
            for report in &result.reports {
                assert!(
                    report.evaluations >= 1,
                    "{} never evaluated",
                    report.algorithm
                );
                assert_eq!(report.stop, Stop::TimeLimit, "{}", report.algorithm);
                assert!(
                    report.elapsed < 4.0,
                    "{} overran: {}",
                    report.algorithm,
                    report.elapsed
                );
                assert_eq!(problem.evaluate(&report.best_keys), report.best_cost);
                assert!(report.best_keys.iter().all(|key| (0.0..1.0).contains(key)));
            }
            let best_known = result
                .reports
                .iter()
                .map(|report| report.best_cost)
                .fold(f64::INFINITY, f64::min);
            assert!(best_known < -400.0, "portfolio cost {best_known}");
        }
    }
}

#[test]
fn evaluation_limit_stops_every_algorithm_exactly() {
    use crate::problem::test_support::BatchKnapsack;
    let _guard = serial();
    let scalar = instance();
    let blocks = BatchKnapsack::new(instance(), 16);
    let problems: [(&str, &dyn Problem); 2] = [("scalar", &scalar), ("blocks", &blocks)];
    for (label, problem) in problems {
        for adaptive in [false, true] {
            let specs: Vec<Spec> = Algorithm::all()
                .into_iter()
                .map(|algorithm| small_spec(algorithm, adaptive))
                .collect();
            let mut settings = config(None);
            settings.time_limit = 20.0;
            settings.max_evaluations = Some(300);
            let result = run_portfolio(problem, &specs, &settings).unwrap();
            for report in &result.reports {
                assert!(
                    report.evaluations <= 300,
                    "{label} {} used {}",
                    report.algorithm,
                    report.evaluations
                );
                assert_eq!(
                    report.stop,
                    Stop::MaxEvaluations,
                    "{label} {}",
                    report.algorithm
                );
                assert_eq!(report.evaluations, 300, "{label} {}", report.algorithm);
                assert!(report.elapsed < 10.0);
            }
        }
    }
}

#[test]
fn a_single_worker_with_a_limit_is_reproducible() {
    let _guard = serial();
    let problem = instance();
    let specs: Vec<Spec> = Algorithm::all()
        .into_iter()
        .map(|algorithm| small_spec(algorithm, false))
        .collect();
    let mut settings = config(Some(1));
    settings.time_limit = 30.0;
    settings.max_evaluations = Some(250);
    let first = run_portfolio(&problem, &specs, &settings).unwrap();
    let second = run_portfolio(&problem, &specs, &settings).unwrap();
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    for (left, right) in first.reports.iter().zip(&second.reports) {
        assert_eq!(left.evaluations, right.evaluations, "{}", left.algorithm);
        assert_eq!(left.best_cost, right.best_cost, "{}", left.algorithm);
    }
}

#[test]
fn a_zero_limit_is_rejected_and_prefill_ignores_the_limit() {
    let _guard = serial();
    let problem = instance();
    let mut settings = config(None);
    settings.max_evaluations = Some(0);
    assert!(matches!(
        run_portfolio(&problem, &specs(false), &settings),
        Err(EngineError::Invalid(message)) if message.contains("max_evaluations")
    ));
    settings.max_evaluations = Some(40);
    settings.prefill = true;
    settings.pool_size = 25;
    let result = run_portfolio(&problem, &specs(false), &settings).unwrap();
    assert_eq!(result.initialization.unwrap().evaluations, 25);
    assert!(result.reports.iter().all(|report| report.evaluations <= 40));
}

#[test]
fn every_algorithm_runs_on_a_batch_scored_problem() {
    use crate::problem::test_support::BatchKnapsack;
    use std::sync::atomic::Ordering;
    let _guard = serial();
    let problem = BatchKnapsack::new(instance(), 16);
    for adaptive in [false, true] {
        let specs: Vec<Spec> = Algorithm::all()
            .into_iter()
            .map(|algorithm| small_spec(algorithm, adaptive))
            .collect();
        let mut settings = config(None);
        settings.time_limit = 0.5;
        let result = run_portfolio(&problem, &specs, &settings).unwrap();
        assert_eq!(result.reports.len(), 12);
        assert_eq!(problem.inner.evaluate(&result.best_keys), result.best_cost);
        for report in &result.reports {
            assert!(
                report.evaluations >= 1,
                "{} never evaluated",
                report.algorithm
            );
            assert_eq!(report.stop, Stop::TimeLimit, "{}", report.algorithm);
            assert_eq!(
                problem.inner.evaluate(&report.best_keys),
                report.best_cost,
                "{}",
                report.algorithm
            );
        }
        assert!(
            problem.rows.load(Ordering::Relaxed) > 4 * problem.calls.load(Ordering::Relaxed),
            "blocks should carry several rows on average"
        );
    }
}

#[test]
fn single_worker_shares_time_between_searches() {
    let _guard = serial();
    let problem = instance();
    let result = run_portfolio(&problem, &specs(true), &config(Some(1))).unwrap();
    assert_eq!(result.workers, 1);
    let elapsed: f64 = result.reports.iter().map(|report| report.elapsed).sum();
    assert!(elapsed < 2.0, "elapsed {elapsed}");
    assert!(result.reports.iter().all(|report| report.evaluations >= 1));
}

#[test]
fn rejects_invalid_parameter_vectors_before_running() {
    let _guard = serial();
    let problem = instance();
    let mut spec = small_spec(Algorithm::Brkga, false);
    spec.offline = vec![1.0, 0.15, 0.10, 0.7];
    assert!(matches!(
        run_portfolio(&problem, &[spec.clone()], &config(None)),
        Err(EngineError::Invalid(message)) if message.contains("BRKGA")
    ));
    spec.offline = vec![20.0, 0.5, 0.5, 0.7];
    assert!(run_portfolio(&problem, &[spec.clone()], &config(None)).is_err());
    spec.offline = vec![20.0, 0.1];
    assert!(run_portfolio(&problem, &[spec], &config(None)).is_err());
    let mut sa = small_spec(Algorithm::Sa, true);
    sa.states = vec![vec![10.0, 1e5, 0.9, 0.5, 0.1]];
    assert!(run_portfolio(&problem, &[sa.clone()], &config(None)).is_err());
    sa.states.clear();
    assert!(run_portfolio(&problem, &[sa], &config(None)).is_err());
    for algorithm in Algorithm::all() {
        assert!(small_spec(algorithm, false).validate().is_ok());
        assert!(small_spec(algorithm, true).validate().is_ok());
    }
}

#[test]
fn rejects_invalid_configuration() {
    let _guard = serial();
    let problem = instance();
    assert!(run_portfolio(&problem, &[], &config(None)).is_err());
    let mut bad = config(None);
    bad.time_limit = 0.0;
    assert!(run_portfolio(&problem, &specs(false), &bad).is_err());
}

#[test]
fn nonfinite_cost_cancels_and_errors() {
    let _guard = serial();
    struct Broken;
    impl Problem for Broken {
        fn dimension(&self) -> usize {
            10
        }
        fn evaluate(&self, _keys: &[f64]) -> f64 {
            f64::NAN
        }
    }
    let error = run_portfolio(&Broken, &specs(false), &config(None)).unwrap_err();
    assert!(matches!(error, EngineError::InvalidCost { .. }));
}
