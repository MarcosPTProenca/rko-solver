//! Integration tests for the opt-in Q-table snapshot import and export.
//!
//! Objective:
//! - Verify that the public snapshot API round-trips exactly, rejects every malformed or
//!   incompatible document before it can change a controller, and that the portfolio exports one
//!   snapshot per adaptive search and no snapshot for a default run.
//!
//! Technical approach:
//! - Build small ILS graphs with `QLearning::from_spec` and run `engine::run_portfolio` on a
//!   seeded knapsack with bounded evaluations, so every assertion is independent of wall time.
//! - Mutate valid documents textually to cover each decoder rule, and compare controller state
//!   before and after rejected loads.
//!
//! Flow (pseudocode):
//! 1. Round-trip a controller snapshot through `encode` and `decode`.
//! 2. Apply each malformed mutation and expect a decoder message naming the broken rule.
//! 3. Load incompatible snapshots and expect an error with the controller unchanged.
//! 4. Run portfolios with export, import and invalid configurations and check the reports.
//!
//! Important criteria:
//! - The default configuration produces no snapshot; export produces one per adaptive search.
//! - A rejected import never partially changes a controller.
//!
//! Inputs/Outputs:
//! - Input: synthetic ILS graphs and a seeded knapsack.
//! - Output: assertions over snapshots, `Result`s and portfolio reports.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, Provenance, QLearning, QTableSnapshot, SCHEMA_LINE};
use rko_core::rng::Rng;
use rko_core::search::Stop;
use std::sync::Arc;

fn grid_spec(algorithm: Algorithm, axes: &[Vec<f64>], adaptive: bool) -> Spec {
    Spec {
        algorithm,
        offline: vec![0.1, 0.5],
        states: QLearning::grid_states(axes, |_| true),
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

fn ils_axes() -> Vec<Vec<f64>> {
    vec![vec![0.1, 0.2], vec![0.3, 0.5]]
}

fn controller(spec: &Spec) -> QLearning {
    QLearning::from_spec(spec, 1.0, &mut Rng::new(7)).expect("feasible graph")
}

fn snapshot_of(spec: &Spec) -> QTableSnapshot {
    controller(spec)
        .snapshot(Algorithm::Ils)
        .with_provenance(Provenance {
            dimension: 40,
            seed: 9,
            evaluations: 120,
            index: 0,
        })
}

fn instance() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

fn config(threads: Option<usize>, export: bool, import: Option<QTableSnapshot>) -> Config {
    Config {
        time_limit: 60.0,
        max_evaluations: Some(200),
        seed: 5,
        threads,
        progress_schedule: true,
        qtable_export: export,
        qtable_import: import.map(Arc::new),
        ..Config::default()
    }
}

#[test]
fn snapshot_round_trips_exactly() {
    let snapshot = snapshot_of(&grid_spec(Algorithm::Ils, &ils_axes(), true));
    let text = snapshot.encode();
    assert!(text.starts_with(SCHEMA_LINE));
    assert_eq!(
        QTableSnapshot::decode(&text).expect("valid document"),
        snapshot
    );
}

#[test]
fn decoder_rejects_each_malformed_document() {
    let text = snapshot_of(&grid_spec(Algorithm::Ils, &ils_axes(), true)).encode();
    let cases: [(String, &str); 10] = [
        (
            text.replacen(SCHEMA_LINE, "RKO-QTABLE 2", 1),
            "must start with",
        ),
        (
            text.replacen("algorithm ILS", "algorithm FOO", 1),
            "unknown algorithm",
        ),
        (text.replacen("| ", "| 0:NaN ", 1), "non-finite"),
        (text.replacen("| ", "| 99:0.5 ", 1), "outside 4 states"),
        (
            text.replacen("| ", "| 0:0.5 0:0.6 ", 1),
            "lists a destination twice",
        ),
        (
            text.replacen("axis 0 0.1 0.2", "axis 0 0.1 0.25", 1),
            "do not match",
        ),
        (
            text.replacen("state 0 0.1 0.3", "state 0 0.1", 1),
            "holds 1 parameters",
        ),
        (format!("{text}extra\n"), "after its last state"),
        (
            text.replacen("parameters 2", &format!("parameters {}", usize::MAX), 1),
            "must start with 'axis'",
        ),
        (
            text.lines().take(10).collect::<Vec<_>>().join("\n"),
            "ends before",
        ),
    ];
    for (document, expected) in cases {
        let message = QTableSnapshot::decode(&document).expect_err(expected);
        assert!(
            message.contains(expected),
            "{message} does not contain {expected}"
        );
    }
}

#[test]
fn load_rejects_a_different_grid_without_changing_the_controller() {
    let source = snapshot_of(&grid_spec(Algorithm::Ils, &ils_axes(), true));
    let wider = grid_spec(Algorithm::Ils, &[vec![0.1, 0.2, 0.3], vec![0.3, 0.5]], true);
    let mut target = controller(&wider);
    let before = target.snapshot(Algorithm::Ils);
    let message = target.load(&source).expect_err("grid mismatch");
    assert!(message.contains("states"), "{message}");
    assert_eq!(target.snapshot(Algorithm::Ils), before);
}

#[test]
fn load_rejects_a_different_action_graph() {
    let axes = vec![vec![0.1, 0.2, 0.3], vec![0.3, 0.5]];
    let unrestricted = grid_spec(Algorithm::Ils, &axes, true);
    let source = snapshot_of(&unrestricted);
    let adjacent = Spec {
        action_space: ActionSpace::Adjacent { axes: axes.clone() },
        ..grid_spec(Algorithm::Ils, &axes, true)
    };
    let mut target = controller(&adjacent);
    let message = target.load(&source).expect_err("action set mismatch");
    assert!(message.contains("action set"), "{message}");
}

#[test]
fn load_warm_starts_the_controller_and_recomputes_the_greedy_action() {
    let spec = grid_spec(Algorithm::Ils, &ils_axes(), true);
    let mut edited = snapshot_of(&spec);
    for state in &mut edited.states {
        for (_, q) in &mut state.actions {
            *q = -*q + 0.25;
        }
    }
    let mut target = controller(&spec);
    target.load(&edited).expect("compatible snapshot");
    assert_eq!(target.snapshot(Algorithm::Ils).states, edited.states);
    for index in 0..target.len() {
        let state = target.state(index);
        let best = state.q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(state.max_q, best);
        assert_eq!(state.q[state.max_action], best);
    }
}

#[test]
fn default_run_exports_no_snapshot() {
    let specs = [grid_spec(Algorithm::Ils, &ils_axes(), true)];
    let result = run_portfolio(&instance(), &specs, &config(Some(1), false, None)).unwrap();
    assert!(result.reports.iter().all(|report| report.qtable.is_none()));
}

#[test]
fn export_yields_one_snapshot_per_adaptive_search_with_distinct_provenance() {
    let specs = [
        grid_spec(Algorithm::Ils, &ils_axes(), true),
        grid_spec(Algorithm::Ils, &ils_axes(), true),
        grid_spec(Algorithm::Ils, &ils_axes(), false),
    ];
    let problem = instance();
    let result = run_portfolio(&problem, &specs, &config(Some(2), true, None)).unwrap();
    let first = result.reports[0].qtable.as_ref().expect("adaptive export");
    let second = result.reports[1].qtable.as_ref().expect("adaptive export");
    assert!(result.reports[2].qtable.is_none());
    assert_eq!(first.provenance.index, 0);
    assert_eq!(second.provenance.index, 1);
    assert_ne!(first.provenance.seed, second.provenance.seed);
    assert_eq!(first.provenance.dimension, problem.dimension());
    assert_eq!(first.states.len(), 4);
    assert_eq!(QTableSnapshot::decode(&first.encode()).unwrap(), *first);
}

#[test]
fn single_worker_export_is_reproducible_for_a_fixed_seed() {
    let specs = [grid_spec(Algorithm::Ils, &ils_axes(), true)];
    let problem = instance();
    let run = || {
        run_portfolio(&problem, &specs, &config(Some(1), true, None))
            .unwrap()
            .reports[0]
            .qtable
            .as_ref()
            .map(QTableSnapshot::encode)
    };
    assert_eq!(run(), run());
}

#[test]
fn imported_table_is_accepted_by_a_compatible_portfolio() {
    let specs = [grid_spec(Algorithm::Ils, &ils_axes(), true)];
    let problem = instance();
    let exported = run_portfolio(&problem, &specs, &config(Some(1), true, None))
        .unwrap()
        .reports[0]
        .qtable
        .clone()
        .expect("export");
    let imported = run_portfolio(
        &problem,
        &specs,
        &config(Some(1), true, Some(exported.clone())),
    )
    .expect("compatible import");
    assert_eq!(
        imported.reports[0].qtable.as_ref().map(|s| s.states.len()),
        Some(4)
    );
}

#[test]
fn invalid_import_and_export_configurations_are_rejected_before_any_search() {
    let problem = instance();
    let adaptive = [grid_spec(Algorithm::Ils, &ils_axes(), true)];
    let offline = [grid_spec(Algorithm::Ils, &ils_axes(), false)];
    let exported = snapshot_of(&adaptive[0]);

    let no_adaptive = run_portfolio(&problem, &offline, &config(Some(1), true, None));
    assert!(
        matches!(no_adaptive, Err(EngineError::Invalid(ref m)) if m.contains("export requires"))
    );

    let wrong_algorithm = [grid_spec(
        Algorithm::Vns,
        &[vec![1.0, 2.0], vec![0.0, 0.5]],
        true,
    )];
    let unused = run_portfolio(
        &problem,
        &wrong_algorithm,
        &config(Some(1), false, Some(exported.clone())),
    );
    assert!(matches!(unused, Err(EngineError::Invalid(ref m)) if m.contains("import requires")));

    let other_grid = [grid_spec(
        Algorithm::Ils,
        &[vec![0.1, 0.2, 0.3], vec![0.3, 0.5]],
        true,
    )];
    let mismatch = run_portfolio(
        &problem,
        &other_grid,
        &config(Some(1), false, Some(exported)),
    );
    assert!(matches!(mismatch, Err(EngineError::Invalid(_))));
}

struct FailingAfter {
    inner: Knapsack,
    limit: usize,
    calls: std::sync::atomic::AtomicUsize,
}

impl Problem for FailingAfter {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let call = self
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if call >= self.limit {
            f64::NAN
        } else {
            self.inner.evaluate(keys)
        }
    }
}

fn algorithm_grids() -> Vec<(Algorithm, Vec<f64>, Vec<Vec<f64>>)> {
    vec![
        (
            Algorithm::Sa,
            vec![100.0, 1e5, 0.98, 0.01, 0.05],
            vec![
                vec![50.0, 100.0],
                vec![1e5],
                vec![0.97, 0.99],
                vec![0.01],
                vec![0.05],
            ],
        ),
        (
            Algorithm::Ils,
            vec![0.1, 0.2],
            vec![vec![0.05, 0.1], vec![0.1, 0.2]],
        ),
        (
            Algorithm::Vns,
            vec![3.0, 0.05],
            vec![vec![2.0, 3.0], vec![0.05, 0.1]],
        ),
        (
            Algorithm::Lns,
            vec![0.1, 0.3, 1000.0, 0.95],
            vec![
                vec![0.05, 0.1],
                vec![0.15, 0.2],
                vec![1000.0],
                vec![0.95, 0.96],
            ],
        ),
        (
            Algorithm::Brkga,
            vec![30.0, 0.15, 0.10, 0.7],
            vec![
                vec![20.0, 30.0],
                vec![0.1, 0.2],
                vec![0.05, 0.1],
                vec![0.6, 0.7],
            ],
        ),
        (
            Algorithm::BrkgaCs,
            vec![30.0, 0.2, 0.05, 0.7, 0.6],
            vec![
                vec![20.0, 30.0],
                vec![0.1, 0.2],
                vec![0.05, 0.1],
                vec![0.6, 0.7],
            ],
        ),
        (
            Algorithm::Pso,
            vec![15.0, 2.0, 2.0, 0.7],
            vec![
                vec![10.0, 15.0],
                vec![1.5, 2.0],
                vec![1.5, 2.0],
                vec![0.4, 0.7],
            ],
        ),
        (
            Algorithm::Ga,
            vec![20.0, 0.8, 0.02],
            vec![vec![10.0, 20.0], vec![0.6, 0.8], vec![0.01, 0.02]],
        ),
        (
            Algorithm::Grasp,
            vec![0.125, 0.01],
            vec![vec![0.1, 0.5], vec![0.125, 0.0625], vec![0.01, 0.005]],
        ),
    ]
}

#[test]
fn every_adaptive_algorithm_exports_a_table_and_reimports_it() {
    let problem = instance();
    for (algorithm, offline, axes) in algorithm_grids() {
        let spec = Spec {
            algorithm,
            offline,
            states: QLearning::grid_states(&axes, |_| true),
            adaptive: true,
            action_space: ActionSpace::Unrestricted,
        };
        let first = run_portfolio(
            &problem,
            std::slice::from_ref(&spec),
            &config(Some(1), true, None),
        )
        .unwrap_or_else(|error| panic!("{}: {error}", algorithm.name()));
        let table = first.reports[0]
            .qtable
            .clone()
            .unwrap_or_else(|| panic!("{} exported no table", algorithm.name()));
        assert_eq!(table.algorithm, algorithm);
        assert_eq!(table.states.len(), spec.states.len());
        assert_eq!(QTableSnapshot::decode(&table.encode()).unwrap(), table);
        let second = run_portfolio(
            &problem,
            std::slice::from_ref(&spec),
            &config(Some(1), true, Some(table.clone())),
        )
        .unwrap_or_else(|error| panic!("{} import: {error}", algorithm.name()));
        let reimported = second.reports[0]
            .qtable
            .as_ref()
            .unwrap_or_else(|| panic!("{} re-export missing", algorithm.name()));
        assert_eq!(reimported.states.len(), table.states.len());
        for (before, after) in table.states.iter().zip(&reimported.states) {
            assert_eq!(before.parameters, after.parameters);
            let destinations = |state: &rko_core::qlearning::SnapshotState| -> Vec<usize> {
                state
                    .actions
                    .iter()
                    .map(|(destination, _)| *destination)
                    .collect()
            };
            assert_eq!(destinations(before), destinations(after));
        }
    }
}

#[test]
fn exact_evaluation_budget_holds_with_import_and_export() {
    let problem = instance();
    let adaptive = [
        grid_spec(Algorithm::Ils, &ils_axes(), true),
        grid_spec(Algorithm::Ils, &ils_axes(), true),
    ];
    let exported = run_portfolio(&problem, &adaptive, &config(Some(1), true, None))
        .unwrap()
        .reports[0]
        .qtable
        .clone()
        .map(Arc::new);
    let mut settings = config(Some(2), true, None);
    settings.qtable_import = exported;
    settings.nelder_mead_budget = Some(7);
    let result = run_portfolio(&problem, &adaptive, &settings).unwrap();
    for report in &result.reports {
        assert_eq!(report.evaluations, 200);
        assert_eq!(report.stop, Stop::MaxEvaluations);
        assert!(report.qtable.is_some());
    }
}

#[test]
fn objective_failure_cancels_peers_with_import_and_export_enabled() {
    let problem = FailingAfter {
        inner: instance(),
        limit: 30,
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let imported = snapshot_of(&grid_spec(Algorithm::Ils, &ils_axes(), true));
    let specs = [
        grid_spec(Algorithm::Ils, &ils_axes(), true),
        grid_spec(Algorithm::Ils, &ils_axes(), true),
    ];
    let mut settings = config(Some(2), true, Some(imported));
    settings.time_limit = 30.0;
    settings.max_evaluations = None;
    let outcome = run_portfolio(&problem, &specs, &settings);
    assert!(
        matches!(outcome, Err(EngineError::InvalidCost { .. })),
        "{outcome:?}"
    );
}

#[test]
fn deadline_stop_still_exports_the_table_with_import() {
    let problem = instance();
    let specs = [grid_spec(Algorithm::Ils, &ils_axes(), true)];
    let imported = snapshot_of(&specs[0]);
    let mut settings = config(Some(1), true, Some(imported));
    settings.time_limit = 0.2;
    settings.max_evaluations = None;
    let result = run_portfolio(&problem, &specs, &settings).unwrap();
    let report = &result.reports[0];
    assert_eq!(report.stop, Stop::TimeLimit);
    assert!(report.evaluations > 0);
    assert!(report.qtable.is_some());
}
