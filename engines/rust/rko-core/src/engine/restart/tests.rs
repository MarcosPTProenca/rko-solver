//! Unit tests of the restart-cycle schedule, seeds and merge rules.

use super::*;
use crate::search::{HistoryPoint, Stop};

fn point(elapsed: f64, evaluations: u64, cost: f64) -> HistoryPoint {
    HistoryPoint {
        elapsed,
        evaluations,
        cost,
    }
}

fn report(
    index: usize,
    evaluations: u64,
    elapsed: f64,
    cost: f64,
    history: Vec<HistoryPoint>,
) -> SearchReport {
    SearchReport {
        index,
        algorithm: "ILS",
        seed: 7 + index as u64,
        evaluations,
        delta_evaluations: 0,
        elapsed,
        budget: elapsed,
        stop: Stop::TimeLimit,
        best_cost: cost,
        best_keys: vec![cost],
        history,
        history_observations: 0,
        annealing: None,
        qtable: None,
    }
}

fn init(evaluations: u64, elapsed: f64, pool_len: usize) -> Initialization {
    Initialization {
        seed: 3,
        evaluations,
        elapsed,
        pool_len,
        collisions: 1,
        collision_evaluations: 2,
    }
}

#[test]
fn cycle_count_matches_the_reciprocal_of_the_fraction() {
    assert_eq!(cycle_count(1.0), 1);
    assert_eq!(cycle_count(0.5), 2);
    assert_eq!(cycle_count(0.25), 4);
    assert_eq!(cycle_count(1.0 / 3.0), 3);
    assert_eq!(cycle_count(0.3), 4);
    assert_eq!(cycle_count(0.001), 1000);
}

#[test]
fn a_full_fraction_is_one_cycle_equal_to_the_time_limit() {
    assert_eq!(cycle_ends(2.5, 1.0), vec![2.5]);
}

#[test]
fn half_fraction_splits_the_limit_in_two_equal_cycles() {
    assert_eq!(cycle_ends(4.0, 0.5), vec![2.0, 4.0]);
}

#[test]
fn a_partial_final_cycle_is_cut_at_the_time_limit() {
    let ends = cycle_ends(1.0, 0.3);
    assert_eq!(ends.len(), 4);
    assert!((ends[0] - 0.3).abs() < 1e-12);
    assert!((ends[1] - 0.6).abs() < 1e-12);
    assert!((ends[2] - 0.9).abs() < 1e-12);
    assert_eq!(ends[3], 1.0);
}

#[test]
fn cycle_ends_increase_and_finish_at_the_limit_for_tiny_budgets() {
    for (limit, fraction) in [(0.001, 0.37), (1e-6, 0.5), (30.0, 0.07)] {
        let ends = cycle_ends(limit, fraction);
        assert_eq!(*ends.last().expect("at least one cycle"), limit);
        assert!(ends.windows(2).all(|pair| pair[0] < pair[1]), "{ends:?}");
    }
}

#[test]
fn cycle_zero_keeps_the_configured_seed_and_later_cycles_differ() {
    assert_eq!(cycle_seed(42, 0), 42);
    let second = cycle_seed(42, 1);
    let third = cycle_seed(42, 2);
    assert_ne!(second, 42);
    assert_ne!(second, third);
    assert_eq!(second, cycle_seed(42, 1));
}

#[test]
fn cycle_config_sets_seed_and_window_and_keeps_other_settings() {
    let config = Config {
        seed: 9,
        pool_size: 13,
        time_limit: 5.0,
        ..Config::default()
    };
    let first = cycle_config(&config, 0, 5.0);
    assert_eq!(first.seed, 9);
    assert_eq!(first.time_limit, 5.0);
    let later = cycle_config(&config, 2, 1.5);
    assert_eq!(later.seed, cycle_seed(9, 2));
    assert_eq!(later.time_limit, 1.5);
    assert_eq!(later.pool_size, 13);
}

#[test]
fn exhaustion_needs_a_limit_and_every_search_at_it() {
    let mut ledger = RestartLedger::new();
    assert!(!ledger.exhausted(Some(0)));
    ledger.absorb(
        vec![
            report(0, 10, 0.1, -1.0, Vec::new()),
            report(1, 4, 0.1, -2.0, Vec::new()),
        ],
        (-2.0, vec![0.0]),
        None,
        0,
    );
    assert!(!ledger.exhausted(None));
    assert!(!ledger.exhausted(Some(10)));
    assert_eq!(ledger.evaluations(1), 4);
    ledger.absorb(
        vec![
            report(0, 0, 0.1, -1.0, Vec::new()),
            report(1, 6, 0.1, -2.0, Vec::new()),
        ],
        (-2.0, vec![0.0]),
        None,
        0,
    );
    assert!(ledger.exhausted(Some(10)));
}

/// Builds a ledger that has absorbed one cycle with a fixed report, history and incumbent.
///
/// # Arguments
///
/// * `initialization` - Optional initialization report of that cycle.
///
/// # Returns
///
/// A `RestartLedger` holding the absorbed cycle, with a per-search limit of 16 history points.
fn first_cycle(initialization: Option<Initialization>) -> RestartLedger {
    let mut ledger = RestartLedger::new();
    ledger.absorb(
        vec![report(
            0,
            10,
            0.5,
            -5.0,
            vec![point(0.1, 3, -3.0), point(0.4, 9, -5.0)],
        )],
        (-5.0, vec![0.1]),
        initialization,
        16,
    );
    ledger
}

#[test]
fn merge_sums_counters_keeps_the_lower_incumbent_and_offsets_history() {
    let mut ledger = first_cycle(Some(init(4, 0.2, 8)));
    ledger.absorb(
        vec![report(
            0,
            7,
            0.5,
            -6.0,
            vec![point(0.2, 2, -6.0), point(0.3, 5, -4.5)],
        )],
        (-6.0, vec![0.9]),
        Some(init(5, 0.1, 9)),
        16,
    );
    let result = ledger.into_result(1.0, 1, None, None);
    let merged = &result.reports[0];
    assert_eq!(merged.evaluations, 17);
    assert!((merged.elapsed - 1.0).abs() < 1e-12);
    assert_eq!(merged.stop, Stop::TimeLimit);
    assert_eq!(merged.best_cost, -6.0);
    assert_eq!(merged.best_keys, vec![-6.0]);
    assert_eq!(merged.seed, 7);
    assert_eq!(result.best_cost, -6.0);
    assert_eq!(result.best_keys, vec![0.9]);
    assert_eq!(result.cycles, 2);
    let costs: Vec<f64> = merged.history.iter().map(|sample| sample.cost).collect();
    assert_eq!(costs, vec![-3.0, -5.0, -6.0]);
    let evaluations: Vec<u64> = merged
        .history
        .iter()
        .map(|sample| sample.evaluations)
        .collect();
    assert_eq!(evaluations, vec![3, 9, 12]);
    let elapsed: Vec<f64> = merged.history.iter().map(|sample| sample.elapsed).collect();
    assert!((elapsed[2] - 0.7).abs() < 1e-12);
    let initialization = result.initialization.expect("prefill ran in both cycles");
    assert_eq!(initialization.evaluations, 9);
    assert_eq!(initialization.pool_len, 9);
    assert_eq!(initialization.collisions, 2);
    assert_eq!(initialization.collision_evaluations, 4);
    assert!((initialization.elapsed - 0.3).abs() < 1e-12);
}

#[test]
fn merged_history_is_thinned_to_the_limit_keeping_both_ends() {
    let mut ledger = first_cycle(None);
    ledger.absorb(
        vec![report(0, 7, 0.5, -6.0, vec![point(0.2, 2, -6.0)])],
        (-6.0, vec![0.9]),
        None,
        2,
    );
    let result = ledger.into_result(1.0, 1, None, None);
    let costs: Vec<f64> = result.reports[0]
        .history
        .iter()
        .map(|sample| sample.cost)
        .collect();
    assert_eq!(costs, vec![-3.0, -6.0]);
}

#[test]
fn a_later_cycle_that_does_not_improve_keeps_the_earlier_incumbent() {
    let mut ledger = RestartLedger::new();
    ledger.absorb(
        vec![report(0, 5, 0.2, -4.0, vec![point(0.1, 2, -4.0)])],
        (-4.0, vec![0.4]),
        None,
        8,
    );
    ledger.absorb(
        vec![report(0, 5, 0.2, -1.0, vec![point(0.1, 2, -1.0)])],
        (-1.0, vec![0.7]),
        None,
        8,
    );
    let result = ledger.into_result(0.4, 1, None, None);
    assert_eq!(result.best_cost, -4.0);
    assert_eq!(result.best_keys, vec![0.4]);
    assert_eq!(result.reports[0].history.len(), 1);
    assert_eq!(result.reports[0].history[0].cost, -4.0);
}
