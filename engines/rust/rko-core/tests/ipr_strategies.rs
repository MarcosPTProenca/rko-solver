//! Integration tests for the opt-in RKO 3.0 IPR path-relinking strategies.
//!
//! Objective:
//! - Verify that every `IprStrategy` runs through `run_portfolio`, respects the exact global
//!   evaluation budget, decodes its incumbent consistently, and is reproducible for a fixed seed
//!   with one worker.
//! - Verify that the default and explicit `Legacy` strategies are identical, and that non-legacy
//!   strategies are rejected before any search starts when no IPR search is in the portfolio.
//!
//! Technical approach:
//! - Run `run_portfolio` on a fixed Knapsack instance with one IPR spec per strategy.
//! - Compare seeded reruns and check the incumbent with an independent `Problem::evaluate`.
//!
//! Flow (pseudocode):
//! 1. Verify default and explicit legacy options produce identical results.
//! 2. For each strategy, run twice with one seed and check budget, determinism and decoding.
//! 3. Verify validation rejects non-legacy strategies without an IPR search.
//! 4. Verify a time-limited run returns promptly for the online strategy.
//!
//! Important criteria:
//! - Tests verify contracts, determinism and budget invariants; no quality claim is made.
//!
//! Inputs/Outputs:
//! - Input: fixed Knapsack instance, an IPR spec and `IprOptions`.
//! - Output: assertions over costs, keys, evaluation counts and `EngineError::Invalid`.

use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::mh::ipr::{IprOptions, IprStrategy};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use std::time::Instant;

const STRATEGIES: [IprStrategy; 7] = [
    IprStrategy::OneWay,
    IprStrategy::BackAndForth,
    IprStrategy::Mixed,
    IprStrategy::Grapr,
    IprStrategy::Truncated,
    IprStrategy::External,
    IprStrategy::Online,
];

/// Builds the fixed Knapsack instance shared by every test.
///
/// # Returns
///
/// A 40-item Knapsack with deterministic profits and weights.
fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|i| 10 + (i * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|i| 5 + (i * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 450)
}

/// Builds the IPR spec, which has no tunable parameters.
///
/// # Returns
///
/// A non-adaptive IPR specification.
fn ipr_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Ipr,
        offline: Vec::new(),
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

/// Builds a single-worker configuration with the given IPR strategy and budget.
///
/// # Arguments
///
/// * `strategy` - Path relinking policy under test.
/// * `max_evaluations` - Global evaluation budget.
/// * `seed` - Random seed of the run.
///
/// # Returns
///
/// The portfolio configuration.
fn config_with(strategy: IprStrategy, max_evaluations: u64, seed: u64) -> Config {
    Config {
        time_limit: 30.0,
        seed,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(max_evaluations),
        ipr_options: IprOptions {
            strategy,
            ..IprOptions::default()
        },
        ..Config::default()
    }
}

#[test]
fn explicit_legacy_strategy_matches_the_default_configuration() {
    let problem = knapsack();
    let spec = [ipr_spec()];
    let default_run = run_portfolio(
        &problem,
        &spec,
        &Config {
            time_limit: 30.0,
            seed: 5,
            pool_size: 8,
            threads: Some(1),
            max_evaluations: Some(300),
            ..Config::default()
        },
    )
    .unwrap();
    let explicit_run =
        run_portfolio(&problem, &spec, &config_with(IprStrategy::Legacy, 300, 5)).unwrap();
    assert_eq!(default_run.best_cost, explicit_run.best_cost);
    assert_eq!(default_run.best_keys, explicit_run.best_keys);
    assert_eq!(
        default_run.reports[0].evaluations,
        explicit_run.reports[0].evaluations
    );
}

#[test]
fn every_strategy_is_seeded_budgeted_and_decodes_its_incumbent() {
    let problem = knapsack();
    let spec = [ipr_spec()];
    for strategy in STRATEGIES {
        let first = run_portfolio(&problem, &spec, &config_with(strategy, 400, 13)).unwrap();
        let second = run_portfolio(&problem, &spec, &config_with(strategy, 400, 13)).unwrap();
        assert_eq!(first.reports[0].evaluations, 400, "{strategy:?}");
        assert_eq!(first.best_cost, second.best_cost, "{strategy:?}");
        assert_eq!(first.best_keys, second.best_keys, "{strategy:?}");
        assert_eq!(
            problem.evaluate(&first.best_keys),
            first.best_cost,
            "{strategy:?}"
        );
    }
}

#[test]
fn non_legacy_strategies_are_rejected_without_an_ipr_search() {
    let problem = knapsack();
    let brkga_only = [Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.25],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }];
    for strategy in STRATEGIES {
        let result = run_portfolio(&problem, &brkga_only, &config_with(strategy, 50, 1));
        assert!(
            matches!(
                result,
                Err(EngineError::Invalid(ref msg)) if msg.contains("IPR path strategy")
            ),
            "{strategy:?}: {result:?}"
        );
    }
    let legacy = run_portfolio(
        &problem,
        &brkga_only,
        &config_with(IprStrategy::Legacy, 50, 1),
    );
    assert!(legacy.is_ok());
}

#[test]
fn online_strategy_returns_promptly_under_a_time_limit() {
    let problem = knapsack();
    let spec = [ipr_spec()];
    let config = Config {
        time_limit: 0.3,
        seed: 21,
        pool_size: 8,
        threads: Some(1),
        ipr_options: IprOptions {
            strategy: IprStrategy::Online,
            ..IprOptions::default()
        },
        ..Config::default()
    };
    let started = Instant::now();
    let run = run_portfolio(&problem, &spec, &config).unwrap();
    assert!(started.elapsed().as_secs_f64() < 10.0);
    assert_eq!(problem.evaluate(&run.best_keys), run.best_cost);
}
