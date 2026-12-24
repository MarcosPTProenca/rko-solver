//! Integration tests for opt-in RKO 3.0 BRKGA parent selection and adaptive population growth.
//!
//! Objective:
//! - Verify that `BrkgaParentSelection::Mixed` and `BrkgaPopulationGrowth::Offspring` work
//!   independently and together in `run_portfolio`, respect exact evaluation budgets, and are
//!   deterministic under a fixed seed with one worker.
//! - Verify that legacy defaults (`NonElite` + `Random`) are unchanged and that unsupported
//!   portfolios are rejected before any search starts.
//!
//! Technical approach:
//! - Run `run_portfolio` on a fixed Knapsack instance with offline and adaptive BRKGA specs
//!   across all four combinations of `(parent_selection, population_growth)`.
//! - Check `Config::validate_portfolio` against non-BRKGA and offline-BRKGA portfolios.
//!
//! Flow (pseudocode):
//! 1. Verify default and explicit legacy options produce identical results.
//! 2. Run `Mixed` alone, `Offspring` alone, and both together; check determinism and budgets.
//! 3. Verify `Offspring` growth stops cleanly under tight evaluation limits.
//! 4. Verify validation rejects `Mixed` without BRKGA and `Offspring` without adaptive BRKGA.
//!
//! Important criteria:
//! - Tests verify contracts, determinism and budget invariants; no quality claim is made.
//!
//! Inputs/Outputs:
//! - Input: fixed Knapsack instance, BRKGA/ILS/BRKGA_CS specs and `BrkgaOptions`.
//! - Output: assertions over costs, keys, evaluation counts and `EngineError::Invalid`.

use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::mh::brkga::{BrkgaOptions, BrkgaParentSelection, BrkgaPopulationGrowth};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|i| 10 + (i * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|i| 5 + (i * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 450)
}

fn brkga_spec(adaptive: bool) -> Spec {
    let axes = vec![
        vec![10.0, 24.0, 40.0],
        vec![0.15, 0.25],
        vec![0.10, 0.15],
        vec![0.65, 0.75],
    ];
    Spec {
        algorithm: Algorithm::Brkga,
        offline: vec![20.0, 0.20, 0.10, 0.70],
        states: QLearning::grid_states(&axes, |_| true),
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

fn config_with(options: BrkgaOptions, max_evaluations: u64, seed: u64) -> Config {
    Config {
        time_limit: 30.0,
        seed,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(max_evaluations),
        brkga_options: options,
        de_options: rko_core::mh::de::DeOptions::default(),
        ipr_options: rko_core::mh::ipr::IprOptions::default(),
        nm_exchange: rko_core::nm_exchange::NmExchangeOptions::default(),
        sa_cycle: rko_core::mh::sa_cycle::SaCycleOptions::default(),
        ..Config::default()
    }
}

#[test]
fn explicit_legacy_options_match_default_config_for_offline_and_adaptive_brkga() {
    let problem = knapsack();
    for adaptive in [false, true] {
        let spec = [brkga_spec(adaptive)];
        let default_run = run_portfolio(
            &problem,
            &spec,
            &config_with(BrkgaOptions::default(), 300, 11),
        )
        .unwrap();
        let explicit_run = run_portfolio(
            &problem,
            &spec,
            &config_with(
                BrkgaOptions {
                    parent_selection: BrkgaParentSelection::NonElite,
                    population_growth: BrkgaPopulationGrowth::Random,
                },
                300,
                11,
            ),
        )
        .unwrap();
        assert_eq!(default_run.best_cost, explicit_run.best_cost);
        assert_eq!(default_run.best_keys, explicit_run.best_keys);
        assert_eq!(
            default_run.reports[0].evaluations,
            explicit_run.reports[0].evaluations
        );
    }
}

#[test]
fn mixed_parent_selection_is_deterministic_budgeted_and_distinct_from_legacy() {
    let problem = knapsack();
    let spec = [brkga_spec(false)];
    let legacy = run_portfolio(
        &problem,
        &spec,
        &config_with(BrkgaOptions::default(), 400, 19),
    )
    .unwrap();
    let mixed_opts = BrkgaOptions {
        parent_selection: BrkgaParentSelection::Mixed,
        population_growth: BrkgaPopulationGrowth::Random,
    };
    let first = run_portfolio(&problem, &spec, &config_with(mixed_opts, 400, 19)).unwrap();
    let second = run_portfolio(&problem, &spec, &config_with(mixed_opts, 400, 19)).unwrap();
    assert_eq!(first.reports[0].evaluations, 400);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    assert!(first.best_keys.iter().all(|k| (0.0..1.0).contains(k)));
    assert_ne!(legacy.best_keys, first.best_keys);
}

#[test]
fn offspring_growth_works_independently_and_combined_with_mixed_parents() {
    let problem = knapsack();
    let spec = [brkga_spec(true)];
    let random_growth = run_portfolio(
        &problem,
        &spec,
        &config_with(BrkgaOptions::default(), 500, 23),
    )
    .unwrap();

    for parent_selection in [BrkgaParentSelection::NonElite, BrkgaParentSelection::Mixed] {
        let opts = BrkgaOptions {
            parent_selection,
            population_growth: BrkgaPopulationGrowth::Offspring,
        };
        let first = run_portfolio(&problem, &spec, &config_with(opts, 500, 23)).unwrap();
        let second = run_portfolio(&problem, &spec, &config_with(opts, 500, 23)).unwrap();
        assert_eq!(first.reports[0].evaluations, 500);
        assert_eq!(first.best_cost, second.best_cost);
        assert_eq!(first.best_keys, second.best_keys);
        assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
        assert!(first.best_keys.iter().all(|k| (0.0..1.0).contains(k)));
        assert_ne!(random_growth.best_keys, first.best_keys);
    }
}

#[test]
fn offspring_growth_stops_cleanly_at_small_evaluation_budgets() {
    let problem = knapsack();
    let spec = [brkga_spec(true)];
    let opts = BrkgaOptions {
        parent_selection: BrkgaParentSelection::Mixed,
        population_growth: BrkgaPopulationGrowth::Offspring,
    };
    for budget in [15_u64, 25, 45, 70] {
        let result = run_portfolio(&problem, &spec, &config_with(opts, budget, 5)).unwrap();
        assert_eq!(result.reports[0].evaluations, budget);
        assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
        assert!(result.best_keys.iter().all(|k| (0.0..1.0).contains(k)));
    }
}

#[test]
fn validation_rejects_unsupported_portfolios_before_search() {
    let problem = knapsack();
    let ils = [Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.1, 0.2],
        states: vec![vec![0.1, 0.2]],
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    }];
    let brkga_cs = [Spec {
        algorithm: Algorithm::BrkgaCs,
        offline: vec![20.0, 0.2, 0.1, 0.7, 0.6],
        states: vec![vec![20.0, 0.2, 0.1, 0.7]],
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    }];
    let mixed = config_with(
        BrkgaOptions {
            parent_selection: BrkgaParentSelection::Mixed,
            population_growth: BrkgaPopulationGrowth::Random,
        },
        50,
        1,
    );
    assert!(matches!(
        run_portfolio(&problem, &ils, &mixed),
        Err(EngineError::Invalid(msg)) if msg.contains("BRKGA")
    ));
    assert!(matches!(
        run_portfolio(&problem, &brkga_cs, &mixed),
        Err(EngineError::Invalid(msg)) if msg.contains("BRKGA")
    ));

    let offspring = config_with(
        BrkgaOptions {
            parent_selection: BrkgaParentSelection::NonElite,
            population_growth: BrkgaPopulationGrowth::Offspring,
        },
        50,
        1,
    );
    assert!(matches!(
        run_portfolio(&problem, &ils, &offspring),
        Err(EngineError::Invalid(msg)) if msg.contains("adaptive BRKGA")
    ));
    assert!(matches!(
        run_portfolio(&problem, &[brkga_spec(false)], &offspring),
        Err(EngineError::Invalid(msg)) if msg.contains("adaptive BRKGA")
    ));
}
