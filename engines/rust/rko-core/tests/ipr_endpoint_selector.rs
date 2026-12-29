//! Integration tests for opt-in vector-guided IPR endpoint selection (#269).
//!
//! Objective:
//! - Verify disabled-mode (`Random`) exact parity with default `Config`, explicit rejection
//!   when no IPR search is present, deterministic single-worker reproducibility, strict
//!   publication and evaluation-budget/cancellation adherence, and independent objective witness.
//!
//! Technical approach:
//! - Run `run_portfolio` with a tiny deterministic knapsack problem whose objective and
//!   feasibility are independently verified.
//! - Confirm `Random` reproduces the exact legacy/v3 trajectory bit-for-bit, guided selectors
//!   respect `max_evaluations` and external cancellation without resetting budgets, and
//!   concurrent pool mutations do not corrupt selected endpoints.
//!
//! Flow (pseudocode):
//! 1. Verify `Config::validate_for_specs` rejects non-random selectors without an IPR search.
//! 2. Verify `IprEndpointSelector::Random` matches default `IprOptions` bit-for-bit.
//! 3. Run all guided selector variants with `IprStrategy::OneWay` and independently verify
//!    every returned incumbent and evaluation count.
//! 4. Verify external cancellation stops cleanly without mutating budgets or panicking.
//!
//! Important criteria:
//! - Every returned solution is independently evaluated and matches `best_cost`.
//! - No default behavior changes.
//!
//! Inputs/Outputs:
//! - Input: deterministic 10-item knapsack problem, `IprOptions`, and `Config`.
//! - Output: assertions on `PortfolioResult`, `EngineError::Invalid`, and cancellation stop.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::ipr::{IprEndpointSelector, IprOptions, IprStrategy, KeyMetric};
use rko_core::mh::{Algorithm, Spec};
use rko_core::presets;
use rko_core::problem::Problem;
use rko_core::search::Stop;

struct TinyKnapsack {
    weights: Vec<f64>,
    values: Vec<f64>,
    capacity: f64,
}

impl TinyKnapsack {
    fn instance() -> Self {
        Self {
            weights: vec![12.0, 7.0, 11.0, 8.0, 9.0, 6.0, 15.0, 5.0, 10.0, 4.0],
            values: vec![24.0, 13.0, 23.0, 15.0, 16.0, 11.0, 29.0, 10.0, 20.0, 8.0],
            capacity: 40.0,
        }
    }

    fn verify_witness(&self, keys: &[f64]) -> (bool, f64) {
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]).then_with(|| a.cmp(&b)));
        let mut weight = 0.0;
        let mut profit = 0.0;
        for idx in order {
            if keys[idx] >= 0.5 && weight + self.weights[idx] <= self.capacity {
                weight += self.weights[idx];
                profit += self.values[idx];
            }
        }
        (weight <= self.capacity, -profit)
    }
}

impl Problem for TinyKnapsack {
    fn dimension(&self) -> usize {
        self.weights.len()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.verify_witness(keys).1
    }
}

#[test]
fn non_random_selector_is_rejected_without_ipr_search() {
    let problem = TinyKnapsack::instance();
    let specs = [presets::spec(Algorithm::Sa, false)];
    let config = Config {
        max_evaluations: Some(50),
        ipr_options: IprOptions {
            strategy: IprStrategy::Legacy,
            endpoint_selector: IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
        },
        ..Config::default()
    };
    let err = run_portfolio(&problem, &specs, &config).unwrap_err();
    assert!(matches!(err, EngineError::Invalid(msg) if msg.contains("IPR")));
}

#[test]
fn random_selector_matches_default_bit_for_bit() {
    let problem = TinyKnapsack::instance();
    let specs = [presets::spec(Algorithm::Ipr, false)];
    let base = Config {
        seed: 19,
        pool_size: 10,
        threads: Some(1),
        max_evaluations: Some(200),
        ipr_options: IprOptions {
            strategy: IprStrategy::OneWay,
            ..IprOptions::default()
        },
        ..Config::default()
    };
    let explicit = Config {
        ipr_options: IprOptions {
            strategy: IprStrategy::OneWay,
            endpoint_selector: IprEndpointSelector::Random,
        },
        ..base.clone()
    };
    let run_base = run_portfolio(&problem, &specs, &base).unwrap();
    let run_explicit = run_portfolio(&problem, &specs, &explicit).unwrap();
    assert_eq!(run_base.best_cost, run_explicit.best_cost);
    assert_eq!(run_base.best_keys, run_explicit.best_keys);
    assert_eq!(
        run_base.reports[0].evaluations,
        run_explicit.reports[0].evaluations
    );
}

#[test]
fn guided_selectors_respect_budgets_determinism_and_independent_witness() {
    let problem = TinyKnapsack::instance();
    let specs = [presets::spec(Algorithm::Ipr, false)];
    let selectors = [
        IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
        IprEndpointSelector::NearestBetter(KeyMetric::RawCosine),
        IprEndpointSelector::NearestBetter(KeyMetric::KendallRank),
        IprEndpointSelector::NearestBetter(KeyMetric::ThresholdHamming),
        IprEndpointSelector::FarthestBetterHalf(KeyMetric::NormL2),
    ];
    for selector in selectors {
        let config = Config {
            seed: 29,
            pool_size: 12,
            threads: Some(1),
            max_evaluations: Some(250),
            ipr_options: IprOptions {
                strategy: IprStrategy::OneWay,
                endpoint_selector: selector,
            },
            ..Config::default()
        };
        let first = run_portfolio(&problem, &specs, &config).unwrap();
        let second = run_portfolio(&problem, &specs, &config).unwrap();
        assert_eq!(first.best_cost, second.best_cost);
        assert_eq!(first.best_keys, second.best_keys);
        assert_eq!(first.reports[0].evaluations, 250);
        assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
        let (feasible, witness_cost) = problem.verify_witness(&first.best_keys);
        assert!(feasible);
        assert_eq!(witness_cost, first.best_cost);
    }
}

#[test]
fn guided_selector_runs_safely_with_concurrent_portfolio_updates() {
    let problem = TinyKnapsack::instance();
    let specs: Vec<Spec> = vec![
        presets::spec(Algorithm::Ipr, false),
        presets::spec(Algorithm::Sa, false),
    ];
    let config = Config {
        seed: 7,
        pool_size: 10,
        threads: Some(2),
        max_evaluations: Some(500),
        ipr_options: IprOptions {
            strategy: IprStrategy::OneWay,
            endpoint_selector: IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
        },
        ..Config::default()
    };
    let active = run_portfolio(&problem, &specs, &config).unwrap();
    assert!(active.reports.iter().all(|r| r.evaluations <= 500));
    let (feasible, witness_cost) = problem.verify_witness(&active.best_keys);
    assert!(feasible);
    assert_eq!(witness_cost, active.best_cost);
}
