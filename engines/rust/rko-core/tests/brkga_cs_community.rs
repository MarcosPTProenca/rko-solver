//! System tests for the opt-in RKO 3.0 BRKGA-CS community rule through the public portfolio API.
//!
//! Objective:
//! - Verify that `CommunityRule::V3` runs end to end through `run_portfolio`, reports the
//!   reproduced objective of its incumbent, honors the exact evaluation budget, reproduces under
//!   a fixed seed with one worker, and is rejected when no BRKGA-CS search is requested.
//!
//! Technical approach:
//! - Run `run_portfolio` on a Knapsack instance with offline `[p, pe, pm, rhoe, sigma]` values.
//! - Compare the incumbent history by evaluation count and cost; wall-clock stamps are excluded.
//! - Compare reported costs with `Problem::evaluate` on the returned keys (independent witness).
//!
//! Flow (pseudocode):
//! 1. Run the v3 rule under an evaluation limit and check the exact count and stop reason.
//! 2. Repeat the same seeded run and compare incumbents bit for bit.
//! 3. Request the v3 rule without BRKGA-CS and expect a validation error.
//!
//! Important criteria:
//! - Correctness and invariants only; no speed or quality claim is made here.
//!
//! Inputs/Outputs:
//! - Input: a Knapsack problem, a BRKGA-CS `Spec` and a `Config`.
//! - Output: assertions on budgets, witnesses, reproducibility and rejection messages.

use rko_core::engine::{Config, run_portfolio};
use rko_core::mh::brkga_cs_community::CommunityRule;
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::search::Stop;

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|index| 12 + (index * 29) % 83).collect();
    let weights: Vec<i64> = (0..40).map(|index| 4 + (index * 41) % 43).collect();
    Knapsack::new(&profits, &weights, 480)
}

fn brkga_cs_spec() -> Spec {
    Spec {
        algorithm: Algorithm::BrkgaCs,
        offline: vec![30.0, 0.2, 0.1, 0.7, 0.6],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn config(rule: CommunityRule, max_evaluations: u64) -> Config {
    Config {
        time_limit: 60.0,
        seed: 21,
        pool_size: 8,
        threads: Some(1),
        history_limit: 32,
        max_evaluations: Some(max_evaluations),
        brkga_cs_community: rule,
        ..Config::default()
    }
}

/// The v3 rule stops at the exact evaluation limit and reports an incumbent whose cost is
/// reproduced by the objective.
#[test]
fn v3_rule_honors_exact_budget_and_witnesses_incumbent() {
    let problem = knapsack();
    let result = run_portfolio(
        &problem,
        &[brkga_cs_spec()],
        &config(CommunityRule::V3, 1500),
    )
    .expect("v3 BRKGA-CS should run");
    let report = &result.reports[0];
    assert_eq!(report.evaluations, 1500);
    assert_eq!(report.stop, Stop::MaxEvaluations);
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
    assert_eq!(report.best_cost, result.best_cost);
}

/// A seeded single-worker v3 run reproduces its incumbent and history exactly.
#[test]
fn v3_rule_is_reproducible_with_a_fixed_seed() {
    let problem = knapsack();
    let first = run_portfolio(
        &problem,
        &[brkga_cs_spec()],
        &config(CommunityRule::V3, 1200),
    )
    .expect("first run");
    let second = run_portfolio(
        &problem,
        &[brkga_cs_spec()],
        &config(CommunityRule::V3, 1200),
    )
    .expect("second run");
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    let trace = |result: &rko_core::engine::PortfolioResult| -> Vec<(u64, f64)> {
        result.reports[0]
            .history
            .iter()
            .map(|point| (point.evaluations, point.cost))
            .collect()
    };
    assert_eq!(trace(&first), trace(&second));
}

/// The default rule and an explicit legacy rule produce the same seeded run.
#[test]
fn legacy_rule_matches_default_configuration() {
    let problem = knapsack();
    let explicit = run_portfolio(
        &problem,
        &[brkga_cs_spec()],
        &config(CommunityRule::Legacy, 1000),
    )
    .expect("explicit legacy run");
    let default = run_portfolio(
        &problem,
        &[brkga_cs_spec()],
        &Config {
            time_limit: 60.0,
            seed: 21,
            pool_size: 8,
            threads: Some(1),
            history_limit: 32,
            max_evaluations: Some(1000),
            ..Config::default()
        },
    )
    .expect("default run");
    assert_eq!(explicit.best_keys, default.best_keys);
    assert_eq!(explicit.best_cost, default.best_cost);
}

/// The v3 rule is rejected explicitly when the portfolio has no BRKGA-CS search.
#[test]
fn v3_rule_requires_a_brkga_cs_search() {
    let problem = knapsack();
    let grasp = Spec {
        algorithm: Algorithm::Grasp,
        offline: vec![0.125, 0.015625],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    };
    let error = run_portfolio(&problem, &[grasp], &config(CommunityRule::V3, 200))
        .expect_err("v3 without BRKGA-CS must be rejected");
    assert!(error.to_string().contains("BRKGA_CS"), "{error}");
}
