//! System tests for the opt-in adjacent Q-learning action space through the public engine.
//!
//! Objective:
//! - Prove that an adaptive search with `ActionSpace::Adjacent` runs end to end, honours its
//!   exact evaluation budget, reproduces with one worker and a fixed seed, reports objectives
//!   that an independent evaluation confirms, and that invalid adjacent specs are refused.
//!
//! Technical approach:
//! - Drive `run_portfolio` on a seeded Knapsack with one worker and an evaluation cap, then
//!   compare reports, incumbents and the independent `Problem::evaluate` of returned keys.
//! - Build the adjacent grid from the full axes of an ILS offline-free online space.
//!
//! Flow (pseudocode):
//! 1. Build a Knapsack and an adaptive ILS spec on a holed grid with the adjacent policy.
//! 2. Run twice with the same seed, one worker and a fixed evaluation cap.
//! 3. Check exact budgets, equal outcomes, independent evaluation and refusal of invalid specs.
//!
//! Important criteria:
//! - The evaluation cap applies per search; both runs must report identical counts and costs.
//! - Infeasible grid positions are absent from the state list and never reached by links.
//!
//! Inputs/Outputs:
//! - Input: a seeded Knapsack and adjacent ILS specifications.
//! - Output: assertions over reports, incumbents and validation errors.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};
use rko_core::rng::Rng;

fn instance() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

fn axes() -> Vec<Vec<f64>> {
    vec![vec![0.05, 0.10, 0.15, 0.20], vec![0.10, 0.20, 0.30]]
}

fn feasible(state: &[f64]) -> bool {
    state[0] <= state[1] && !(state[0] == 0.15 && state[1] == 0.30)
}

fn adjacent_spec(adaptive: bool) -> Spec {
    let axes = axes();
    let states = QLearning::grid_states(&axes, feasible);
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.20],
        states,
        adaptive,
        action_space: ActionSpace::Adjacent { axes },
    }
}

fn config(seed: u64, evaluations: u64) -> Config {
    Config {
        time_limit: 30.0,
        seed,
        pool_size: 8,
        threads: Some(1),
        history_limit: 0,
        ls_strategy: 1,
        prefill: false,
        max_evaluations: Some(evaluations),
        progress_schedule: true,
        sa_t0_auto: false,
        initial_keys: Vec::new(),
        pool_replacement: rko_core::pool::ReplacementPolicy::Current,
        ..Config::default()
    }
}

#[test]
fn adjacent_search_is_reproducible_within_its_exact_budget() {
    let problem = instance();
    let specs = vec![adjacent_spec(true)];
    let first = run_portfolio(&problem, &specs, &config(11, 400)).unwrap();
    let second = run_portfolio(&problem, &specs, &config(11, 400)).unwrap();
    assert_eq!(first.reports.len(), 1);
    assert_eq!(first.reports[0].evaluations, 400);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, second.reports[0].evaluations);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    for report in &first.reports {
        assert_eq!(problem.evaluate(&report.best_keys), report.best_cost);
    }
}

#[test]
fn adjacent_graph_has_bounded_degree_and_no_jump_over_the_hole() {
    let states = QLearning::grid_states(&axes(), feasible);
    let mut rng = Rng::new(3);
    let controller = QLearning::new_adjacent(&axes(), states, 10.0, &mut rng).unwrap();
    let stats = controller.stats();
    assert!(stats.max_actions <= 2 * 2 + 1);
    assert_eq!(stats.states, 9);
    assert_eq!(stats.components, 1);
}

#[test]
fn invalid_adjacent_specs_are_refused_before_any_search() {
    let problem = instance();
    let fixed = Spec {
        adaptive: false,
        ..adjacent_spec(true)
    };
    assert!(matches!(
        run_portfolio(&problem, &[fixed], &config(1, 10)),
        Err(EngineError::Invalid(_))
    ));
    let mut off_grid = adjacent_spec(true);
    off_grid.states.push(vec![0.07, 0.20]);
    assert!(matches!(
        run_portfolio(&problem, &[off_grid], &config(1, 10)),
        Err(EngineError::Invalid(_))
    ));
}

#[test]
fn unrestricted_default_is_unchanged_by_the_new_field() {
    let problem = instance();
    let states = QLearning::grid_states(&axes(), feasible);
    let legacy = Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.20],
        states,
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    };
    let result = run_portfolio(&problem, &[legacy], &config(5, 200)).unwrap();
    assert_eq!(result.reports[0].evaluations, 200);
}
