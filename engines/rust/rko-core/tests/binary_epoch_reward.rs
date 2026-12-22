//! Integration contract for the opt-in binary epoch-improvement reward of adaptive Q-learning.
//!
//! Objective:
//! - Check through the public `run_portfolio` entry point that the binary reward is reproducible
//!   under one seeded worker, keeps the exact evaluation budget, returns witnessed solutions,
//!   is refused without an adaptive search, and leaves the default run unchanged.
//!
//! Technical approach:
//! - Run one adaptive ILS search on a fixed Knapsack instance, with a grid of online states
//!   built from `QLearning::grid_states`, and compare runs that differ only in the flag.
//! - Re-evaluate every returned key vector with the problem's objective to witness its cost.
//!
//! Flow (pseudocode):
//! 1. Build a Knapsack instance and an adaptive ILS specification over a fixed grid.
//! 2. Run the binary configuration twice with one worker and the same seed.
//! 3. Check the exact budget, reproducibility, objective witnesses and the default equivalence.
//! 4. Refuse the flag when every specification is offline.
//!
//! Important criteria:
//! - The reward rule is validated by unit tests; this file checks only public behavior.
//! - No quality or speed claim is made; the scientific qualification is tracked in issue 279.
//!
//! Inputs/Outputs:
//! - Input: fixed Knapsack instance, adaptive and offline specifications and seeds.
//! - Output: run results or refusal errors.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};

const EVALUATIONS: u64 = 400;

fn instance() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

fn ils_spec(adaptive: bool) -> Spec {
    let axes = vec![vec![0.05, 0.10, 0.15, 0.20], vec![0.10, 0.20, 0.30]];
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.20],
        states: QLearning::grid_states(&axes, |state: &[f64]| state[0] <= state[1]),
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

fn config(binary_epoch_reward: bool) -> Config {
    Config {
        time_limit: 30.0,
        seed: 17,
        pool_size: 8,
        threads: Some(1),
        history_limit: 0,
        ls_strategy: 1,
        prefill: false,
        max_evaluations: Some(EVALUATIONS),
        progress_schedule: true,
        binary_epoch_reward,
        sa_t0_auto: false,
        initial_keys: Vec::new(),
        ..Config::default()
    }
}

/// Two seeded single-worker runs with the flag enabled return the same witnessed result and
/// spend exactly the configured evaluation budget.
#[test]
fn binary_reward_run_is_reproducible_and_exactly_budgeted() {
    let problem = instance();
    let specs = vec![ils_spec(true)];
    let first = run_portfolio(&problem, &specs, &config(true)).unwrap();
    let second = run_portfolio(&problem, &specs, &config(true)).unwrap();
    assert_eq!(first.reports.len(), 1);
    assert_eq!(first.reports[0].evaluations, EVALUATIONS);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, second.reports[0].evaluations);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    for report in &first.reports {
        assert_eq!(problem.evaluate(&report.best_keys), report.best_cost);
    }
}

/// The default keeps the magnitude reward, and an explicit false yields the same seeded run.
#[test]
fn disabled_flag_is_the_default_and_matches_it_exactly() {
    assert!(!Config::default().binary_epoch_reward);
    let problem = instance();
    let specs = vec![ils_spec(true)];
    let default_built = Config {
        time_limit: 30.0,
        seed: 17,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(EVALUATIONS),
        progress_schedule: true,
        ..Config::default()
    };
    let explicit = run_portfolio(&problem, &specs, &config(false)).unwrap();
    let default = run_portfolio(&problem, &specs, &default_built).unwrap();
    assert_eq!(explicit.best_cost, default.best_cost);
    assert_eq!(explicit.best_keys, default.best_keys);
    assert_eq!(
        explicit.reports[0].evaluations,
        default.reports[0].evaluations
    );
}

/// The binary reward has no meaning without adaptive Q-learning, so the run is refused.
#[test]
fn binary_reward_is_refused_without_an_adaptive_search() {
    let problem = instance();
    let specs = vec![ils_spec(false)];
    let error = run_portfolio(&problem, &specs, &config(true)).unwrap_err();
    assert!(matches!(
        error,
        EngineError::Invalid(ref message) if message.contains("binary epoch reward")
    ));
}
