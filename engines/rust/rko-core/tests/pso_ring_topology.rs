//! Integration contract for the opt-in ring-topology social guidance of particle swarm optimization.
//!
//! Objective:
//! - Pin the ring neighbourhood oracle (wrap-around, small swarms, ties, resizing and absence of
//!   stale personal bests) and check through the public `run_portfolio` entry point that the
//!   ring option is reproducible under one seeded worker, keeps the exact evaluation budget,
//!   returns witnessed solutions, is refused without a PSO search, and differs from the default.
//!
//! Technical approach:
//! - Call `ring_best_index` on hand-computed cost vectors, comparing each result with the
//!   neighbour triple `(index - 1, index, index + 1)` taken modulo the swarm size.
//! - Run offline and adaptive PSO on a fixed Knapsack instance and re-evaluate every returned
//!   key vector with the problem objective to witness its cost.
//!
//! Flow (pseudocode):
//! 1. Check the neighbourhood oracle on fixed cost vectors, including ties and resizing.
//! 2. Run the ring configuration twice with one worker and the same seed.
//! 3. Check the exact budget, reproducibility, objective witnesses and the default equivalence.
//! 4. Run an adaptive PSO whose swarm grows and shrinks under the ring option.
//! 5. Refuse the option when no PSO search is in the portfolio.
//!
//! Important criteria:
//! - The asynchronous local-best rule is checked on current personal costs only; no shared pool
//!   lookup is involved.
//! - No quality or speed claim is made; the scientific qualification is tracked in issue 279.
//!
//! Inputs/Outputs:
//! - Input: cost vectors, a fixed Knapsack instance, PSO specifications and seeds.
//! - Output: neighbour indices, run results or refusal errors.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::pso::ring_best_index;
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};

const EVALUATIONS: u64 = 400;

fn instance() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

fn pso_spec(adaptive: bool) -> Spec {
    let axes = vec![
        vec![8.0, 12.0, 20.0],
        vec![1.5, 2.0],
        vec![1.5, 2.0],
        vec![0.6, 0.7],
    ];
    Spec {
        algorithm: Algorithm::Pso,
        offline: vec![12.0, 2.0, 2.0, 0.7],
        states: QLearning::grid_states(&axes, |_: &[f64]| true),
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

fn config(pso_ring_topology: bool) -> Config {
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
        pso_ring_topology,
        sa_t0_auto: false,
        initial_keys: Vec::new(),
        ..Config::default()
    }
}

/// The neighbourhood of a particle is itself, its left and its right neighbour, and the
/// particle with the lowest personal cost in that set is returned.
#[test]
fn ring_picks_the_best_of_self_and_two_neighbours() {
    let costs = [4.0, 2.0, 9.0, 7.0, 1.0];
    assert_eq!(ring_best_index(&costs, 0), 4);
    assert_eq!(ring_best_index(&costs, 1), 1);
    assert_eq!(ring_best_index(&costs, 2), 1);
    assert_eq!(ring_best_index(&costs, 3), 4);
    assert_eq!(ring_best_index(&costs, 4), 4);
}

/// The first and last particles are neighbours of each other.
#[test]
fn wrap_around_connects_the_first_and_last_particles() {
    let costs = [9.0, 5.0, 1.0];
    assert_eq!(ring_best_index(&costs, 0), 2);
    assert_eq!(ring_best_index(&costs, 2), 2);
    assert_eq!(ring_best_index(&costs, 1), 2);
}

/// A single particle is its own neighbourhood; two particles are each other's two neighbours.
#[test]
fn small_swarms_are_well_defined() {
    assert_eq!(ring_best_index(&[3.0], 0), 0);
    let pair = [3.0, 1.0];
    assert_eq!(ring_best_index(&pair, 0), 1);
    assert_eq!(ring_best_index(&pair, 1), 1);
    let reversed = [1.0, 3.0];
    assert_eq!(ring_best_index(&reversed, 1), 0);
}

/// Ties keep the particle itself, then prefer the left neighbour over the right one.
#[test]
fn ties_prefer_self_then_left_then_right() {
    assert_eq!(ring_best_index(&[2.0, 2.0, 2.0], 1), 1);
    assert_eq!(ring_best_index(&[5.0, 2.0, 2.0, 9.0], 0), 1);
    assert_eq!(ring_best_index(&[9.0, 1.0, 9.0, 1.0], 0), 3);
}

/// The neighbourhood follows the current swarm length after a swarm shrinks.
#[test]
fn resizing_uses_the_current_swarm_length() {
    let grown = [4.0, 2.0, 9.0, 7.0, 1.0];
    assert_eq!(ring_best_index(&grown, 4), 4);
    let shrunk = &grown[..3];
    assert_eq!(ring_best_index(shrunk, 2), 1);
}

/// The result reads the costs passed in at call time, so an improved personal best is used
/// immediately and a previous choice is not retained.
#[test]
fn updated_personal_costs_replace_the_previous_choice() {
    let mut costs = [4.0, 2.0, 9.0];
    assert_eq!(ring_best_index(&costs, 2), 1);
    costs[1] = 10.0;
    assert_eq!(ring_best_index(&costs, 2), 0);
}

/// Two seeded single-worker ring runs return the same witnessed result and spend exactly the
/// configured evaluation budget.
#[test]
fn ring_run_is_reproducible_and_exactly_budgeted() {
    let problem = instance();
    let specs = vec![pso_spec(false)];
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

/// The global incumbent is never worse than any search report, and it keeps the global best.
#[test]
fn ring_keeps_the_global_incumbent_witnessed() {
    let problem = instance();
    let result = run_portfolio(&problem, &[pso_spec(false)], &config(true)).unwrap();
    for report in &result.reports {
        assert!(result.best_cost <= report.best_cost);
    }
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
}

/// The default and an explicit false yield the same seeded run, so the disabled path is the
/// legacy global-best swarm.
#[test]
fn disabled_flag_is_the_default_and_matches_it_exactly() {
    assert!(!Config::default().pso_ring_topology);
    let problem = instance();
    let specs = vec![pso_spec(false)];
    let explicit = run_portfolio(&problem, &specs, &config(false)).unwrap();
    let default_built = Config {
        time_limit: 30.0,
        seed: 17,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(EVALUATIONS),
        progress_schedule: true,
        ..Config::default()
    };
    let default = run_portfolio(&problem, &specs, &default_built).unwrap();
    assert_eq!(explicit.best_cost, default.best_cost);
    assert_eq!(explicit.best_keys, default.best_keys);
    assert_eq!(
        explicit.reports[0].evaluations,
        default.reports[0].evaluations
    );
}

/// The ring option changes the seeded search relative to the global-best default.
#[test]
fn ring_option_changes_the_seeded_search() {
    let problem = instance();
    let specs = vec![pso_spec(false)];
    let global = run_portfolio(&problem, &specs, &config(false)).unwrap();
    let ring = run_portfolio(&problem, &specs, &config(true)).unwrap();
    assert!(
        global.best_keys != ring.best_keys || global.best_cost != ring.best_cost,
        "ring topology produced the same seeded result as the global topology"
    );
}

/// A swarm that grows and shrinks under adaptive control keeps the exact budget and witnessed
/// incumbent with the ring option.
#[test]
fn adaptive_ring_swarm_resizes_within_the_budget() {
    let problem = instance();
    let specs = vec![pso_spec(true)];
    let result = run_portfolio(&problem, &specs, &config(true)).unwrap();
    assert_eq!(result.reports[0].evaluations, EVALUATIONS);
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
}

/// The ring option has no meaning without a PSO search, so the run is refused.
#[test]
fn ring_option_is_refused_without_a_pso_search() {
    let problem = instance();
    let ils = Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.20],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    };
    let error = run_portfolio(&problem, &[ils], &config(true)).unwrap_err();
    assert!(matches!(
        error,
        EngineError::Invalid(ref message) if message.contains("ring PSO topology")
    ));
}
