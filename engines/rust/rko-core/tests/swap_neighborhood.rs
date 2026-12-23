//! Integration contract for the opt-in sampled swap neighborhood.
//!
//! Objective:
//! - Verify that the sampled swap policy is reachable through the public portfolio entry point,
//!   respects the global evaluation limit, reproduces under a fixed seed with one worker, keeps
//!   the legacy exhaustive default unchanged, and stops on a deadline during a sampled sweep.
//!
//! Technical approach:
//! - Run `run_portfolio` with an ILS specification (its local search uses the RVND descent that
//!   contains the swap sweep) on a 120-item Knapsack, where `min(n(n-1)/2, 20n)` is below the
//!   full pair count and sampling therefore applies.
//! - Every reported best vector is re-scored by the problem itself (independent objective witness).
//! - The sampled sweep is driven directly through `LocalSearch::swap` under a short deadline.
//!
//! Flow (pseudocode):
//! 1. Build the fixture problem and the ILS specification.
//! 2. Run the portfolio twice with the sampled policy and compare the outcomes.
//! 3. Run the portfolio with the default policy and with an explicit `Exhaustive` policy.
//! 4. Run one sampled swap sweep under a 5 ms deadline and expect a time-limit stop.
//!
//! Important criteria:
//! - Each search reports no more evaluations than its global limit.
//! - Under a fixed seed and one worker, sampled runs are identical.
//! - The default configuration and an explicit `Exhaustive` policy are identical.
//! - No test asserts solution quality or speed.
//!
//! Inputs/Outputs:
//! - Input: a Knapsack fixture, an ILS specification, configurations and a deadline.
//! - Output: portfolio results, reports, and the stop reason of the sampled sweep.

use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::local_search::{LocalSearch, SwapNeighborhood};
use rko_core::mh::{Algorithm, Spec};
use rko_core::operators::random_keys;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Knapsack of 120 items with fixed profits, weights and a capacity that binds.
fn fixture() -> Knapsack {
    let profits: Vec<i64> = (0..120).map(|index| 5 + (index as i64 * 17) % 23).collect();
    let weights: Vec<i64> = (0..120).map(|index| 3 + (index as i64 * 11) % 19).collect();
    Knapsack::new(&profits, &weights, 400)
}

/// One ILS search specification with the default offline values and no adaptive state.
fn ils() -> Spec {
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.20],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

/// Single-worker configuration with a global evaluation limit and the given swap policy.
fn config(limit: u64, policy: Option<SwapNeighborhood>) -> Config {
    Config {
        time_limit: 60.0,
        seed: 17,
        threads: Some(1),
        max_evaluations: Some(limit),
        swap_neighborhood: policy.unwrap_or_default(),
        ..Config::default()
    }
}

#[test]
fn sampled_portfolio_respects_the_limit_and_reproduces_under_a_fixed_seed() {
    let problem = fixture();
    let spec = ils();
    let settings = config(3000, Some(SwapNeighborhood::Sampled));
    let first = run_portfolio(&problem, std::slice::from_ref(&spec), &settings).expect("runs");
    let second = run_portfolio(&problem, std::slice::from_ref(&spec), &settings).expect("runs");
    for report in &first.reports {
        assert!(
            report.evaluations <= 3000,
            "evaluations {}",
            report.evaluations
        );
        assert_eq!(problem.evaluate(&report.best_keys), report.best_cost);
    }
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.reports[0].evaluations, second.reports[0].evaluations);
}

#[test]
fn default_policy_matches_an_explicit_exhaustive_policy() {
    let problem = fixture();
    let spec = ils();
    let default =
        run_portfolio(&problem, std::slice::from_ref(&spec), &config(3000, None)).expect("runs");
    let explicit = run_portfolio(
        &problem,
        std::slice::from_ref(&spec),
        &config(3000, Some(SwapNeighborhood::Exhaustive)),
    )
    .expect("runs");
    assert_eq!(default.best_keys, explicit.best_keys);
    assert_eq!(default.best_cost, explicit.best_cost);
    assert_eq!(
        default.reports[0].evaluations,
        explicit.reports[0].evaluations
    );
}

#[test]
fn deadline_interrupts_a_sampled_sweep() {
    let problem = Knapsack::new(&vec![5; 3000], &vec![3; 3000], 600);
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_millis(5), 0)
        .with_swap_neighborhood(SwapNeighborhood::Sampled);
    let mut rng = Rng::new(1);
    let mut keys = vec![0.2; 3000];
    let first = search.eval(&keys).unwrap();
    let mut local = LocalSearch::new();
    let outcome = local.swap(&mut keys, first, 2, &mut search, &mut rng);
    assert_eq!(outcome, Err(Stop::TimeLimit));
}

#[test]
fn sampled_policy_parses_only_its_two_names() {
    assert_eq!("exhaustive".parse(), Ok(SwapNeighborhood::Exhaustive));
    assert_eq!("sampled".parse(), Ok(SwapNeighborhood::Sampled));
    assert!("Sampled".parse::<SwapNeighborhood>().is_err());
    assert!("uniform".parse::<SwapNeighborhood>().is_err());
    assert_eq!(SwapNeighborhood::Sampled.as_str(), "sampled");
}

/// Sampled sweep stops at the capped pair count, the exhaustive sweep at `n(n-1)/2`.
#[test]
fn sampled_swap_sweep_evaluates_only_the_capped_pairs() {
    let n = 100;
    let profits: Vec<i64> = (0..n).map(|index| 5 + (index as i64 * 17) % 23).collect();
    let weights: Vec<i64> = (0..n).map(|index| 3 + (index as i64 * 11) % 19).collect();
    let problem = Knapsack::new(&profits, &weights, 400);
    let cancel = AtomicBool::new(false);
    let mut spent = Vec::new();
    for mode in [SwapNeighborhood::Exhaustive, SwapNeighborhood::Sampled] {
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
            .with_swap_neighborhood(mode);
        let mut rng = Rng::new(4);
        let mut keys = vec![0.0; n];
        random_keys(&mut keys, &mut rng);
        let start = search.eval(&keys).unwrap();
        let before = search.evaluations();
        let mut local = LocalSearch::new();
        local
            .swap(&mut keys, start, 1, &mut search, &mut rng)
            .unwrap();
        spent.push(search.evaluations() - before);
    }
    assert_eq!(
        spent,
        vec![4950, 2000],
        "exhaustive n(n-1)/2, sampled min(n(n-1)/2, 20n)"
    );
}
