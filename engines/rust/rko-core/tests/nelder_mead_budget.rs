//! Integration contract for the opt-in per-call evaluation budget of cooperative Nelder-Mead.
//!
//! Objective:
//! - Verify that a cooperative (elite-pool) Nelder-Mead call never exceeds its own budget, nests
//!   inside the global evaluation limit without overshooting it, reports exact evaluation counts
//!   for scalar and batched problems, and keeps the legacy unbounded call when the option is off.
//!
//! Technical approach:
//! - Drive `NelderMead` directly through the public `Search`, `Pool` and `Problem` APIs on small
//!   Knapsack fixtures of dimension 1, 2 and 8, with empty, single and two-entry pools.
//! - Every returned key vector is re-scored by the problem itself (independent objective witness).
//! - A batched wrapper counts the rows it receives so block accounting is checked against the
//!   search counter, and a cancelling wrapper exercises a late cancellation.
//! - The public portfolio entry point is exercised once with a single worker.
//!
//! Flow (pseudocode):
//! 1. Build a fixture problem, a seeded pool and a start point from one seed.
//! 2. Run Nelder-Mead with a given policy, budget, global limit and pool size.
//! 3. Compare the evaluation count, result, keys and witness with the expected values.
//!
//! Important criteria:
//! - A capped call never performs an evaluation that would exceed its budget.
//! - A budget that does not bind reproduces the legacy trajectory exactly.
//! - Random-pool calls and the default configuration are unaffected by the option.
//!
//! Inputs/Outputs:
//! - Input: fixture problems, pool sizes, budgets, global limits, seeds and cancellation flags.
//! - Output: scalar results, exact evaluation counts and verified key vectors or stop reasons.

use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::{Algorithm, Spec};
use rko_core::operators::{NelderMead, PoolPolicy, random_keys};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Knapsack of `dimension` items with fixed profits, weights and capacity.
fn knapsack(dimension: usize) -> Knapsack {
    let profits: Vec<i64> = (0..dimension)
        .map(|index| 5 + (index as i64 * 17) % 23)
        .collect();
    let weights: Vec<i64> = (0..dimension)
        .map(|index| 3 + (index as i64 * 11) % 19)
        .collect();
    Knapsack::new(&profits, &weights, (dimension as i64 * 4).max(6))
}

/// Knapsack that scores blocks of rows together and counts the rows it was asked to score.
struct BatchKnapsack {
    inner: Knapsack,
    size: usize,
    rows: AtomicUsize,
    scalar: AtomicUsize,
}

impl Problem for BatchKnapsack {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.scalar.fetch_add(1, Ordering::Relaxed);
        self.inner.evaluate(keys)
    }

    fn evaluate_batch(&self, keys: &[f64], out: &mut [f64]) {
        self.rows.fetch_add(out.len(), Ordering::Relaxed);
        for (row, slot) in keys.chunks_exact(self.dimension()).zip(out.iter_mut()) {
            *slot = self.inner.evaluate(row);
        }
    }

    fn batch_size(&self) -> usize {
        self.size
    }
}

/// Knapsack that raises the cancel flag once it has scored `after` vectors.
struct CancelAfter<'a> {
    inner: Knapsack,
    cancel: &'a AtomicBool,
    after: usize,
    seen: AtomicUsize,
}

impl Problem for CancelAfter<'_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        if self.seen.fetch_add(1, Ordering::Relaxed) + 1 >= self.after {
            self.cancel.store(true, Ordering::Relaxed);
        }
        self.inner.evaluate(keys)
    }
}

/// Outcome of one Nelder-Mead call: result, keys after the call, starting cost and used evaluations.
struct Outcome {
    result: Result<f64, Stop>,
    keys: Vec<f64>,
    origin: f64,
    used: u64,
}

/// Builds a search with an optional per-call budget and an optional global evaluation limit.
fn search<'a>(
    problem: &'a dyn Problem,
    cancel: &'a AtomicBool,
    budget: Option<u64>,
    limit: Option<u64>,
) -> Search<'a> {
    let now = Instant::now();
    let search = Search::new(problem, cancel, now, now + Duration::from_secs(60), 0)
        .with_nelder_mead_budget(budget);
    match limit {
        Some(limit) => search.with_max_evaluations(limit),
        None => search,
    }
}

/// Fills a pool with `elites` random evaluated vectors drawn from `rng`.
fn seeded_pool(problem: &dyn Problem, elites: usize, rng: &mut Rng) -> Pool {
    let pool = Pool::new(8);
    for _ in 0..elites {
        let mut keys = vec![0.0; problem.dimension()];
        random_keys(&mut keys, rng);
        pool.insert(problem.evaluate(&keys), &keys, 0);
    }
    pool
}

/// Runs one cooperative or random-pool Nelder-Mead call and records its evaluation count.
fn call(
    problem: &dyn Problem,
    policy: PoolPolicy,
    budget: Option<u64>,
    limit: Option<u64>,
    elites: usize,
    seed: u64,
) -> Outcome {
    let cancel = AtomicBool::new(false);
    let mut rng = Rng::new(seed);
    let pool = seeded_pool(problem, elites, &mut rng);
    let mut keys = vec![0.0; problem.dimension()];
    random_keys(&mut keys, &mut rng);
    let origin = problem.evaluate(&keys);
    let mut search = search(problem, &cancel, budget, limit);
    let result = NelderMead::new(policy).run(&mut keys, origin, &mut search, &pool, &mut rng);
    Outcome {
        result,
        keys,
        origin,
        used: search.evaluations(),
    }
}

/// Asserts that the reported cost is the problem's own score of the returned keys.
fn assert_witness(problem: &dyn Problem, outcome: &Outcome) {
    let cost = outcome.result.expect("the call must complete");
    assert_eq!(problem.evaluate(&outcome.keys), cost);
    assert!(cost <= outcome.origin);
}

#[test]
fn legacy_elite_call_is_not_bounded_below_a_small_cap() {
    let problem = knapsack(8);
    let outcome = call(&problem, PoolPolicy::Elite, None, None, 2, 1);
    assert_witness(&problem, &outcome);
    assert!(
        outcome.used > 4,
        "the legacy call used {} evaluations",
        outcome.used
    );
}

#[test]
fn each_cooperative_call_stays_within_its_budget() {
    for dimension in [1_usize, 2, 8] {
        let problem = knapsack(dimension);
        for elites in 0..=2 {
            for budget in 1..=12_u64 {
                for seed in 0..4_u64 {
                    let outcome = call(
                        &problem,
                        PoolPolicy::Elite,
                        Some(budget),
                        None,
                        elites,
                        seed,
                    );
                    assert_witness(&problem, &outcome);
                    assert!(
                        outcome.used <= budget,
                        "dim {dimension} elites {elites} budget {budget} seed {seed}: used {}",
                        outcome.used
                    );
                }
            }
        }
    }
}

#[test]
fn empty_and_single_pool_respect_exact_small_budgets() {
    let problem = knapsack(2);
    let exact = [
        (0, 1, 0),
        (0, 2, 2),
        (0, 3, 3),
        (1, 1, 0),
        (1, 2, 2),
        (2, 1, 1),
        (2, 2, 2),
    ];
    for (elites, budget, expected) in exact {
        let outcome = call(&problem, PoolPolicy::Elite, Some(budget), None, elites, 9);
        assert_eq!(
            outcome.used, expected,
            "elites {elites} budget {budget}: used {}",
            outcome.used
        );
        assert_witness(&problem, &outcome);
        if expected == 0 {
            assert_eq!(
                outcome.keys,
                call(&problem, PoolPolicy::Elite, Some(budget), None, elites, 9).keys
            );
            assert_eq!(outcome.result.expect("completes"), outcome.origin);
        }
    }
}

#[test]
fn batched_problem_counts_every_row_it_scores() {
    for size in [2_usize, 4, 8] {
        for budget in 1..=16_u64 {
            let problem = BatchKnapsack {
                inner: knapsack(8),
                size,
                rows: AtomicUsize::new(0),
                scalar: AtomicUsize::new(0),
            };
            let cancel = AtomicBool::new(false);
            let mut rng = Rng::new(21);
            let pool = seeded_pool(&problem, 2, &mut rng);
            let mut keys = vec![0.0; problem.dimension()];
            random_keys(&mut keys, &mut rng);
            let origin = problem.evaluate(&keys);
            problem.rows.store(0, Ordering::Relaxed);
            problem.scalar.store(0, Ordering::Relaxed);
            let mut search = search(&problem, &cancel, Some(budget), None);
            let result = NelderMead::new(PoolPolicy::Elite)
                .run(&mut keys, origin, &mut search, &pool, &mut rng)
                .expect("the call must complete");
            let rows = problem.rows.load(Ordering::Relaxed);
            let scalar = problem.scalar.load(Ordering::Relaxed);
            assert!(
                search.evaluations() <= budget,
                "size {size} budget {budget}"
            );
            assert_eq!(search.evaluations(), (rows + scalar) as u64);
            if budget >= 5 {
                assert!(rows >= 4, "size {size} budget {budget}: rows {rows}");
            }
            assert_eq!(problem.evaluate(&keys), result);
        }
    }
}

#[test]
fn nested_budget_never_overshoots_the_global_limit() {
    let problem = knapsack(8);
    let cancel = AtomicBool::new(false);
    let mut rng = Rng::new(4);
    let pool = seeded_pool(&problem, 2, &mut rng);
    let mut keys = vec![0.0; problem.dimension()];
    random_keys(&mut keys, &mut rng);
    let origin = problem.evaluate(&keys);
    let mut search = search(&problem, &cancel, Some(10), Some(2));
    let result =
        NelderMead::new(PoolPolicy::Elite).run(&mut keys, origin, &mut search, &pool, &mut rng);
    assert!(matches!(result, Err(Stop::MaxEvaluations)));
    assert_eq!(search.evaluations(), 2);
}

#[test]
fn global_limit_below_the_budget_ends_the_search_without_overshoot() {
    let problem = knapsack(8);
    for limit in 1..=6_u64 {
        let outcome = call(&problem, PoolPolicy::Elite, Some(12), Some(limit), 2, 5);
        assert!(
            outcome.used <= limit,
            "limit {limit}: used {}",
            outcome.used
        );
    }
}

#[test]
fn non_binding_budget_reproduces_the_legacy_call() {
    for dimension in [1_usize, 2, 8] {
        let problem = knapsack(dimension);
        for seed in 0..6_u64 {
            let legacy = call(&problem, PoolPolicy::Elite, None, None, 2, seed);
            let capped = call(
                &problem,
                PoolPolicy::Elite,
                Some(legacy.used.max(1)),
                None,
                2,
                seed,
            );
            assert_eq!(legacy.used, capped.used, "dim {dimension} seed {seed}");
            assert_eq!(legacy.keys, capped.keys);
            assert_eq!(legacy.result, capped.result);
        }
    }
}

#[test]
fn random_pool_call_ignores_the_option() {
    let problem = knapsack(8);
    for seed in 0..4_u64 {
        let legacy = call(&problem, PoolPolicy::Random, None, None, 2, seed);
        let capped = call(&problem, PoolPolicy::Random, Some(1), None, 2, seed);
        assert_eq!(legacy.used, capped.used);
        assert_eq!(legacy.keys, capped.keys);
        assert_eq!(legacy.result, capped.result);
    }
}

#[test]
fn late_cancellation_keeps_the_incumbent_keys() {
    let cancel = AtomicBool::new(false);
    let problem = CancelAfter {
        inner: knapsack(8),
        cancel: &cancel,
        after: 3,
        seen: AtomicUsize::new(0),
    };
    let mut rng = Rng::new(8);
    let pool = seeded_pool(&problem, 2, &mut rng);
    let mut keys = vec![0.0; problem.dimension()];
    random_keys(&mut keys, &mut rng);
    let original = keys.clone();
    let origin = problem.evaluate(&keys);
    let mut search = search(&problem, &cancel, Some(20), None);
    let result =
        NelderMead::new(PoolPolicy::Elite).run(&mut keys, origin, &mut search, &pool, &mut rng);
    assert!(matches!(result, Err(Stop::Cancelled)));
    assert_eq!(keys, original);
}

#[test]
fn zero_budget_is_rejected_by_the_configuration() {
    let zero = Config {
        nelder_mead_budget: Some(0),
        ..Config::default()
    };
    assert!(zero.validate().is_err());
    let one = Config {
        nelder_mead_budget: Some(1),
        ..Config::default()
    };
    assert!(one.validate().is_ok());
    assert!(Config::default().nelder_mead_budget.is_none());
}

#[test]
fn portfolio_reports_each_search_within_the_global_limit() {
    let problem = knapsack(8);
    let spec = Spec {
        algorithm: Algorithm::Lns,
        offline: vec![0.1, 0.3, 1.0, 0.95],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    };
    let config = Config {
        time_limit: 60.0,
        seed: 13,
        threads: Some(1),
        max_evaluations: Some(40),
        nelder_mead_budget: Some(5),
        ..Config::default()
    };
    let first = run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("runs");
    let second = run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("runs");
    for report in &first.reports {
        assert!(
            report.evaluations <= 40,
            "evaluations {}",
            report.evaluations
        );
        assert_eq!(problem.evaluate(&report.best_keys), report.best_cost);
    }
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.best_cost, second.best_cost);
}
