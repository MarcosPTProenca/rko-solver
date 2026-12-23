//! Unit and integration tests for the opt-in RKO 3.0 Lorenz/logistic chaotic neighborhood.
//!
//! Objective:
//! - Verify `ChaosGen` state evolution, determinism, finite bounds and absence of NaN/overflow.
//! - Verify `chaos_ls` enforces the `18 * n` candidate cap, reflects keys into `[0, 1)`,
//!   preserves the incumbent on flat objectives and on early cancellation/budget exhaustion,
//!   and works for both strategy 1 and strategy 2.
//! - Verify RVND default behavior is unchanged when `chaos_local_search` is false, and
//!   portfolio runs respect exact global/nested budgets and single-worker reproducibility.
//!
//! Technical approach:
//! - Exercise `ChaosGen`, `chaos_ls`, `LocalSearch::rvnd` and `run_portfolio` on deterministic
//!   synthetic problems (flat, smooth quadratic and Knapsack).
//!
//! Flow (pseudocode):
//! 1. Test `ChaosGen` state evolution, long-horizon finiteness and seeded reproducibility.
//! 2. Test `chaos_ls` `18 * n` evaluation cap, reflection bounds and no-improvement preservation.
//! 3. Test cancellation and mid-sweep budget stops preserving the best incumbent.
//! 4. Test RVND and `run_portfolio` with `chaos_local_search` false vs true.
//!
//! Important criteria:
//! - No speed or quality claims; tests verify numerical stability, invariants and contracts.
//!
//! Inputs/Outputs:
//! - Input: deterministic seeds, synthetic objectives and Knapsack instances.
//! - Output: pass/fail assertions on state finiteness, budgets, reflection and reproducibility.

use rko_core::chaos_ls::{CHAOS_R_INIT, CHAOS_SKIP, CHAOS_TRIALS_PER_KEY, ChaosGen, chaos_ls};
use rko_core::engine::{Config, run_portfolio};
use rko_core::local_search::LocalSearch;
use rko_core::mh::{Algorithm, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

struct FlatProblem(usize);

impl Problem for FlatProblem {
    fn dimension(&self) -> usize {
        self.0
    }

    fn evaluate(&self, _keys: &[f64]) -> f64 {
        42.0
    }
}

struct QuadraticProblem {
    target: Vec<f64>,
}

impl Problem for QuadraticProblem {
    fn dimension(&self) -> usize {
        self.target.len()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.iter()
            .zip(&self.target)
            .map(|(k, t)| (k - t) * (k - t))
            .sum()
    }
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..24).map(|i| 10 + ((i * 37) % 91) as i64).collect();
    let weights: Vec<i64> = (0..24).map(|i| 5 + ((i * 53) % 47) as i64).collect();
    Knapsack::new(&profits, &weights, 300)
}

fn ils_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.1, 0.2],
        states: Vec::new(),
        adaptive: false,
        action_space: Default::default(),
    }
}

#[test]
fn chaos_gen_evolves_deterministically_without_nan_or_overflow() {
    let start = [0.0, 0.25, 0.5, 0.75, 0.999_999];
    let mut rng_a = Rng::new(77);
    let mut rng_b = Rng::new(77);
    let mut gen_a = ChaosGen::init(&start, &mut rng_a);
    let mut gen_b = ChaosGen::init(&start, &mut rng_b);
    assert_eq!(gen_a.state(), gen_b.state());

    for _ in 0..500 {
        let move_a = gen_a.next_move(start.len(), CHAOS_R_INIT, CHAOS_SKIP, &mut rng_a);
        let move_b = gen_b.next_move(start.len(), CHAOS_R_INIT, CHAOS_SKIP, &mut rng_b);
        assert_eq!(move_a, move_b);
        let (idx, delta) = move_a;
        assert!(idx < start.len());
        assert!(delta.is_finite() && delta.abs() <= CHAOS_R_INIT + 1e-12);
        let (x, y, z, xl) = gen_a.state();
        assert!(x.is_finite() && y.is_finite() && z.is_finite() && xl.is_finite());
        assert!((0.0..=1.0).contains(&xl));
    }
}

#[test]
fn chaos_ls_respects_18n_cap_reflection_and_no_improvement_preservation() {
    let n = 6;
    let problem = FlatProblem(n);
    let cancel = AtomicBool::new(false);
    let start = vec![0.0, 0.999, 0.5, 0.001, 0.7, 0.3];

    for strategy in [1u8, 2u8] {
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
        let mut rng = Rng::new(13);
        let mut keys = start.clone();
        let cost = chaos_ls(&mut keys, 42.0, strategy, &mut search, &mut rng).unwrap();
        assert_eq!(cost, 42.0);
        assert_eq!(keys, start);
        assert_eq!(search.evaluations(), (n * CHAOS_TRIALS_PER_KEY) as u64);
    }
}

#[test]
fn chaos_ls_improves_smooth_objective_and_preserves_incumbent_on_interruption() {
    let problem = QuadraticProblem {
        target: vec![0.15, 0.85, 0.35, 0.65, 0.25, 0.75],
    };
    let start = vec![0.9, 0.1, 0.9, 0.1, 0.9, 0.1];
    let start_cost = problem.evaluate(&start);

    for strategy in [1u8, 2u8] {
        let cancel = AtomicBool::new(false);
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
        let mut rng = Rng::new(5);
        let mut keys = start.clone();
        let after = chaos_ls(&mut keys, start_cost, strategy, &mut search, &mut rng).unwrap();
        assert!(after < start_cost, "strategy {strategy} should improve");
        assert!((problem.evaluate(&keys) - after).abs() < 1e-12);
        assert!(keys.iter().all(|k| k.is_finite() && (0.0..1.0).contains(k)));
    }

    let cancel = AtomicBool::new(true);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
    let mut rng = Rng::new(5);
    let mut keys = start.clone();
    assert_eq!(
        chaos_ls(&mut keys, start_cost, 1, &mut search, &mut rng),
        Err(Stop::Cancelled)
    );
    assert_eq!(keys, start);
    assert_eq!(search.evaluations(), 0);

    let cancel_budget = AtomicBool::new(false);
    let mut bounded = Search::new(
        &problem,
        &cancel_budget,
        now,
        now + Duration::from_secs(10),
        0,
    )
    .with_max_evaluations(10);
    let mut rng = Rng::new(5);
    let mut keys = start.clone();
    assert_eq!(
        chaos_ls(&mut keys, start_cost, 2, &mut bounded, &mut rng),
        Err(Stop::MaxEvaluations)
    );
    assert_eq!(bounded.evaluations(), 10);
    assert!(problem.evaluate(&keys) <= start_cost);
}

#[test]
fn rvnd_default_skips_chaos_and_opt_in_portfolio_is_reproducible() {
    let flat = FlatProblem(4);
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let pool = Pool::new(4);

    let mut search_off = Search::new(&flat, &cancel, now, now + Duration::from_secs(10), 0);
    let mut local_off = LocalSearch::new();
    let mut keys_off = vec![0.2, 0.4, 0.6, 0.8];
    let mut rng_off = Rng::new(9);
    local_off
        .rvnd(&mut keys_off, 42.0, 1, &mut search_off, &pool, &mut rng_off)
        .unwrap();

    let mut search_on = Search::new(&flat, &cancel, now, now + Duration::from_secs(10), 0)
        .with_chaos_local_search(true);
    let mut local_on = LocalSearch::new();
    let mut keys_on = vec![0.2, 0.4, 0.6, 0.8];
    let mut rng_on = Rng::new(9);
    local_on
        .rvnd(&mut keys_on, 42.0, 1, &mut search_on, &pool, &mut rng_on)
        .unwrap();
    assert_eq!(
        search_on.evaluations() - search_off.evaluations(),
        (4 * CHAOS_TRIALS_PER_KEY) as u64
    );

    let problem = knapsack();
    let specs = [ils_spec()];
    let config = Config {
        time_limit: 30.0,
        seed: 23,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(150),
        nelder_mead_budget: Some(12),
        chaos_local_search: true,
        ..Config::default()
    };
    let first = run_portfolio(&problem, &specs, &config).expect("first run");
    let second = run_portfolio(&problem, &specs, &config).expect("second run");
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, 150);
    assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
}
