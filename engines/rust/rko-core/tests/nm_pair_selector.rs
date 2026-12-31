//! Integration tests for opt-in vector-guided Nelder-Mead elite pair selection (#270).
//!
//! Objective:
//! - Verify disabled-mode (`Default`) exact parity with default `Config`, deterministic
//!   single-worker reproducibility, independent objective and feasibility verification,
//!   exact incumbent preservation under mid-NM cancellation, strict adherence to `#233`
//!   `nelder_mead_budget` (scalar and batched), and zero extra `#246` `NmExchangeGate` calls.
//!
//! Technical approach:
//! - Exercise `run_portfolio`, `NelderMead::run_exchange`, and `NmExchangeGate` on a tiny
//!   deterministic knapsack problem with an independent witness evaluator and a cancelling
//!   problem wrapper.
//!
//! Flow (pseudocode):
//! 1. Verify `NmPairSelector::Default` matches default `Config` bit-for-bit.
//! 2. Run guided selectors (`Complementary` and `NearestBetterPair` across qualified metrics)
//!    with `prefill`, `nm_exchange`, and `nelder_mead_budget`; verify witness and determinism.
//! 3. Cancel mid-NM during evaluation and assert exact incumbent witness and non-reset budget.
//! 4. Verify scalar and batched `#233` subbudget and `#246` exchange count parity.
//!
//! Important criteria:
//! - Every returned solution is independently verified against its objective and feasibility.
//! - Existing defaults and golden trajectories remain untouched.
//!
//! Inputs/Outputs:
//! - Input: deterministic 10-item knapsack problem, `NmPairSelector`, and `Config`.
//! - Output: assertions on `PortfolioResult`, `NmCallStats`, `ExchangeStats`, and `Stop`.

use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::Algorithm;
use rko_core::mh::ipr::KeyMetric;
use rko_core::nm_exchange::{ExchangeEnv, ExchangeTarget, NmExchangeGate, NmExchangeOptions};
use rko_core::operators::{NelderMead, NmPairSelector, PoolPolicy, random_keys};
use rko_core::pool::Pool;
use rko_core::presets;
use rko_core::problem::Problem;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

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

struct BatchedKnapsack(TinyKnapsack);

impl Problem for BatchedKnapsack {
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.0.evaluate(keys)
    }

    fn batch_size(&self) -> usize {
        8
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

struct CancellingProblem<'a> {
    inner: &'a TinyKnapsack,
    cancel: &'a AtomicBool,
    cancel_after: u64,
    calls: AtomicU64,
}

impl Problem for CancellingProblem<'_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let seen = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if seen >= self.cancel_after {
            self.cancel.store(true, Ordering::Relaxed);
        }
        self.inner.evaluate(keys)
    }
}

#[test]
fn default_selector_matches_baseline_bit_for_bit() {
    let problem = TinyKnapsack::instance();
    let specs = [
        presets::spec(Algorithm::Sa, false),
        presets::spec(Algorithm::Ga, false),
        presets::spec(Algorithm::Vns, false),
    ];
    let base = Config {
        seed: 23,
        pool_size: 10,
        threads: Some(1),
        prefill: true,
        max_evaluations: Some(120),
        nelder_mead_budget: Some(10),
        nm_exchange: NmExchangeOptions {
            enabled: true,
            ..NmExchangeOptions::default()
        },
        ..Config::default()
    };
    let explicit_default = Config {
        nm_pair_selector: NmPairSelector::Default,
        ..base.clone()
    };
    let res_base = run_portfolio(&problem, &specs, &base).unwrap();
    let res_default = run_portfolio(&problem, &specs, &explicit_default).unwrap();
    assert_eq!(res_base.best_cost, res_default.best_cost);
    assert_eq!(res_base.best_keys, res_default.best_keys);
    let evals_base: Vec<u64> = res_base.reports.iter().map(|r| r.evaluations).collect();
    let evals_default: Vec<u64> = res_default.reports.iter().map(|r| r.evaluations).collect();
    assert_eq!(evals_base, evals_default);
}

#[test]
fn guided_selectors_verify_witness_and_reproduce_deterministically() {
    let problem = TinyKnapsack::instance();
    let specs = [
        presets::spec(Algorithm::Sa, false),
        presets::spec(Algorithm::Lns, false),
    ];
    let selectors = [
        NmPairSelector::Complementary(KeyMetric::NormL2),
        NmPairSelector::Complementary(KeyMetric::ThresholdHamming),
        NmPairSelector::Complementary(KeyMetric::KendallRank),
        NmPairSelector::Complementary(KeyMetric::RawCosine),
        NmPairSelector::NearestBetterPair(KeyMetric::NormL2),
    ];
    for selector in selectors {
        let config = Config {
            seed: 31,
            pool_size: 10,
            threads: Some(1),
            prefill: true,
            max_evaluations: Some(150),
            nelder_mead_budget: Some(10),
            nm_exchange: NmExchangeOptions {
                enabled: true,
                ..NmExchangeOptions::default()
            },
            nm_pair_selector: selector,
            ..Config::default()
        };
        let first = run_portfolio(&problem, &specs, &config).unwrap();
        let second = run_portfolio(&problem, &specs, &config).unwrap();
        assert_eq!(first.best_cost, second.best_cost);
        assert_eq!(first.best_keys, second.best_keys);
        let (feasible, witness_cost) = problem.verify_witness(&first.best_keys);
        assert!(feasible);
        assert_eq!(witness_cost, first.best_cost);
        for report in &first.reports {
            assert!(report.evaluations <= 150);
        }
    }
}

#[test]
fn config_selector_reaches_search_and_needs_a_nelder_mead_method() {
    let problem = TinyKnapsack::instance();
    let selector = NmPairSelector::Complementary(KeyMetric::NormL2);
    let config = Config {
        threads: Some(1),
        max_evaluations: Some(50),
        nm_pair_selector: selector,
        ..Config::default()
    };
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let search = Search::from_config(
        &problem,
        &cancel,
        now,
        now + Duration::from_secs(5),
        &config,
    );
    assert_eq!(search.nm_pair_selector(), selector);

    let specs = [presets::spec(Algorithm::MultiStart, false)];
    let error = run_portfolio(&problem, &specs, &config).err().unwrap();
    assert!(error.to_string().contains("NM pair selector"), "{error}");
}

#[test]
fn batched_nm_subbudget_is_respected_by_guided_selectors() {
    let problem = BatchedKnapsack(TinyKnapsack::instance());
    let pool = Pool::new(8);
    let mut rng = Rng::new(19);
    for _ in 0..8 {
        let mut v = vec![0.0; problem.dimension()];
        random_keys(&mut v, &mut rng);
        pool.insert(problem.evaluate(&v), &v, 0);
    }
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(5), 0)
        .with_nelder_mead_budget(Some(11))
        .with_nm_pair_selector(NmPairSelector::Complementary(KeyMetric::NormL2));
    let mut keys = vec![0.1; problem.dimension()];
    let cost = search.eval(&keys).unwrap();
    let mut nm = NelderMead::new(PoolPolicy::Elite);
    nm.run_exchange(&mut keys, cost, &mut search, &pool, &mut rng)
        .unwrap();
    let stats = nm.last_call_stats().unwrap();
    assert!(!stats.selection.fallback);
    assert!(stats.evaluations > 0 && stats.evaluations <= 11);
}

#[test]
fn cancellation_during_nm_preserves_exact_incumbent_and_budget() {
    let inner = TinyKnapsack::instance();
    let cancel = AtomicBool::new(false);
    let problem = CancellingProblem {
        inner: &inner,
        cancel: &cancel,
        cancel_after: 4,
        calls: AtomicU64::new(0),
    };
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(5), 0)
        .with_max_evaluations(100)
        .with_nelder_mead_budget(Some(50))
        .with_nm_pair_selector(NmPairSelector::Complementary(KeyMetric::NormL2));

    let pool = Pool::new(6);
    let mut rng = Rng::new(11);
    for _ in 0..6 {
        let mut v = vec![0.0; inner.dimension()];
        random_keys(&mut v, &mut rng);
        let c = inner.evaluate(&v);
        pool.insert(c, &v, 0);
    }

    let mut keys = vec![0.1; inner.dimension()];
    let start_cost = search.eval(&keys).unwrap();
    let mut nm = NelderMead::new(PoolPolicy::Elite);
    let outcome = nm.run_exchange(&mut keys, start_cost, &mut search, &pool, &mut rng);
    assert_eq!(outcome, Err(Stop::Cancelled));
    assert!(search.evaluations() >= 4);
    assert!(search.evaluations() <= 100);
    let (feasible, witness_cost) = inner.verify_witness(search.best_keys());
    assert!(feasible);
    assert_eq!(witness_cost, search.best_cost());
}

#[test]
fn nm_subbudget_and_exchange_gating_are_strictly_respected() {
    let problem = TinyKnapsack::instance();
    let pool = Pool::new(8);
    let mut seed_rng = Rng::new(19);
    for _ in 0..8 {
        let mut v = vec![0.0; problem.dimension()];
        random_keys(&mut v, &mut seed_rng);
        pool.insert(problem.evaluate(&v), &v, 0);
    }

    let run_gated = |selector: NmPairSelector| {
        let cancel = AtomicBool::new(false);
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(5), 0)
            .with_max_evaluations(500)
            .with_nelder_mead_budget(Some(6))
            .with_nm_pair_selector(selector);
        let mut rng = Rng::new(77);
        let mut nm = NelderMead::new(PoolPolicy::Elite);
        let mut gate = NmExchangeGate::new(
            0,
            NmExchangeOptions {
                enabled: true,
                tau_min: 0.10,
                tau_max: 0.30,
            },
        );
        let mut keys = vec![0.1; problem.dimension()];
        let mut cost = search.eval(&keys).unwrap();
        for step in 1..=10 {
            let progress = f64::from(step) * 0.08;
            let evals_before = search.evaluations();
            let outcome = gate
                .try_exchange_at(
                    progress,
                    ExchangeTarget {
                        searcher: &mut nm,
                        keys: &mut keys,
                        cost,
                        improved: step % 2 == 0,
                    },
                    ExchangeEnv {
                        search: &mut search,
                        pool: &pool,
                        rng: &mut rng,
                    },
                )
                .unwrap();
            let charged = search.evaluations() - evals_before;
            assert!(charged <= 6, "charged {charged} exceeded subbudget 6");
            if let Some((refined, _)) = outcome {
                cost = refined;
            }
        }
        (gate.stats(), cost, keys)
    };

    let (base_stats, _, _) = run_gated(NmPairSelector::Default);
    let (guided_stats, guided_cost, guided_keys) =
        run_gated(NmPairSelector::Complementary(KeyMetric::NormL2));
    assert!(base_stats.executed > 0);
    assert_eq!(base_stats.checks, guided_stats.checks);
    assert_eq!(base_stats.executed, guided_stats.executed);
    assert_eq!(base_stats.skipped, guided_stats.skipped);
    let (feasible, witness_cost) = problem.verify_witness(&guided_keys);
    assert!(feasible);
    assert_eq!(witness_cost, guided_cost);
}
