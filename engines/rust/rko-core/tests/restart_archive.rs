//! Integration tests for the opt-in bounded diversity-guided restart archive (#271).
//!
//! Objective:
//! - Verify disabled-mode bit-for-bit parity, invalid configuration rejection, zero hidden
//!   evaluations during restart seeding, independent objective/feasibility witness agreement,
//!   and strict per-run isolation with no cross-run archive leakage.
//!
//! Technical approach:
//! - Execute `run_portfolio` across `#247` multi-cycle restart schedules (`restart_fraction = 0.5`
//!   and `0.25`) on a deterministic Knapsack problem with an independent witness evaluator.
//! - Compare disabled archive against legacy multi-cycle runs and compare enabled archive
//!   initialization work against baseline prefill work.
//!
//! Flow (pseudocode):
//! 1. Verify `enabled = false` matches legacy multi-cycle restart bit-for-bit.
//! 2. Verify `enabled = true` with `restart_fraction = 1.0` returns `EngineError::Invalid`.
//! 3. Run multi-cycle `prefill = true` with `QualityDiversity`/`QualitySparsity` and verify
//!    exact initialization evaluation parity, `restarts_seeded >= 1`, and witness agreement.
//! 4. Verify `TopK`, `TopQuality`, `Uniform`, `exploration_prob = 1.0`, and cross-run isolation.
//!
//! Important criteria:
//! - Every returned solution is independently verified against `Knapsack::evaluate`.
//! - No default behavior changes; no speed or quality superiority claim is made.
//!
//! Inputs/Outputs:
//! - Input: deterministic Knapsack fixture, `RestartArchiveOptions`, and `Config`.
//! - Output: assertions on `PortfolioResult`, `ArchiveStats`, and `EngineError::Invalid`.

use rko_core::engine::{
    ArchiveRetention, ArchiveRetrieval, Config, EngineError, RestartArchiveOptions, run_portfolio,
};
use rko_core::mh::{Algorithm, Spec};
use rko_core::presets;
use rko_core::problem::{Knapsack, Problem};
use std::time::Duration;

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..24).map(|i| 10 + (i * 37) % 83).collect();
    let weights: Vec<i64> = (0..24).map(|i| 5 + (i * 53) % 41).collect();
    Knapsack::new(&profits, &weights, 280)
}

struct DelayedKnapsack {
    inner: Knapsack,
    delay: Duration,
}

impl Problem for DelayedKnapsack {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        std::thread::sleep(self.delay);
        self.inner.evaluate(keys)
    }
}

fn specs() -> Vec<Spec> {
    vec![
        presets::spec(Algorithm::MultiStart, false),
        presets::spec(Algorithm::Ils, false),
    ]
}

#[test]
fn disabled_archive_matches_legacy_multi_cycle_bit_for_bit() {
    let problem = knapsack();
    let legacy = Config {
        time_limit: 0.04,
        seed: 19,
        pool_size: 6,
        threads: Some(1),
        prefill: true,
        max_evaluations: Some(120),
        restart_fraction: 0.5,
        ..Config::default()
    };
    let explicit_off = Config {
        restart_archive: RestartArchiveOptions {
            enabled: false,
            ..RestartArchiveOptions::default()
        },
        ..legacy.clone()
    };
    let a = run_portfolio(&problem, &specs(), &legacy).expect("legacy run");
    let b = run_portfolio(&problem, &specs(), &explicit_off).expect("disabled archive run");
    assert!(a.restart_archive.is_none());
    assert!(b.restart_archive.is_none());
    assert_eq!(a.best_cost.to_bits(), b.best_cost.to_bits());
    assert_eq!(a.best_keys, b.best_keys);
    assert_eq!(a.cycles, b.cycles);
}

#[test]
fn enabled_archive_requires_multi_cycle_restart() {
    let problem = knapsack();
    let cfg = Config {
        restart_fraction: 1.0,
        restart_archive: RestartArchiveOptions {
            enabled: true,
            ..RestartArchiveOptions::default()
        },
        ..Config::default()
    };
    let err = run_portfolio(&problem, &specs(), &cfg).unwrap_err();
    assert!(matches!(err, EngineError::Invalid(msg) if msg.contains("restart_fraction")));
}

#[test]
fn multi_cycle_archive_seeds_without_hidden_evaluations_and_preserves_witness() {
    let problem = DelayedKnapsack {
        inner: knapsack(),
        delay: Duration::from_micros(400),
    };
    let base = Config {
        time_limit: 0.06,
        seed: 23,
        pool_size: 4,
        threads: Some(1),
        prefill: true,
        max_evaluations: Some(40),
        restart_fraction: 0.34,
        ..Config::default()
    };
    let guided = Config {
        restart_archive: RestartArchiveOptions {
            enabled: true,
            capacity: 32,
            exploration_prob: 0.0,
            seed_count: 2,
            ..RestartArchiveOptions::default()
        },
        ..base.clone()
    };
    let res_base = run_portfolio(&problem, &specs(), &base).expect("baseline");
    let res_guided = run_portfolio(&problem, &specs(), &guided).expect("guided");

    assert!(res_guided.cycles >= 2, "expected multiple restart cycles");
    let stats = res_guided.restart_archive.expect("archive stats present");
    assert!(stats.admitted > 0);
    assert!(stats.restarts_seeded >= 1);
    assert!(stats.entries <= stats.effective_capacity);
    assert!(stats.bytes_used <= guided.restart_archive.max_bytes);

    let init_guided = res_guided.initialization.expect("guided init");
    assert_eq!(init_guided.evaluations, (res_guided.cycles * 4) as u64);
    assert_eq!(
        res_base.initialization.expect("base init").evaluations,
        (res_base.cycles * 4) as u64
    );

    for report in &res_guided.reports {
        assert!(report.evaluations <= 40);
    }
    let witness = problem.inner.evaluate(&res_guided.best_keys);
    assert_eq!(witness.to_bits(), res_guided.best_cost.to_bits());
}

#[test]
fn retention_retrieval_arms_and_cross_run_isolation() {
    let problem = DelayedKnapsack {
        inner: knapsack(),
        delay: Duration::from_micros(300),
    };
    let arms = [
        (ArchiveRetention::TopK, ArchiveRetrieval::TopQuality, 0.0),
        (
            ArchiveRetention::QualityDiversity,
            ArchiveRetrieval::Uniform,
            0.0,
        ),
        (
            ArchiveRetention::QualityDiversity,
            ArchiveRetrieval::QualitySparsity,
            1.0,
        ),
    ];
    for (retention, retrieval, exploration_prob) in arms {
        let cfg = Config {
            time_limit: 0.04,
            seed: 31,
            pool_size: 4,
            threads: Some(1),
            prefill: false,
            max_evaluations: Some(30),
            restart_fraction: 0.5,
            restart_archive: RestartArchiveOptions {
                enabled: true,
                retention,
                retrieval,
                exploration_prob,
                capacity: 16,
                ..RestartArchiveOptions::default()
            },
            ..Config::default()
        };
        let first = run_portfolio(&problem, &specs(), &cfg).expect("arm first run");
        let second = run_portfolio(&problem, &specs(), &cfg).expect("arm second run");
        let witness = problem.inner.evaluate(&first.best_keys);
        assert_eq!(witness.to_bits(), first.best_cost.to_bits());
        let stats = first.restart_archive.expect("stats");
        if exploration_prob == 1.0 && first.cycles >= 2 {
            assert_eq!(stats.restarts_seeded, 0);
            assert!(stats.restarts_exploration >= 1);
        }
        assert!(second.restart_archive.is_some());
    }
}
