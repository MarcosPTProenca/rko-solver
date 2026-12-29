//! Unit tests for allocation-free random-key operators (blending, shaking, Nelder-Mead).
//!
//! Objective:
//! - Verify blending statistics and complement clamping, shaking range bounds, and
//!   Nelder-Mead scalar and batched non-worsening and budget guarantees.
//!
//! Technical approach:
//! - Run deterministic seeded checks against synthetic vectors and `Knapsack` / `BatchKnapsack`.
//!
//! Flow (pseudocode):
//! 1. Assert blending mutation rate, fair parent choice, and complement clamping.
//! 2. Assert shaking modifies a bounded number of genes while preserving `[0, 1)`.
//! 3. Assert Nelder-Mead scalar and batched calls never worsen and respect budgets.
//!
//! Important criteria:
//! - Deterministic, offline, zero wall-clock assumptions.
//!
//! Inputs/Outputs:
//! - Input: synthetic key vectors, `Knapsack`, `BatchKnapsack`, `Pool`, and `Rng`.
//! - Output: test assertions.

use super::*;
use crate::problem::{Knapsack, Problem};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

#[test]
fn blend_statistics_match_specification() {
    let mut rng = Rng::new(11);
    let n = 20_000;
    let a = vec![0.25; n];
    let b = vec![0.75; n];
    let mut out = vec![0.0; n];
    blend(&a, &b, false, &mut out, &mut rng);
    let from_a = out.iter().filter(|&&value| value == 0.25).count() as f64;
    let from_b = out.iter().filter(|&&value| value == 0.75).count() as f64;
    let mutated = n as f64 - from_a - from_b;
    assert!(
        (mutated / n as f64 - 0.02).abs() < 0.006,
        "mutated {mutated}"
    );
    assert!((from_a / (from_a + from_b) - 0.5).abs() < 0.02);
    assert!(out.iter().all(|value| (0.0..1.0).contains(value)));
}

#[test]
fn blend_complement_clamps() {
    let mut rng = Rng::new(2);
    let a = vec![0.5; 5_000];
    let b = vec![0.0; 5_000];
    let mut out = vec![0.0; 5_000];
    blend(&a, &b, true, &mut out, &mut rng);
    assert!(out.iter().all(|&value| value < 1.0));
    assert!(out.contains(&0.999_999_9));
}

#[test]
fn shake_changes_bounded_genes_and_keeps_range() {
    let mut rng = Rng::new(4);
    let original: Vec<f64> = (0..200).map(|index| f64::from(index) / 200.0).collect();
    let mut keys = original.clone();
    shake(&mut keys, 0.01, 0.05, &mut rng);
    let changed = keys.iter().zip(&original).filter(|(x, y)| x != y).count();
    assert!(changed >= 1 && changed <= 2 * (200.0 * 0.05) as usize + 2);
    assert!(keys.iter().all(|value| (0.0..1.0).contains(value)));
}

#[test]
fn nelder_mead_batches_candidates_and_keeps_its_guarantees() {
    use crate::problem::test_support::BatchKnapsack;
    use std::sync::atomic::Ordering;
    let profits: Vec<i64> = (1..=60).collect();
    let weights: Vec<i64> = (1..=60).map(|value| value * 2).collect();
    let problem = BatchKnapsack::new(Knapsack::new(&profits, &weights, 900), 8);
    let mut rng = Rng::new(17);
    let cancel = AtomicBool::new(false);
    let pool = Pool::new(5);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(5), 0);
    let mut keys = vec![0.0; 60];
    random_keys(&mut keys, &mut rng);
    search.eval(&keys).unwrap();
    let mut searcher = NelderMead::default();
    for _ in 0..30 {
        let before = problem.inner.evaluate(&keys);
        let after = searcher
            .run(&mut keys, before, &mut search, &pool, &mut rng)
            .unwrap();
        assert!(after <= before);
        assert_eq!(after, problem.inner.evaluate(&keys));
        pool.insert(after, &keys, 0);
    }
    let calls = problem.calls.load(Ordering::Relaxed);
    let rows = problem.rows.load(Ordering::Relaxed);
    assert!(
        rows > calls,
        "candidates should share calls: {rows} rows in {calls} calls"
    );
}

#[test]
fn nelder_mead_never_worsens_and_respects_budget() {
    let mut rng = Rng::new(9);
    let profits: Vec<i64> = (1..=60).collect();
    let weights: Vec<i64> = (1..=60).map(|value| value * 2).collect();
    let problem = Knapsack::new(&profits, &weights, 900);
    let cancel = AtomicBool::new(false);
    let pool = Pool::new(5);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(5), 0);
    let mut keys = vec![0.0; 60];
    random_keys(&mut keys, &mut rng);
    let start = search.eval(&keys).unwrap();
    let mut searcher = NelderMead::default();
    for _ in 0..20 {
        let before = problem.evaluate(&keys);
        let after = searcher
            .run(&mut keys, before, &mut search, &pool, &mut rng)
            .unwrap();
        assert!(after <= before);
        assert_eq!(after, problem.evaluate(&keys));
        pool.insert(after, &keys, 0);
    }
    assert!(search.best_cost() <= start);
}
