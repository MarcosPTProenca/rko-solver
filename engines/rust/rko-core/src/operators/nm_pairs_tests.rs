//! Unit tests for vector-guided Nelder-Mead elite pair selection (#270).
//!
//! Objective:
//! - Verify hand-computed `Complementary` and `NearestBetterPair` selections, rank cutoffs,
//!   deterministic tie-breaking, equal-cost distinct-key handling, degenerate fallbacks,
//!   `FromStr` parsing, and identical NM trajectory given the same supplied pair.
//!
//! Technical approach:
//! - Test `select_from_snapshot` directly on controlled `Entry` fixtures, `select_pair` on
//!   populated and degenerate `Pool` instances, and `NelderMead::run_exchange` for trajectory
//!   invariance when guided and baseline selectors supply the same vertex pair.
//!
//! Flow (pseudocode):
//! 1. Assert the #270 fixture `x=(0.1,0.1), a=(0.2,0.1), b=(0.9,0.9), c=(0.21,0.1)`.
//! 2. Assert rank cutoff, tie-breaking, equal-cost distinct keys, and key-deduplication rules.
//! 3. Assert all degenerate/empty/zero-norm/all-worse fallbacks and `FromStr` parsing.
//! 4. Assert identical NM trajectory when guided and baseline supply the same `(a, b)` pair.
//!
//! Important criteria:
//! - Deterministic, offline, zero wall-clock assumptions.
//!
//! Inputs/Outputs:
//! - Input: synthetic `Entry` slices, `Pool`, `Knapsack`, and `Rng`.
//! - Output: test assertions.

use super::*;
use crate::problem::{Knapsack, Problem};
use crate::search::Search;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn entry(cost: f64, keys: &[f64]) -> Entry {
    Entry {
        cost,
        keys: keys.to_vec(),
        source: 0,
    }
}

#[test]
fn complementary_l2_selects_hand_computed_fixture_distinct_from_baselines() {
    let x = [0.1, 0.1];
    let x_cost = 10.0;
    let a = entry(3.0, &[0.2, 0.1]);
    let b = entry(2.0, &[0.9, 0.9]);
    let c = entry(1.0, &[0.21, 0.1]);
    let d = entry(20.0, &[0.85, 0.85]);
    let e = entry(25.0, &[0.95, 0.95]);
    let f = entry(30.0, &[0.99, 0.99]);
    let snapshot = [a.clone(), b.clone(), c.clone(), d, e, f];

    let (chosen_a, chosen_b, trace) = select_from_snapshot(
        &snapshot,
        &x,
        x_cost,
        NmPairSelector::Complementary(KeyMetric::NormL2),
    )
    .expect("complementary selector should pick (a, b)");
    assert_eq!(chosen_a.keys, a.keys);
    assert_eq!(chosen_b.keys, b.keys);
    assert!(!trace.fallback);
    assert_eq!(trace.rank_a, 2);
    assert_eq!(trace.rank_b, 1);
    let expected_d_xa = (0.01_f64 / 2.0).sqrt();
    let expected_d_xb = ((0.8_f64 * 0.8 + 0.8 * 0.8) / 2.0).sqrt();
    let expected_d_ab = ((0.7_f64 * 0.7 + 0.8 * 0.8) / 2.0).sqrt();
    assert!((trace.d_x_a - expected_d_xa).abs() < 1e-12);
    assert!((trace.d_x_b - expected_d_xb).abs() < 1e-12);
    assert!((trace.d_a_b - expected_d_ab).abs() < 1e-12);

    let (near_a, near_b, near_trace) = select_from_snapshot(
        &snapshot,
        &x,
        x_cost,
        NmPairSelector::NearestBetterPair(KeyMetric::NormL2),
    )
    .expect("nearest-better-pair should pick (a, c)");
    assert_eq!(near_a.keys, a.keys);
    assert_eq!(near_b.keys, c.keys);
    assert!(!near_trace.fallback);

    let pool = Pool::new(6);
    for item in &snapshot {
        pool.insert(item.cost, &item.keys, 0);
    }
    let mut base_first = Vec::new();
    let mut base_second = Vec::new();
    pool.best_pair(&mut base_first, &mut base_second)
        .expect("pool best_pair");
    assert_eq!(base_first, c.keys);
    assert_eq!(base_second, b.keys);
    assert_ne!(base_first, chosen_a.keys);
}

#[test]
fn rank_cutoff_excludes_worse_half_and_includes_ties_at_cutoff() {
    let x = [0.1, 0.1];
    let snapshot = [
        entry(1.0, &[0.2, 0.1]),
        entry(2.0, &[0.25, 0.1]),
        entry(2.0, &[0.7, 0.7]),
        entry(5.0, &[0.99, 0.99]),
    ];
    let (a, b, trace) = select_from_snapshot(
        &snapshot,
        &x,
        10.0,
        NmPairSelector::Complementary(KeyMetric::NormL2),
    )
    .expect("should include cutoff tie and exclude worse half");
    assert_eq!(a.keys, vec![0.2, 0.1]);
    assert_eq!(b.keys, vec![0.7, 0.7]);
    assert_eq!(trace.rank_a, 0);
    assert_eq!(trace.rank_b, 2);
}

#[test]
fn tie_breaking_prefers_lower_cost_then_stable_index() {
    let x = [0.5, 0.5];
    let snapshot = [
        entry(4.0, &[0.4, 0.5]),
        entry(2.0, &[0.6, 0.5]),
        entry(1.0, &[0.5, 0.9]),
        entry(1.0, &[0.5, 0.1]),
    ];
    let (a, b, _) = select_from_snapshot(
        &snapshot,
        &x,
        10.0,
        NmPairSelector::Complementary(KeyMetric::NormL2),
    )
    .expect("equidistant ties should break deterministically");
    assert_eq!(a.keys, vec![0.6, 0.5]);
    assert_eq!(b.keys, vec![0.5, 0.9]);
}

#[test]
fn equal_cost_distinct_keys_remain_eligible_while_exact_key_matches_are_excluded() {
    let x = [0.1, 0.1];
    let snapshot = [
        entry(1.0, &[0.1, 0.1]),
        entry(2.0, &[0.2, 0.1]),
        entry(2.0, &[0.2, 0.1]),
        entry(2.0, &[0.8, 0.8]),
    ];
    let (a, b, trace) = select_from_snapshot(
        &snapshot,
        &x,
        10.0,
        NmPairSelector::Complementary(KeyMetric::NormL2),
    )
    .expect("equal-cost distinct keys must remain eligible");
    assert_eq!(a.keys, vec![0.2, 0.1]);
    assert_eq!(b.keys, vec![0.8, 0.8]);
    assert_ne!(a.keys, x);
    assert_ne!(a.keys, b.keys);
    assert!(!trace.fallback);
}

#[test]
fn degenerate_pools_and_metrics_fall_back_to_baseline() {
    let x = [0.1, 0.1];
    assert!(
        select_from_snapshot(
            &[],
            &x,
            10.0,
            NmPairSelector::Complementary(KeyMetric::NormL2)
        )
        .is_none()
    );
    assert!(
        select_from_snapshot(
            &[entry(1.0, &[0.2, 0.1])],
            &x,
            10.0,
            NmPairSelector::Complementary(KeyMetric::NormL2)
        )
        .is_none()
    );
    assert!(
        select_from_snapshot(
            &[entry(1.0, &[0.2]), entry(2.0, &[0.9])],
            &[0.1],
            10.0,
            NmPairSelector::Complementary(KeyMetric::NormL2)
        )
        .is_none()
    );
    assert!(
        select_from_snapshot(
            &[entry(12.0, &[0.2, 0.1]), entry(15.0, &[0.9, 0.9])],
            &x,
            10.0,
            NmPairSelector::Complementary(KeyMetric::NormL2)
        )
        .is_none()
    );
    assert!(
        select_from_snapshot(
            &[entry(1.0, &[0.2, 0.1]), entry(2.0, &[0.9, 0.9])],
            &[0.0, 0.0],
            10.0,
            NmPairSelector::Complementary(KeyMetric::RawCosine)
        )
        .is_none()
    );
    assert!(
        select_from_snapshot(
            &[entry(1.0, &[0.2, 0.1]), entry(2.0, &[0.3, 0.2])],
            &[0.1, 0.1],
            10.0,
            NmPairSelector::Complementary(KeyMetric::ThresholdHamming)
        )
        .is_none()
    );

    let pool = Pool::new(4);
    pool.insert(12.0, &[0.2, 0.1], 0);
    pool.insert(15.0, &[0.9, 0.9], 0);
    let mut rng = Rng::new(7);
    let mut second = Vec::new();
    let mut third = Vec::new();
    let query = PairQuery {
        x_keys: &x,
        x_cost: 10.0,
        policy: PoolPolicy::Elite,
        selector: NmPairSelector::Complementary(KeyMetric::NormL2),
    };
    let (pair, trace) = select_pair(&pool, query, &mut rng, &mut second, &mut third);
    assert_eq!(pair, Some((12.0, 15.0)));
    assert!(trace.fallback);
    assert!(trace.d_x_a.is_nan());
}

#[test]
fn from_str_parses_all_names_and_rejects_unknown() {
    let cases = [
        ("default", NmPairSelector::Default),
        (
            "complementary_l2",
            NmPairSelector::Complementary(KeyMetric::NormL2),
        ),
        (
            "complementary_cosine",
            NmPairSelector::Complementary(KeyMetric::RawCosine),
        ),
        (
            "complementary_kendall",
            NmPairSelector::Complementary(KeyMetric::KendallRank),
        ),
        (
            "complementary_hamming",
            NmPairSelector::Complementary(KeyMetric::ThresholdHamming),
        ),
        (
            "nearest_better_pair_l2",
            NmPairSelector::NearestBetterPair(KeyMetric::NormL2),
        ),
        (
            "nearest_better_pair_cosine",
            NmPairSelector::NearestBetterPair(KeyMetric::RawCosine),
        ),
        (
            "nearest_better_pair_kendall",
            NmPairSelector::NearestBetterPair(KeyMetric::KendallRank),
        ),
        (
            "nearest_better_pair_hamming",
            NmPairSelector::NearestBetterPair(KeyMetric::ThresholdHamming),
        ),
    ];
    for &(name, expected) in &cases {
        assert_eq!(NmPairSelector::from_str(name).unwrap(), expected);
    }
    let err = NmPairSelector::from_str("bogus_selector").unwrap_err();
    assert!(err.contains("bogus_selector"));
    assert!(err.contains("complementary_"));
}

#[test]
fn nelder_mead_trajectory_is_identical_when_guided_and_baseline_supply_same_pair() {
    let profits = vec![10, 20, 30, 40, 50, 60];
    let weights = vec![5, 10, 15, 20, 25, 30];
    let problem = Knapsack::new(&profits, &weights, 60);

    let x_init = vec![0.10, 0.10, 0.10, 0.10, 0.10, 0.10];
    let a_keys = vec![0.20, 0.80, 0.80, 0.20, 0.20, 0.80];
    let b_keys = vec![0.90, 0.90, 0.10, 0.90, 0.10, 0.10];
    let c_keys = vec![0.15, 0.10, 0.10, 0.10, 0.10, 0.10];
    let d_keys = vec![0.20, 0.10, 0.10, 0.10, 0.10, 0.10];
    let x_cost = problem.evaluate(&x_init);
    let a_cost = problem.evaluate(&a_keys);
    let b_cost = problem.evaluate(&b_keys);
    let c_cost = problem.evaluate(&c_keys);
    let d_cost = problem.evaluate(&d_keys);
    assert!(a_cost < b_cost && b_cost < x_cost && c_cost >= x_cost && d_cost >= x_cost);

    let pool = Pool::new(4);
    pool.insert(a_cost, &a_keys, 0);
    pool.insert(b_cost, &b_keys, 0);
    pool.insert(c_cost, &c_keys, 0);
    pool.insert(d_cost, &d_keys, 0);

    let run_once = |selector: NmPairSelector| {
        let cancel = AtomicBool::new(false);
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(5), 0)
            .with_nelder_mead_budget(Some(20))
            .with_nm_pair_selector(selector);
        let mut rng = Rng::new(42);
        let mut keys = x_init.clone();
        let mut nm = crate::operators::NelderMead::new(PoolPolicy::Elite);
        let cost = nm
            .run_exchange(&mut keys, x_cost, &mut search, &pool, &mut rng)
            .unwrap();
        let stats = nm.last_call_stats().unwrap();
        (cost, keys, search.evaluations(), stats)
    };

    let (base_cost, base_keys, base_evals, base_stats) = run_once(NmPairSelector::Default);
    let (guided_cost, guided_keys, guided_evals, guided_stats) =
        run_once(NmPairSelector::Complementary(KeyMetric::NormL2));

    assert_eq!(base_cost, guided_cost);
    assert_eq!(base_keys, guided_keys);
    assert_eq!(base_evals, guided_evals);
    assert!(base_stats.selection.fallback);
    assert!(!guided_stats.selection.fallback);
    assert_eq!(guided_stats.evaluations, guided_evals);
}
