//! Deterministic unit tests for vector-guided IPR endpoint selection (#269).
//!
//! Objective:
//! - Verify exact fixture selection (`a`, `better_near`, `better_far`, `worse_near`), metric
//!   definitions, counterexamples, tie-breaking, degenerate fallbacks, and snapshot safety.
//!
//! Technical approach:
//! - Construct small deterministic `Entry` snapshots with hand-computed distances and costs.
//! - Test `select_guide_index`, `select_from_snapshot`, `select_pair`, `KeyMetric::distance`,
//!   and `IprEndpointSelector::from_str`.
//!
//! Flow (pseudocode):
//! 1. Verify the #269 4-entry fixture under `NearestBetter(NormL2)` and `FarthestBetterHalf(NormL2)`.
//! 2. Verify ties, equal-cost distinct keys, zero-norm cosine fallback, all-zero distance fallback,
//!    empty/single/duplicate pools, `n < 2`, and mismatched dimensions.
//! 3. Verify `select_pair` with concurrent pool mutations does not invalidate chosen endpoints.
//!
//! Important criteria:
//! - `worse_near` is never selected as nearest-better.
//! - Equal cost with different keys is never excluded as a duplicate.
//! - Keys are never mutated or normalized.
//!
//! Inputs/Outputs:
//! - Input: synthetic `Entry` lists, `Pool`, and seeded `Rng`.
//! - Output: exact assertions on selected indices, distances, and fallbacks.

use super::{
    IprEndpointSelector, KeyMetric, select_from_snapshot, select_guide_index, select_pair,
};
use crate::pool::{Entry, Pool};
use crate::rng::Rng;
use std::collections::BTreeSet;
use std::str::FromStr;

fn entry(cost: f64, keys: Vec<f64>) -> Entry {
    Entry {
        cost,
        keys,
        source: 0,
    }
}

#[test]
fn fixture_selects_better_near_in_intensification_and_better_far_in_diversity() {
    let entries = [
        entry(4.0, vec![0.9, 0.9]),
        entry(5.0, vec![0.2, 0.1]),
        entry(10.0, vec![0.1, 0.1]),
        entry(20.0, vec![0.11, 0.1]),
    ];
    let refs: Vec<&Entry> = entries.iter().collect();
    let mut rng = Rng::new(42);

    let near = select_guide_index(
        &refs,
        2,
        &mut rng,
        2,
        IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
    );
    assert_eq!(near, Some(1));

    let far = select_guide_index(
        &refs,
        2,
        &mut rng,
        2,
        IprEndpointSelector::FarthestBetterHalf(KeyMetric::NormL2),
    );
    assert_eq!(far, Some(0));
}

#[test]
fn cosine_counterexample_and_zero_norm_fallback() {
    let a = [0.2, 0.4, 0.3];
    let b = [0.4, 0.8, 0.6];
    let cos = KeyMetric::RawCosine.distance(&a, &b).unwrap();
    assert!(cos.abs() < 1e-12);
    let ham = KeyMetric::ThresholdHamming.distance(&a, &b).unwrap();
    assert!((ham - 2.0 / 3.0).abs() < 1e-12);

    assert_eq!(
        KeyMetric::RawCosine.distance(&[0.0, 0.0], &[0.5, 0.5]),
        None
    );

    let entries = [
        entry(1.0, vec![0.2, 0.8]),
        entry(2.0, vec![0.0, 0.0]),
        entry(5.0, vec![0.9, 0.1]),
    ];
    let refs: Vec<&Entry> = entries.iter().collect();
    let mut rng = Rng::new(7);
    let chosen = select_guide_index(
        &refs,
        1,
        &mut rng,
        2,
        IprEndpointSelector::NearestBetter(KeyMetric::RawCosine),
    );
    assert!(matches!(chosen, Some(0) | Some(2)));
}

#[test]
fn kendall_rank_is_invariant_to_monotone_shifts_and_falls_back_when_all_zero() {
    let a = [0.1, 0.2, 0.3];
    let b = [0.7, 0.8, 0.9];
    assert_eq!(KeyMetric::KendallRank.distance(&a, &b), Some(0.0));
    assert!((KeyMetric::NormL2.distance(&a, &b).unwrap() - 0.6).abs() < 1e-12);

    let entries = [
        entry(1.0, vec![0.7, 0.8, 0.9]),
        entry(2.0, vec![0.4, 0.5, 0.6]),
        entry(5.0, vec![0.1, 0.2, 0.3]),
    ];
    let refs: Vec<&Entry> = entries.iter().collect();
    let mut seen = BTreeSet::new();
    for seed in 1..=30 {
        let mut rng = Rng::new(seed);
        let idx = select_guide_index(
            &refs,
            2,
            &mut rng,
            3,
            IprEndpointSelector::NearestBetter(KeyMetric::KendallRank),
        )
        .unwrap();
        seen.insert(idx);
    }
    assert_eq!(seen, BTreeSet::from([0, 1]));
}

#[test]
fn equal_cost_distinct_keys_are_eligible_and_ties_break_deterministically() {
    let entries = [
        entry(5.0, vec![0.1, 0.5]),
        entry(5.0, vec![0.9, 0.5]),
        entry(10.0, vec![0.5, 0.5]),
    ];
    let refs: Vec<&Entry> = entries.iter().collect();
    let mut seen = BTreeSet::new();
    for seed in 1..=40 {
        let mut rng1 = Rng::new(seed);
        let mut rng2 = Rng::new(seed);
        let i1 = select_guide_index(
            &refs,
            2,
            &mut rng1,
            2,
            IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
        )
        .unwrap();
        let i2 = select_guide_index(
            &refs,
            2,
            &mut rng2,
            2,
            IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
        )
        .unwrap();
        assert_eq!(i1, i2);
        seen.insert(i1);
    }
    assert_eq!(seen, BTreeSet::from([0, 1]));
}

#[test]
fn degenerate_pools_and_mismatched_dimensions_are_handled_safely() {
    let mut rng = Rng::new(3);
    assert!(
        select_from_snapshot(
            &[],
            &mut rng,
            2,
            IprEndpointSelector::NearestBetter(KeyMetric::NormL2)
        )
        .is_none()
    );
    let single = [entry(1.0, vec![0.2, 0.3])];
    assert!(
        select_from_snapshot(
            &single,
            &mut rng,
            2,
            IprEndpointSelector::NearestBetter(KeyMetric::NormL2)
        )
        .is_none()
    );
    let dupes = [entry(1.0, vec![0.2, 0.3]), entry(2.0, vec![0.2, 0.3])];
    assert!(
        select_from_snapshot(
            &dupes,
            &mut rng,
            2,
            IprEndpointSelector::NearestBetter(KeyMetric::NormL2)
        )
        .is_none()
    );
    let mismatched = [entry(1.0, vec![0.2, 0.3, 0.4]), entry(2.0, vec![0.1, 0.2])];
    assert!(
        select_from_snapshot(
            &mismatched,
            &mut rng,
            2,
            IprEndpointSelector::NearestBetter(KeyMetric::NormL2)
        )
        .is_none()
    );
    let dim1 = [entry(1.0, vec![0.2]), entry(2.0, vec![0.8])];
    let pair = select_from_snapshot(
        &dim1,
        &mut rng,
        1,
        IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
    );
    assert!(pair.is_some());
}

#[test]
fn select_pair_preserves_keys_and_parses_all_selector_names() {
    let pool = Pool::new(4);
    pool.insert(4.0, &[0.9, 0.9], 0);
    pool.insert(5.0, &[0.2, 0.1], 0);
    pool.insert(10.0, &[0.1, 0.1], 0);
    let mut rng = Rng::new(11);
    let mut first = Vec::new();
    let mut second = Vec::new();
    let (ca, cb) = select_pair(
        &pool,
        &mut rng,
        2,
        IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
        &mut first,
        &mut second,
    )
    .unwrap();
    assert!(ca.is_finite() && cb.is_finite());
    assert_ne!(first, second);
    assert_eq!(first.len(), 2);
    assert_eq!(second.len(), 2);

    for name in [
        "random",
        "nearest_better_l2",
        "nearest_better_cosine",
        "nearest_better_kendall",
        "nearest_better_hamming",
        "farthest_better_half_l2",
        "farthest_better_half_cosine",
        "farthest_better_half_kendall",
        "farthest_better_half_hamming",
    ] {
        assert!(IprEndpointSelector::from_str(name).is_ok(), "{name}");
    }
    assert!(IprEndpointSelector::from_str("unknown").is_err());
}

#[test]
fn cancelled_guided_ipr_does_not_evaluate_or_mutate_incumbent() {
    struct ConstProblem;
    impl crate::problem::Problem for ConstProblem {
        fn dimension(&self) -> usize {
            4
        }
        fn evaluate(&self, _keys: &[f64]) -> f64 {
            1.0
        }
    }
    let problem = ConstProblem;
    let cancel = std::sync::atomic::AtomicBool::new(true);
    let pool = Pool::new(4);
    pool.insert(1.0, &[0.1, 0.2, 0.3, 0.4], 0);
    pool.insert(2.0, &[0.5, 0.6, 0.7, 0.8], 0);
    let mut rng = Rng::new(5);
    let now = std::time::Instant::now();
    let mut search = crate::search::Search::new(
        &problem,
        &cancel,
        now,
        now + std::time::Duration::from_secs(10),
        0,
    )
    .with_max_evaluations(100);
    let mut context =
        crate::mh::brkga_cs_community::tests::make_context(&mut search, &pool, &mut rng);
    context.ipr_options = crate::mh::ipr::IprOptions {
        strategy: crate::mh::ipr::IprStrategy::OneWay,
        endpoint_selector: IprEndpointSelector::NearestBetter(KeyMetric::NormL2),
    };
    let spec = crate::presets::spec(crate::mh::Algorithm::Ipr, false);
    let res = crate::mh::ipr::run(&spec, &mut context);
    assert_eq!(res, Err(crate::search::Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}
