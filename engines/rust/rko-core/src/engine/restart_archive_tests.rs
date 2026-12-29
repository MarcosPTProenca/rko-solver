//! Unit tests for the bounded diversity-guided restart archive (#271).
//!
//! Objective:
//! - Verify bounded entry/byte storage, overflow handling, validation/deduplication rules,
//!   `TopK` vs `QualityDiversity` retention, and `QualitySparsity` / `TopQuality` / `Uniform`
//!   retrieval with hand-computed fixtures.
//!
//! Technical approach:
//! - Test `RestartArchive` directly without running a full portfolio so every score, tie-break,
//!   eviction, and recent-ID transition is exact and deterministic.
//!
//! Flow (pseudocode):
//! 1. Verify entry/byte ceilings, zero dimension/capacity, and overflow disable cleanly.
//! 2. Verify invalid records, exact duplicates, equal-cost distinct keys, and cost mismatches.
//! 3. Verify `QualityDiversity` protects the best half and retains novel regions.
//! 4. Verify the hand fixture (two dense points near 0.1 vs one isolated point near 0.9),
//!    ties, single-entry, exploration draw, and recent-ID filtering.
//!
//! Important criteria:
//! - No objective callbacks occur during archive admission or retrieval.
//!
//! Inputs/Outputs:
//! - Input: scripted `ArchiveRecord` keys, costs, and `RestartArchiveOptions`.
//! - Output: assertions on `ArchiveStats`, retained entries, and selected seed keys.

use super::*;

fn meta(source: usize, cycle: usize) -> RecordMeta {
    RecordMeta {
        source,
        cycle,
        evaluation: 1,
        feasible: true,
    }
}

fn opts(capacity: usize) -> RestartArchiveOptions {
    RestartArchiveOptions {
        enabled: true,
        capacity,
        exploration_prob: 0.0,
        ..RestartArchiveOptions::default()
    }
}

#[test]
fn byte_budget_and_overflow_disable_without_allocation() {
    let overflow = RestartArchive::new(usize::MAX, opts(64));
    assert_eq!(overflow.stats().effective_capacity, 0);
    assert!(overflow.stats().disabled_by_budget);

    let zero_dim = RestartArchive::new(0, opts(64));
    assert_eq!(zero_dim.stats().effective_capacity, 0);
    assert!(zero_dim.stats().disabled_by_budget);

    let zero_cap = RestartArchive::new(4, opts(0));
    assert_eq!(zero_cap.stats().effective_capacity, 0);
    assert!(!zero_cap.stats().disabled_by_budget);

    let mut tiny_bytes = RestartArchive::new(
        10,
        RestartArchiveOptions {
            max_bytes: 16,
            ..opts(64)
        },
    );
    assert_eq!(tiny_bytes.stats().effective_capacity, 0);
    assert!(tiny_bytes.stats().disabled_by_budget);
    assert!(!tiny_bytes.admit(&[0.5; 10], 1.0, meta(0, 0)));
    assert_eq!(tiny_bytes.stats().rejected_invalid, 1);
}

#[test]
fn validation_deduplication_and_equal_cost_semantics() {
    let mut arch = RestartArchive::new(2, opts(8));
    assert!(!arch.admit(&[0.5], 1.0, meta(0, 0)));
    assert!(!arch.admit(&[0.5, 1.0], 1.0, meta(0, 0)));
    assert!(!arch.admit(&[-0.1, 0.5], 1.0, meta(0, 0)));
    assert!(!arch.admit(&[0.5, f64::NAN], 1.0, meta(0, 0)));
    assert!(!arch.admit(&[0.5, 0.5], f64::INFINITY, meta(0, 0)));
    assert!(!arch.admit(
        &[0.5, 0.5],
        1.0,
        RecordMeta {
            feasible: false,
            ..meta(0, 0)
        }
    ));
    assert_eq!(arch.stats().rejected_invalid, 6);

    assert!(arch.admit(&[0.2, 0.3], 5.0, meta(0, 0)));
    assert!(!arch.admit(&[0.2, 0.3], 5.0, meta(1, 0)));
    assert_eq!(arch.stats().rejected_duplicate, 1);

    assert!(arch.admit(&[0.7, 0.8], 5.0, meta(1, 0)));
    assert!(arch.admit(&[0.2, 0.3], 4.5, meta(2, 0)));
    assert_eq!(arch.entries().len(), 3);
}

#[test]
fn quality_diversity_protects_best_half_and_admits_novel_region() {
    let mut arch = RestartArchive::new(
        2,
        RestartArchiveOptions {
            retention: ArchiveRetention::QualityDiversity,
            novelty_threshold: 0.2,
            ..opts(4)
        },
    );
    assert!(arch.admit(&[0.10, 0.10], 1.0, meta(0, 0)));
    assert!(arch.admit(&[0.11, 0.10], 2.0, meta(0, 0)));
    assert!(arch.admit(&[0.12, 0.10], 3.0, meta(0, 0)));
    assert!(arch.admit(&[0.13, 0.10], 4.0, meta(0, 0)));

    assert!(arch.admit(&[0.90, 0.90], 3.5, meta(1, 0)));
    let keys: Vec<&[f64]> = arch.entries().iter().map(|e| e.keys.as_slice()).collect();
    assert!(keys.contains(&[0.10, 0.10].as_slice()));
    assert!(keys.contains(&[0.11, 0.10].as_slice()));
    assert!(keys.contains(&[0.90, 0.90].as_slice()));
    assert!(!keys.contains(&[0.13, 0.10].as_slice()));
    assert_eq!(arch.stats().evictions, 1);
}

#[test]
fn top_k_retention_keeps_strictly_lowest_costs() {
    let mut arch = RestartArchive::new(
        2,
        RestartArchiveOptions {
            retention: ArchiveRetention::TopK,
            ..opts(2)
        },
    );
    assert!(arch.admit(&[0.1, 0.1], 2.0, meta(0, 0)));
    assert!(arch.admit(&[0.2, 0.2], 3.0, meta(0, 0)));
    assert!(!arch.admit(&[0.9, 0.9], 4.0, meta(0, 0)));
    assert!(arch.admit(&[0.3, 0.3], 1.0, meta(0, 0)));
    let costs: Vec<f64> = arch.entries().iter().map(|e| e.cost).collect();
    assert_eq!(costs, vec![1.0, 2.0]);
}

#[test]
fn hand_fixture_selects_isolated_good_point_over_dense_cluster() {
    let mut arch = RestartArchive::new(
        2,
        RestartArchiveOptions {
            retrieval: ArchiveRetrieval::QualitySparsity,
            quality_weight: 0.4,
            recent_window: 2,
            ..opts(8)
        },
    );
    arch.admit(&[0.10, 0.10], 1.0, meta(0, 0));
    arch.admit(&[0.90, 0.90], 1.05, meta(1, 0));
    arch.admit(&[0.11, 0.10], 1.1, meta(0, 0));
    arch.admit(&[0.105, 0.105], 5.0, meta(2, 0));
    arch.admit(&[0.115, 0.105], 6.0, meta(2, 0));
    arch.admit(&[0.12, 0.10], 7.0, meta(2, 0));

    let mut rng = Rng::new(7);
    let first = arch.select_restart_seeds(&mut rng);
    assert_eq!(first, vec![vec![0.90, 0.90]]);
    assert_eq!(arch.stats().restarts_seeded, 1);

    let second = arch.select_restart_seeds(&mut rng);
    assert_ne!(second, vec![vec![0.90, 0.90]]);
    assert_eq!(arch.stats().restarts_seeded, 2);
}

#[test]
fn exploration_draw_single_entry_and_empty_fallbacks() {
    let mut empty = RestartArchive::new(2, opts(4));
    let mut rng = Rng::new(3);
    assert!(empty.select_restart_seeds(&mut rng).is_empty());
    assert_eq!(empty.stats().restarts_fallback, 1);

    let mut single = RestartArchive::new(2, opts(4));
    single.admit(&[0.4, 0.6], 2.0, meta(0, 0));
    assert_eq!(single.select_restart_seeds(&mut rng), vec![vec![0.4, 0.6]]);

    let mut explore = RestartArchive::new(
        2,
        RestartArchiveOptions {
            exploration_prob: 1.0,
            ..opts(4)
        },
    );
    explore.admit(&[0.4, 0.6], 2.0, meta(0, 0));
    assert!(explore.select_restart_seeds(&mut rng).is_empty());
    assert_eq!(explore.stats().restarts_exploration, 1);
}

#[test]
fn parses_retention_retrieval_and_validates_options() {
    assert_eq!(
        "top_k".parse::<ArchiveRetention>(),
        Ok(ArchiveRetention::TopK)
    );
    assert_eq!(
        "quality_diversity".parse::<ArchiveRetention>(),
        Ok(ArchiveRetention::QualityDiversity)
    );
    assert!("other".parse::<ArchiveRetention>().is_err());

    assert_eq!(
        "quality_sparsity".parse::<ArchiveRetrieval>(),
        Ok(ArchiveRetrieval::QualitySparsity)
    );
    assert_eq!(
        "top_quality".parse::<ArchiveRetrieval>(),
        Ok(ArchiveRetrieval::TopQuality)
    );
    assert_eq!(
        "uniform".parse::<ArchiveRetrieval>(),
        Ok(ArchiveRetrieval::Uniform)
    );
    assert!("other".parse::<ArchiveRetrieval>().is_err());

    let enabled = RestartArchiveOptions {
        enabled: true,
        ..RestartArchiveOptions::default()
    };
    assert!(enabled.validate(1).is_err());
    assert!(enabled.validate(2).is_ok());
    assert!(
        RestartArchiveOptions {
            quality_weight: 1.5,
            ..enabled
        }
        .validate(2)
        .is_err()
    );
    assert!(
        RestartArchiveOptions {
            exploration_prob: -0.1,
            ..enabled
        }
        .validate(2)
        .is_err()
    );
    assert!(
        RestartArchiveOptions {
            novelty_threshold: f64::NAN,
            ..enabled
        }
        .validate(2)
        .is_err()
    );
}
