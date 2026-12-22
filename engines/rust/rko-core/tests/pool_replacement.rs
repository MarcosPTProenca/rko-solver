//! Integration contract for the opt-in RKO 3.0 elite replacement policies.
//!
//! Objective:
//! - Check the public `Pool` replacement rules with hand-calculated evictions, ties, zero norms,
//!   invalid costs, exact-key deduplication and concurrent publication.
//!
//! Technical approach:
//! - Build small pools through `Pool::with_policy` and inspect them with `top`, `best` and
//!   `insert` return values, so only the public API is exercised.
//!
//! Flow (pseudocode):
//! 1. Fill a pool of known capacity with a fixed set of costs and keys.
//! 2. Offer one candidate and compare the retained costs with the hand-computed result.
//!
//! Important criteria:
//! - Expected results were computed by hand from the RKO 3.0 scoring rule
//!   (`0.5 * normalized rank + 0.5 * min-max cosine`) and are compared exactly.
//!
//! Inputs/Outputs:
//! - Input: fixed costs, key vectors and policy variants.
//! - Output: retained cost sequences and admission flags.

use rko_core::pool::{Pool, ReplacementPolicy};
use rko_core::rng::Rng;

fn filled(policy: ReplacementPolicy, rows: &[(f64, [f64; 2])]) -> Pool {
    let pool = Pool::with_policy(rows.len(), policy);
    for (cost, keys) in rows {
        pool.insert(*cost, keys, 0);
    }
    pool
}

fn costs(pool: &Pool) -> Vec<f64> {
    pool.top(usize::MAX)
        .iter()
        .map(|entry| entry.cost)
        .collect()
}

/// Hand calculation: capacity 4 protects indices 0 and 1; candidates are indices 2 (cost 3)
/// and 3 (cost 4), with normalized rank 0.5 and 1.0. Against s = [2, 0], index 2 has cosine 1
/// and index 3 has cosine 0. Scores are 0.5 * 0.5 + 0.5 * 1 = 0.75 and 0.5 * 1 + 0 = 0.5, so
/// index 2 is evicted and the retained costs are [1, 2, 2.5, 4].
#[test]
fn rank_cosine_evicts_the_redundant_candidate_by_hand() {
    let pool = filled(
        ReplacementPolicy::RankCosine,
        &[
            (1.0, [5.0, 5.0]),
            (2.0, [6.0, 6.0]),
            (3.0, [1.0, 0.0]),
            (4.0, [0.0, 1.0]),
        ],
    );
    assert_eq!(pool.insert(2.5, &[2.0, 0.0], 1), (true, false));
    assert_eq!(costs(&pool), vec![1.0, 2.0, 2.5, 4.0]);
}

/// Hand calculation: the rank-only score is 0.5 for index 2 and 1.0 for index 3, so index 3
/// (cost 4) is evicted and the retained costs are [1, 2, 2.5, 3].
#[test]
fn rank_only_evicts_the_worst_candidate_by_hand() {
    let pool = filled(
        ReplacementPolicy::RankOnly,
        &[
            (1.0, [5.0, 5.0]),
            (2.0, [6.0, 6.0]),
            (3.0, [1.0, 0.0]),
            (4.0, [0.0, 1.0]),
        ],
    );
    assert_eq!(pool.insert(2.5, &[2.0, 0.0], 1), (true, false));
    assert_eq!(costs(&pool), vec![1.0, 2.0, 2.5, 3.0]);
}

#[test]
fn current_policy_is_unchanged_and_evicts_the_worst() {
    let pool = filled(
        ReplacementPolicy::Current,
        &[
            (1.0, [5.0, 5.0]),
            (2.0, [6.0, 6.0]),
            (3.0, [1.0, 0.0]),
            (4.0, [0.0, 1.0]),
        ],
    );
    assert_eq!(pool.insert(2.5, &[2.0, 0.0], 1), (true, false));
    assert_eq!(costs(&pool), vec![1.0, 2.0, 2.5, 3.0]);
    assert_eq!(Pool::new(4).policy(), ReplacementPolicy::Current);
}

/// Hand calculation: zero candidate keys make every cosine 0, so the similarity term is 1 for
/// all candidates and the rank decides; index 3 (cost 4) is evicted.
#[test]
fn zero_norm_candidate_key_scores_as_neutral_similarity() {
    let pool = filled(
        ReplacementPolicy::RankCosine,
        &[
            (1.0, [5.0, 5.0]),
            (2.0, [6.0, 6.0]),
            (3.0, [1.0, 0.0]),
            (4.0, [0.0, 1.0]),
        ],
    );
    assert_eq!(pool.len(), pool.capacity());
    assert_eq!(pool.insert(2.5, &[0.0, 0.0], 1), (true, false));
    assert_eq!(costs(&pool), vec![1.0, 2.0, 2.5, 3.0]);
}

/// Distinct equal-cost keys keep their arrival order and do not displace the incumbent.
#[test]
fn equal_cost_keys_are_distinct_and_keep_the_incumbent() {
    let pool = filled(
        ReplacementPolicy::RankCosine,
        &[(1.0, [0.1, 0.0]), (2.0, [0.2, 0.0]), (3.0, [0.3, 0.0])],
    );
    assert_eq!(pool.insert(1.0, &[0.0, 0.1], 1), (true, false));
    let entries = pool.top(3);
    assert_eq!(entries[0].keys, [0.1, 0.0]);
    assert_eq!(entries[1].keys, [0.0, 0.1]);
    assert_eq!(entries[1].cost, 1.0);
    assert_eq!(pool.insert(2.0, &[0.0, 0.2], 1), (false, false));
}

#[test]
fn rank_cosine_never_evicts_the_protected_half_or_the_incumbent() {
    let pool = filled(
        ReplacementPolicy::RankCosine,
        &[
            (1.0, [5.0, 5.0]),
            (2.0, [6.0, 6.0]),
            (3.0, [1.0, 0.0]),
            (4.0, [0.0, 1.0]),
        ],
    );
    pool.insert(2.5, &[2.0, 0.0], 1);
    pool.insert(2.6, &[0.0, 2.0], 1);
    assert_eq!(pool.best().unwrap().cost, 1.0);
    assert_eq!(
        pool.top(2).iter().map(|e| e.cost).collect::<Vec<_>>(),
        vec![1.0, 2.0]
    );
}

#[test]
fn exact_key_duplicate_is_still_deduplicated_under_rank_cosine() {
    let pool = filled(
        ReplacementPolicy::RankCosine,
        &[
            (1.0, [5.0, 5.0]),
            (2.0, [6.0, 6.0]),
            (3.0, [1.0, 0.0]),
            (4.0, [0.0, 1.0]),
        ],
    );
    assert_eq!(pool.insert(3.5, &[1.0, 0.0], 1), (false, false));
    assert_eq!(pool.insert(2.9, &[1.0, 0.0], 1), (true, false));
    assert_eq!(costs(&pool), vec![1.0, 2.0, 2.9, 4.0]);
}

#[test]
fn non_finite_costs_are_rejected_under_every_policy() {
    for policy in [
        ReplacementPolicy::Current,
        ReplacementPolicy::RankOnly,
        ReplacementPolicy::RankCosine,
    ] {
        let pool = Pool::with_policy(3, policy);
        pool.insert(1.0, &[0.1], 0);
        assert_eq!(pool.insert(f64::NAN, &[0.2], 0), (false, false));
        assert_eq!(pool.insert(f64::INFINITY, &[0.3], 0), (false, false));
        assert_eq!(pool.insert(f64::NEG_INFINITY, &[0.4], 0), (false, false));
        assert_eq!(costs(&pool), vec![1.0]);
    }
}

/// Hand calculation: capacity 6 gives candidates 3, 4, 5 with normalized ranks 1/3, 2/3, 1 and
/// cosines 1, 0, 1/3 to s = [2, 0, 0]. Scores are 2/3, 1/3 and 2/3, a tie between index 3 and
/// index 5; the first candidate (index 3, cost 4) is evicted.
#[test]
fn equal_scores_resolve_to_the_first_candidate() {
    let pool = Pool::with_policy(6, ReplacementPolicy::RankCosine);
    let rows: [(f64, [f64; 3]); 6] = [
        (1.0, [5.0, 5.0, 5.0]),
        (2.0, [6.0, 6.0, 6.0]),
        (3.0, [7.0, 7.0, 7.0]),
        (4.0, [1.0, 0.0, 0.0]),
        (5.0, [0.0, 1.0, 0.0]),
        (6.0, [1.0, 2.0, 2.0]),
    ];
    for (cost, keys) in rows {
        pool.insert(cost, &keys, 0);
    }
    assert_eq!(pool.insert(2.5, &[2.0, 0.0, 0.0], 1), (true, false));
    assert_eq!(costs(&pool), vec![1.0, 2.0, 2.5, 3.0, 5.0, 6.0]);
}

#[test]
fn parses_policy_names_and_rejects_unknown_ones() {
    assert_eq!(
        "current".parse::<ReplacementPolicy>(),
        Ok(ReplacementPolicy::Current)
    );
    assert_eq!(
        "rank".parse::<ReplacementPolicy>(),
        Ok(ReplacementPolicy::RankOnly)
    );
    assert_eq!(
        "rank_cosine".parse::<ReplacementPolicy>(),
        Ok(ReplacementPolicy::RankCosine)
    );
    assert!("fallback".parse::<ReplacementPolicy>().is_err());
}

/// Concurrent publishers expose sorted, valid key/cost snapshots and retain a strict best.
#[test]
fn concurrent_rank_cosine_inserts_preserve_invariants() {
    let pool = Pool::with_policy(10, ReplacementPolicy::RankCosine);
    assert_eq!(pool.insert(0.0, &[0.0, 0.5], 0), (true, true));
    std::thread::scope(|scope| {
        for thread in 0..4_u32 {
            let pool = &pool;
            scope.spawn(move || {
                let mut rng = Rng::new(u64::from(thread));
                for _ in 0..32 {
                    for _ in 0..64 {
                        let key = [rng.f64(), rng.f64()];
                        pool.insert(key[0], &key, thread as usize);
                    }
                    let entries = pool.top(100);
                    assert!(entries.len() <= 10);
                    assert_eq!(entries[0].keys, [0.0, 0.5]);
                    assert!(entries.windows(2).all(|pair| pair[0].cost <= pair[1].cost));
                    assert!(
                        entries
                            .iter()
                            .all(|entry| entry.cost.to_bits() == entry.keys[0].to_bits())
                    );
                }
            });
        }
    });
    assert_eq!(pool.len(), 10);
}
