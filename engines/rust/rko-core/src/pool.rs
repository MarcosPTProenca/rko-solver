//! Shared elite solution pool.
//!
//! Objective:
//! - Let concurrent searches exchange their best distinct chromosomes cheaply.
//!
//! Technical approach:
//! - A bounded, cost-sorted vector behind an `RwLock`; searches mostly read two
//!   random entries (Nelder-Mead) and rarely write.
//! - An atomic holds the cost an entry must beat to be admitted, so non-improving
//!   inserts return without touching the lock.
//! - Identical chromosomes are deduplicated; a strictly better observation replaces
//!   the retained one.
//! - Opt-in `ReplacementPolicy::RankOnly` and `ReplacementPolicy::RankCosine` (RKO 3.0,
//!   `Method.h` `UpdatePoolSolutions`) evict from the worse half only: the score is the
//!   normalized cost rank, optionally averaged with the min-max rescaled cosine similarity
//!   of the key vectors. Cosine measures key direction, not decoded-solution distance.
//!
//! Flow (pseudocode):
//! 1. Reject a non-finite cost or a candidate that cannot beat the admission threshold.
//! 2. Under the write lock, drop or replace an identical chromosome.
//! 3. When full, remove the policy victim (last entry for `Current`; highest-scoring worse-half
//!    candidate otherwise), then insert in cost order.
//!
//! Important criteria:
//! - Entries are always sorted by ascending cost and bounded by `capacity`.
//! - The RKO 3.0 policies never evict the best `len / 2` entries; a zero-norm key has cosine 0;
//!   equal scores keep the first candidate.
//! - Costs must be finite; keys are validated by `Search`.
//!
//! Inputs/Outputs:
//! - Input: cost, key slice and a producing-algorithm index.
//! - Output: admission flag, sampled pairs and the current best entry.

use crate::rng::Rng;
use std::str::FromStr;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Victim selection when a full pool admits a better candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplacementPolicy {
    /// Evict the worst entry (the original policy, the default).
    #[default]
    Current,
    /// Evict the worst candidate of the worse half by cost rank alone.
    RankOnly,
    /// Evict the candidate of the worse half maximizing `0.5 * rank + 0.5 * similarity`.
    RankCosine,
}

impl FromStr for ReplacementPolicy {
    type Err = String;

    /// Parses `current`, `rank` or `rank_cosine`.
    ///
    /// # Arguments
    ///
    /// * `text` - Policy name.
    ///
    /// # Returns
    ///
    /// The matching policy.
    ///
    /// # Errors
    ///
    /// Returns the rejected name when it is not a known policy.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "current" => Ok(Self::Current),
            "rank" => Ok(Self::RankOnly),
            "rank_cosine" => Ok(Self::RankCosine),
            other => Err(format!(
                "unknown pool replacement policy {other:?}; use current, rank or rank_cosine"
            )),
        }
    }
}

/// One retained elite chromosome.
#[derive(Clone, Debug)]
pub struct Entry {
    /// Objective value.
    pub cost: f64,
    /// Random keys.
    pub keys: Vec<f64>,
    /// Index of the algorithm that produced the entry.
    pub source: usize,
}

/// Thread-safe fixed-capacity pool of distinct elite chromosomes.
#[derive(Debug)]
pub struct Pool {
    capacity: usize,
    policy: ReplacementPolicy,
    entries: RwLock<Vec<Entry>>,
    threshold_bits: AtomicU64,
}

impl Pool {
    /// Creates an empty pool with the original replacement policy.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of retained entries, at least one.
    ///
    /// # Panics
    ///
    /// Panics when `capacity` is zero.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self::with_policy(capacity, ReplacementPolicy::Current)
    }

    /// Creates an empty pool with the given replacement policy.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of retained entries, at least one.
    /// * `policy` - Victim selection used when a full pool admits a better candidate.
    ///
    /// # Panics
    ///
    /// Panics when `capacity` is zero.
    #[must_use]
    pub fn with_policy(capacity: usize, policy: ReplacementPolicy) -> Self {
        assert!(capacity >= 1, "pool capacity must be positive");
        Self {
            capacity,
            policy,
            entries: RwLock::new(Vec::with_capacity(capacity + 1)),
            threshold_bits: AtomicU64::new(f64::INFINITY.to_bits()),
        }
    }

    /// Replacement policy in effect.
    #[must_use]
    pub fn policy(&self) -> ReplacementPolicy {
        self.policy
    }

    /// Configured capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current occupancy.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.read().expect("pool lock poisoned").len()
    }

    /// Whether the pool holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Offers a candidate; returns whether it was admitted and whether it is a new best.
    ///
    /// # Arguments
    ///
    /// * `cost` - Objective value; non-finite values are rejected.
    /// * `keys` - Random keys of the candidate.
    /// * `source` - Index of the producing algorithm.
    ///
    /// # Returns
    ///
    /// `(admitted, new_best)`.
    pub fn insert(&self, cost: f64, keys: &[f64], source: usize) -> (bool, bool) {
        if !cost.is_finite() || cost >= f64::from_bits(self.threshold_bits.load(Ordering::Relaxed))
        {
            return (false, false);
        }
        let mut entries = self.entries.write().expect("pool lock poisoned");
        if let Some(position) = entries.iter().position(|entry| entry.keys == keys) {
            if cost >= entries[position].cost {
                return (false, false);
            }
            entries.remove(position);
        }
        if entries.len() >= self.capacity && cost >= entries[entries.len() - 1].cost {
            return (false, false);
        }
        let new_best = entries.first().is_none_or(|entry| cost < entry.cost);
        if entries.len() >= self.capacity {
            let victim = self.victim(&entries, cost, keys);
            entries.remove(victim);
        }
        let slot = entries.partition_point(|entry| entry.cost <= cost);
        entries.insert(
            slot,
            Entry {
                cost,
                keys: keys.to_vec(),
                source,
            },
        );
        let threshold = if entries.len() >= self.capacity {
            entries[entries.len() - 1].cost
        } else {
            f64::INFINITY
        };
        self.threshold_bits
            .store(threshold.to_bits(), Ordering::Relaxed);
        (true, new_best)
    }

    /// Chooses the index of the entry to evict from a full, sorted pool.
    ///
    /// # Arguments
    ///
    /// * `entries` - Full pool sorted by ascending cost, with at least one entry.
    /// * `cost` - Cost of the admitted candidate; entries from its slot onward are worse.
    /// * `keys` - Keys of the admitted candidate.
    ///
    /// # Returns
    ///
    /// Index of the victim. `Current` returns the last index. The RKO 3.0 policies score only
    /// the worse half `entries[len / 2..]` among entries worse than the candidate and return
    /// the highest-scoring one, the first one on ties.
    fn victim(&self, entries: &[Entry], cost: f64, keys: &[f64]) -> usize {
        if self.policy == ReplacementPolicy::Current {
            return entries.len() - 1;
        }
        let len = entries.len();
        let start = len / 2;
        let first = entries
            .partition_point(|entry| entry.cost <= cost)
            .max(start);
        let count = len - start;
        let use_cosine = self.policy == ReplacementPolicy::RankCosine;
        let sims: Vec<f64> = if use_cosine {
            entries[first..]
                .iter()
                .map(|entry| cosine(keys, &entry.keys))
                .collect()
        } else {
            Vec::new()
        };
        let (sim_min, sim_max) = sims
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &sim| {
                (lo.min(sim), hi.max(sim))
            });
        let mut victim = len - 1;
        let mut best_score = f64::NEG_INFINITY;
        for index in first..len {
            let rank = (index - start + 1) as f64 / count as f64;
            let score = if use_cosine {
                let sim = sims[index - first];
                let sim_norm = if sim_max > sim_min {
                    (sim - sim_min) / (sim_max - sim_min)
                } else {
                    1.0
                };
                0.5 * rank + 0.5 * sim_norm
            } else {
                rank
            };
            if score > best_score {
                best_score = score;
                victim = index;
            }
        }
        victim
    }

    /// Copies two distinct random entries into the supplied buffers.
    ///
    /// Returns their costs, or `None` when fewer than two entries exist.
    pub fn sample_pair(
        &self,
        rng: &mut Rng,
        first: &mut Vec<f64>,
        second: &mut Vec<f64>,
    ) -> Option<(f64, f64)> {
        let entries = self.entries.read().expect("pool lock poisoned");
        if entries.len() < 2 {
            return None;
        }
        let a = rng.below(entries.len());
        let mut b = rng.below(entries.len() - 1);
        if b >= a {
            b += 1;
        }
        first.clear();
        first.extend_from_slice(&entries[a].keys);
        second.clear();
        second.extend_from_slice(&entries[b].keys);
        Some((entries[a].cost, entries[b].cost))
    }

    /// Copies the two best entries into the supplied buffers.
    ///
    /// Returns their costs, or `None` when fewer than two entries exist.
    pub fn best_pair(&self, first: &mut Vec<f64>, second: &mut Vec<f64>) -> Option<(f64, f64)> {
        let entries = self.entries.read().expect("pool lock poisoned");
        if entries.len() < 2 {
            return None;
        }
        first.clear();
        first.extend_from_slice(&entries[0].keys);
        second.clear();
        second.extend_from_slice(&entries[1].keys);
        Some((entries[0].cost, entries[1].cost))
    }

    /// Returns clones of the top `limit` entries.
    #[must_use]
    pub fn top(&self, limit: usize) -> Vec<Entry> {
        let entries = self.entries.read().expect("pool lock poisoned");
        entries.iter().take(limit).cloned().collect()
    }

    /// Returns a clone of the best entry.
    #[must_use]
    pub fn best(&self) -> Option<Entry> {
        self.entries
            .read()
            .expect("pool lock poisoned")
            .first()
            .cloned()
    }
}

/// Cosine similarity of two key vectors, 0 when either has zero norm.
///
/// # Arguments
///
/// * `a` - First key vector.
/// * `b` - Second key vector, compared over the shorter common length.
///
/// # Returns
///
/// Similarity in `[-1, 1]`, or 0 for a zero norm or a non-finite result.
fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut dot, mut norm_a, mut norm_b) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    let sim = dot / (norm_a.sqrt() * norm_b.sqrt());
    if sim.is_finite() {
        sim.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_sorted_bounded_distinct() {
        let pool = Pool::new(3);
        assert_eq!(pool.insert(5.0, &[0.1], 0), (true, true));
        assert_eq!(pool.insert(3.0, &[0.2], 0), (true, true));
        assert_eq!(pool.insert(4.0, &[0.3], 1), (true, false));
        assert_eq!(pool.insert(6.0, &[0.4], 1), (false, false));
        assert_eq!(pool.insert(3.5, &[0.5], 1), (true, false));
        let costs: Vec<f64> = pool.top(10).iter().map(|entry| entry.cost).collect();
        assert_eq!(costs, vec![3.0, 3.5, 4.0]);
        assert_eq!(pool.len(), 3);
    }

    #[test]
    fn identical_chromosome_only_improves() {
        let pool = Pool::new(3);
        pool.insert(5.0, &[0.1], 0);
        assert_eq!(pool.insert(5.0, &[0.1], 1), (false, false));
        assert_eq!(pool.insert(4.0, &[0.1], 1), (true, true));
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.best().unwrap().cost, 4.0);
    }

    #[test]
    fn equal_cost_distinct_chromosomes_coexist() {
        let pool = Pool::new(3);
        pool.insert(5.0, &[0.1], 0);
        assert_eq!(pool.insert(5.0, &[0.2], 0), (true, false));
        assert_eq!(pool.len(), 2);
    }

    #[test]
    fn sample_pair_needs_two_and_returns_distinct() {
        let pool = Pool::new(4);
        let mut rng = Rng::new(1);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        pool.insert(1.0, &[0.1], 0);
        assert!(pool.sample_pair(&mut rng, &mut a, &mut b).is_none());
        pool.insert(2.0, &[0.2], 0);
        for _ in 0..50 {
            let (cost_a, cost_b) = pool.sample_pair(&mut rng, &mut a, &mut b).unwrap();
            assert_ne!(cost_a, cost_b);
            assert_ne!(a, b);
        }
    }

    #[test]
    fn concurrent_inserts_preserve_invariants() {
        let pool = Pool::new(10);
        std::thread::scope(|scope| {
            for thread in 0..4_u32 {
                let pool = &pool;
                scope.spawn(move || {
                    let mut rng = Rng::new(u64::from(thread));
                    for _ in 0..2_000 {
                        let key = rng.f64();
                        pool.insert(key, &[key], thread as usize);
                    }
                });
            }
        });
        let entries = pool.top(100);
        assert_eq!(entries.len(), 10);
        assert!(entries.windows(2).all(|pair| pair[0].cost <= pair[1].cost));
    }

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

    #[test]
    fn rank_cosine_evicts_the_redundant_candidate_by_hand() {
        // capacity 4 -> protected half = indices 0,1; candidates 2 (cost 3) and 3 (cost 4).
        // costRank: idx2 = 0.5, idx3 = 1.0. Cosine to s=[1,0]: idx2 [1,0] -> 1, idx3 [0,1] -> 0.
        // scores: idx2 = 0.5*0.5 + 0.5*1 = 0.75, idx3 = 0.5*1 + 0.5*0 = 0.5 -> evict idx2.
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

    #[test]
    fn zero_norm_candidate_key_scores_as_neutral_similarity() {
        // A zero candidate key has cosine 0 for every pair, so similarity carries no signal and
        // the rank term decides: the worst candidate is evicted, as in the rank-only policy.
        let pool = filled(
            ReplacementPolicy::RankCosine,
            &[
                (1.0, [5.0, 5.0]),
                (2.0, [6.0, 6.0]),
                (3.0, [0.0, 0.0]),
                (4.0, [0.0, 0.0]),
            ],
        );
        assert_eq!(pool.insert(2.5, &[2.0, 0.0], 1), (true, false));
        assert_eq!(costs(&pool), vec![1.0, 2.0, 2.5, 3.0]);
    }

    #[test]
    fn zero_norm_candidate_key_is_never_nan() {
        let pool = filled(
            ReplacementPolicy::RankCosine,
            &[
                (1.0, [5.0, 5.0]),
                (2.0, [6.0, 6.0]),
                (3.0, [0.0, 0.0]),
                (4.0, [0.0, 0.0]),
            ],
        );
        assert_eq!(pool.insert(0.0, &[0.0, 0.0], 1), (true, true));
        assert!(costs(&pool).iter().all(|cost| cost.is_finite()));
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

    #[test]
    fn equal_scores_resolve_to_the_first_candidate() {
        // capacity 6 -> candidates 3,4,5 with costRank 1/3, 2/3, 1. Cosines to s=[1,0,0]: 1, 0, 1/3.
        // scores: idx3 = 1/6 + 1/2 = 2/3, idx4 = 1/3, idx5 = 1/2 + 1/6 = 2/3 -> tie, first wins.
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

    #[test]
    fn concurrent_rank_cosine_inserts_preserve_invariants() {
        let pool = Pool::with_policy(10, ReplacementPolicy::RankCosine);
        std::thread::scope(|scope| {
            for thread in 0..4_u32 {
                let pool = &pool;
                scope.spawn(move || {
                    let mut rng = Rng::new(u64::from(thread));
                    for _ in 0..2_000 {
                        let key = [rng.f64(), rng.f64()];
                        pool.insert(key[0], &key, thread as usize);
                    }
                });
            }
        });
        let entries = pool.top(100);
        assert_eq!(entries.len(), 10);
        assert!(entries.windows(2).all(|pair| pair[0].cost <= pair[1].cost));
    }
}
