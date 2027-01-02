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

use crate::pool_credit::{CreditReport, PoolCreditLedger, PublicationStamp};
use crate::rng::Rng;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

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
    credit: Option<Mutex<PoolCreditLedger>>,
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
            credit: None,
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
        self.insert_stamped(cost, keys, source, PublicationStamp::default())
    }

    /// Offers a candidate with the publishing search's stamp; behaves like `insert`.
    ///
    /// When credit recording is enabled, an admitted candidate is also recorded in the
    /// ledger while the write lock is held, so ledger order equals pool order.
    ///
    /// # Arguments
    ///
    /// * `cost` - Objective value; non-finite values are rejected.
    /// * `keys` - Random keys of the candidate.
    /// * `source` - Index of the producing algorithm, also used as the worker index.
    /// * `stamp` - Evaluations and elapsed seconds of the publishing search.
    ///
    /// # Returns
    ///
    /// `(admitted, new_best)`.
    pub fn insert_stamped(
        &self,
        cost: f64,
        keys: &[f64],
        source: usize,
        stamp: PublicationStamp,
    ) -> (bool, bool) {
        if !cost.is_finite() || cost >= f64::from_bits(self.threshold_bits.load(Ordering::Relaxed))
        {
            return (false, false);
        }
        let mut entries = self.entries.write().expect("pool lock poisoned");
        let new_best = entries.first().is_none_or(|entry| cost < entry.cost);
        if !self.make_room(&mut entries, cost, keys) {
            return (false, false);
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
        if let Some(ledger) = &self.credit {
            ledger
                .lock()
                .expect("credit lock poisoned")
                .record(source, cost, stamp);
        }
        (true, new_best)
    }

    /// Frees the slot of a cheaper solution: drops the entry with the same keys or, in a full
    /// pool, the victim of the replacement policy.
    ///
    /// # Returns
    ///
    /// `false`, with the entries unchanged, when the solution is not admitted.
    fn make_room(&self, entries: &mut Vec<Entry>, cost: f64, keys: &[f64]) -> bool {
        if let Some(position) = entries.iter().position(|entry| entry.keys == keys) {
            let cheaper = cost < entries[position].cost;
            if cheaper {
                entries.remove(position);
            }
            return cheaper;
        }
        if entries.len() < self.capacity {
            return true;
        }
        let admitted = cost < entries[entries.len() - 1].cost;
        if admitted {
            let victim = self.victim(entries, cost, keys);
            entries.remove(victim);
        }
        admitted
    }

    /// Starts recording improvement credit for the given workers.
    ///
    /// The baseline is the current best entry, so publications already in the pool (the
    /// initial pool) receive no credit. Call before the searches share the pool.
    ///
    /// # Arguments
    ///
    /// * `algorithms` - Algorithm label of each worker, indexed by the `source` argument.
    pub fn enable_credit(&mut self, algorithms: &[&'static str]) {
        let initial = self.best().map(|entry| entry.cost);
        self.credit = Some(Mutex::new(PoolCreditLedger::new(algorithms, initial)));
    }

    /// Whether admitted candidates are recorded in a credit ledger.
    ///
    /// # Returns
    ///
    /// `true` after `enable_credit`.
    #[must_use]
    pub fn records_credit(&self) -> bool {
        self.credit.is_some()
    }

    /// Snapshot of the credit ledger, when recording is enabled.
    ///
    /// # Returns
    ///
    /// `Some(report)` after `enable_credit`, otherwise `None`.
    #[must_use]
    pub fn credit_report(&self) -> Option<CreditReport> {
        self.credit
            .as_ref()
            .map(|ledger| ledger.lock().expect("credit lock poisoned").report())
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

    /// Copies one random entry whose length matches `out` into `out` and returns its cost.
    ///
    /// # Arguments
    ///
    /// * `rng` - Random source used to pick an entry index uniformly.
    /// * `out` - Caller-owned destination slice receiving the entry's keys.
    ///
    /// # Returns
    ///
    /// The sampled entry's finite cost, or `None` when the pool is empty or the entry has an
    /// incompatible length or non-finite cost.
    pub fn sample_one(&self, rng: &mut Rng, out: &mut [f64]) -> Option<f64> {
        let entries = self.entries.read().expect("pool lock poisoned");
        if entries.is_empty() {
            return None;
        }
        let chosen = &entries[rng.below(entries.len())];
        if chosen.keys.len() != out.len() || !chosen.cost.is_finite() {
            return None;
        }
        out.copy_from_slice(&chosen.keys);
        Some(chosen.cost)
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

    /// Copies up to `limit` top entries whose key length equals `n` into a flat caller buffer.
    ///
    /// # Arguments
    ///
    /// * `limit` - Maximum number of elite entries to copy.
    /// * `n` - Expected key dimension of each entry.
    /// * `out` - Caller-owned flat buffer, cleared and filled with `count * n` keys.
    ///
    /// # Returns
    ///
    /// Number of elite entries copied into `out`.
    pub fn copy_top_keys(&self, limit: usize, n: usize, out: &mut Vec<f64>) -> usize {
        out.clear();
        if limit == 0 {
            return 0;
        }
        let entries = self.entries.read().expect("pool lock poisoned");
        let mut count = 0;
        for entry in entries.iter().take(limit) {
            if entry.keys.len() == n && entry.cost.is_finite() {
                out.extend_from_slice(&entry.keys);
                count += 1;
            }
        }
        count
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
}
