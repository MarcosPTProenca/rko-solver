//! Random-key move operators, tabu memory and adaptive move weights for Tabu Search.
//!
//! Objective:
//! - Provide the five RKO 3.0 random-key move families, the per-key tabu expiration table, and
//!   the 20-iteration adaptive roulette-wheel move weights without hot-loop allocations.
//!
//! Technical approach:
//! - `apply_move` mutates a caller-owned neighbor slice in place and records changed indices into
//!   a reusable buffer for `Swap`, `Insert`, `Block`, `Reassign` and `Mirror`.
//! - `TabuMemory` stores the iteration at which each key expires; `MoveWeights` updates weights
//!   every `SEGMENT` (20) iterations with exponential smoothing (`REACTION = 0.1`, floor `0.05`).
//!
//! Flow (pseudocode):
//! 1. Sort current key indices into a reusable `order` vector.
//! 2. Draw a `MoveKind` from `MoveWeights` and apply it in place with `apply_move`.
//! 3. Check `TabuMemory::is_tabu` on the changed indices; mark accepted changes via `forbid`.
//! 4. Accumulate move scores and call `MoveWeights::finish_iteration` each iteration.
//!
//! Important criteria:
//! - Every move keeps all keys finite and strictly in `[0, 1)`.
//! - Zero heap allocations in the hot loop once buffers are sized to `n`.
//!
//! Inputs/Outputs:
//! - Input: key slices, sorted index order, `Rng`, iteration counters and scores.
//! - Output: mutated keys, changed key indices, tabu checks and updated move weights.

pub use super::de::reflect_key;
use crate::rng::Rng;

/// Number of random-key move families in adaptive Tabu Search.
pub const NUM_MOVES: usize = 5;

/// Iterations per adaptive weight update segment (`TS_SEGMENT`).
pub const SEGMENT: usize = 20;

/// Reaction factor of exponential weight smoothing (`TS_REACTION`).
pub const REACTION: f64 = 0.1;

/// Lower bound on any move family weight (`TS_MIN_WEIGHT`).
pub const MIN_WEIGHT: f64 = 0.05;

/// Score awarded when the applied move yields a new global best (`TS_SCORE_BEST`).
pub const SCORE_BEST: f64 = 33.0;

/// Score awarded when the applied move improves the current solution (`TS_SCORE_BETTER`).
pub const SCORE_BETTER: f64 = 9.0;

/// Score awarded when the applied move does not improve the current solution (`TS_SCORE_APPLIED`).
pub const SCORE_APPLIED: f64 = 1.0;

/// Maximum reversed block length as a fraction of dimension (`TS_BLOCK_MAX_FRAC`).
pub const BLOCK_MAX_FRAC: f64 = 0.2;

/// Maximum perturbation step of the local reassign move (`TS_STEP`).
pub const STEP: f64 = 0.1;

/// Maximum tabu tenure as a fraction of dimension (`TS_MAX_TENURE_FRAC`).
pub const MAX_TENURE_FRAC: f64 = 0.25;

/// Largest key value strictly below one used when reflection or midpoint hits one.
const JUST_BELOW_ONE: f64 = 0.999_999;

/// The five random-key move families of RKO 3.0 Tabu Search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    /// Exchange the values of two keys.
    Swap = 0,
    /// Set one key to the midpoint of a gap in the sorted key order.
    Insert = 1,
    /// Reverse the values of a contiguous range of keys in the sorted order.
    Block = 2,
    /// Reassign one key uniformly or by a reflected local step.
    Reassign = 3,
    /// Flip one key around 0.5 (`1 - key`).
    Mirror = 4,
}

impl MoveKind {
    /// Converts a zero-based index in `0..NUM_MOVES` into its `MoveKind`.
    #[must_use]
    pub fn from_index(index: usize) -> Self {
        match index {
            0 => Self::Swap,
            1 => Self::Insert,
            2 => Self::Block,
            3 => Self::Reassign,
            _ => Self::Mirror,
        }
    }

    /// Returns the zero-based table index of this move family.
    #[inline]
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Sorts key indices `0..keys.len()` by ascending key value with deterministic index tie-breaking.
///
/// # Arguments
///
/// * `keys` - Current random-key vector.
/// * `order` - Reusable destination buffer overwritten with sorted indices.
pub fn sort_key_order(keys: &[f64], order: &mut Vec<usize>) {
    order.clear();
    order.extend(0..keys.len());
    order.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));
}

/// Applies one random-key move to `keys` in place and records changed indices in `changed`.
///
/// # Arguments
///
/// * `kind` - Move family to apply.
/// * `keys` - Neighbor vector modified in place.
/// * `order` - Indices of the base solution sorted by ascending key value.
/// * `rng` - Private random stream.
/// * `changed` - Reusable destination buffer receiving indices modified by the move.
pub fn apply_move(
    kind: MoveKind,
    keys: &mut [f64],
    order: &[usize],
    rng: &mut Rng,
    changed: &mut Vec<usize>,
) {
    changed.clear();
    match kind {
        MoveKind::Swap => apply_swap(keys, rng, changed),
        MoveKind::Insert => apply_insert(keys, order, rng, changed),
        MoveKind::Block => apply_block(keys, order, rng, changed),
        MoveKind::Reassign => apply_reassign(keys, rng, changed),
        MoveKind::Mirror => apply_mirror(keys, rng, changed),
    }
}

/// Exchanges the values of two distinct keys (or key 0 with itself when `n == 1`).
fn apply_swap(keys: &mut [f64], rng: &mut Rng, changed: &mut Vec<usize>) {
    let n = keys.len();
    let i = rng.below(n);
    let mut j = rng.below(n);
    while i == j && n > 1 {
        j = rng.below(n);
    }
    keys.swap(i, j);
    changed.push(i);
    if j != i {
        changed.push(j);
    }
}

/// Moves one random key to the midpoint of a gap in the sorted order.
fn apply_insert(keys: &mut [f64], order: &[usize], rng: &mut Rng, changed: &mut Vec<usize>) {
    let n = keys.len();
    let i = rng.below(n);
    let rank = rng.range_inclusive(0, n);
    let lower = if rank == 0 {
        0.0
    } else {
        keys[order[rank - 1]]
    };
    let upper = if rank == n { 1.0 } else { keys[order[rank]] };
    let mut value = 0.5 * (lower + upper);
    if value >= 1.0 {
        value = JUST_BELOW_ONE;
    }
    keys[i] = value;
    changed.push(i);
}

/// Reverses the key values of a contiguous slice of `order` of length in `[2, max(2, 0.2*n)]`.
fn apply_block(keys: &mut [f64], order: &[usize], rng: &mut Rng, changed: &mut Vec<usize>) {
    let n = keys.len();
    if n < 2 {
        return;
    }
    let max_len = ((BLOCK_MAX_FRAC * n as f64) as usize).max(2).min(n);
    let len = rng.range_inclusive(2, max_len);
    let start = rng.below(n - len + 1);
    for offset in 0..len / 2 {
        keys.swap(order[start + offset], order[start + len - 1 - offset]);
    }
    changed.extend_from_slice(&order[start..start + len]);
}

/// Reassigns one random key uniformly in `[0, 1)` or by a reflected local step in `[-0.1, 0.1]`.
fn apply_reassign(keys: &mut [f64], rng: &mut Rng, changed: &mut Vec<usize>) {
    let i = rng.below(keys.len());
    keys[i] = if rng.f64() < 0.5 {
        rng.uniform(0.0, JUST_BELOW_ONE)
    } else {
        reflect_key(keys[i] + rng.uniform(-STEP, STEP))
    };
    changed.push(i);
}

/// Replaces one random key with `1 - key` clamped to `[0, JUST_BELOW_ONE]`.
fn apply_mirror(keys: &mut [f64], rng: &mut Rng, changed: &mut Vec<usize>) {
    let i = rng.below(keys.len());
    keys[i] = (1.0 - keys[i]).clamp(0.0, JUST_BELOW_ONE);
    changed.push(i);
}

/// Per-key tabu expiration table storing the iteration at which each key becomes admissible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TabuMemory {
    until: Vec<u64>,
}

impl TabuMemory {
    /// Creates an empty tabu memory of length `dimension` with no forbidden keys.
    #[must_use]
    pub fn new(dimension: usize) -> Self {
        Self {
            until: vec![0; dimension],
        }
    }

    /// Returns whether any index in `changed` is still tabu at `iteration`.
    #[must_use]
    pub fn is_tabu(&self, changed: &[usize], iteration: u64) -> bool {
        changed.iter().any(|&key| iteration < self.until[key])
    }

    /// Marks every index in `changed` tabu until `iteration + tenure`.
    pub fn forbid(&mut self, changed: &[usize], iteration: u64, tenure: usize) {
        let expires = iteration + tenure as u64;
        for &key in changed {
            self.until[key] = expires;
        }
    }

    /// Clears all tabu expirations back to zero.
    pub fn clear(&mut self) {
        self.until.fill(0);
    }

    /// Returns the raw per-key expiration iterations.
    #[must_use]
    pub fn until(&self) -> &[u64] {
        &self.until
    }
}

/// Adaptive roulette-wheel move weights updated every `SEGMENT` iterations.
#[derive(Clone, Debug, PartialEq)]
pub struct MoveWeights {
    weights: [f64; NUM_MOVES],
    scores: [f64; NUM_MOVES],
    uses: [u64; NUM_MOVES],
    segment_iters: usize,
}

impl Default for MoveWeights {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveWeights {
    /// Initializes all five move weights to `1.0` with zeroed segment accumulators.
    #[must_use]
    pub fn new() -> Self {
        Self {
            weights: [1.0; NUM_MOVES],
            scores: [0.0; NUM_MOVES],
            uses: [0; NUM_MOVES],
            segment_iters: 0,
        }
    }

    /// Returns the current move family weights.
    #[must_use]
    pub fn weights(&self) -> &[f64; NUM_MOVES] {
        &self.weights
    }

    /// Draws one move family with probability proportional to its weight and records its use.
    pub fn select(&mut self, rng: &mut Rng) -> MoveKind {
        let total: f64 = self.weights.iter().sum();
        let draw = rng.uniform(0.0, total);
        let mut acc = 0.0;
        let mut chosen = NUM_MOVES - 1;
        for (index, &weight) in self.weights.iter().enumerate() {
            acc += weight;
            if draw <= acc {
                chosen = index;
                break;
            }
        }
        self.uses[chosen] += 1;
        MoveKind::from_index(chosen)
    }

    /// Increments the usage counter of `kind` without drawing from an RNG.
    pub fn record_use(&mut self, kind: MoveKind) {
        self.uses[kind.index()] += 1;
    }

    /// Adds `score` to the segment accumulator of `kind`.
    pub fn record_score(&mut self, kind: MoveKind, score: f64) {
        self.scores[kind.index()] += score;
    }

    /// Advances the segment counter and updates weights every `SEGMENT` iterations.
    ///
    /// # Arguments
    ///
    /// * `num_neighbors` - Neighborhood size scaling factor of the completed iteration.
    ///
    /// # Returns
    ///
    /// `true` when the segment completed and weights were updated, `false` otherwise.
    pub fn finish_iteration(&mut self, num_neighbors: usize) -> bool {
        self.segment_iters += 1;
        if self.segment_iters < SEGMENT {
            return false;
        }
        let scale = num_neighbors as f64;
        for m in 0..NUM_MOVES {
            if self.uses[m] > 0 {
                let mean_score = self.scores[m] / self.uses[m] as f64;
                self.weights[m] =
                    (1.0 - REACTION) * self.weights[m] + REACTION * mean_score * scale;
            }
            if self.weights[m] < MIN_WEIGHT {
                self.weights[m] = MIN_WEIGHT;
            }
            self.scores[m] = 0.0;
            self.uses[m] = 0;
        }
        self.segment_iters = 0;
        true
    }
}
