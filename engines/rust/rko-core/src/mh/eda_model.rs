//! Sparse circular edge histogram and template-based EHBSA/WT sampler for EDA.
//!
//! Objective:
//! - Maintain a bounded sparse edge histogram over elite sorted-key permutations and sample
//!   child random-key vectors by preserving a circular parent template and resynthesizing the
//!   remaining positions in `O(n)` time and `O(n)` memory.
//!
//! Technical approach:
//! - `build_permutation` stably sorts key indices with `f64::total_cmp` so ties break
//!   deterministically by index.
//! - `EdgeHistogram` decays prior weights by `1 - alpha`, prunes entries below `0.02`,
//!   accumulates circular directed edges `(u -> v)` with weight `gain` and reverse edges
//!   `(v -> u)` with weight `0.5 * gain`, and caps each node to at most `MAX_ADJ` (`32`)
//!   highest-weight neighbors.
//! - `Sampler` retains a contiguous circular template segment of `n - cut_len` indices,
//!   samples remaining indices from `adj[cur]` with uniform exploration weight `eps_smooth`,
//!   and reassigns strictly increasing sorted template key values circularly.
//!
//! Flow (pseudocode):
//! 1. Decay/clear adjacency lists and accumulate circular edges from training vectors.
//! 2. Truncate each node's adjacency list to top `MAX_ADJ` weights.
//! 3. Sample a child permutation from a template and map sorted template keys circularly.
//!
//! Important criteria:
//! - Strictly `O(n)` memory (`<= 32` neighbors per node) and zero per-evaluation allocations
//!   when `EdgeHistogram` and `Sampler` are reused across generations.
//! - Tied or constant template keys are strictly separated in `[0, 1)` so sampled children
//!   always represent valid permutations.
//!
//! Inputs/Outputs:
//! - Input: training random-key slices, template keys, `SampleParams`, and `Rng`.
//! - Output: updated sparse adjacency lists and sampled child random-key vectors.

use super::population::Population;
use crate::rng::Rng;

/// Maximum tracked elite neighbors per node, matching `EDA_MAX_ADJ` in RKO 3.0 `EDA.h`.
pub const MAX_ADJ: usize = 32;

/// Minimum decayed edge weight retained in sparse adjacency lists.
pub const PRUNE_THRESHOLD: f32 = 0.02;

/// One weighted directed neighbor entry in a node's sparse edge list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeWeight {
    /// Destination key index.
    pub to: usize,
    /// Exponentially smoothed edge weight.
    pub weight: f32,
}

/// Sampling hyperparameters for one EHBSA/WT draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleParams {
    /// Fraction of positions to cut and resample, in `(0, 1]`.
    pub cut_ratio: f64,
    /// Laplace-like uniform exploration weight, `>= 0`.
    pub eps_smooth: f64,
}

/// Parameters for one edge-histogram update from population elites and optional pool elites.
pub(super) struct HistogramUpdate {
    pub(super) elite_count: usize,
    pub(super) pool_count: usize,
    pub(super) alpha: f64,
    pub(super) first_gen: bool,
}

/// Fills `perm` with indices `0..keys.len()` sorted by ascending key value.
///
/// Uses a stable sort with `f64::total_cmp` so equal or constant keys break ties
/// deterministically by ascending index.
///
/// # Arguments
///
/// * `keys` - Random-key vector of length `n`.
/// * `perm` - Reusable destination buffer overwritten with the permutation.
pub fn build_permutation(keys: &[f64], perm: &mut Vec<usize>) {
    perm.clear();
    perm.extend(0..keys.len());
    perm.sort_by(|&left, &right| keys[left].total_cmp(&keys[right]));
}

/// Sparse, exponentially smoothed circular edge histogram bounded to `MAX_ADJ` neighbors per node.
pub struct EdgeHistogram {
    adj: Vec<Vec<EdgeWeight>>,
    perm: Vec<usize>,
}

impl EdgeHistogram {
    /// Allocates an empty edge histogram for `n` key positions.
    ///
    /// # Arguments
    ///
    /// * `n` - Random-key dimension.
    ///
    /// # Returns
    ///
    /// An empty `EdgeHistogram` with pre-sized outer storage.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            adj: (0..n).map(|_| Vec::with_capacity(MAX_ADJ)).collect(),
            perm: Vec::with_capacity(n),
        }
    }

    /// Returns the current sparse neighbor list of `node`.
    ///
    /// # Arguments
    ///
    /// * `node` - Key index in `0..n`.
    ///
    /// # Returns
    ///
    /// Slice of weighted outgoing neighbors, at most `MAX_ADJ` entries long.
    #[must_use]
    pub fn neighbors(&self, node: usize) -> &[EdgeWeight] {
        &self.adj[node]
    }

    /// Updates the edge histogram from an explicit slice of training key vectors.
    ///
    /// # Arguments
    ///
    /// * `train_set` - Training random-key vectors.
    /// * `alpha` - EMA learning rate in `(0, 1)`.
    /// * `first_gen` - When `true`, clears prior weights and initializes from the batch.
    pub fn update(&mut self, train_set: &[&[f64]], alpha: f64, first_gen: bool) {
        let n = self.adj.len();
        if train_set.is_empty() || n < 2 {
            return;
        }
        let (decay, gain) = ema_factors(alpha, train_set.len() as f64, first_gen);
        self.apply_decay(decay, first_gen);
        for keys in train_set {
            if keys.len() >= n {
                self.accumulate_keys(&keys[..n], gain);
            }
        }
        self.cap_neighbors();
    }

    /// Updates the edge histogram from ranked population elites and optional pool elites.
    pub(super) fn update_from_sources(
        &mut self,
        population: &Population,
        pool_keys: &[f64],
        update: HistogramUpdate,
    ) {
        let n = self.adj.len();
        let total = update.elite_count + update.pool_count;
        if total == 0 || n < 2 {
            return;
        }
        let (decay, gain) = ema_factors(update.alpha, total as f64, update.first_gen);
        self.apply_decay(decay, update.first_gen);
        for rank in 0..update.elite_count {
            self.accumulate_keys(population.ranked(rank), gain);
        }
        for index in 0..update.pool_count {
            self.accumulate_keys(&pool_keys[index * n..(index + 1) * n], gain);
        }
        self.cap_neighbors();
    }

    fn apply_decay(&mut self, decay: f32, first_gen: bool) {
        if first_gen {
            for list in &mut self.adj {
                list.clear();
            }
            return;
        }
        for list in &mut self.adj {
            list.retain_mut(|edge| {
                edge.weight *= decay;
                edge.weight >= PRUNE_THRESHOLD
            });
        }
    }

    fn accumulate_keys(&mut self, keys: &[f64], gain: f32) {
        let n = self.adj.len();
        build_permutation(keys, &mut self.perm);
        for index in 0..n {
            let from = self.perm[index];
            let to = self.perm[if index + 1 == n { 0 } else { index + 1 }];
            add_edge(&mut self.adj[from], to, gain);
            add_edge(&mut self.adj[to], from, 0.5 * gain);
        }
    }

    fn cap_neighbors(&mut self) {
        for list in &mut self.adj {
            if list.len() > MAX_ADJ {
                list.sort_by(|left, right| {
                    right
                        .weight
                        .total_cmp(&left.weight)
                        .then_with(|| left.to.cmp(&right.to))
                });
                list.truncate(MAX_ADJ);
            }
        }
    }
}

/// Computes the EMA decay and per-solution batch gain matching `EDAUpdateEdgeHistogram`.
fn ema_factors(alpha: f64, count: f64, first_gen: bool) -> (f32, f32) {
    if first_gen {
        (0.0_f32, (1.0 / count) as f32)
    } else {
        ((1.0 - alpha) as f32, (alpha / count) as f32)
    }
}

/// Adds `weight` to an existing edge `to` or appends a new entry.
fn add_edge(list: &mut Vec<EdgeWeight>, to: usize, weight: f32) {
    for edge in list.iter_mut() {
        if edge.to == to {
            edge.weight += weight;
            return;
        }
    }
    list.push(EdgeWeight { to, weight });
}

/// Reusable scratch buffers for `O(n)` template-based edge-histogram sampling.
pub struct Sampler {
    parent_perm: Vec<usize>,
    child_perm: Vec<usize>,
    rem: Vec<usize>,
    pos_in_rem: Vec<usize>,
    sorted_keys: Vec<f64>,
}

impl Sampler {
    /// Allocates reusable sampling buffers for dimension `n`.
    ///
    /// # Arguments
    ///
    /// * `n` - Random-key dimension.
    ///
    /// # Returns
    ///
    /// A `Sampler` sized for `n` keys.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            parent_perm: Vec::with_capacity(n),
            child_perm: Vec::with_capacity(n),
            rem: Vec::with_capacity(n),
            pos_in_rem: Vec::with_capacity(n),
            sorted_keys: Vec::with_capacity(n),
        }
    }

    /// Samples one child random-key vector using EHBSA/WT from `templ` and `histogram`.
    ///
    /// # Arguments
    ///
    /// * `templ` - Template key vector of length `n`.
    /// * `histogram` - Sparse edge histogram learned over elite permutations.
    /// * `params` - Cut ratio and uniform exploration smoothing weight.
    /// * `rng` - Random source.
    /// * `child` - Destination key slice of length `n`.
    pub fn sample(
        &mut self,
        templ: &[f64],
        histogram: &EdgeHistogram,
        params: SampleParams,
        rng: &mut Rng,
        child: &mut [f64],
    ) {
        let n = child.len();
        if n < 2 {
            child.copy_from_slice(&templ[..n]);
            return;
        }
        build_permutation(&templ[..n], &mut self.parent_perm);
        build_strict_sorted_keys(templ, &self.parent_perm, &mut self.sorted_keys);
        let cut_len = ((params.cut_ratio * n as f64).round() as usize).clamp(2, n);
        let keep_len = n - cut_len;
        let start = rng.below(n);
        self.reset_remaining(n);
        self.child_perm.clear();
        for offset in 0..keep_len {
            let node = self.parent_perm[(start + offset) % n];
            self.child_perm.push(node);
            self.mark_used(node);
        }
        let mut current = if keep_len > 0 {
            self.child_perm[keep_len - 1]
        } else {
            let first = self.rem[rng.below(self.rem.len())];
            self.child_perm.push(first);
            self.mark_used(first);
            first
        };
        while self.child_perm.len() < n {
            let next = pick_next_node(
                histogram.neighbors(current),
                &self.rem,
                &self.pos_in_rem,
                params.eps_smooth,
                rng,
            );
            self.child_perm.push(next);
            self.mark_used(next);
            current = next;
        }
        for (offset, &node) in self.child_perm.iter().enumerate() {
            let slot = (start + offset) % n;
            child[node] = self.sorted_keys[slot];
        }
    }

    fn reset_remaining(&mut self, n: usize) {
        self.rem.clear();
        self.rem.extend(0..n);
        self.pos_in_rem.clear();
        self.pos_in_rem.extend(0..n);
    }

    fn mark_used(&mut self, node: usize) {
        let position = self.pos_in_rem[node];
        let last = self
            .rem
            .pop()
            .expect("remaining node pool must be non-empty");
        if position < self.rem.len() {
            self.rem[position] = last;
            self.pos_in_rem[last] = position;
        }
        self.pos_in_rem[node] = usize::MAX;
    }
}

/// Extracts strictly increasing key values in `[0, 1)` from `templ` ordered by `parent_perm`.
fn build_strict_sorted_keys(templ: &[f64], parent_perm: &[usize], sorted_keys: &mut Vec<f64>) {
    let n = parent_perm.len();
    sorted_keys.clear();
    for &index in parent_perm {
        sorted_keys.push(templ[index]);
    }
    for index in 1..n {
        if sorted_keys[index] <= sorted_keys[index - 1] {
            let next = sorted_keys[index - 1].next_up();
            if next >= 1.0 {
                for (slot, value) in sorted_keys.iter_mut().enumerate() {
                    *value = (slot as f64 + 0.5) / n as f64;
                }
                break;
            }
            sorted_keys[index] = next;
        }
    }
}

/// Collects unplaced outgoing neighbors into fixed stack buffers and returns `(count, sum_w)`.
fn collect_candidates(
    neighbors: &[EdgeWeight],
    pos_in_rem: &[usize],
    cand_node: &mut [usize; MAX_ADJ],
    cand_weight: &mut [f64; MAX_ADJ],
) -> (usize, f64) {
    let mut count = 0_usize;
    let mut sum_w = 0.0_f64;
    for edge in neighbors {
        if pos_in_rem[edge.to] != usize::MAX && count < MAX_ADJ {
            cand_node[count] = edge.to;
            cand_weight[count] = f64::from(edge.weight);
            sum_w += f64::from(edge.weight);
            count += 1;
        }
    }
    (count, sum_w)
}

/// Draws one candidate node proportionally to `cand_weight[..count]`.
fn draw_weighted(cand_node: &[usize], cand_weight: &[f64], sum_w: f64, rng: &mut Rng) -> usize {
    let target = rng.f64() * sum_w;
    let mut acc = 0.0_f64;
    for (&node, &weight) in cand_node.iter().zip(cand_weight) {
        acc += weight;
        if target <= acc {
            return node;
        }
    }
    cand_node[cand_node.len() - 1]
}

/// Chooses the next unplaced node from `neighbors` with smoothing `eps_smooth`, or uniformly.
fn pick_next_node(
    neighbors: &[EdgeWeight],
    rem: &[usize],
    pos_in_rem: &[usize],
    eps_smooth: f64,
    rng: &mut Rng,
) -> usize {
    let mut cand_node = [0_usize; MAX_ADJ];
    let mut cand_weight = [0.0_f64; MAX_ADJ];
    let (count, sum_w) =
        collect_candidates(neighbors, pos_in_rem, &mut cand_node, &mut cand_weight);
    if count > 0 && sum_w > 0.0 && rng.f64() * (sum_w + eps_smooth) < sum_w {
        return draw_weighted(&cand_node[..count], &cand_weight[..count], sum_w, rng);
    }
    rem[rng.below(rem.len())]
}
