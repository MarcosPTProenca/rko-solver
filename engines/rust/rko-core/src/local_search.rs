//! Neighborhood local searches and Random Variable Neighborhood Descent.
//!
//! Objective:
//! - Provide swap, mirror and Farey-interval sweeps plus the RVND driver that
//!   combines them with Nelder-Mead, all on reusable scratch buffers.
//!
//! Technical approach:
//! - Every sweep visits a freshly shuffled coordinate order. Strategy 1 accepts an
//!   improving move immediately and continues from it (reverting rejected moves in
//!   place); strategy 2 scores every move against a fixed base and applies only the
//!   best one at the end.
//! - The default descent tries the four neighborhoods in the fixed order mirror, Farey,
//!   Nelder-Mead, swap, returning to the first after every improvement and finishing when
//!   all four fail in a row. Opt-in `RvndOptions` additionally allows randomized untried
//!   neighborhood selection, an explicit sweep cap, and omitting inline Nelder-Mead to
//!   ablate RKO 3.0 `RVND` orchestration independently of `chaos_local_search`.
//! - `CandidateIntensification` lets GA, BRKGA and PSO replace their in-generation Nelder-Mead
//!   with one RVND call on the best newly evaluated candidate of the generation.
//!
//! Flow (pseudocode):
//! 1. Shuffle the visiting order.
//! 2. Evaluate each neighbor through `Search::eval`, keeping or reverting it.
//! 3. Descent: run the first untried neighborhood on a copy, adopt it only if it improves.
//!
//! Important criteria:
//! - Evaluations per sweep: `O(n^2)` (swap, `O(20 n)` sampled), `O(n)` (mirror), `O(18 n)` (Farey).
//! - The incumbent cost is supplied by the caller and never re-evaluated.
//!
//! Inputs/Outputs:
//! - Input: keys, their cost, a strategy (1 or 2), `Search`, `Pool` and `Rng`.
//! - Output: improved keys in place and their cost.
//!
//! References:
//! - `docs/references.md, section swap-local-search`.
//! - `docs/references.md, section farey-local-search`.
//! - `docs/references.md, section mirror-local-search`.
//! - `docs/references.md, section nelder-mead-simplex`.
//! - `docs/references.md, section random-variable-neighborhood-descent-rvnd`.

pub use crate::intensification::{CandidateIntensification, Intensification};
use crate::operators::{NelderMead, PoolPolicy};
use crate::pool::Pool;
use crate::rng::Rng;
use crate::search::{Search, Stop};
pub use crate::swap_pairs::SwapNeighborhood;

/// Interval boundaries of the Farey discretization.
pub const FAREY: [f64; 19] = [
    0.00, 0.142_857, 0.166_667, 0.20, 0.25, 0.285_714, 0.333_333, 0.40, 0.428_571, 0.50, 0.571_429,
    0.60, 0.666_667, 0.714_286, 0.75, 0.80, 0.833_333, 0.857_143, 1.0,
];

const SWAP: u8 = 0;
const MIRROR: u8 = 1;
const NELDER_MEAD: u8 = 2;
const FAREY_SWEEP: u8 = 3;
const CHAOS: u8 = 4;

/// Largest accepted per-call RVND sweep cap.
pub const MAX_RVND_MAX_SWEEPS: usize = 10_000;

/// Neighborhood selection order used by RVND.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RvndOrder {
    /// Fixed cheap-first order: mirror, Farey, optional Nelder-Mead, swap, optional chaos.
    #[default]
    Fixed,
    /// Uniform random draw without replacement among untried neighborhoods, refreshed on
    /// every strict improvement (RKO 3.0 `RVND`).
    Random,
}

impl std::str::FromStr for RvndOrder {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "fixed" => Ok(Self::Fixed),
            "random" => Ok(Self::Random),
            other => Err(format!(
                "unknown rvnd_order '{other}'; expected 'fixed' or 'random'"
            )),
        }
    }
}

/// Opt-in RVND orchestration settings for neighborhood order, sweep cap and inline Nelder-Mead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RvndOptions {
    /// Order in which untried neighborhoods are chosen (`Fixed` default, `Random` for RKO 3.0).
    pub order: RvndOrder,
    /// Maximum neighborhood sweeps per RVND call (`None` default, `Some(20)` in RKO 3.0).
    pub max_sweeps: Option<usize>,
    /// Whether Nelder-Mead is included inline inside RVND (`true` default, `false` in RKO 3.0).
    pub include_nelder_mead: bool,
}

impl Default for RvndOptions {
    fn default() -> Self {
        Self {
            order: RvndOrder::Fixed,
            max_sweeps: None,
            include_nelder_mead: true,
        }
    }
}

/// Stack-allocated active and remaining neighborhood list for one RVND call.
struct NeighborhoodList {
    all: [u8; 5],
    all_len: usize,
    remaining: [u8; 5],
    remaining_len: usize,
}

impl NeighborhoodList {
    fn new(include_nelder_mead: bool, include_chaos: bool) -> Self {
        let mut all = [0_u8; 5];
        let mut len = 0;
        all[len] = MIRROR;
        len += 1;
        all[len] = FAREY_SWEEP;
        len += 1;
        if include_nelder_mead {
            all[len] = NELDER_MEAD;
            len += 1;
        }
        all[len] = SWAP;
        len += 1;
        if include_chaos {
            all[len] = CHAOS;
            len += 1;
        }
        Self {
            all,
            all_len: len,
            remaining: all,
            remaining_len: len,
        }
    }

    fn reset(&mut self) {
        self.remaining = self.all;
        self.remaining_len = self.all_len;
    }

    fn pick(&self, order: RvndOrder, rng: &mut Rng) -> Option<(usize, u8)> {
        if self.remaining_len == 0 {
            return None;
        }
        let pos = match order {
            RvndOrder::Fixed => 0,
            RvndOrder::Random => rng.below(self.remaining_len),
        };
        Some((pos, self.remaining[pos]))
    }

    fn remove(&mut self, pos: usize) {
        self.remaining.copy_within(pos + 1..self.remaining_len, pos);
        self.remaining_len -= 1;
    }
}

/// Flips one key about 0.5, guarding values at the lower boundary.
#[inline]
fn mirrored(value: f64) -> f64 {
    if value > 0.000_01 {
        1.0 - value
    } else {
        0.999_99
    }
}

/// One neighborhood move, resolved against the current vector when it is scored.
#[derive(Clone, Copy, Debug)]
enum Move {
    /// Exchange the keys at two positions.
    Swap(usize, usize),
    /// Mirror the key at a position about 0.5.
    Mirror(usize),
    /// Replace the key at a position with a value.
    Set(usize, f64),
}

/// Up to two `(index, new value)` changes that realize a move.
#[derive(Clone, Copy, Debug)]
struct Changes {
    items: [(usize, f64); 2],
    length: usize,
}

impl Changes {
    fn as_slice(&self) -> &[(usize, f64)] {
        &self.items[..self.length]
    }
}

impl Move {
    fn changes(self, keys: &[f64]) -> Changes {
        match self {
            Self::Swap(a, b) => Changes {
                items: [(a, keys[b]), (b, keys[a])],
                length: 2,
            },
            Self::Mirror(index) => Changes {
                items: [(index, mirrored(keys[index])), (0, 0.0)],
                length: 1,
            },
            Self::Set(index, value) => Changes {
                items: [(index, value), (0, 0.0)],
                length: 1,
            },
        }
    }
}

/// Reusable local-search engine with scratch buffers.
#[derive(Clone, Debug, Default)]
pub struct LocalSearch {
    order: Vec<usize>,
    candidate: Vec<f64>,
    snapshot: Vec<f64>,
    rows: Vec<f64>,
    costs: Vec<f64>,
    changes: Vec<Changes>,
    nelder_mead: NelderMead,
}

impl LocalSearch {
    /// Creates an engine with empty buffers and random pool vertices.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an engine whose Nelder-Mead uses the given pool vertex policy.
    #[must_use]
    pub fn with_policy(policy: PoolPolicy) -> Self {
        Self {
            nelder_mead: NelderMead::new(policy),
            ..Self::default()
        }
    }

    /// Runs `body` under the worker's optional local-search evaluation cap, restoring `keys`
    /// if the cap interrupts the call before completion.
    fn run_bounded<F>(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        search: &mut Search<'_>,
        body: F,
    ) -> Result<f64, Stop>
    where
        F: FnOnce(&mut Self, &mut [f64], &mut Search<'_>) -> Result<f64, Stop>,
    {
        if search.local_search_budget().is_none() {
            return body(self, keys, search);
        }
        let mut snapshot = std::mem::take(&mut self.snapshot);
        snapshot.clear();
        snapshot.extend_from_slice(keys);
        let mut completed = false;
        let result = search.run_bounded_local_search(cost, |search| {
            let value = body(self, keys, search)?;
            completed = true;
            Ok(value)
        });
        if !completed {
            keys.copy_from_slice(&snapshot);
        }
        self.snapshot = snapshot;
        result
    }

    /// Runs Nelder-Mead from `keys`.
    pub fn nelder_mead(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        search: &mut Search<'_>,
        pool: &Pool,
        rng: &mut Rng,
    ) -> Result<f64, Stop> {
        self.run_bounded(keys, cost, search, |local, keys, search| {
            local.nelder_mead.run(keys, cost, search, pool, rng)
        })
    }

    /// Returns mutable access to the owned Nelder-Mead searcher for gated pool exchanges.
    #[inline]
    pub fn nelder_mead_mut(&mut self) -> &mut NelderMead {
        &mut self.nelder_mead
    }

    fn shuffled_order(&mut self, n: usize, rng: &mut Rng) {
        self.order.clear();
        self.order.extend(0..n);
        rng.shuffle(&mut self.order);
    }

    /// Scores `moves` against `keys`, accepting per `strategy` and returning the final cost.
    ///
    /// Scalar problems follow the exact sequential path. Batch-capable problems score
    /// blocks of upcoming moves together: strategy 2 uses a fixed base so blocks are
    /// exact; strategy 1 speculates, and when a move is accepted the remaining
    /// moves of the block are queued again and scored against the new base, so the
    /// accepted trajectory equals the sequential one and only stale scores are wasted.
    fn sweep(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        strategy: u8,
        search: &mut Search<'_>,
        moves: &mut dyn Iterator<Item = Move>,
    ) -> Result<f64, Stop> {
        search.sync(keys);
        let capacity = search.batch_size();
        let mut best = cost;
        if capacity <= 1 {
            let mut chosen = None;
            for step in moves {
                let changes = step.changes(keys);
                let value = search.probe(keys, changes.as_slice())?;
                if value < best {
                    best = value;
                    if strategy == 1 {
                        search.commit(keys, changes.as_slice());
                    } else {
                        chosen = Some(changes);
                    }
                }
            }
            if let Some(changes) = chosen {
                search.commit(keys, changes.as_slice());
            }
            return Ok(best);
        }

        let width = keys.len();
        let mut pending: std::collections::VecDeque<Move> = std::collections::VecDeque::new();
        let mut exhausted = false;
        let mut block = if strategy == 1 {
            capacity.min(8)
        } else {
            capacity
        };
        let mut chosen: Option<Changes> = None;
        loop {
            while pending.len() < block && !exhausted {
                match moves.next() {
                    Some(step) => pending.push_back(step),
                    None => exhausted = true,
                }
            }
            if pending.is_empty() {
                break;
            }
            let count = pending.len().min(block);
            self.rows.clear();
            self.changes.clear();
            for step in pending.iter().take(count) {
                let changes = step.changes(keys);
                let start = self.rows.len();
                self.rows.extend_from_slice(keys);
                for &(index, value) in changes.as_slice() {
                    self.rows[start + index] = value;
                }
                self.changes.push(changes);
            }
            self.costs.resize(count, 0.0);
            search.eval_batch(&self.rows, &mut self.costs)?;
            debug_assert_eq!(self.rows.len(), count * width);
            let mut accepted = None;
            for (row, &value) in self.costs.iter().enumerate() {
                if value < best {
                    best = value;
                    if strategy == 1 {
                        accepted = Some(row);
                        break;
                    }
                    chosen = Some(self.changes[row]);
                }
            }
            match accepted {
                Some(row) => {
                    let changes = self.changes[row];
                    search.commit(keys, changes.as_slice());
                    for _ in 0..=row {
                        pending.pop_front();
                    }
                    block = capacity.min(8);
                }
                None => {
                    for _ in 0..count {
                        pending.pop_front();
                    }
                    block = (block * 2).min(capacity);
                }
            }
        }
        if let Some(changes) = chosen {
            search.commit(keys, changes.as_slice());
        }
        Ok(best)
    }

    /// Pairwise-swap sweep over all coordinate pairs.
    pub fn swap(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        strategy: u8,
        search: &mut Search<'_>,
        rng: &mut Rng,
    ) -> Result<f64, Stop> {
        let n = keys.len();
        if n < 2 {
            return Ok(cost);
        }
        self.shuffled_order(n, rng);
        let order = std::mem::take(&mut self.order);
        let pairs = crate::swap_pairs::pair_source(search.swap_neighborhood(), n, rng);
        let mut moves = pairs.map(|(i, j)| Move::Swap(order[i], order[j]));
        let result = self.sweep(keys, cost, strategy, search, &mut moves);
        self.order = order;
        result
    }

    /// Single-coordinate mirror sweep.
    pub fn mirror(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        strategy: u8,
        search: &mut Search<'_>,
        rng: &mut Rng,
    ) -> Result<f64, Stop> {
        let n = keys.len();
        if n == 0 {
            return Ok(cost);
        }
        self.shuffled_order(n, rng);
        let order = std::mem::take(&mut self.order);
        let mut moves = order.iter().map(|&index| Move::Mirror(index));
        let result = self.sweep(keys, cost, strategy, search, &mut moves);
        self.order = order;
        result
    }

    /// Farey-interval resampling sweep over each coordinate.
    pub fn farey(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        strategy: u8,
        search: &mut Search<'_>,
        rng: &mut Rng,
    ) -> Result<f64, Stop> {
        let n = keys.len();
        if n == 0 {
            return Ok(cost);
        }
        self.shuffled_order(n, rng);
        let order = std::mem::take(&mut self.order);
        let mut cells = order
            .iter()
            .flat_map(|&index| (0..FAREY.len() - 1).map(move |interval| (index, interval)));
        let mut moves = std::iter::from_fn(|| {
            cells.next().map(|(index, interval)| {
                Move::Set(index, rng.uniform(FAREY[interval], FAREY[interval + 1]))
            })
        });
        let result = self.sweep(keys, cost, strategy, search, &mut moves);
        self.order = order;
        result
    }
}

/// Bundles shared search state passed to each RVND neighborhood sweep.
struct DescentEnv<'a, 'b> {
    strategy: u8,
    search: &'a mut Search<'b>,
    pool: &'a Pool,
    rng: &'a mut Rng,
}

impl LocalSearch {
    /// Dispatches one RVND neighborhood sweep onto `candidate`.
    fn run_neighborhood(
        &mut self,
        kind: u8,
        candidate: &mut [f64],
        cost: f64,
        env: &mut DescentEnv<'_, '_>,
    ) -> Result<f64, Stop> {
        match kind {
            SWAP => self.swap(candidate, cost, env.strategy, env.search, env.rng),
            MIRROR => self.mirror(candidate, cost, env.strategy, env.search, env.rng),
            NELDER_MEAD => self
                .nelder_mead
                .run(candidate, cost, env.search, env.pool, env.rng),
            CHAOS => crate::chaos_ls::chaos_ls(candidate, cost, env.strategy, env.search, env.rng),
            _ => self.farey(candidate, cost, env.strategy, env.search, env.rng),
        }
    }
}

impl LocalSearch {
    /// Variable neighborhood descent over mirror, Farey, optional Nelder-Mead, swap and opt-in chaos.
    pub fn rvnd(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        strategy: u8,
        search: &mut Search<'_>,
        pool: &Pool,
        rng: &mut Rng,
    ) -> Result<f64, Stop> {
        self.run_bounded(keys, cost, search, |local, keys, search| {
            let mut env = DescentEnv {
                strategy,
                search,
                pool,
                rng,
            };
            local.rvnd_unbounded(keys, cost, &mut env)
        })
    }

    /// Executes the RVND sweep loop without re-entering the local-search budget guard.
    fn rvnd_unbounded(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        env: &mut DescentEnv<'_, '_>,
    ) -> Result<f64, Stop> {
        let mut current_cost = cost;
        let options = env.search.rvnd_options();
        let mut list =
            NeighborhoodList::new(options.include_nelder_mead, env.search.chaos_local_search());
        let mut sweeps = 0_usize;
        let mut candidate = std::mem::take(&mut self.candidate);
        let result = (|| {
            while options.max_sweeps.is_none_or(|limit| sweeps < limit) {
                let Some((pos, kind)) = list.pick(options.order, env.rng) else {
                    break;
                };
                sweeps += 1;
                candidate.clear();
                candidate.extend_from_slice(keys);
                let value = self.run_neighborhood(kind, &mut candidate, current_cost, env)?;
                if value < current_cost {
                    keys.copy_from_slice(&candidate);
                    current_cost = value;
                    list.reset();
                } else {
                    list.remove(pos);
                }
            }
            Ok(current_cost)
        })();
        self.candidate = candidate;
        result
    }
}

#[cfg(test)]
#[path = "local_search_tests.rs"]
mod tests;
