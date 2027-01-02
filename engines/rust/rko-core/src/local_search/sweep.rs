//! Scalar and batched sweeps over a stream of elementary key moves.
//!
//! Objective:
//! - Score the moves of one neighborhood pass and apply the accepted ones.
//!
//! Technical approach:
//! - A `Move` is resolved into at most two key changes against the vector it is scored on.
//! - `Sweep::run_scalar` probes one move at a time; `Sweeper` scores blocks of moves for
//!   batch-capable problems and requeues the moves left behind an accepted one.
//!
//! Flow (pseudocode):
//! 1. Bind the evaluator to the keys and choose the scalar or the batched path.
//! 2. Score moves; commit improvements at once (strategy 1) or keep the best one (strategy 2).
//! 3. Commit the kept move and return the final cost.
//!
//! Important criteria:
//! - Both paths accept the same trajectory; a batched pass only wastes stale scores.
//! - Row buffers are reused across blocks and sweeps.
//!
//! Inputs/Outputs:
//! - Input: keys, their cost, an acceptance strategy, a `Search` and the moves.
//! - Output: improved keys in place and their cost.

use crate::search::{Search, Stop, first_lowest};
use std::collections::VecDeque;

/// Largest block of speculative moves scored after an accepted move.
const SPECULATIVE_BLOCK: usize = 8;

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
pub(super) enum Move {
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

/// Upcoming moves of a batched sweep and the adaptive number scored per block.
struct MoveQueue<'m> {
    moves: std::iter::Fuse<&'m mut dyn Iterator<Item = Move>>,
    pending: VecDeque<Move>,
    block: usize,
    capacity: usize,
}

impl<'m> MoveQueue<'m> {
    /// Creates a queue whose first block holds at most `block` moves.
    fn new(moves: &'m mut dyn Iterator<Item = Move>, block: usize, capacity: usize) -> Self {
        Self {
            moves: moves.fuse(),
            pending: VecDeque::new(),
            block: block.min(capacity),
            capacity,
        }
    }

    /// Tops the queue up to one block and returns how many moves to score, `None` at the end.
    fn fill(&mut self) -> Option<usize> {
        while self.pending.len() < self.block
            && let Some(step) = self.moves.next()
        {
            self.pending.push_back(step);
        }
        let count = self.pending.len().min(self.block);
        (count > 0).then_some(count)
    }

    /// Discards a fully scored block and doubles the next one.
    fn advance(&mut self, count: usize) {
        self.pending.drain(..count);
        self.block = (self.block * 2).min(self.capacity);
    }

    /// Discards the moves up to an accepted one and restarts with a small block.
    fn restart(&mut self, count: usize) {
        self.pending.drain(..count);
        self.block = self.capacity.min(SPECULATIVE_BLOCK);
    }
}

/// One pass over a neighborhood: its moves, acceptance strategy and evaluator.
pub(super) struct Sweep<'a, 'b> {
    /// Acceptance strategy: 1 sequential, 2 fixed-base best.
    pub(super) strategy: u8,
    /// Budgeted evaluator of the sweep.
    pub(super) search: &'a mut Search<'b>,
    /// Moves in visiting order.
    pub(super) moves: &'a mut dyn Iterator<Item = Move>,
}

impl Sweep<'_, '_> {
    /// Scores the moves one at a time, committing improvements per strategy.
    fn run_scalar(self, keys: &mut [f64], cost: f64) -> Result<f64, Stop> {
        let mut best = cost;
        let mut chosen = None;
        for step in self.moves {
            let changes = step.changes(keys);
            let value = self.search.probe(keys, changes.as_slice())?;
            if value < best {
                best = value;
                if self.strategy == 1 {
                    self.search.commit(keys, changes.as_slice());
                } else {
                    chosen = Some(changes);
                }
            }
        }
        if let Some(changes) = chosen {
            self.search.commit(keys, changes.as_slice());
        }
        Ok(best)
    }
}

/// Reusable row, cost and change buffers of the batched sweeps.
#[derive(Clone, Debug, Default)]
pub(super) struct Sweeper {
    rows: Vec<f64>,
    costs: Vec<f64>,
    changes: Vec<Changes>,
}

impl Sweeper {
    /// Runs a sweep against `keys` and returns the final cost.
    ///
    /// Scalar problems follow the exact sequential path. Batch-capable problems score
    /// blocks of upcoming moves together: strategy 2 uses a fixed base so blocks are
    /// exact; strategy 1 speculates, and when a move is accepted the remaining
    /// moves of the block are queued again and scored against the new base, so the
    /// accepted trajectory equals the sequential one and only stale scores are wasted.
    pub(super) fn sweep(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        sweep: Sweep<'_, '_>,
    ) -> Result<f64, Stop> {
        if keys.is_empty() {
            return Ok(cost);
        }
        sweep.search.sync(keys);
        if sweep.search.batch_size() <= 1 {
            sweep.run_scalar(keys, cost)
        } else {
            self.sweep_batched(keys, cost, sweep)
        }
    }

    /// Scores the moves in blocks, reproducing the accepted trajectory of `Sweep::run_scalar`.
    fn sweep_batched(
        &mut self,
        keys: &mut [f64],
        cost: f64,
        sweep: Sweep<'_, '_>,
    ) -> Result<f64, Stop> {
        let sequential = sweep.strategy == 1;
        let capacity = sweep.search.batch_size();
        let first_block = if sequential {
            SPECULATIVE_BLOCK
        } else {
            capacity
        };
        let mut queue = MoveQueue::new(sweep.moves, first_block, capacity);
        let mut best = cost;
        let mut chosen = None;
        while let Some(count) = queue.fill() {
            self.score_block(keys, queue.pending.iter().take(count), sweep.search)?;
            let Some(row) = self.improving_row(best, sequential) else {
                queue.advance(count);
                continue;
            };
            best = self.costs[row];
            if sequential {
                sweep.search.commit(keys, self.changes[row].as_slice());
                queue.restart(row + 1);
            } else {
                chosen = Some(self.changes[row]);
                queue.advance(count);
            }
        }
        if let Some(changes) = chosen {
            sweep.search.commit(keys, changes.as_slice());
        }
        Ok(best)
    }

    /// Row of the scored block that beats `best`: the first one, or the cheapest one.
    fn improving_row(&self, best: f64, first: bool) -> Option<usize> {
        if first {
            self.costs.iter().position(|&value| value < best)
        } else {
            Some(first_lowest(&self.costs)).filter(|&row| self.costs[row] < best)
        }
    }

    /// Scores one block of moves, each applied to `keys`, into `costs` and `changes`.
    fn score_block<'m>(
        &mut self,
        keys: &[f64],
        block: impl Iterator<Item = &'m Move>,
        search: &mut Search<'_>,
    ) -> Result<(), Stop> {
        self.rows.clear();
        self.changes.clear();
        for step in block {
            let changes = step.changes(keys);
            let start = self.rows.len();
            self.rows.extend_from_slice(keys);
            for &(index, value) in changes.as_slice() {
                self.rows[start + index] = value;
            }
            self.changes.push(changes);
        }
        self.costs.resize(self.changes.len(), 0.0);
        search.eval_batch(&self.rows, &mut self.costs)
    }
}
