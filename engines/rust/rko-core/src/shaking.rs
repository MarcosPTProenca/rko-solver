//! Opt-in shaking move sets for random-key perturbation.
//!
//! Objective:
//! - Perturb random keys with the classic four elementary moves or, when enabled, a fifth
//!   move that reverses a block of sorted ranks, keeping every key in `[0, 1)`.
//!
//! Technical approach:
//! - Intensity is `floor(n * U(beta_min, beta_max)) + 1` elementary moves, each drawn
//!   uniformly from the active move set. The classic set keeps the original draws.
//! - `Shaker` owns the move set and a reusable rank buffer, so block moves allocate at
//!   most once per search instead of once per move.
//!
//! Flow (pseudocode):
//! 1. Draw the intensity from the beta bounds and apply that many moves.
//! 2. Draw one move index uniformly among the active moves.
//! 3. Apply a classic move, or reverse a valid rank block from a uniform start.
//!
//! Important criteria:
//! - Block sizes outside `2..=dimension` are rejected at configuration time; a block move
//!   reached with an invalid size leaves the keys unchanged.
//! - Ties in the rank order break by gene index, so block moves are deterministic.
//!
//! Inputs/Outputs:
//! - Input: a key slice, beta bounds, an `Rng` and, for block moves, the move set.
//! - Output: keys perturbed in place.

use std::str::FromStr;

use crate::rng::Rng;

/// Elementary move set used by [`Shaker`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShakeMoves {
    /// Random reset, mirror, swap and neighbor swap: the original set and the default.
    #[default]
    Classic,
    /// The classic set plus a reversal of `changed_keys` consecutive sorted ranks.
    RankBlockReversal {
        /// Number of consecutive sorted-rank positions one reversal rewrites, from 2 to the dimension.
        changed_keys: usize,
    },
}

impl FromStr for ShakeMoves {
    type Err = String;

    /// Parses `classic` or `rank_block:<changed_keys>`.
    ///
    /// # Arguments
    ///
    /// * `text` - Move-set name; the block size follows the colon.
    ///
    /// # Returns
    ///
    /// The matching move set. The block size is checked against the dimension later.
    ///
    /// # Errors
    ///
    /// Returns a message when the name is unknown or the block size is not a non-negative integer.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text == "classic" {
            return Ok(Self::Classic);
        }
        let invalid = || format!("unknown shake moves {text:?}; use classic or rank_block:<keys>");
        let size = text.strip_prefix("rank_block:").ok_or_else(invalid)?;
        let changed_keys = size.parse::<usize>().map_err(|_| invalid())?;
        Ok(Self::RankBlockReversal { changed_keys })
    }
}

/// Shaking with a fixed move set and a reusable sorted-rank buffer.
#[derive(Clone, Debug, Default)]
pub struct Shaker {
    moves: ShakeMoves,
    order: Vec<usize>,
}

impl Shaker {
    /// Creates a shaker for `moves`; its rank buffer grows on first use.
    ///
    /// # Arguments
    ///
    /// * `moves` - Elementary move set applied by every call to [`Shaker::shake`].
    ///
    /// # Returns
    ///
    /// A shaker with an empty rank buffer.
    #[must_use]
    pub fn new(moves: ShakeMoves) -> Self {
        Self {
            moves,
            order: Vec::new(),
        }
    }

    /// Perturbs `keys` in place with the configured move set.
    ///
    /// # Arguments
    ///
    /// * `keys` - Random keys, modified in place and kept in `[0, 1)`.
    /// * `beta_min` - Lower bound of the intensity fraction.
    /// * `beta_max` - Upper bound of the intensity fraction.
    /// * `rng` - Stream that draws the intensity and every move.
    pub fn shake(&mut self, keys: &mut [f64], beta_min: f64, beta_max: f64, rng: &mut Rng) {
        let block = match self.moves {
            ShakeMoves::Classic => None,
            ShakeMoves::RankBlockReversal { changed_keys } => Some(changed_keys),
        };
        perturb(keys, beta_min, beta_max, block, &mut self.order, rng);
    }

    /// Copies `source` into `out` and perturbs the copy with the configured move set.
    ///
    /// # Arguments
    ///
    /// * `source` - Keys copied from; left unchanged.
    /// * `out` - Destination of the same length, overwritten and then perturbed.
    /// * `betas` - Pair `(beta_min, beta_max)` bounding the intensity fraction.
    /// * `rng` - Stream that draws the intensity and every move.
    pub fn shake_from(
        &mut self,
        source: &[f64],
        out: &mut [f64],
        betas: (f64, f64),
        rng: &mut Rng,
    ) {
        out.copy_from_slice(source);
        self.shake(out, betas.0, betas.1, rng);
    }

    /// Fills each `source.len()`-sized row of `rows` with a perturbed copy of `source`.
    ///
    /// # Arguments
    ///
    /// * `source` - Keys copied into every row; left unchanged.
    /// * `rows` - Row-major buffer whose length is a multiple of `source.len()`.
    /// * `betas` - Pair `(beta_min, beta_max)` bounding the intensity fraction.
    /// * `rng` - Stream that draws the intensity and every move, row by row.
    pub fn shake_rows(
        &mut self,
        source: &[f64],
        rows: &mut [f64],
        betas: (f64, f64),
        rng: &mut Rng,
    ) {
        for row in rows.chunks_exact_mut(source.len()) {
            self.shake_from(source, row, betas, rng);
        }
    }
}

/// Perturbs `keys` in place with randomly chosen elementary moves.
pub fn shake(keys: &mut [f64], beta_min: f64, beta_max: f64, rng: &mut Rng) {
    perturb(keys, beta_min, beta_max, None, &mut Vec::new(), rng);
}

/// Applies `floor(n * U(beta_min, beta_max)) + 1` moves drawn uniformly from the move set.
///
/// The block reversal is the fifth move and is drawn only when `block` is `Some` and valid.
fn perturb(
    keys: &mut [f64],
    beta_min: f64,
    beta_max: f64,
    block: Option<usize>,
    order: &mut Vec<usize>,
    rng: &mut Rng,
) {
    let n = keys.len();
    if n == 0 {
        return;
    }
    let intensity = (n as f64 * rng.uniform(beta_min, beta_max)) as usize + 1;
    let move_count = if block.is_some() { 5 } else { 4 };
    for _ in 0..intensity {
        match rng.range_inclusive(1, move_count) {
            5 => apply_block_move(keys, block, order, rng),
            choice => apply_classic_move(keys, choice, rng),
        }
    }
}

/// Applies one of the four classic moves selected by `choice` (1 to 4).
///
/// Swap moves are skipped when `keys` has fewer than two genes; any other choice is a no-op.
///
/// # Arguments
///
/// * `keys` - Random keys, modified in place.
/// * `choice` - Classic move index drawn uniformly by the caller.
/// * `rng` - Generator supplying the gene and position draws.
fn apply_classic_move(keys: &mut [f64], choice: usize, rng: &mut Rng) {
    let n = keys.len();
    match choice {
        1 => {
            let index = rng.below(n);
            keys[index] = rng.f64();
        }
        2 => {
            let index = rng.below(n);
            keys[index] = if keys[index] > 0.0001 {
                1.0 - keys[index]
            } else {
                0.9999
            };
        }
        3 => swap_random_genes(keys, rng),
        4 => swap_adjacent_genes(keys, rng),
        _ => {}
    }
}

/// Swaps two uniformly drawn gene positions, leaving `keys` unchanged when it has fewer than two genes.
///
/// # Arguments
///
/// * `keys` - Random keys, modified in place.
/// * `rng` - Generator supplying the two position draws.
fn swap_random_genes(keys: &mut [f64], rng: &mut Rng) {
    let n = keys.len();
    if n < 2 {
        return;
    }
    let first = rng.below(n);
    let second = rng.below(n);
    keys.swap(first, second);
}

/// Swaps a uniformly drawn gene with its successor, leaving `keys` unchanged when it has fewer than two genes.
///
/// # Arguments
///
/// * `keys` - Random keys, modified in place.
/// * `rng` - Generator supplying the position draw.
fn swap_adjacent_genes(keys: &mut [f64], rng: &mut Rng) {
    let n = keys.len();
    if n < 2 {
        return;
    }
    let index = rng.below(n - 1);
    keys.swap(index, index + 1);
}

/// Reverses a random valid rank block when `block` lies in `2..=keys.len()`.
///
/// # Arguments
///
/// * `keys` - Random keys, modified in place.
/// * `block` - Configured block size, or `None` when the move is not enabled.
/// * `order` - Reusable buffer that receives the ascending gene indices.
/// * `rng` - Generator supplying the block start.
fn apply_block_move(keys: &mut [f64], block: Option<usize>, order: &mut Vec<usize>, rng: &mut Rng) {
    let n = keys.len();
    if let Some(changed_keys) = block.filter(|&size| (2..=n).contains(&size)) {
        let start = rng.below(n - changed_keys + 1);
        reverse_sorted_block(keys, order, start, changed_keys);
    }
}

/// Reverses the keys of `changed_keys` consecutive sorted ranks beginning at rank `start`.
///
/// Genes are ranked by ascending `(key, index)`, so ties resolve deterministically. The
/// genes at ranks `start..start + changed_keys` exchange their keys pairwise from the
/// outside in: the block keeps its key multiset, becomes descending and every other gene
/// stays untouched. At most `changed_keys` keys change; an odd block keeps its middle rank.
///
/// # Arguments
///
/// * `keys` - Random keys, modified in place.
/// * `order` - Reusable buffer that receives the ascending gene indices.
/// * `start` - First sorted rank of the block.
/// * `changed_keys` - Number of ranks in the block; a block smaller than 2, larger than
///   `keys` or ending past the last rank leaves `keys` unchanged.
pub fn reverse_sorted_block(
    keys: &mut [f64],
    order: &mut Vec<usize>,
    start: usize,
    changed_keys: usize,
) {
    let n = keys.len();
    if changed_keys < 2 || changed_keys > n || start > n - changed_keys {
        return;
    }
    order.clear();
    order.extend(0..n);
    order.sort_unstable_by(|&first, &second| {
        keys[first]
            .total_cmp(&keys[second])
            .then(first.cmp(&second))
    });
    for offset in 0..changed_keys / 2 {
        keys.swap(
            order[start + offset],
            order[start + changed_keys - 1 - offset],
        );
    }
}
