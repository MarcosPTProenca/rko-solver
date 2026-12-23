//! Swap pair selection for the local-search swap sweep.
//!
//! Objective:
//! - Choose which coordinate pairs the swap sweep evaluates: every pair (`Exhaustive`, the
//!   legacy default) or a capped uniform sample without replacement (`Sampled`).
//!
//! Technical approach:
//! - The exhaustive source walks the upper triangle row by row without storing anything.
//! - Pairs of the sampled source are addressed by a row-major upper-triangle index, decoded to
//!   `(i, j)` in `O(log n)` by binary search over the row starts.
//! - Sampling uses Floyd's algorithm: exactly `min(n(n-1)/2, 20n)` distinct indices with a
//!   bounded number of draws and `O(20n)` memory, sorted so the order depends only on the seed.
//!
//! Flow (pseudocode):
//! 1. Exhaustive: yield `(i, j)` for `i < j < n` in row-major order.
//! 2. Sampled: compute `cap = min(n(n-1)/2, 20n)`; when `cap` equals the pair count take every
//!    index without drawing, otherwise draw `cap` distinct indices with Floyd's loop and sort them.
//! 3. Sampled: decode each stored index with `pair_at` as the sweep consumes it.
//!
//! Important criteria:
//! - Pair counts at most `20n` are exhaustive and leave the generator untouched.
//! - Sampled indices are distinct, in range, and reproducible for a fixed seed.
//!
//! Inputs/Outputs:
//! - Input: a swap policy, the number of keys `n`, and the generator (used only when sampling).
//! - Output: a `SwapPairs` iterator yielding `(usize, usize)` pairs with `i < j < n`.

use std::collections::HashSet;
use std::str::FromStr;

use crate::rng::Rng;

/// Swap candidates per key when the sampled swap neighborhood caps the pair count.
const SWAP_SAMPLE_PER_KEY: u64 = 20;

/// Pair-selection policy of the swap sweep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SwapNeighborhood {
    /// Every coordinate pair, the legacy quadratic sweep.
    #[default]
    Exhaustive,
    /// At most `min(n(n-1)/2, 20n)` distinct pairs drawn uniformly without replacement.
    Sampled,
}

impl SwapNeighborhood {
    /// Returns the name accepted by `FromStr`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exhaustive => "exhaustive",
            Self::Sampled => "sampled",
        }
    }
}

impl FromStr for SwapNeighborhood {
    type Err = String;

    /// Parses `exhaustive` or `sampled`.
    ///
    /// # Arguments
    ///
    /// * `value` - The policy name.
    ///
    /// # Returns
    ///
    /// The matching `SwapNeighborhood`.
    ///
    /// # Errors
    ///
    /// Returns an error message naming the value when it is neither policy.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "exhaustive" => Ok(Self::Exhaustive),
            "sampled" => Ok(Self::Sampled),
            other => Err(format!("unknown swap neighborhood: {other}")),
        }
    }
}

/// Iterator over the `(i, j)` swap pairs of one sweep, with `i < j < n`.
pub(crate) enum SwapPairs {
    /// Row-major walk of the upper triangle, holding the current row and column.
    Exhaustive {
        /// Number of keys.
        n: usize,
        /// Current first index of the pair.
        row: usize,
        /// Current second index of the pair.
        column: usize,
    },
    /// Pairs decoded from the sorted sample indices.
    Sampled {
        /// Number of keys used to decode each index.
        n: usize,
        /// Remaining sorted row-major pair indices.
        indices: std::vec::IntoIter<u64>,
    },
}

impl Iterator for SwapPairs {
    type Item = (usize, usize);

    /// Advances to the next swap pair.
    ///
    /// # Returns
    ///
    /// The next `(i, j)` pair, or `None` once every pair of the sweep was produced.
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Exhaustive { n, row, column } => {
                if *column >= *n {
                    *row += 1;
                    *column = *row + 1;
                }
                if *row + 1 >= *n {
                    return None;
                }
                let pair = (*row, *column);
                *column += 1;
                Some(pair)
            }
            Self::Sampled { n, indices } => indices.next().map(|index| pair_at(*n, index)),
        }
    }
}

/// Builds the pair iterator of one swap sweep for the given policy.
///
/// # Arguments
///
/// * `policy` - The swap neighborhood policy of the search.
/// * `n` - Number of keys.
/// * `rng` - Generator consumed only by the sampled policy.
///
/// # Returns
///
/// A `SwapPairs` iterator over the pairs the sweep evaluates.
pub(crate) fn pair_source(policy: SwapNeighborhood, n: usize, rng: &mut Rng) -> SwapPairs {
    match policy {
        SwapNeighborhood::Exhaustive => SwapPairs::Exhaustive {
            n,
            row: 0,
            column: 1,
        },
        SwapNeighborhood::Sampled => SwapPairs::Sampled {
            n,
            indices: pair_sample(n, rng).into_iter(),
        },
    }
}

/// Number of pairs of `n` keys, `n(n-1)/2`.
#[inline]
fn pair_total(n: usize) -> u64 {
    let n = n as u64;
    n * n.saturating_sub(1) / 2
}

/// Maps a row-major upper-triangle index to its `(i, j)` pair with `i < j < n`.
///
/// Binary-searches the row whose first index does not exceed `index`, in `O(log n)`.
#[inline]
fn pair_at(n: usize, index: u64) -> (usize, usize) {
    let row_start = |row: usize| {
        let row = row as u64;
        row * (2 * n as u64 - row - 1) / 2
    };
    let (mut low, mut high) = (0, n - 2);
    while low < high {
        let mid = (low + high).div_ceil(2);
        if row_start(mid) <= index {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let column = low + 1 + usize::try_from(index - row_start(low)).unwrap_or(usize::MAX);
    (low, column)
}

/// Draws the sorted row-major indices of the swap pairs to evaluate.
///
/// Uses all `n(n-1)/2` pairs (drawing no random numbers) when that count is at most
/// `20n`; otherwise draws exactly `20n` distinct pairs with Floyd's algorithm, which
/// needs `O(20n)` memory and a bounded number of draws, and sorts them so the sweep order
/// depends only on the seed.
///
/// # Arguments
///
/// * `n` - Number of keys, at least two for a non-empty pair space.
/// * `rng` - Generator consumed only when sampling.
///
/// # Returns
///
/// The sorted pair indices, with `pair_total(n)` entries when the count is not capped.
fn pair_sample(n: usize, rng: &mut Rng) -> Vec<u64> {
    let total = pair_total(n);
    let cap = total.min(SWAP_SAMPLE_PER_KEY * n as u64);
    if cap == total {
        return (0..total).collect();
    }
    let mut chosen = HashSet::with_capacity(usize::try_from(cap).unwrap_or(usize::MAX));
    let mut out = Vec::with_capacity(usize::try_from(cap).unwrap_or(usize::MAX));
    for j in total - cap..total {
        let draw = rng.below(usize::try_from(j + 1).unwrap_or(usize::MAX)) as u64;
        let pick = if chosen.insert(draw) {
            draw
        } else {
            chosen.insert(j);
            j
        };
        out.push(pick);
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_index_decoding_is_a_bijection_onto_upper_triangle() {
        for n in 2..=9 {
            let total = (n * (n - 1) / 2) as u64;
            let mut seen = HashSet::new();
            for index in 0..total {
                let (i, j) = pair_at(n, index);
                assert!(i < j && j < n, "pair ({i}, {j}) out of range for n={n}");
                assert!(seen.insert((i, j)), "duplicate pair for n={n}");
            }
            assert_eq!(seen.len() as u64, total);
        }
    }

    #[test]
    fn exhaustive_source_yields_every_pair_in_row_major_order() {
        for n in 0..=6 {
            let mut expected = Vec::new();
            for i in 0..n {
                for j in i + 1..n {
                    expected.push((i, j));
                }
            }
            let mut rng = Rng::new(1);
            let pairs: Vec<(usize, usize)> =
                pair_source(SwapNeighborhood::Exhaustive, n, &mut rng).collect();
            assert_eq!(pairs, expected, "n={n}");
        }
    }

    #[test]
    fn small_instances_sample_every_pair_without_drawing_random_numbers() {
        for n in [2, 3, 5, 41] {
            let mut rng = Rng::new(9);
            let mut reference = Rng::new(9);
            let total = (n * (n - 1) / 2) as u64;
            assert_eq!(pair_sample(n, &mut rng), (0..total).collect::<Vec<u64>>());
            assert_eq!(rng.next_u64(), reference.next_u64(), "rng untouched");
        }
    }

    #[test]
    fn large_instances_draw_capped_distinct_sorted_pairs_reproducibly() {
        let n = 1000;
        let first = pair_sample(n, &mut Rng::new(7));
        let second = pair_sample(n, &mut Rng::new(7));
        assert_eq!(first.len(), 20 * n);
        assert!(
            first.windows(2).all(|pair| pair[0] < pair[1]),
            "sorted and distinct"
        );
        assert_eq!(first, second, "same seed, same sample");
        let total = (n * (n - 1) / 2) as u64;
        assert!(first.iter().all(|&index| index < total));
    }
}
