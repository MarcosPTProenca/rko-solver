//! Deterministic random stream from a public or secret 64-bit seed.
//!
//! Objective:
//! - Give the cohort generator, the random edits and the study order one reproducible source
//!   of draws that nobody can predict without the seed.
//!
//! Technical approach:
//! - SHA-256 in counter mode over a domain name, the seed words and a block counter.
//!
//! Flow (pseudocode):
//! 1. Hash the domain and the words into a key.
//! 2. For each draw, hash the key with the next counter and take eight bytes.
//! 3. Reject draws that would bias a bounded value.
//!
//! Important criteria:
//! - Equal domain and words give equal draws on every host.
//! - Different domains never share a stream.
//!
//! Inputs/Outputs:
//! - Input: a domain name and seed words.
//! - Output: uniform integers and permutations.

use sha2::Digest;
use sha2::Sha256;

/// Counter-mode stream of uniform integers.
#[derive(Clone, Debug)]
pub struct Stream {
    /// Hash of the domain and the words.
    key: [u8; 32],
    /// Draws taken so far.
    counter: u64,
}

impl Stream {
    /// Starts the stream of `domain` and `words`.
    #[must_use]
    pub fn new(domain: &str, words: &[u64]) -> Self {
        let mut hash = Sha256::new();
        hash.update((domain.len() as u64).to_le_bytes());
        hash.update(domain.as_bytes());
        for word in words {
            hash.update(word.to_le_bytes());
        }
        Self {
            key: hash.finalize().into(),
            counter: 0,
        }
    }

    /// Next uniform 64-bit value.
    pub fn draw(&mut self) -> u64 {
        let mut hash = Sha256::new();
        hash.update(self.key);
        hash.update(self.counter.to_le_bytes());
        self.counter += 1;
        let digest = hash.finalize();
        digest[..8]
            .iter()
            .rev()
            .fold(0, |value, byte| (value << 8) | u64::from(*byte))
    }

    /// Uniform value from zero to `bound - 1`.
    ///
    /// # Panics
    ///
    /// Panics when `bound` is zero.
    pub fn below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "a draw needs a positive bound");
        let limit = u64::MAX - u64::MAX % bound;
        loop {
            let value = self.draw();
            if value < limit {
                return value % bound;
            }
        }
    }

    /// Uniform index into a collection of `length` entries.
    ///
    /// # Panics
    ///
    /// Panics when `length` is zero.
    pub fn index(&mut self, length: usize) -> usize {
        self.below(length as u64) as usize
    }

    /// Puts `items` into a uniform order.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            items.swap(last, self.index(last + 1));
        }
    }
}
