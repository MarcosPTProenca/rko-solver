//! Blending crossover of Nelder-Mead with dense and sparse gene-selection kernels.
//!
//! Objective:
//! - Build a child key vector from two parents, choosing for each gene which parent
//!   supplies it and whether the complement is taken, with a configurable per-gene
//!   mutation rate.
//!
//! Technical approach:
//! - `BlendKernel::Dense` draws one 64-bit word per gene: its high 53 bits drive the
//!   mutation test and bit zero drives the parent choice.
//! - `BlendKernel::Sparse` samples geometric gaps between mutations and packs the
//!   parent-choice bits, realising the same independent Bernoulli mutation law as the
//!   dense kernel.
//! - `BlendSettings` validates the kernel and the rate once, so the hot loop receives
//!   only checked values.
//!
//! Flow (pseudocode):
//! 1. Validate the kernel and the mutation rate in `[0, 1]`.
//! 2. For each gene, decide mutation and parent choice with the selected kernel.
//! 3. Write the child keys into the caller-owned output slice.
//!
//! Important criteria:
//! - Keys stay in `[0, 1)`; complement moves are clamped to 0.9999999.
//! - A mutation rate of zero or one short-circuits the geometric gap sampling.
//! - No allocation happens inside `blend_with`.
//!
//! Inputs/Outputs:
//! - Input: two parent key slices, the complement flag, the output slice, the settings and an `Rng`.
//! - Output: the child keys written into the output slice.

use std::str::FromStr;

use crate::rng::Rng;

/// Default per-gene mutation probability of the blending crossover.
pub const DEFAULT_BLEND_MUTATION_RATE: f64 = 0.02;

/// Gene-selection kernel of the blending crossover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlendKernel {
    /// One random word per gene; the legacy kernel.
    #[default]
    Dense,
    /// Geometric gaps between mutations with packed parent-choice bits.
    Sparse,
}

impl FromStr for BlendKernel {
    type Err = String;

    /// Parses `dense` or `sparse`.
    ///
    /// # Errors
    ///
    /// Returns the message naming the accepted kernels for any other text.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "dense" => Ok(Self::Dense),
            "sparse" => Ok(Self::Sparse),
            other => Err(format!(
                "unknown blend kernel {other:?}; use dense or sparse"
            )),
        }
    }
}

/// Kernel and per-gene mutation probability of the blending crossover.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendSettings {
    /// Gene-selection kernel.
    pub kernel: BlendKernel,
    /// Independent per-gene mutation probability, within `[0, 1]`.
    pub mutation_rate: f64,
}

impl Default for BlendSettings {
    /// Returns the legacy dense kernel at the 2% mutation probability.
    fn default() -> Self {
        Self {
            kernel: BlendKernel::Dense,
            mutation_rate: DEFAULT_BLEND_MUTATION_RATE,
        }
    }
}

impl BlendSettings {
    /// Builds validated blending settings.
    ///
    /// # Arguments
    ///
    /// * `kernel` - Gene-selection kernel.
    /// * `mutation_rate` - Per-gene mutation probability.
    ///
    /// # Returns
    ///
    /// The settings when the rate is finite and within `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns a message naming the rate when it is NaN, infinite or outside `[0, 1]`.
    pub fn new(kernel: BlendKernel, mutation_rate: f64) -> Result<Self, String> {
        if mutation_rate.is_finite() && (0.0..=1.0).contains(&mutation_rate) {
            Ok(Self {
                kernel,
                mutation_rate,
            })
        } else {
            Err(format!(
                "blend mutation rate must be finite and within [0, 1], got {mutation_rate}"
            ))
        }
    }

    /// Checks that the stored rate is finite and within `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns the same message as `BlendSettings::new` for an out-of-range rate.
    pub fn validate(&self) -> Result<(), String> {
        Self::new(self.kernel, self.mutation_rate).map(|_| ())
    }
}

/// Writes a uniform-crossover child with the default 2% dense mutation into `out`.
///
/// When `complement` is true, genes inherited from `parent_b` are replaced by
/// `clamp(1 - gene, 0, 0.9999999)`.
#[inline]
pub fn blend(parent_a: &[f64], parent_b: &[f64], complement: bool, out: &mut [f64], rng: &mut Rng) {
    blend_with(
        parent_a,
        parent_b,
        complement,
        out,
        rng,
        BlendSettings::default(),
    );
}

/// Writes a uniform-crossover child using the kernel and mutation rate of `settings`.
///
/// # Arguments
///
/// * `parent_a` - First parent keys, read at every gene.
/// * `parent_b` - Second parent keys, read at every gene.
/// * `complement` - Whether inherited genes from `parent_b` are complemented.
/// * `out` - Destination of the same length as the parents.
/// * `rng` - Generator owned by the calling search.
/// * `settings` - Validated kernel and mutation probability.
#[inline]
pub fn blend_with(
    parent_a: &[f64],
    parent_b: &[f64],
    complement: bool,
    out: &mut [f64],
    rng: &mut Rng,
    settings: BlendSettings,
) {
    debug_assert_eq!(parent_a.len(), parent_b.len());
    debug_assert_eq!(parent_a.len(), out.len());
    match settings.kernel {
        BlendKernel::Dense => {
            blend_dense(
                parent_a,
                parent_b,
                complement,
                out,
                rng,
                settings.mutation_rate,
            );
        }
        BlendKernel::Sparse => {
            blend_sparse(
                parent_a,
                parent_b,
                complement,
                out,
                rng,
                settings.mutation_rate,
            );
        }
    }
}

/// Returns the inherited value of one gene, complementing `parent_b` when requested.
#[inline]
fn inherit(gene_a: f64, gene_b: f64, complement: bool, from_b: bool) -> f64 {
    if !from_b {
        gene_a
    } else if complement {
        (1.0 - gene_b).clamp(0.0, 0.999_999_9)
    } else {
        gene_b
    }
}

/// Dense kernel: one word per gene, high bits for the mutation test and bit zero for the parent.
#[inline]
fn blend_dense(
    parent_a: &[f64],
    parent_b: &[f64],
    complement: bool,
    out: &mut [f64],
    rng: &mut Rng,
    mutation_rate: f64,
) {
    for ((slot, &gene_a), &gene_b) in out.iter_mut().zip(parent_a).zip(parent_b) {
        let word = rng.next_u64();
        if Rng::unit_from_word(word) < mutation_rate {
            *slot = rng.f64();
        } else {
            *slot = inherit(gene_a, gene_b, complement, word & 1 == 1);
        }
    }
}

/// Sparse kernel: jumps between mutations with geometric gaps and packs parent-choice bits.
///
/// Each gap is the number of inherited genes before the next mutation; the gap law is the
/// geometric distribution with success probability `mutation_rate`, which gives the same
/// per-gene Bernoulli mutations as the dense kernel.
#[inline]
fn blend_sparse(
    parent_a: &[f64],
    parent_b: &[f64],
    complement: bool,
    out: &mut [f64],
    rng: &mut Rng,
    mutation_rate: f64,
) {
    let width = out.len();
    let mut index = 0_usize;
    let mut bits = 0_u64;
    let mut left = 0_u32;
    while index < width {
        let remaining = width - index;
        let gap = geometric_gap(mutation_rate, rng);
        let inherited = if gap < remaining as f64 {
            gap as usize
        } else {
            remaining
        };
        for position in index..index + inherited {
            if left == 0 {
                bits = rng.next_u64();
                left = 64;
            }
            let from_b = bits & 1 == 1;
            bits >>= 1;
            left -= 1;
            out[position] = inherit(parent_a[position], parent_b[position], complement, from_b);
        }
        index += inherited;
        if index < width {
            out[index] = rng.f64();
            index += 1;
        }
    }
}

/// Draws the number of inherited genes before the next mutation, or infinity when none follows.
///
/// Uses inverse transform sampling on `U` in `(0, 1]`, so the logarithm is always finite. A
/// probability of zero returns infinity and a probability of one returns zero.
#[inline]
fn geometric_gap(mutation_rate: f64, rng: &mut Rng) -> f64 {
    geometric_gap_from_uniform(mutation_rate, 1.0 - rng.f64())
}

/// Maps a uniform draw in `(0, 1]` to the geometric gap of `mutation_rate`.
///
/// The gap is `floor(ln(uniform) / ln(1 - rate))`. A uniform of exactly one (the draw of
/// zero) gives a gap of zero, and a rate of zero or one short-circuits to infinity or zero.
///
/// # Arguments
///
/// * `mutation_rate` - Per-gene mutation probability, within `[0, 1]`.
/// * `uniform` - Uniform sample in `(0, 1]`.
///
/// # Returns
///
/// The non-negative number of inherited genes before the next mutation, or infinity.
#[inline]
fn geometric_gap_from_uniform(mutation_rate: f64, uniform: f64) -> f64 {
    if mutation_rate <= 0.0 {
        return f64::INFINITY;
    }
    if mutation_rate >= 1.0 {
        return 0.0;
    }
    (uniform.ln() / (-mutation_rate).ln_1p()).floor()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A uniform of one (a zero random draw) gives a zero gap for every rate.
    #[test]
    fn zero_random_draw_gives_a_zero_gap() {
        assert_eq!(geometric_gap_from_uniform(0.02, 1.0), 0.0);
        assert_eq!(geometric_gap_from_uniform(1e-9, 1.0), 0.0);
    }

    /// Rate 0 gives an infinite gap and rate 1 gives a zero gap.
    #[test]
    fn rate_bounds_short_circuit_the_gap() {
        assert_eq!(geometric_gap_from_uniform(0.0, 0.5), f64::INFINITY);
        assert_eq!(geometric_gap_from_uniform(1.0, 0.5), 0.0);
        assert_eq!(geometric_gap_from_uniform(1.0, 1e-300), 0.0);
    }

    /// The smallest uniform gives a non-NaN, non-negative gap for every positive rate.
    #[test]
    fn smallest_uniform_gives_a_finite_gap_for_every_positive_rate() {
        let smallest = 1.0 / 9_007_199_254_740_992.0;
        for rate in [
            f64::MIN_POSITIVE,
            5e-324,
            1e-300,
            1e-9,
            0.02,
            0.5,
            0.999_999,
        ] {
            let gap = geometric_gap_from_uniform(rate, smallest);
            assert!(!gap.is_nan(), "rate {rate}");
            assert!(gap >= 0.0, "rate {rate} gap {gap}");
        }
    }

    /// A smaller uniform draw gives a larger geometric gap.
    #[test]
    fn gap_is_monotone_in_the_uniform_draw() {
        let rate = 0.02;
        let near_zero = geometric_gap_from_uniform(rate, 1e-6);
        let near_one = geometric_gap_from_uniform(rate, 0.9);
        assert!(near_zero > near_one);
    }
}
