//! Deterministic quantization of random keys and the views built from it.
//!
//! Objective:
//! - Define one rounding and boundary policy per representation.
//!
//! Technical approach:
//! - `Key` is the storage type of a packed population; `Arm` names a read-only view, including
//!   the hypothetical uniform 24-bit grid that has no storage type.
//!
//! Flow (pseudocode):
//! 1. Clamp the input into `[0, 1)`.
//! 2. Store it with the arm's rounding.
//! 3. Expand it back to `f64` exactly.
//!
//! Important criteria:
//! - Every expanded value is in `[0, 1)`.
//! - `f32` rounds to nearest and replaces `1.0` with the largest binary32 below one.
//! - Fixed-point grids round down.
//!
//! Inputs/Outputs:
//! - Input: `f64` keys.
//! - Output: packed values and their `f64` expansions.

use std::cmp::Ordering;

/// Largest `f64` below one, the upper clamp of every view.
pub const BELOW_ONE: f64 = 1.0 - f64::EPSILON / 2.0;

/// Storage type of one packed random key.
pub trait Key: Copy + Default + 'static {
    /// Stores `value`, clamped into `[0, 1)`.
    fn pack(value: f64) -> Self;

    /// Expands the stored value to `f64`.
    fn expand(self) -> f64;

    /// The `f64` keys a decoder reads: expanded into `scratch`, or the row itself for `f64`.
    fn decodable<'a>(row: &'a [Self], scratch: &'a mut [f64]) -> &'a [f64] {
        for (slot, &key) in scratch.iter_mut().zip(row) {
            *slot = key.expand();
        }
        scratch
    }

    /// `chosen` when `take` is true, otherwise `other`, computed with a bit mask.
    fn masked(take: bool, chosen: Self, other: Self) -> Self;

    /// Orders two stored keys by value.
    fn order(&self, other: &Self) -> Ordering;
}

/// Clamps a key into `[0, 1)`.
#[inline]
#[must_use]
pub fn clamp_unit(value: f64) -> f64 {
    value.clamp(0.0, BELOW_ONE)
}

impl Key for f64 {
    #[inline]
    fn masked(take: bool, chosen: Self, other: Self) -> Self {
        let mask = u64::from(take).wrapping_neg();
        Self::from_bits((chosen.to_bits() & mask) | (other.to_bits() & !mask))
    }

    #[inline]
    fn pack(value: f64) -> Self {
        clamp_unit(value)
    }

    #[inline]
    fn expand(self) -> f64 {
        self
    }

    #[inline]
    fn decodable<'a>(row: &'a [Self], _scratch: &'a mut [f64]) -> &'a [f64] {
        row
    }

    #[inline]
    fn order(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }
}

impl Key for f32 {
    #[inline]
    fn masked(take: bool, chosen: Self, other: Self) -> Self {
        let mask = u32::from(take).wrapping_neg();
        Self::from_bits((chosen.to_bits() & mask) | (other.to_bits() & !mask))
    }

    #[inline]
    fn pack(value: f64) -> Self {
        (clamp_unit(value) as f32).min(1.0_f32.next_down())
    }

    #[inline]
    fn expand(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn order(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }
}

impl Key for u32 {
    #[inline]
    fn masked(take: bool, chosen: Self, other: Self) -> Self {
        let mask = u32::from(take).wrapping_neg();
        (chosen & mask) | (other & !mask)
    }

    #[inline]
    fn pack(value: f64) -> Self {
        (clamp_unit(value) * 4_294_967_296.0) as u32
    }

    #[inline]
    fn expand(self) -> f64 {
        f64::from(self) * (1.0 / 4_294_967_296.0)
    }

    #[inline]
    fn order(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }
}

impl Key for u16 {
    #[inline]
    fn masked(take: bool, chosen: Self, other: Self) -> Self {
        let mask = u16::from(take).wrapping_neg();
        (chosen & mask) | (other & !mask)
    }

    #[inline]
    fn pack(value: f64) -> Self {
        (clamp_unit(value) * 65_536.0) as u16
    }

    #[inline]
    fn expand(self) -> f64 {
        f64::from(self) * (1.0 / 65_536.0)
    }

    #[inline]
    fn order(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }
}

/// Read-only view compared by the diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// Unchanged baseline.
    F64,
    /// Round to nearest binary32.
    F32,
    /// Hypothetical uniform 24-bit grid.
    U24,
    /// Uniform 32-bit grid.
    U32,
    /// Uniform 16-bit grid.
    U16,
}

/// Every arm, baseline first.
pub const ARMS: [Arm; 5] = [Arm::F64, Arm::F32, Arm::U24, Arm::U32, Arm::U16];

impl Arm {
    /// Protocol label of the arm.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::U24 => "u24",
            Self::U32 => "u32",
            Self::U16 => "u16",
        }
    }

    /// The value of `key` as this representation would hold it.
    #[inline]
    #[must_use]
    pub fn view(self, key: f64) -> f64 {
        match self {
            Self::F64 => key,
            Self::F32 => f32::pack(key).expand(),
            Self::U24 => (clamp_unit(key) * 16_777_216.0).floor() / 16_777_216.0,
            Self::U32 => u32::pack(key).expand(),
            Self::U16 => u16::pack(key).expand(),
        }
    }

    /// Writes the view of `keys` into `out`.
    pub fn view_into(self, keys: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(keys.iter().map(|&key| self.view(key)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixtures() -> Vec<f64> {
        let grid = |bits: i32| 2.0_f64.powi(-bits);
        let mut values = vec![0.0, f64::from_bits(1), f64::MIN_POSITIVE, 0.5, BELOW_ONE];
        for bits in [16, 24, 25, 26, 32] {
            for base in [
                grid(bits),
                0.5 - grid(bits),
                0.5 + grid(bits),
                1.0 - grid(bits),
            ] {
                values.extend([base.next_down(), base, base.next_up()]);
            }
        }
        values.push(0.5_f64.next_down());
        values
    }

    #[test]
    fn every_fixture_stays_in_the_unit_interval() {
        for value in fixtures() {
            for arm in ARMS {
                let view = arm.view(value);
                assert!((0.0..1.0).contains(&view), "{} of {value}", arm.label());
            }
        }
    }

    #[test]
    fn views_never_invert_the_order_of_two_keys() {
        let mut values = fixtures();
        values.sort_by(f64::total_cmp);
        for arm in ARMS {
            for pair in values.windows(2) {
                assert!(arm.view(pair[0]) <= arm.view(pair[1]), "{}", arm.label());
            }
        }
    }

    #[test]
    fn fixed_point_floors_and_keeps_the_half_threshold() {
        for arm in [Arm::U16, Arm::U24, Arm::U32] {
            for value in fixtures() {
                assert!(arm.view(value) <= value);
                assert_eq!(arm.view(value) >= 0.5, value >= 0.5, "{}", arm.label());
            }
        }
        assert_eq!(u32::pack(BELOW_ONE), u32::MAX);
        assert_eq!(u16::pack(BELOW_ONE), u16::MAX);
    }

    #[test]
    fn f32_rounding_crosses_the_half_threshold_and_never_reaches_one() {
        let under = 0.5 - 2.0_f64.powi(-27);
        assert!(under < 0.5);
        assert_eq!(Arm::F32.view(under), 0.5);
        assert_eq!(Arm::F32.view(BELOW_ONE), f64::from(1.0_f32.next_down()));
    }

    #[test]
    fn masked_selection_returns_the_requested_key() {
        assert_eq!(<f64 as Key>::masked(true, 0.25, 0.5), 0.25);
        assert_eq!(<f32 as Key>::masked(false, 0.25, 0.5), 0.5);
        assert_eq!(<u32 as Key>::masked(true, 7, 9), 7);
        assert_eq!(<u16 as Key>::masked(false, 7, 9), 9);
    }

    #[test]
    fn inputs_outside_the_domain_are_clamped() {
        for arm in [Arm::F32, Arm::U24, Arm::U32, Arm::U16] {
            assert_eq!(arm.view(-1.0), 0.0);
            assert!(arm.view(1.0) < 1.0);
        }
    }

    #[test]
    fn a_new_tie_is_possible_between_distinct_keys() {
        let (low, high) = (0.3, 0.3 + 1e-12);
        for arm in [Arm::F32, Arm::U24, Arm::U32, Arm::U16] {
            assert_eq!(arm.view(low), arm.view(high));
        }
        assert!(Arm::F64.view(low) < Arm::F64.view(high));
    }
}
