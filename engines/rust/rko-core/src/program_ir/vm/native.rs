//! Native kernel operations for the decoder VM.
//!
//! Objective:
//! - Execute `SortKeyIndices`, `SortByScore`, and `ArgMinMasked` using reusable scratch.
//!
//! Technical approach:
//! - Encode floating-point keys into order-preserving `u64` bit keys (`-0.0 -> 0.0`),
//!   sort into thread-local `sort_buf`, and write deterministic integer outputs.
//!
//! Flow (pseudocode):
//! 1. Dispatch on `NativeOp` variant.
//! 2. Validate finite values where required and populate reusable `sort_buf` or scan masked scores.
//! 3. Write resulting indices into target scratch or scalar slots.
//!
//! Important criteria:
//! - Zero `unsafe` code, zero `//` comments, and reuses thread-local scratch buffers.
//!
//! Inputs/Outputs:
//! - Input: Candidate keys, `NativeOp`, and mutable `VmScratch`.
//! - Output: `Ok(())` or `ProgramError` on non-finite scores.

use super::VmScratch;
use crate::program_ir::ir::{NativeOp, ProgramError};

fn sortable_key(value: f64) -> u64 {
    let bits = (value + 0.0).to_bits();
    if bits & (1_u64 << 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

fn sort_and_store_indices(sort_buf: &mut [(u64, u32)], dst: &mut [i64]) {
    sort_buf.sort_unstable();
    for (slot, &(_, id)) in dst.iter_mut().zip(sort_buf.iter()) {
        *slot = id as i64;
    }
}

/// Execute one native kernel statement inside worker scratch.
pub(super) fn exec_native(
    keys: &[f64],
    op: &NativeOp,
    scratch: &mut VmScratch,
) -> Result<(), ProgramError> {
    match op {
        NativeOp::SortKeyIndices {
            key_offset,
            len,
            out_scratch_i64,
        } => {
            exec_sort_key_indices(keys, *key_offset, *len, *out_scratch_i64, scratch);
            Ok(())
        }
        NativeOp::SortByScore {
            len,
            score_scratch_f64,
            out_scratch_i64,
        } => exec_sort_by_score(*len, *score_scratch_f64, *out_scratch_i64, scratch),
        NativeOp::ArgMinMasked {
            len,
            score_scratch_f64,
            mask_scratch_i64,
            out_var_i64,
        } => exec_argmin_masked(
            *len,
            *score_scratch_f64,
            *mask_scratch_i64,
            *out_var_i64,
            scratch,
        ),
    }
}

fn exec_sort_key_indices(
    keys: &[f64],
    key_offset: usize,
    len: usize,
    out_scratch_i64: usize,
    scratch: &mut VmScratch,
) {
    scratch.sort_buf.clear();
    for i in 0..len {
        scratch
            .sort_buf
            .push((sortable_key(keys[key_offset + i]), i as u32));
    }
    let dst = &mut scratch.scratch_i64[out_scratch_i64][..len];
    sort_and_store_indices(&mut scratch.sort_buf, dst);
}

fn exec_sort_by_score(
    len: usize,
    score_scratch_f64: usize,
    out_scratch_i64: usize,
    scratch: &mut VmScratch,
) -> Result<(), ProgramError> {
    scratch.sort_buf.clear();
    let scores = &scratch.scratch_f64[score_scratch_f64][..len];
    for (i, &val) in scores.iter().enumerate() {
        if !val.is_finite() {
            return Err(ProgramError::new(
                "UNSUPPORTED_NON_FINITE",
                "SortByScore encountered non-finite score",
            ));
        }
        scratch.sort_buf.push((sortable_key(val), i as u32));
    }
    let dst = &mut scratch.scratch_i64[out_scratch_i64][..len];
    sort_and_store_indices(&mut scratch.sort_buf, dst);
    Ok(())
}

fn exec_argmin_masked(
    len: usize,
    score_scratch_f64: usize,
    mask_scratch_i64: usize,
    out_var_i64: usize,
    scratch: &mut VmScratch,
) -> Result<(), ProgramError> {
    let scores = &scratch.scratch_f64[score_scratch_f64][..len];
    let mask = &scratch.scratch_i64[mask_scratch_i64][..len];
    let mut best_idx: i64 = -1;
    let mut best_val = f64::INFINITY;
    for i in 0..len {
        if mask[i] == 0 {
            continue;
        }
        let v = scores[i];
        if !v.is_finite() {
            return Err(ProgramError::new(
                "UNSUPPORTED_NON_FINITE",
                "ArgMinMasked encountered non-finite score",
            ));
        }
        if best_idx == -1 || v < best_val {
            best_idx = i as i64;
            best_val = v;
        }
    }
    scratch.vars_i64[out_var_i64] = best_idx;
    Ok(())
}
