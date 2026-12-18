//! Native mathematical model input validation.
//!
//! Objective:
//! - Reject malformed plans and candidate keys before evaluation.
//!
//! Technical approach:
//! - Check the shape and values of model arrays in dependency order.
//!
//! Flow (pseudocode):
//! 1. Validate variable bounds and free-variable indices.
//! 2. Validate objective terms, sparse constraint rows, and scoring.
//! 3. Validate key count and range at the checked evaluation boundary.
//!
//! Important criteria:
//! - Keep the first specific diagnostic and never read unvalidated indices.
//!
//! Inputs/Outputs:
//! - Input: Model plans or candidate key slices.
//! - Output: Success or a specific mathematical model error.

use super::{MathModelError, MathModelPlan, MathScoring};

/// Check that the candidate has the expected number of finite unit-interval keys.
pub(super) fn validate_keys(keys: &[f64], expected: usize) -> Result<(), MathModelError> {
    if keys.len() != expected {
        return Err(MathModelError::new(format!(
            "expected {expected} keys, got {}",
            keys.len()
        )));
    }
    for &key in keys {
        if !key.is_finite() || !(0.0..=1.0).contains(&key) {
            return Err(MathModelError::new(
                "all keys must be finite floats in [0, 1]",
            ));
        }
    }
    Ok(())
}

/// Validate every plan section before constructing a native evaluator.
pub(super) fn validate_plan(plan: &MathModelPlan) -> Result<(), MathModelError> {
    validate_variables(plan)?;
    validate_objective(plan)?;
    validate_rows(plan)?;
    validate_scoring(plan)?;
    Ok(())
}

fn validate_variables(plan: &MathModelPlan) -> Result<(), MathModelError> {
    if plan.base_values.len() != plan.n_vars {
        return Err(MathModelError::new("base_values length must match n_vars"));
    }
    if !plan.base_values.iter().all(|v| v.is_finite()) {
        return Err(MathModelError::new("base_values must be finite"));
    }
    validate_free_variables(plan)
}

fn validate_free_variables(plan: &MathModelPlan) -> Result<(), MathModelError> {
    let n_free = plan.free_indices.len();
    if plan.lower.len() != n_free || plan.upper.len() != n_free || plan.is_integer.len() != n_free {
        return Err(MathModelError::new(
            "free variable bound arrays must match free_indices length",
        ));
    }
    let mut seen = vec![false; plan.n_vars];
    for (idx, &var_idx) in plan.free_indices.iter().enumerate() {
        validate_free_entry(plan, idx, var_idx, &mut seen)?;
    }
    Ok(())
}

fn validate_free_entry(
    plan: &MathModelPlan,
    idx: usize,
    var_idx: usize,
    seen: &mut [bool],
) -> Result<(), MathModelError> {
    if var_idx >= plan.n_vars || seen[var_idx] {
        return Err(MathModelError::new(
            "free_indices contains out-of-range or duplicate variable index",
        ));
    }
    seen[var_idx] = true;
    let lo = plan.lower[idx];
    let hi = plan.upper[idx];
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(MathModelError::new(
            "free variable bounds must be finite with lower <= upper",
        ));
    }
    Ok(())
}

fn validate_objective(plan: &MathModelPlan) -> Result<(), MathModelError> {
    if plan.obj_coeffs.len() != plan.n_vars {
        return Err(MathModelError::new("obj_coeffs length must match n_vars"));
    }
    if !plan.obj_constant.is_finite()
        || !plan.obj_lower.is_finite()
        || !plan.obj_upper.is_finite()
        || plan.obj_lower > plan.obj_upper
        || !plan.obj_coeffs.iter().all(|c| c.is_finite())
    {
        return Err(MathModelError::new(
            "objective coefficients, constant, and bounds must be finite",
        ));
    }
    validate_quadratic_objective(plan)
}

fn validate_quadratic_objective(plan: &MathModelPlan) -> Result<(), MathModelError> {
    if plan.quad_i.len() != plan.quad_coeffs.len() || plan.quad_j.len() != plan.quad_coeffs.len() {
        return Err(MathModelError::new(
            "quadratic term arrays must have equal length",
        ));
    }
    if plan
        .quad_i
        .iter()
        .chain(&plan.quad_j)
        .any(|&idx| idx >= plan.n_vars)
    {
        return Err(MathModelError::new(
            "quadratic term index must be below n_vars",
        ));
    }
    if !plan.quad_coeffs.iter().all(|c| c.is_finite()) {
        return Err(MathModelError::new("quadratic coefficients must be finite"));
    }
    Ok(())
}

fn validate_rows(plan: &MathModelPlan) -> Result<(), MathModelError> {
    let n_rows = plan.row_constants.len();
    validate_row_shapes(plan, n_rows)?;
    for r in 0..n_rows {
        if plan.row_offsets[r] > plan.row_offsets[r + 1] {
            return Err(MathModelError::new("row_offsets must be non-decreasing"));
        }
        if !valid_row_metadata(plan, r) {
            return Err(MathModelError::new(
                "row bounds, constants, tolerances, and scales must be valid",
            ));
        }
    }
    validate_row_coefficients(plan)
}

fn validate_row_shapes(plan: &MathModelPlan, n_rows: usize) -> Result<(), MathModelError> {
    if plan.row_offsets.len() != n_rows + 1 {
        return Err(MathModelError::new(
            "row_offsets length must equal n_rows + 1",
        ));
    }
    let metadata = [
        &plan.row_lower,
        &plan.row_upper,
        &plan.row_lower_tol,
        &plan.row_upper_tol,
        &plan.row_scales,
    ];
    if metadata.iter().any(|field| field.len() != n_rows) {
        return Err(MathModelError::new("row metadata arrays must match n_rows"));
    }
    if plan.row_cols.len() != plan.row_coeffs.len() {
        return Err(MathModelError::new(
            "row_cols and row_coeffs must have equal length",
        ));
    }
    if plan.row_offsets[0] != 0 || plan.row_offsets[n_rows] != plan.row_cols.len() {
        return Err(MathModelError::new(
            "row_offsets must start at 0 and end at nnz",
        ));
    }
    Ok(())
}

fn validate_row_coefficients(plan: &MathModelPlan) -> Result<(), MathModelError> {
    for (&col, &coeff) in plan.row_cols.iter().zip(&plan.row_coeffs) {
        if col >= plan.n_vars || !coeff.is_finite() {
            return Err(MathModelError::new(
                "row column index out of range or non-finite coefficient",
            ));
        }
    }
    Ok(())
}

fn valid_row_metadata(plan: &MathModelPlan, row: usize) -> bool {
    let tolerances = [plan.row_lower_tol[row], plan.row_upper_tol[row]];
    plan.row_constants[row].is_finite()
        && tolerances
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        && plan.row_scales[row].is_finite()
        && plan.row_scales[row] > 0.0
        && plan.row_lower[row] <= plan.row_upper[row]
}

fn validate_scoring(plan: &MathModelPlan) -> Result<(), MathModelError> {
    if let MathScoring::WeightedPenalty(weight) = plan.scoring
        && (!weight.is_finite() || weight <= 0.0)
    {
        return Err(MathModelError::new(
            "weighted penalty weight must be finite and positive",
        ));
    }
    Ok(())
}
