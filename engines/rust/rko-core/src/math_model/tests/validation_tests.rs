//! Regression tests for native mathematical model validation.
//!
//! Objective:
//! - Verify that malformed plans fail before evaluation with specific diagnostics.
//!
//! Technical approach:
//! - Corrupt one field at a time in a valid binary facility model.
//!
//! Flow (pseudocode):
//! 1. Construct the valid plan.
//! 2. Apply one mutation.
//! 3. Compare the compilation error with the expected diagnostic.
//!
//! Important criteria:
//! - Each mutation exercises the public compiler independently.
//!
//! Inputs/Outputs:
//! - Input: Malformed model plans.
//! - Output: Assertions on compiler diagnostics.

use super::*;

type InvalidPlanCase = (fn(&mut MathModelPlan), &'static str);

/// Exercise malformed variable, objective, and constraint data through compilation.
#[test]
fn rejects_malformed_plans_with_specific_diagnostics() {
    let cases: &[InvalidPlanCase] = &[
        (
            |p| p.base_values.clear(),
            "base_values length must match n_vars",
        ),
        (
            |p| p.base_values[0] = f64::NAN,
            "base_values must be finite",
        ),
        (
            |p| p.lower.clear(),
            "free variable bound arrays must match free_indices length",
        ),
        (
            |p| p.free_indices[1] = 0,
            "free_indices contains out-of-range or duplicate variable index",
        ),
        (
            |p| p.lower[0] = 2.0,
            "free variable bounds must be finite with lower <= upper",
        ),
        (
            |p| p.obj_coeffs.clear(),
            "obj_coeffs length must match n_vars",
        ),
        (
            |p| p.obj_upper = f64::INFINITY,
            "objective coefficients, constant, and bounds must be finite",
        ),
        (
            |p| p.quad_i.push(0),
            "quadratic term arrays must have equal length",
        ),
        (
            |p| {
                p.quad_i.push(p.n_vars);
                p.quad_j.push(0);
                p.quad_coeffs.push(1.0);
            },
            "quadratic term index must be below n_vars",
        ),
        (
            |p| {
                p.quad_i.push(0);
                p.quad_j.push(0);
                p.quad_coeffs.push(f64::NAN);
            },
            "quadratic coefficients must be finite",
        ),
        (
            |p| p.row_lower_tol.clear(),
            "row metadata arrays must match n_rows",
        ),
        (
            |p| p.row_coeffs.clear(),
            "row_cols and row_coeffs must have equal length",
        ),
        (
            |p| p.row_offsets[0] = 1,
            "row_offsets must start at 0 and end at nnz",
        ),
        (
            |p| p.row_offsets[1] = 5,
            "row_offsets must be non-decreasing",
        ),
        (
            |p| p.row_scales[0] = 0.0,
            "row bounds, constants, tolerances, and scales must be valid",
        ),
        (
            |p| p.row_cols[0] = p.n_vars,
            "row column index out of range or non-finite coefficient",
        ),
        (
            |p| p.scoring = MathScoring::WeightedPenalty(0.0),
            "weighted penalty weight must be finite and positive",
        ),
    ];
    for (mutate, diagnostic) in cases {
        let mut plan = sample_facility_plan();
        mutate(&mut plan);
        assert_eq!(
            CompiledMathModel::new(plan).unwrap_err().to_string(),
            *diagnostic
        );
    }
}
