//! Native bounded linear and mixed-integer mathematical model evaluator.
//!
//! Objective:
//! - Evaluate compiled bounded linear and mixed-integer mathematical models directly in
//!   Rust as a lock-free `Problem`, with zero Python callbacks and zero per-evaluation
//!   heap allocations on the hot path.
//!
//! Technical approach:
//! - Receive validated variable domains, folded objective coefficients, and CSR sparse
//!   constraint rows once at compile time.
//! - Reuse a thread-local `MathScratch` buffer to map random keys in `[0, 1]` to exact
//!   continuous, integer, or binary variable values, compute the original objective, and
//!   accumulate row violations in a single sparse pass.
//! - Support both `feasibility_first` and `weighted_penalty` scoring matching
//!   `CompiledLinearModel` semantics, plus direct variable-assignment evaluation for
//!   external decoders.
//!
//! Flow (pseudocode):
//! 1. Validate dimensions, CSR offsets, finite bounds, and scoring parameters once in
//!    `CompiledMathModel::new`.
//! 2. On `Problem::evaluate(keys)`, copy fixed base values into thread-local scratch,
//!    map free keys to bounded continuous/integer values, evaluate objective and sparse
//!    rows, and return the scalar minimization score.
//! 3. On `decode(keys)` or `evaluate_assignment(values)`, return the full
//!    `MathModelEvaluation` witness for inspection and oracle verification.
//!
//! Important criteria:
//! - `unsafe` code is forbidden; zero per-evaluation heap allocations in `evaluate`.
//! - Deterministic across concurrent worker threads because scratch is thread-local.
//! - Non-finite keys or malformed dimensions fail explicitly on checked entrypoints.
//!
//! Inputs/Outputs:
//! - Input: validated `MathModelPlan` at compile time and finite key slices at evaluation.
//! - Output: finite minimization score or `MathModelEvaluation` witness.

use crate::problem::Problem;
use std::cell::RefCell;
use std::fmt;

/// Scoring mode used to convert objective and constraint violations into a search score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MathScoring {
    /// Rank all feasible solutions in `[0.0, 0.5]` and infeasible solutions above `1.0`.
    FeasibilityFirst,
    /// Add `weight * sum(residual^2)` for violated rows to the oriented objective.
    WeightedPenalty(f64),
}

/// Validation or evaluation error raised by `CompiledMathModel`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MathModelError {
    message: String,
}

impl MathModelError {
    /// Create a new error with a diagnostic message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for MathModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for MathModelError {}

/// Immutable compiled mathematical model specification transferred once into Rust.
#[derive(Clone, Debug)]
pub struct MathModelPlan {
    /// Total number of variables in the original model (free and fixed).
    pub n_vars: usize,
    /// Original variable index for each free random-key coordinate.
    pub free_indices: Vec<usize>,
    /// Fixed variable values (0.0 at free variable positions), length `n_vars`.
    pub base_values: Vec<f64>,
    /// Inclusive lower bound for each free variable, length `free_indices.len()`.
    pub lower: Vec<f64>,
    /// Inclusive upper bound for each free variable, length `free_indices.len()`.
    pub upper: Vec<f64>,
    /// Whether each free variable has an integer or binary domain.
    pub is_integer: Vec<bool>,
    /// Whether the original objective is maximization.
    pub maximize: bool,
    /// Objective coefficients in original variable order, length `n_vars`.
    pub obj_coeffs: Vec<f64>,
    /// Original objective constant term (unfolded).
    pub obj_constant: f64,
    /// First variable index of each quadratic objective term, length `quad_coeffs.len()`.
    pub quad_i: Vec<usize>,
    /// Second variable index of each quadratic objective term (`i <= j` is not required).
    pub quad_j: Vec<usize>,
    /// Coefficient of each quadratic term `c * x[i] * x[j]` in original units.
    pub quad_coeffs: Vec<f64>,
    /// Conservative lower endpoint of the original objective over variable bounds.
    pub obj_lower: f64,
    /// Conservative upper endpoint of the original objective over variable bounds.
    pub obj_upper: f64,
    /// CSR row offsets into `row_cols` and `row_coeffs`, length `n_rows + 1`.
    pub row_offsets: Vec<usize>,
    /// Column indices for nonzero constraint terms.
    pub row_cols: Vec<usize>,
    /// Coefficients for nonzero constraint terms.
    pub row_coeffs: Vec<f64>,
    /// Constant offsets for each constraint row, length `n_rows`.
    pub row_constants: Vec<f64>,
    /// Lower bounds for each constraint row (`f64::NEG_INFINITY` if absent).
    pub row_lower: Vec<f64>,
    /// Upper bounds for each constraint row (`f64::INFINITY` if absent).
    pub row_upper: Vec<f64>,
    /// Lower-side feasibility tolerance for each constraint row.
    pub row_lower_tol: Vec<f64>,
    /// Upper-side feasibility tolerance for each constraint row.
    pub row_upper_tol: Vec<f64>,
    /// Normalization scale for each constraint row.
    pub row_scales: Vec<f64>,
    /// Scoring strategy for mapping objective and violations to a minimization score.
    pub scoring: MathScoring,
}

/// Complete evaluation witness for one variable assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct MathModelEvaluation {
    /// Decoded or supplied variable values in original variable order.
    pub values: Vec<f64>,
    /// Original objective value (before sign negation for maximization).
    pub objective: f64,
    /// Scalar minimization score used by the search engine.
    pub score: f64,
    /// Whether all constraints satisfy their declared tolerances.
    pub feasible: bool,
    /// Maximum adjusted constraint violation across all rows.
    pub max_violation: f64,
    /// Sum of adjusted constraint violations across all rows.
    pub total_violation: f64,
}

#[derive(Default)]
struct MathScratch {
    values: Vec<f64>,
}

thread_local! {
    static MATH_SCRATCH: RefCell<MathScratch> = RefCell::new(MathScratch::default());
}

/// Validated, thread-safe native mathematical model implementing `Problem`.
#[derive(Clone, Debug)]
pub struct CompiledMathModel {
    plan: MathModelPlan,
}

impl CompiledMathModel {
    /// Validate and freeze a `MathModelPlan` for lock-free native evaluation.
    pub fn new(plan: MathModelPlan) -> Result<Self, MathModelError> {
        validate_plan(&plan)?;
        Ok(Self { plan })
    }

    /// Return the immutable validated plan.
    #[must_use]
    pub fn plan(&self) -> &MathModelPlan {
        &self.plan
    }

    /// Number of original variables (free and fixed).
    #[must_use]
    pub fn n_vars(&self) -> usize {
        self.plan.n_vars
    }

    /// Number of constraint rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.plan.row_constants.len()
    }

    /// Checked scalar evaluation for direct Python or API callers.
    pub fn evaluate_checked(&self, keys: &[f64]) -> Result<f64, MathModelError> {
        validate_keys(keys, self.plan.free_indices.len())?;
        Ok(self.evaluate(keys))
    }

    /// Decode `keys` and return the complete variable assignment and feasibility witness.
    pub fn decode(&self, keys: &[f64]) -> Result<MathModelEvaluation, MathModelError> {
        validate_keys(keys, self.plan.free_indices.len())?;
        let mut values = self.plan.base_values.clone();
        map_keys_into(&self.plan, keys, &mut values);
        Ok(self.score_values(values))
    }

    /// Evaluate an externally constructed complete variable assignment without key mapping.
    pub fn evaluate_assignment(
        &self,
        values: &[f64],
    ) -> Result<MathModelEvaluation, MathModelError> {
        if values.len() != self.plan.n_vars {
            return Err(MathModelError::new(format!(
                "expected {} variable values, got {}",
                self.plan.n_vars,
                values.len()
            )));
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(MathModelError::new("all variable values must be finite"));
        }
        Ok(self.score_values(values.to_vec()))
    }

    /// Evaluate an externally constructed assignment into a scalar score without allocation.
    #[must_use]
    pub fn score_assignment_slice(&self, values: &[f64]) -> f64 {
        let (objective, feasible, _max_viol, _total_viol, score) =
            evaluate_slice(&self.plan, values);
        let _ = (objective, feasible);
        score
    }

    fn score_values(&self, values: Vec<f64>) -> MathModelEvaluation {
        let (objective, feasible, max_violation, total_violation, score) =
            evaluate_slice(&self.plan, &values);
        MathModelEvaluation {
            values,
            objective,
            score,
            feasible,
            max_violation,
            total_violation,
        }
    }
}

impl Problem for CompiledMathModel {
    fn dimension(&self) -> usize {
        self.plan.free_indices.len()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        MATH_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let n_vars = self.plan.n_vars;
            if scratch.values.len() < n_vars {
                scratch.values.resize(n_vars, 0.0);
            }
            let buf = &mut scratch.values[..n_vars];
            buf.copy_from_slice(&self.plan.base_values);
            map_keys_into(&self.plan, keys, buf);
            let (_obj, _feasible, _max_v, _tot_v, score) = evaluate_slice(&self.plan, buf);
            score
        })
    }
}

fn map_keys_into(plan: &MathModelPlan, keys: &[f64], values: &mut [f64]) {
    for (k_idx, &var_idx) in plan.free_indices.iter().enumerate() {
        let key = keys[k_idx].clamp(0.0, 1.0);
        let lo = plan.lower[k_idx];
        let hi = plan.upper[k_idx];
        let mapped = if plan.is_integer[k_idx] {
            let width = hi - lo + 1.0;
            (lo + (key * width).floor()).min(hi)
        } else {
            lo + key * (hi - lo)
        };
        values[var_idx] = mapped.clamp(lo, hi);
    }
}

fn evaluate_slice(plan: &MathModelPlan, values: &[f64]) -> (f64, bool, f64, f64, f64) {
    let mut objective = plan.obj_constant;
    for (&coeff, &val) in plan.obj_coeffs.iter().zip(values.iter()) {
        if coeff != 0.0 {
            objective += coeff * val;
        }
    }
    for ((&i, &j), &coeff) in plan.quad_i.iter().zip(&plan.quad_j).zip(&plan.quad_coeffs) {
        objective += coeff * values[i] * values[j];
    }

    let n_rows = plan.row_constants.len();
    let mut feasible = true;
    let mut max_violation = 0.0_f64;
    let mut total_violation = 0.0_f64;
    let mut guidance = 0.0_f64;
    let mut sq_penalty = 0.0_f64;

    for r in 0..n_rows {
        let start = plan.row_offsets[r];
        let end = plan.row_offsets[r + 1];
        let mut activity = plan.row_constants[r];
        for idx in start..end {
            activity += plan.row_coeffs[idx] * values[plan.row_cols[idx]];
        }
        let lower = plan.row_lower[r];
        let upper = plan.row_upper[r];
        let lr = if lower.is_finite() {
            (lower - activity).max(0.0)
        } else {
            0.0
        };
        let ur = if upper.is_finite() {
            (activity - upper).max(0.0)
        } else {
            0.0
        };
        let lv = (lr - plan.row_lower_tol[r]).max(0.0);
        let uv = (ur - plan.row_upper_tol[r]).max(0.0);
        if lv > 0.0 || uv > 0.0 {
            feasible = false;
            let row_v = lv.max(uv);
            if row_v > max_violation {
                max_violation = row_v;
            }
            total_violation += lv + uv;
            let scale = plan.row_scales[r];
            guidance += (lv + uv) / scale;
            if lv > 0.0 {
                sq_penalty += lr * lr;
            }
            if uv > 0.0 {
                sq_penalty += ur * ur;
            }
        }
    }

    let oriented = if plan.maximize { -objective } else { objective };
    let score = match plan.scoring {
        MathScoring::WeightedPenalty(weight) => oriented + weight * sq_penalty,
        MathScoring::FeasibilityFirst => {
            if feasible {
                let width = plan.obj_upper - plan.obj_lower;
                let mut fraction = if width > 0.0 {
                    (objective - plan.obj_lower) / width
                } else {
                    0.0
                };
                if plan.maximize && width > 0.0 {
                    fraction = 1.0 - fraction;
                }
                0.5 * fraction.clamp(0.0, 1.0)
            } else {
                1.0 + guidance / (n_rows.max(1) as f64)
            }
        }
    };

    (objective, feasible, max_violation, total_violation, score)
}

fn validate_keys(keys: &[f64], expected: usize) -> Result<(), MathModelError> {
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

fn validate_plan(plan: &MathModelPlan) -> Result<(), MathModelError> {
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
    let n_free = plan.free_indices.len();
    if plan.lower.len() != n_free || plan.upper.len() != n_free || plan.is_integer.len() != n_free {
        return Err(MathModelError::new(
            "free variable bound arrays must match free_indices length",
        ));
    }
    let mut seen = vec![false; plan.n_vars];
    for (idx, &var_idx) in plan.free_indices.iter().enumerate() {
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
    if plan.row_offsets.len() != n_rows + 1 {
        return Err(MathModelError::new(
            "row_offsets length must equal n_rows + 1",
        ));
    }
    if plan.row_lower.len() != n_rows
        || plan.row_upper.len() != n_rows
        || plan.row_lower_tol.len() != n_rows
        || plan.row_upper_tol.len() != n_rows
        || plan.row_scales.len() != n_rows
    {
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
    for r in 0..n_rows {
        if plan.row_offsets[r] > plan.row_offsets[r + 1] {
            return Err(MathModelError::new("row_offsets must be non-decreasing"));
        }
        if !plan.row_constants[r].is_finite()
            || !plan.row_lower_tol[r].is_finite()
            || plan.row_lower_tol[r] < 0.0
            || !plan.row_upper_tol[r].is_finite()
            || plan.row_upper_tol[r] < 0.0
            || !plan.row_scales[r].is_finite()
            || plan.row_scales[r] <= 0.0
            || plan.row_lower[r].is_nan()
            || plan.row_upper[r].is_nan()
            || plan.row_lower[r] > plan.row_upper[r]
        {
            return Err(MathModelError::new(
                "row bounds, constants, tolerances, and scales must be valid",
            ));
        }
    }
    for (&col, &coeff) in plan.row_cols.iter().zip(plan.row_coeffs.iter()) {
        if col >= plan.n_vars || !coeff.is_finite() {
            return Err(MathModelError::new(
                "row column index out of range or non-finite coefficient",
            ));
        }
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_facility_plan() -> MathModelPlan {
        MathModelPlan {
            n_vars: 4,
            free_indices: vec![0, 1, 2, 3],
            base_values: vec![0.0; 4],
            lower: vec![0.0; 4],
            upper: vec![1.0; 4],
            is_integer: vec![true; 4],
            maximize: false,
            obj_coeffs: vec![10.0, 20.0, 2.0, 3.0],
            obj_constant: 0.0,
            quad_i: Vec::new(),
            quad_j: Vec::new(),
            quad_coeffs: Vec::new(),
            obj_lower: 0.0,
            obj_upper: 35.0,
            row_offsets: vec![0, 2, 4, 6],
            row_cols: vec![2, 3, 2, 0, 3, 1],
            row_coeffs: vec![1.0, 1.0, 1.0, -1.0, 1.0, -1.0],
            row_constants: vec![0.0, 0.0, 0.0],
            row_lower: vec![1.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
            row_upper: vec![1.0, 0.0, 0.0],
            row_lower_tol: vec![1e-9, 0.0, 0.0],
            row_upper_tol: vec![1e-9, 1e-9, 1e-9],
            row_scales: vec![2.0, 2.0, 2.0],
            scoring: MathScoring::WeightedPenalty(1000.0),
        }
    }

    #[test]
    fn evaluates_feasible_and_infeasible_candidates() {
        let model = CompiledMathModel::new(sample_facility_plan()).unwrap();
        let feasible = model.decode(&[0.9, 0.1, 0.9, 0.1]).unwrap();
        assert!(feasible.feasible);
        assert_eq!(feasible.values, vec![1.0, 0.0, 1.0, 0.0]);
        assert!((feasible.objective - 12.0).abs() < 1e-12);
        assert!((feasible.score - 12.0).abs() < 1e-12);

        let infeasible = model.decode(&[0.1, 0.1, 0.9, 0.1]).unwrap();
        assert!(!infeasible.feasible);
        assert!((infeasible.max_violation - 1.0).abs() < 1e-8);
        assert!(infeasible.score > 1000.0);
    }

    #[test]
    fn rejects_invalid_keys_and_plans() {
        let model = CompiledMathModel::new(sample_facility_plan()).unwrap();
        assert!(model.evaluate_checked(&[0.5, 0.5]).is_err());
        assert!(model.evaluate_checked(&[f64::NAN, 0.5, 0.5, 0.5]).is_err());
        assert!(model.evaluate_checked(&[1.5, 0.5, 0.5, 0.5]).is_err());

        let mut bad = sample_facility_plan();
        bad.row_offsets = vec![0, 1];
        assert!(CompiledMathModel::new(bad).is_err());
    }

    #[test]
    fn evaluates_feasibility_first_and_assignment_slice() {
        let mut plan = sample_facility_plan();
        plan.scoring = MathScoring::FeasibilityFirst;
        let model = CompiledMathModel::new(plan).unwrap();
        let eval = model.evaluate_assignment(&[1.0, 0.0, 1.0, 0.0]).unwrap();
        assert!(eval.feasible);
        assert!(eval.score >= 0.0 && eval.score <= 0.5);
        assert_eq!(
            model.score_assignment_slice(&[1.0, 0.0, 1.0, 0.0]),
            eval.score
        );
    }
}
