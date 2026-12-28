//! Compiled math model evaluation against an independent oracle.
//!
//! Objective:
//! - Check key mapping, objective, violations and both scoring modes on a model that mixes
//!   integer, continuous and fixed variables, a quadratic term and a range row.
//!
//! Technical approach:
//! - `Oracle` recomputes every quantity from the written model, without the plan's sparse
//!   arrays, and is compared with `CompiledMathModel` on seeded random keys.
//!
//! Flow (pseudocode):
//! 1. Build the plan of the model below for one direction and scoring mode.
//! 2. Draw keys and compute the oracle witness.
//! 3. Compare `decode`, `evaluate` and `score_assignment_slice` with it.
//!
//! Important criteria:
//! - Model: `x` integer in [0, 4], `y` continuous in [0, 3], `z` fixed to 2.
//! - Objective `3x - 2y + 5z + 0.5xy + 1`; row `2 <= x + y <= 5`.
//!
//! Inputs/Outputs:
//! - Input: seeded keys.
//! - Output: pass or fail.

use rko_core::math_model::CompiledMathModel;
use rko_core::math_model::MathModelPlan;
use rko_core::math_model::MathScoring;
use rko_core::problem::Problem;
use rko_core::rng::Rng;

/// Lowest and highest objective over the variable bounds.
const BOUNDS: (f64, f64) = (5.0, 29.0);

/// The plan of the model in the module header.
fn plan(maximize: bool, scoring: MathScoring) -> MathModelPlan {
    MathModelPlan {
        n_vars: 3,
        free_indices: vec![0, 1],
        base_values: vec![0.0, 0.0, 2.0],
        lower: vec![0.0, 0.0],
        upper: vec![4.0, 3.0],
        is_integer: vec![true, false],
        maximize,
        obj_coeffs: vec![3.0, -2.0, 5.0],
        obj_constant: 1.0,
        quad_i: vec![0],
        quad_j: vec![1],
        quad_coeffs: vec![0.5],
        obj_lower: BOUNDS.0,
        obj_upper: BOUNDS.1,
        row_offsets: vec![0, 2],
        row_cols: vec![0, 1],
        row_coeffs: vec![1.0, 1.0],
        row_constants: vec![0.0],
        row_lower: vec![2.0],
        row_upper: vec![5.0],
        row_lower_tol: vec![1e-9],
        row_upper_tol: vec![1e-9],
        row_scales: vec![5.0],
        scoring,
    }
}

/// Expected witness of one key pair.
struct Oracle {
    /// Variable values.
    values: [f64; 3],
    /// Objective in the model's own direction.
    objective: f64,
    /// Violation of the row beyond its tolerance.
    violation: f64,
    /// Minimization score.
    score: f64,
}

impl Oracle {
    /// Evaluates the written model.
    fn new(keys: &[f64], maximize: bool, scoring: MathScoring) -> Self {
        let x = (keys[0] * 5.0).floor().min(4.0);
        let y = keys[1] * 3.0;
        let objective = 3.0 * x - 2.0 * y + 10.0 + 0.5 * x * y + 1.0;
        let residual = (2.0 - (x + y)).max(0.0) + (x + y - 5.0).max(0.0);
        let violation = (residual - 1e-9).max(0.0);
        let oriented = if maximize { -objective } else { objective };
        let score = match scoring {
            MathScoring::WeightedPenalty(weight) if violation > 0.0 => {
                oriented + weight * residual * residual
            }
            MathScoring::WeightedPenalty(_) => oriented,
            MathScoring::FeasibilityFirst if violation > 0.0 => 1.0 + violation / 5.0,
            MathScoring::FeasibilityFirst => {
                let fraction = (objective - BOUNDS.0) / (BOUNDS.1 - BOUNDS.0);
                let ranked = if maximize { 1.0 - fraction } else { fraction };
                0.5 * ranked.clamp(0.0, 1.0)
            }
        };
        Self {
            values: [x, y, 2.0],
            objective,
            violation,
            score,
        }
    }
}

/// Whether two values agree within the oracle tolerance.
fn close(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-9
}

#[test]
fn decoding_and_scoring_match_the_oracle() {
    let mut rng = Rng::new(123);
    let mut seen = [false; 2];
    for maximize in [false, true] {
        for scoring in [
            MathScoring::FeasibilityFirst,
            MathScoring::WeightedPenalty(500.0),
        ] {
            let model = CompiledMathModel::new(plan(maximize, scoring)).expect("valid plan");
            for _ in 0..200 {
                let keys = [rng.f64(), rng.f64()];
                let expected = Oracle::new(&keys, maximize, scoring);
                let actual = model.decode(&keys).expect("valid keys");
                assert_eq!(actual.values, expected.values);
                assert!(close(actual.objective, expected.objective));
                assert_eq!(actual.feasible, expected.violation == 0.0);
                assert!(close(actual.total_violation, expected.violation));
                assert!(close(actual.max_violation, expected.violation));
                assert!(close(actual.score, expected.score));
                assert!(close(model.evaluate(&keys), expected.score));
                assert!(close(
                    model.score_assignment_slice(&actual.values),
                    expected.score
                ));
                seen[usize::from(actual.feasible)] = true;
            }
        }
    }
    assert_eq!(seen, [true, true]);
}
