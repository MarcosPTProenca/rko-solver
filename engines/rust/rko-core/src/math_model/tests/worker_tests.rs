//! Concurrent evaluation test for mathematical models.
//!
//! Objective:
//! - Verify that workers sharing a compiled model get independent results.
//!
//! Technical approach:
//! - Start two workers together and evaluate distinct assignments repeatedly.
//!
//! Flow (pseudocode):
//! 1. Compile one facility model.
//! 2. Release both workers at a barrier.
//! 3. Compare each worker's scores against hand-computed objectives.
//!
//! Important criteria:
//! - Both workers share the model but use different inputs and expected scores.
//!
//! Inputs/Outputs:
//! - Input: A binary facility model and two feasible assignments.
//! - Output: Assertions for the score of each assignment.

use super::*;

/// Check that two workers get distinct scores from the same model.
///
/// For `sample_facility_plan` (`obj = 10*x0 + 20*x1 + 2*x2 + 3*x3`, rows `x2 + x3 = 1`,
/// `x2 - x0 <= 0`, `x3 - x1 <= 0`, integer `[0, 1]` bounds):
/// - `[1.0, 0.0, 1.0, 0.0]` maps to `[1, 0, 1, 0]`, satisfying all rows with score `10 + 2 = 12.0`.
/// - `[0.0, 1.0, 0.0, 1.0]` maps to `[0, 1, 0, 1]`, satisfying all rows with score `20 + 3 = 23.0`.
#[test]
fn shared_model_keeps_worker_scratch_isolated() {
    let model = CompiledMathModel::new(sample_facility_plan()).unwrap();
    let cases = [([1.0, 0.0, 1.0, 0.0], 12.0), ([0.0, 1.0, 0.0, 1.0], 23.0)];
    for workers in [1, 2, 4] {
        let barrier = std::sync::Barrier::new(workers);
        std::thread::scope(|scope| {
            for worker in 0..workers {
                let (model, barrier) = (&model, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    for iteration in 0..64 {
                        let (keys, expected) = cases[(worker + iteration) % cases.len()];
                        assert_eq!(model.evaluate(&keys), expected);
                    }
                });
            }
        });
    }
}
