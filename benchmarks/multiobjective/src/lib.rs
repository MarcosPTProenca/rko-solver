//! Decoder-based biobjective knapsack on the unchanged RKO core (research spike, #413).
//!
//! Objective:
//! - Measure what an external problem package can approximate of a Pareto front without any
//!   multiobjective contract in `rko-core`.
//!
//! Technical approach:
//! - A random-key decoder shared by every arm, an independent verifier, fixed scalarizations
//!   over `rko_core::problem::Problem`, and a bounded nondominated archive kept outside the
//!   engine. A small NSGA-II over the same decoder is the Pareto-aware reference arm.
//!
//! Flow (pseudocode):
//! 1. Read an instance and its reference front.
//! 2. Spend one evaluation budget per arm and collect verified nondominated vectors.
//! 3. Compare each collection with the reference front.
//!
//! Important criteria:
//! - Both objectives are maximized and kept as exact integers.
//! - The engine stays scalar; nothing here is a native multiobjective engine.
//!
//! Inputs/Outputs:
//! - Input: instance files, seeds and evaluation budgets.
//! - Output: approximate fronts and their quality indicators.

pub mod archive;
pub mod decomposition;
pub mod evaluator;
pub mod instance;
pub mod metrics;
pub mod nsga2;
pub mod oracle;
pub mod scalarize;
pub mod verify;
