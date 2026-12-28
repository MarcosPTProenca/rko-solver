//! Standalone symmetric Euclidean TSP problem package for the RKO native core.
//!
//! Specification:
//! - Data: cities with ids 1 to n and plane coordinates, in the TSPLIB subset of `instance`.
//! - Decision: a closed tour, written as the city ids in visiting order.
//! - Hard constraint: every city is visited exactly once.
//! - Objective: minimize the tour length, the sum of `floor(sqrt(dx^2 + dy^2) + 0.5)` over
//!   consecutive cities, including the return to the first one (TSPLIB `EUC_2D`).
//! - Keys: one per city in id order; cities are visited by ascending key.
//! - Not supported: other distance types, asymmetric or explicit matrices, fixed edges, time
//!   windows and several vehicles.
//!
//! Objective:
//! - Solve a real problem with `rko-core` from a native executable, with a verified witness.
//!
//! Technical approach:
//! - Problem modules: `instance`, `decoder`, `objective` and `verify`.
//! - Problem-independent modules: `cli`, `input`, `problem`, `report`, `solve`, `telemetry`.
//!
//! Flow (pseudocode):
//! 1. Load and validate an immutable `Instance`.
//! 2. Search random keys, decoding each into a tour and scoring it.
//! 3. Decode the best keys, verify the witness independently and report it as JSON.
//!
//! Important criteria:
//! - Search improvements change only `decoder`; `rko-core` is never modified.
//! - The verifier shares no code with the decoder or the objective.
//!
//! Inputs/Outputs:
//! - Input: an instance file and run settings.
//! - Output: one JSON document on standard output.

#[path = "../../native-knapsack/src/cli.rs"]
pub mod cli;
pub mod decoder;
#[path = "../../native-knapsack/src/input.rs"]
pub mod input;
pub mod instance;
pub mod objective;
#[path = "../../native-knapsack/src/problem.rs"]
pub mod problem;
#[path = "../../native-knapsack/src/report.rs"]
pub mod report;
#[path = "../../native-knapsack/src/solve.rs"]
pub mod solve;
#[path = "../../native-knapsack/src/telemetry.rs"]
pub mod telemetry;
pub mod verify;
