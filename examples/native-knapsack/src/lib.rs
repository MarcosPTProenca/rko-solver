//! Standalone 0/1 Knapsack problem package for the RKO native core.
//!
//! Specification:
//! - Data: a capacity and items with a unique id, a weight and a profit, all integers >= 0.
//! - Decision: the set of selected item ids.
//! - Hard constraint: the total weight of the selection does not exceed the capacity.
//! - Objective: maximize the total profit; the engine minimizes its negative.
//! - Keys: one per item in file order, read as its packing priority.
//! - Not supported: fractional or repeated items, several knapsacks and real-valued data.
//!
//! Objective:
//! - Solve a real problem with `rko-core` from a native executable, with a verified witness.
//!
//! Technical approach:
//! - Problem modules: `instance`, `decoder`, `objective`, `problem`, `verify` and `report`.
//! - Problem-independent modules: `cli`, `input`, `solve` and `telemetry`.
//!
//! Flow (pseudocode):
//! 1. Load and validate an immutable `Instance`.
//! 2. Search random keys, decoding each into a selection and scoring it.
//! 3. Decode the best keys, verify the witness independently and report it as JSON.
//!
//! Important criteria:
//! - Search improvements change only `decoder`; `rko-core` is never modified.
//! - The verifier shares no code with the decoder or the objective.
//!
//! Inputs/Outputs:
//! - Input: an instance JSON file and run settings.
//! - Output: one JSON document on standard output.

pub mod cli;
pub mod decoder;
pub mod input;
pub mod instance;
pub mod objective;
pub mod problem;
pub mod report;
pub mod solve;
pub mod telemetry;
pub mod verify;
