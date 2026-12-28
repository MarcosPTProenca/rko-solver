//! Standalone 0/1 Knapsack problem package for the RKO native core.
//!
//! Objective:
//! - Solve a real problem with `rko-core` from a native executable, with a verified witness.
//!
//! Technical approach:
//! - Typed reader, decoder, objective and independent verifier are separate modules; a thin
//!   `Problem` adapter connects them to `engine::run_portfolio`.
//!
//! Flow (pseudocode):
//! 1. Load and validate an immutable `Instance`.
//! 2. Search random keys, decoding each into a selection and scoring it.
//! 3. Decode the best keys, verify the witness independently and report it as JSON.
//!
//! Important criteria:
//! - Only `decoder` is meant to be changed by users; `rko-core` is never modified.
//! - The verifier shares no arithmetic with the decoder or the objective.
//!
//! Inputs/Outputs:
//! - Input: an instance JSON file and run settings.
//! - Output: one JSON document on standard output.

pub mod cli;
pub mod decoder;
pub mod instance;
pub mod objective;
pub mod problem;
pub mod report;
pub mod solve;
pub mod verify;
