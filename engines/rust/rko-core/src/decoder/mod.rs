//! Declarative random-key decoder IR and native execution engine.
//!
//! Objective:
//! - Group the typed IR v1 contract (`ir`) and thread-local zero-allocation runtime
//!   (`runtime`) behind one cohesive pure-Rust module in `rko_core`.
//!
//! Technical approach:
//! - Separate compile-time schema/domain/DAG validation from hot-path execution.
//! - Re-export all public IR and runtime types from `rko_core::decoder`.
//!
//! Flow (pseudocode):
//! 1. Construct `DecoderPlan` with `InstanceData`, `KeySlice`, and `DecoderOp`.
//! 2. Compile via `CompiledDecoder::compile(plan)`.
//! 3. Pass `&CompiledDecoder` to `rko_core::engine::run_portfolio` as `&dyn Problem`.
//!
//! Important criteria:
//! - Zero `unsafe` code, zero external dependencies, and no per-evaluation allocations.
//!
//! Inputs/Outputs:
//! - Input: `DecoderPlan` and random-key vectors.
//! - Output: `CompiledDecoder` and deterministic `DecodedAssignment` / scalar scores.

pub mod ir;
pub mod runtime;
#[cfg(test)]
mod tests;

pub use ir::{
    CostMode, DecoderError, DecoderOp, DecoderPlan, InstanceData, KeySlice, SCHEMA_VERSION,
    UNASSIGNED,
};
pub use runtime::{CompiledDecoder, DecodedAssignment};
