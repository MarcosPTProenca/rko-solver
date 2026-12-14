//! Declarative random-key decoder IR and native execution engine.
//!
//! Objective:
//! - Group the typed IR v1/v2 contract (`ir`, `predicates`, `validate`, `validate_ops`) and
//!   thread-local zero-allocation runtime (`scratch`, `runtime`, `ops`, `ops_group`,
//!   `ops_timeline`) behind one cohesive pure-Rust module in `rko_core`.
//!
//! Technical approach:
//! - Separate compile-time schema/domain/DAG validation from hot-path execution.
//! - Re-export all public IR, predicate, and runtime types from `rko_core::decoder`.
//!
//! Flow (pseudocode):
//! 1. Construct `DecoderPlan` with `InstanceData`, `KeySlice`, `PredicateAtom`, and `DecoderOp`.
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
mod ops;
mod ops_group;
mod ops_timeline;
pub mod predicates;
pub mod runtime;
mod scratch;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_slice2;
mod validate;
mod validate_ops;
mod validate_predicates;

pub use ir::{
    AssignPolicy, CostMode, DecoderError, DecoderOp, DecoderPlan, InstanceData, KeySlice,
    SCHEMA_VERSION, SCHEMA_VERSION_V2, UNASSIGNED,
};
pub use predicates::{IntervalTable, PredicateAtom, RelationCsr, RelationDomain};
pub use runtime::{CompiledDecoder, DecodedAssignment};
