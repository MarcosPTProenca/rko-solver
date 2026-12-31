//! Stage 1 research on lower-precision random keys (#414).
//!
//! Objective:
//! - Measure what `f32`, `u32` and `u16` random keys would change in decoded solutions, and what
//!   the key-handling loops would cost, without changing `rko-core`.
//!
//! Technical approach:
//! - Read-only views quantize a key and expand it back to `f64`.
//! - The paper-set parsers, decoders and independent verifiers are compiled from their single
//!   copy in `benchmarks/paper_set`.
//!
//! Flow (pseudocode):
//! 1. `quantize` defines the views.
//! 2. `diagnostics` compares decoded phenotypes of `f64` keys and their views.
//! 3. `kernels` times isolated loops over packed arrays.
//!
//! Important criteria:
//! - Thresholds are preregistered in `protocol.md`; nothing here is a solver prototype.
//!
//! Inputs/Outputs:
//! - Input: digest-verified instance files.
//! - Output: CSV rows printed by the binary.

pub mod diagnostics;
#[path = "../../paper_set/src/instance.rs"]
pub mod instance;
pub mod kernels;
#[path = "../../paper_set/src/mdkp.rs"]
pub mod mdkp;
#[path = "../../paper_set/src/qap.rs"]
pub mod qap;
pub mod quantize;
pub mod samples;
#[path = "../../paper_set/src/tsp.rs"]
pub mod tsp;
