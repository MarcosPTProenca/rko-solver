//! Experimental hill climbing over the decoder of a native Rust problem package.
//!
//! Objective:
//! - Let an external coding harness propose decoders while trusted code decides which one is
//!   kept, without an LLM API, a provider SDK or a Python runtime.
//!
//! Technical approach:
//! - `source`: bounded, screened and hashed decoder text, the only mutable input.
//! - `spec` and `reference`: the evaluation protocol, frozen before any feedback.
//! - `runner`, `podman` and `process`: isolated compilation and execution.
//! - `evaluation`: independent verification and scoring of every panel cell.
//! - `journal` and `campaign`: durable state, budgets and the decision rule.
//! - `batch` and `timeline`: one authorization for linked campaigns and their history.
//! - `export` and `cli`: replayable result and command line.
//! - `edit`, `tour`, `stream` and `study`: the random-edit control and the sealed
//!   confirmation study of the frozen decoders.
//!
//! Flow (pseudocode):
//! 1. Freeze a specification and measure the seed decoder.
//! 2. Reserve an attempt, hand out a request and receive one source file.
//! 3. Wait for the owner to approve the exact source hash, unless a batch authorization
//!    covers the campaign.
//! 4. Compile and run it in containers, verify each witness here and compare with the incumbent.
//! 5. Export the incumbent and replay it without a harness.
//!
//! Important criteria:
//! - Generated code is never compiled or executed outside a rootless Podman container; there
//!   is no fallback and no switch that adds one.
//! - Only the verified objective counts; every other number a candidate prints is a claim.
//! - `docs/self-evolve.md` states the threat model and what it does not cover.
//!
//! Inputs/Outputs:
//! - Input: a campaign configuration, decoder files and owner decisions.
//! - Output: a campaign directory, JSON documents and an exported decoder.

pub mod batch;
pub mod campaign;
pub mod cli;
pub mod edit;
pub mod evaluation;
pub mod export;
pub mod journal;
pub mod podman;
pub mod process;
pub mod reference;
pub mod runner;
pub mod source;
pub mod spec;
pub mod stream;
pub mod study;
pub mod timeline;
pub mod tour;
