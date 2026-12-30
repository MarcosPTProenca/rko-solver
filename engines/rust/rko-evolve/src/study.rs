//! Sealed confirmation study of frozen decoders.
//!
//! Objective:
//! - Run the native protocol of `docs/confirmation-study.md` without any choice left to the
//!   moment when results exist.
//!
//! Technical approach:
//! - `design`: the registered values.
//! - `manifest`: freeze of the arms, code identity, images and exposed instances.
//! - `cohort`: sealed instances from the seed of the owner, with fixed references.
//! - `ledger` and `collector`: resumable execution of every cell exactly once.
//! - `analysis` and `report`: the registered test and its tables, plot and LaTeX section.
//! - `cli`: the commands of these steps.
//!
//! Flow (pseudocode):
//! 1. Freeze the arms of finished campaigns.
//! 2. Draw the cohort from the seed.
//! 3. Collect all cells, then analyze and report them.
//!
//! Important criteria:
//! - No step calls a model; decoders run only through the `Runner` of the campaigns.
//! - No inference exists for an incomplete panel.
//!
//! Inputs/Outputs:
//! - Input: campaign directories, a secret seed and a `Runner`.
//! - Output: a study directory and a report directory.

pub mod analysis;
pub mod cli;
pub mod cohort;
pub mod collector;
pub mod design;
pub mod ledger;
pub mod manifest;
pub mod report;
