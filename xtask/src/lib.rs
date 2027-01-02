//! Repository quality gates and developer tooling of RKO.
//!
//! Objective: run every repository check with Cargo and Git only.
//!
//! Approach: one module per check, each returning a [`Report`] instead of printing or exiting, so
//! the command line, the Git hooks and the tests share one implementation.
//!
//! Flow: resolve the repository, run the requested check, print its report, exit with its verdict.
//!
//! Criteria: no check changes a file unless asked to, and no command raises a recorded baseline.
//!
//! Inputs/outputs: the repository and `cargo xtask` arguments in; a report and an exit status out.

pub mod architecture;
pub mod cargo;
pub mod comments;
pub mod dead_code;
pub mod debt;
pub mod docs;
pub mod document_noise;
pub mod duplication;
pub mod hooks;
pub mod lexer;
pub mod licenses;
pub mod mutation;
pub mod quality;
pub mod ratchet;
pub mod repository;
pub mod rust_functions;
pub mod scientific_claim;
pub mod structure;

/// Result of an operation that can fail for an external reason.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Verdict and printable text of one check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// Whether the check holds.
    pub passed: bool,
    /// Text for the developer.
    pub text: String,
}

impl Report {
    /// Report a check that holds.
    pub fn pass(text: impl Into<String>) -> Self {
        Self {
            passed: true,
            text: text.into(),
        }
    }

    /// Report a failed check with its findings as a list.
    pub fn fail(title: &str, findings: &[String]) -> Self {
        Self {
            passed: false,
            text: format!("{title}:\n- {}", findings.join("\n- ")),
        }
    }
}
