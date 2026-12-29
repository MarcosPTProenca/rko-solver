//! Boundary between the trusted controller and the isolated runtime.
//!
//! Objective:
//! - Let the campaign logic run against the container runtime or a test double.
//!
//! Technical approach:
//! - Four operations exchange bytes only; no path or handle of the host crosses the boundary.
//!
//! Flow (pseudocode):
//! 1. `qualify` the pinned image before spending any budget.
//! 2. `compile` one source into executable bytes.
//! 3. `solve` one panel cell with those bytes.
//! 4. `verify` a solve document with the image's immutable trusted verifier.
//!
//! Important criteria:
//! - `Candidate` errors reject a proposal; `Infrastructure` errors stop the campaign, because
//!   the state of the isolated work is not known.
//! - Returned bytes are untrusted.
//!
//! Inputs/Outputs:
//! - Input: an image id, decoder texts and jobs.
//! - Output: bytes, or a classified error.

use serde::Deserialize;
use serde::Serialize;

/// Runtime that passed qualification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Runtime {
    /// Content id of the image.
    pub image: String,
    /// Repository commit of the trusted sources inside the image.
    pub revision: String,
    /// Version reported by the container engine.
    pub engine: String,
}

/// One cell of the evaluation panel.
#[derive(Clone, Copy, Debug)]
pub struct Job<'a> {
    /// Exact bytes of the instance file.
    pub instance: &'a [u8],
    /// Seed of the solver.
    pub seed: u64,
    /// Evaluations after which each search stops.
    pub max_evaluations: u64,
    /// Search seconds, a safety ceiling above the evaluation budget.
    pub seconds: u64,
}

/// Failed isolated work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunError {
    /// The source did not compile, or its process misbehaved.
    Candidate(String),
    /// The runtime failed or its cleanup could not be confirmed.
    Infrastructure(String),
}

/// Isolated compilation and execution.
pub trait Runner {
    /// Checks the runtime and the effective restrictions of its containers.
    ///
    /// # Errors
    ///
    /// Returns a message when any restriction is missing; no candidate may run then.
    fn qualify(&mut self, image: &str) -> Result<Runtime, String>;

    /// Compiles the trusted package with `source` as its decoder.
    ///
    /// The isolation must hold for any text, screened or not.
    ///
    /// # Errors
    ///
    /// Returns `RunError` when no executable was produced.
    fn compile(&mut self, image: &str, source: &str, seconds: u64) -> Result<Vec<u8>, RunError>;

    /// Runs a compiled package on one cell and returns its standard output.
    ///
    /// # Errors
    ///
    /// Returns `RunError` when the process did not finish normally within its limits.
    fn solve(&mut self, image: &str, binary: &[u8], job: &Job) -> Result<Vec<u8>, RunError>;

    /// Verifies a solve document against `instance` using the image's immutable trusted verifier.
    ///
    /// # Errors
    ///
    /// Returns `RunError::Candidate` when the document is malformed or fails verification,
    /// or `RunError::Infrastructure` when the container runtime fails.
    fn verify(
        &mut self,
        image: &str,
        instance: &[u8],
        document: &[u8],
    ) -> Result<Vec<u8>, RunError>;
}
