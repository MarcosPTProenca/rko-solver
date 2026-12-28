//! `rko-evolve` executable.
//!
//! Objective:
//! - Connect the process to `cli::run` with the container runner.
//!
//! Technical approach:
//! - `Podman` is the only runner this executable can construct.
//!
//! Flow (pseudocode):
//! 1. Collect the arguments.
//! 2. Run the command.
//! 3. Print the document or the diagnostic and exit with the matching code.
//!
//! Important criteria:
//! - Usage errors exit 2, other failures exit 1, and both write only to standard error.
//!
//! Inputs/Outputs:
//! - Input: process arguments.
//! - Output: one JSON line, or the help text, and an exit code.

use rko_evolve::cli;
use rko_evolve::podman::Podman;
use std::ffi::OsString;
use std::io::Write;
use std::process::ExitCode;

/// Runs one command.
fn main() -> ExitCode {
    let mut runner = Podman::new("podman");
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    let print = |text: String| {
        writeln!(std::io::stdout().lock(), "{text}")
            .map_err(|error| cli::Failure::run(format!("cannot write result: {error}")))
    };
    let result = cli::run(&arguments, &mut runner).and_then(print);
    let Err(failure) = result else {
        return ExitCode::SUCCESS;
    };
    eprintln!("error: {}", failure.message);
    ExitCode::from(failure.code)
}
