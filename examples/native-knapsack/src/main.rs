//! `rko-knapsack` executable.
//!
//! Objective:
//! - Connect the process to `cli::run`.
//!
//! Technical approach:
//! - Results go to standard output, diagnostics to standard error.
//!
//! Flow (pseudocode):
//! 1. Collect the arguments as UTF-8.
//! 2. Run the command.
//! 3. Print the document or the diagnostic and exit with the matching code.
//!
//! Important criteria:
//! - Exit 0 only after the document was written completely.
//!
//! Inputs/Outputs:
//! - Input: process arguments.
//! - Output: one JSON line and an exit code.

use rko_native_knapsack::cli;
use std::io::Write;
use std::process::ExitCode;

/// Runs one command.
fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect();
    match cli::run(&arguments) {
        Ok(document) => match writeln!(std::io::stdout().lock(), "{document}") {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: cannot write result: {error}");
                ExitCode::FAILURE
            }
        },
        Err(failure) => {
            eprintln!("error: {}", failure.message);
            ExitCode::from(failure.code)
        }
    }
}
