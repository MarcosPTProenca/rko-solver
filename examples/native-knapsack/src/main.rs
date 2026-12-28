//! `rko-knapsack` executable.
//!
//! Objective:
//! - Connect the process to `cli::run`.
//!
//! Technical approach:
//! - Results go to standard output, diagnostics to standard error.
//!
//! Flow (pseudocode):
//! 1. Collect the arguments without converting their encoding.
//! 2. Run the command.
//! 3. Print the text or the diagnostic and exit with the matching code.
//!
//! Important criteria:
//! - Exit 0 only after the text was written completely.
//!
//! Inputs/Outputs:
//! - Input: process arguments.
//! - Output: one JSON line, or the help text, and an exit code.

use problem_package::cli;
use std::ffi::OsString;
use std::io::Write;
use std::process::ExitCode;

/// Runs one command.
fn main() -> ExitCode {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    match cli::run(&arguments) {
        Ok(text) => match writeln!(std::io::stdout().lock(), "{text}") {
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
