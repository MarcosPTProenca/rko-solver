//! Command-line parsing and dispatch.
//!
//! Objective:
//! - Expose `validate`, `solve` and `verify` with machine-readable output and clear failures.
//!
//! Technical approach:
//! - Flags are `--name value` pairs checked against the list each command accepts.
//!
//! Flow (pseudocode):
//! 1. Parse the command and its flags.
//! 2. Load the instance and run the command.
//! 3. Return one JSON document, or a `Failure` carrying the exit code.
//!
//! Important criteria:
//! - Unknown, repeated or valueless flags are usage errors (exit 2); other failures exit 1.
//! - Nothing is written to standard output when a command fails.
//!
//! Inputs/Outputs:
//! - Input: process arguments without the program name.
//! - Output: a JSON value or a `Failure`.

use crate::instance::Instance;
use crate::problem::KnapsackProblem;
use crate::report;
use crate::solve::Settings;
use crate::solve::solve;
use crate::verify::verify;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::num::NonZeroUsize;
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

/// Help text printed on usage errors.
pub const USAGE: &str = "usage:
  rko-knapsack validate --instance FILE
  rko-knapsack solve --instance FILE [--seed N] [--max-evaluations N] \
[--time-limit SECONDS] [--threads N] [--format json]
  rko-knapsack verify --instance FILE --solution FILE";

/// Largest accepted solution file.
pub const MAX_SOLUTION_BYTES: u64 = 32 * 1024 * 1024;

/// Flags accepted by `solve`.
const SOLVE_FLAGS: &[&str] = &[
    "--instance",
    "--seed",
    "--max-evaluations",
    "--time-limit",
    "--threads",
    "--format",
];

/// Handler of one command.
type Command = fn(&Flags) -> Result<Value, Failure>;

/// Failed command.
#[derive(Debug, PartialEq, Eq)]
pub struct Failure {
    /// Process exit code: 2 for usage errors, 1 otherwise.
    pub code: u8,
    /// Diagnostic for standard error.
    pub message: String,
}

impl Failure {
    /// A usage error.
    fn usage(message: impl Into<String>) -> Self {
        Self {
            code: 2,
            message: format!("{}\n{USAGE}", message.into()),
        }
    }

    /// A data, engine or verification error.
    fn run(error: impl ToString) -> Self {
        Self {
            code: 1,
            message: error.to_string(),
        }
    }
}

/// Parsed `--name value` pairs of one command.
struct Flags(HashMap<String, String>);

impl Flags {
    /// Reads the pairs, accepting only the names in `allowed`.
    fn parse(arguments: &[String], allowed: &[&str]) -> Result<Self, Failure> {
        let mut values = HashMap::new();
        for pair in arguments.chunks(2) {
            let name = pair[0].as_str();
            if !allowed.contains(&name) {
                return Err(Failure::usage(format!("unknown argument '{name}'")));
            }
            let Some(value) = pair.get(1) else {
                return Err(Failure::usage(format!("{name} needs a value")));
            };
            if values.insert(name.to_owned(), value.clone()).is_some() {
                return Err(Failure::usage(format!("{name} given twice")));
            }
        }
        Ok(Self(values))
    }

    /// The value of a mandatory flag.
    fn required(&self, name: &str) -> Result<&Path, Failure> {
        self.0
            .get(name)
            .map(Path::new)
            .ok_or_else(|| Failure::usage(format!("{name} is required")))
    }

    /// The parsed value of an optional flag.
    fn optional<T: FromStr>(&self, name: &str) -> Result<Option<T>, Failure> {
        self.0
            .get(name)
            .map(|value| {
                value
                    .parse()
                    .map_err(|_| Failure::usage(format!("invalid value '{value}' for {name}")))
            })
            .transpose()
    }
}

/// Executes one command line.
///
/// # Errors
///
/// Returns `Failure` for usage, data, engine or verification errors.
pub fn run(arguments: &[String]) -> Result<Value, Failure> {
    let Some((name, rest)) = arguments.split_first() else {
        return Err(Failure::usage("a command is required"));
    };
    let (allowed, command): (&[&str], Command) = match name.as_str() {
        "validate" => (&["--instance"], validate_command),
        "solve" => (SOLVE_FLAGS, solve_command),
        "verify" => (&["--instance", "--solution"], verify_command),
        other => return Err(Failure::usage(format!("unknown command '{other}'"))),
    };
    command(&Flags::parse(rest, allowed)?)
}

/// Loads the instance named by `--instance`.
fn load(flags: &Flags) -> Result<Instance, Failure> {
    Instance::load(flags.required("--instance")?).map_err(Failure::run)
}

/// Checks an instance.
fn validate_command(flags: &Flags) -> Result<Value, Failure> {
    Ok(report::validation(&load(flags)?))
}

/// Rejects output formats other than JSON.
fn check_format(flags: &Flags) -> Result<(), Failure> {
    match flags.optional::<String>("--format")? {
        Some(format) if format != "json" => Err(Failure::usage("--format supports only json")),
        _ => Ok(()),
    }
}

/// Builds the run settings from the flags.
fn settings(flags: &Flags) -> Result<Settings, Failure> {
    check_format(flags)?;
    let defaults = Settings::default();
    Ok(Settings {
        seed: flags.optional("--seed")?.unwrap_or(defaults.seed),
        time_limit: flags
            .optional("--time-limit")?
            .unwrap_or(defaults.time_limit),
        max_evaluations: flags.optional("--max-evaluations")?,
        threads: flags
            .optional::<NonZeroUsize>("--threads")?
            .map(NonZeroUsize::get),
    })
}

/// Solves an instance.
fn solve_command(flags: &Flags) -> Result<Value, Failure> {
    let settings = settings(flags)?;
    let started = Instant::now();
    let problem = KnapsackProblem::new(load(flags)?);
    let read_seconds = started.elapsed().as_secs_f64();
    let outcome = solve(&problem, &settings).map_err(Failure::run)?;
    Ok(report::solution(
        problem.instance(),
        &settings,
        &outcome,
        read_seconds,
    ))
}

/// Reads a saved solve document with a bounded read.
fn read_solution(path: &Path) -> Result<Vec<u8>, Failure> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(MAX_SOLUTION_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|error| Failure::run(format!("cannot read solution: {error}")))?;
    if bytes.len() as u64 > MAX_SOLUTION_BYTES {
        return Err(Failure::run("solution file is too large"));
    }
    Ok(bytes)
}

/// Replays a saved solve document against an instance.
fn verify_command(flags: &Flags) -> Result<Value, Failure> {
    let path = flags.required("--solution")?;
    let instance = load(flags)?;
    let bytes = read_solution(path)?;
    let (claim, capacity) = report::saved_claim(&bytes).map_err(Failure::run)?;
    if capacity != instance.capacity() {
        return Err(Failure::run(
            "verification failed: solution capacity differs from the instance",
        ));
    }
    verify(&instance, &claim).map_err(Failure::run)?;
    Ok(report::verification(&instance, &claim))
}
