//! Command-line parsing and dispatch.
//!
//! Objective:
//! - Expose `validate`, `solve` and `verify` with machine-readable output and clear failures.
//!
//! Technical approach:
//! - Flags are `--name value` pairs checked against the list each command accepts.
//! - Values stay in the platform encoding, so any path the system accepts can be opened.
//!
//! Flow (pseudocode):
//! 1. Return the help text when it is requested.
//! 2. Parse the command and its flags.
//! 3. Load the instance and run the command.
//! 4. Return one JSON document, or a `Failure` carrying the exit code.
//!
//! Important criteria:
//! - Unknown, repeated or valueless flags are usage errors (exit 2); other failures exit 1.
//! - Nothing is written to standard output when a command fails.
//!
//! Inputs/Outputs:
//! - Input: process arguments without the program name.
//! - Output: the text for standard output or a `Failure`.

use crate::input;
use crate::instance::Instance;
use crate::problem::PackageProblem;
use crate::report;
use crate::solve::Adaptation;
use crate::solve::Settings;
use crate::solve::solve;
use crate::verify::verify;
use rko_core::mh::Algorithm;
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::OsStr;
use std::ffi::OsString;
use std::num::NonZeroUsize;
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

/// Help text, also printed on usage errors.
pub const USAGE: &str = concat!(
    "usage: ",
    env!("CARGO_PKG_NAME"),
    " COMMAND [OPTIONS]
  validate --instance FILE
  solve --instance FILE [--seed N] [--max-evaluations N] [--time-limit SECONDS]
        [--threads N] [--algorithms LIST] [--adaptation fixed|adaptive]
        [--pool-size N] [--format json]
  verify --instance FILE --solution FILE
  --help"
);

/// Largest accepted solution file.
pub const MAX_SOLUTION_BYTES: u64 = 32 * 1024 * 1024;

/// Flags accepted by `solve`.
const SOLVE_FLAGS: &[&str] = &[
    "--instance",
    "--seed",
    "--max-evaluations",
    "--time-limit",
    "--threads",
    "--algorithms",
    "--adaptation",
    "--pool-size",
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
struct Flags(HashMap<&'static str, OsString>);

impl Flags {
    /// Reads the pairs, accepting only the names in `allowed`.
    fn parse(arguments: &[OsString], allowed: &[&'static str]) -> Result<Self, Failure> {
        let mut values = HashMap::new();
        for pair in arguments.chunks(2) {
            let Some(name) = allowed.iter().copied().find(|name| pair[0] == *name) else {
                let message = format!("unknown argument '{}'", pair[0].display());
                return Err(Failure::usage(message));
            };
            let Some(value) = pair.get(1) else {
                return Err(Failure::usage(format!("{name} needs a value")));
            };
            if values.insert(name, value.clone()).is_some() {
                return Err(Failure::usage(format!("{name} given twice")));
            }
        }
        Ok(Self(values))
    }

    /// The path given to a mandatory flag.
    fn path(&self, name: &str) -> Result<&Path, Failure> {
        self.0
            .get(name)
            .map(Path::new)
            .ok_or_else(|| Failure::usage(format!("{name} is required")))
    }

    /// The parsed value of an optional flag.
    fn optional<T: FromStr>(&self, name: &str) -> Result<Option<T>, Failure> {
        let Some(value) = self.0.get(name) else {
            return Ok(None);
        };
        let parsed = value.to_str().and_then(|text| text.parse().ok());
        parsed.map(Some).ok_or_else(|| {
            Failure::usage(format!("invalid value '{}' for {name}", value.display()))
        })
    }
}

/// Executes one command line.
///
/// # Errors
///
/// Returns `Failure` for usage, data, engine or verification errors.
pub fn run(arguments: &[OsString]) -> Result<String, Failure> {
    let Some((name, rest)) = arguments.split_first() else {
        return Err(Failure::usage("a command is required"));
    };
    if [Some(name), rest.first()]
        .into_iter()
        .flatten()
        .any(is_help)
    {
        return Ok(USAGE.to_owned());
    }
    let (allowed, command): (&[&str], Command) = match name.to_str() {
        Some("validate") => (&["--instance"], validate_command),
        Some("solve") => (SOLVE_FLAGS, solve_command),
        Some("verify") => (&["--instance", "--solution"], verify_command),
        _ => {
            let message = format!("unknown command '{}'", name.display());
            return Err(Failure::usage(message));
        }
    };
    command(&Flags::parse(rest, allowed)?).map(|document| document.to_string())
}

/// Whether an argument requests the help text.
fn is_help(argument: &OsString) -> bool {
    [OsStr::new("--help"), OsStr::new("-h")].contains(&argument.as_os_str())
}

/// Loads the instance named by `--instance`.
fn load(flags: &Flags) -> Result<Instance, Failure> {
    input::load(flags.path("--instance")?).map_err(Failure::run)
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

/// Parses a comma-separated list of algorithm names.
fn parse_algorithms(flags: &Flags) -> Result<Option<Vec<Algorithm>>, Failure> {
    let Some(raw) = flags.optional::<String>("--algorithms")? else {
        return Ok(None);
    };
    let mut parsed = Vec::new();
    for token in raw.split(',') {
        let name = token.trim();
        if name.is_empty() {
            return Err(Failure::usage("--algorithms must not contain empty names"));
        }
        let algorithm = Algorithm::parse(name)
            .ok_or_else(|| Failure::usage(format!("unknown algorithm '{name}'")))?;
        parsed.push(algorithm);
    }
    Ok(Some(parsed))
}

/// Parses the optional adaptation mode (`fixed` by default).
fn parse_adaptation(flags: &Flags) -> Result<Adaptation, Failure> {
    match flags.optional::<String>("--adaptation")? {
        Some(value) => Adaptation::parse(&value).map_err(Failure::usage),
        None => Ok(Adaptation::Fixed),
    }
}

/// Populates the optional portfolio, adaptation, and pool-size fields on `settings`.
fn apply_portfolio_flags(settings: &mut Settings, flags: &Flags) -> Result<(), Failure> {
    settings.algorithms = parse_algorithms(flags)?;
    settings.adaptation = parse_adaptation(flags)?;
    settings.pool_size = flags
        .optional::<NonZeroUsize>("--pool-size")?
        .map(NonZeroUsize::get);
    Ok(())
}

/// Builds the run settings from the flags.
fn settings(flags: &Flags) -> Result<Settings, Failure> {
    check_format(flags)?;
    let defaults = Settings::default();
    let mut settings = Settings {
        seed: flags.optional("--seed")?.unwrap_or(defaults.seed),
        time_limit: flags
            .optional("--time-limit")?
            .unwrap_or(defaults.time_limit),
        max_evaluations: flags.optional("--max-evaluations")?,
        threads: flags
            .optional::<NonZeroUsize>("--threads")?
            .map(NonZeroUsize::get),
        ..defaults
    };
    apply_portfolio_flags(&mut settings, flags)?;
    Ok(settings)
}

/// Solves an instance.
fn solve_command(flags: &Flags) -> Result<Value, Failure> {
    let settings = settings(flags)?;
    let started = Instant::now();
    let problem = PackageProblem::new(load(flags)?);
    let read_seconds = started.elapsed().as_secs_f64();
    let outcome = solve(&problem, &settings).map_err(Failure::run)?;
    Ok(report::solution(
        problem.instance(),
        &settings,
        &outcome,
        read_seconds,
    ))
}

/// Replays a saved solve document against an instance.
fn verify_command(flags: &Flags) -> Result<Value, Failure> {
    let path = flags.path("--solution")?;
    let instance = load(flags)?;
    let bytes = input::read_file(path, MAX_SOLUTION_BYTES)
        .map_err(|error| Failure::run(format!("cannot read solution: {error}")))?;
    let claim = report::saved_claim(&instance, &bytes)
        .map_err(|error| Failure::run(format!("verification failed: {error}")))?;
    verify(&instance, &claim).map_err(Failure::run)?;
    Ok(report::verification(&instance, &claim))
}
