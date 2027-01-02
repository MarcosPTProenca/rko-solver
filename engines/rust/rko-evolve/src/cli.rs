//! Command-line parsing and dispatch.
//!
//! Objective:
//! - Offer each campaign step as one command with one JSON document as its result.
//!
//! Technical approach:
//! - The first argument is the command and the second its directory. Options are
//!   `--name value` pairs, except the two confirmations, which take no value.
//! - The commands of the sealed study live in `study::cli`.
//!
//! Flow (pseudocode):
//! 1. Return the help text when it is requested.
//! 2. Parse the options that the command accepts.
//! 3. Run the operation with the runner given by the caller.
//!
//! Important criteria:
//! - A rejected candidate is a result, so it exits 0; read `status` in the document.
//! - `approve` needs both the exact hash and the confirmation of a review.
//! - Commands of authorized batches live in `batch::cli`.
//! - No option or environment variable selects another runtime.
//!
//! Inputs/Outputs:
//! - Input: process arguments without the program name and a `Runner`.
//! - Output: the text for standard output or a `Failure`.

use crate::batch::cli as batch;
use crate::campaign::Campaign;
use crate::export;
use crate::export::Replay;
use crate::journal::Provenance;
use crate::runner::Runner;
use crate::source::MAX_BYTES;
use crate::study::cli as study;
use problem_package::input::read_file;
use problem_package::instance::MAX_FILE_BYTES;
use serde_json::Value;
use serde_json::json;
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::Path;
use std::str::FromStr;

/// Help text, also printed on usage errors.
pub const USAGE: &str = "usage: rko-evolve COMMAND DIRECTORY [OPTIONS]
  qualify CAMPAIGN
  create CAMPAIGN --config FILE
  calibrate CAMPAIGN
  request CAMPAIGN
  submit CAMPAIGN --request HASH --source FILE --hypothesis TEXT
         [--provider TEXT] [--harness TEXT] [--model TEXT] [--temperature TEXT]
         [--usage TEXT]
  approve CAMPAIGN --sha256 HASH --reviewed-local-work
  reject CAMPAIGN --reason TEXT [--confirmed-stopped]
  status CAMPAIGN
  stop CAMPAIGN
  export CAMPAIGN --output DIRECTORY
  replay EXPORT --sha256 HASH --instance FILE [--seed N] [--max-evaluations N]
         [--time-limit SECONDS]
  batch-authorize BATCH --config FILE --attempts N --run-without-review
         [--cpu-seconds SECONDS] [--elapsed-seconds SECONDS]
  batch-next BATCH
  batch-submit BATCH --request HASH --source FILE --hypothesis TEXT [provenance as submit]
  batch-status BATCH
  batch-stop BATCH
  batch-export BATCH --output DIRECTORY
  random-edit CAMPAIGN --seed N
  study-freeze STUDY --config FILE --reviewed-local-work
  study-cohort STUDY --seed-file FILE
  study-run STUDY --sha256 HASH [--max-cells N] [--confirmed-stopped]
  study-status STUDY
  study-report STUDY --output DIRECTORY
  --help

Experimental. Candidates are compiled and run only in rootless Podman containers.";

/// Operation behind one command.
type Operation = fn(&Path, &Options, &mut dyn Runner) -> Result<Value, Failure>;

/// Every command with the options it accepts.
const COMMANDS: [(&str, &[&str], Operation); 23] = [
    ("qualify", &[], qualify),
    ("create", &["--config"], create),
    ("calibrate", &[], calibrate),
    ("request", &[], request),
    (
        "submit",
        &[
            "--request",
            "--source",
            "--hypothesis",
            "--provider",
            "--harness",
            "--model",
            "--temperature",
            "--usage",
        ],
        submit,
    ),
    ("approve", &["--sha256", "--reviewed-local-work"], approve),
    ("reject", &["--reason", "--confirmed-stopped"], reject),
    ("status", &[], status),
    ("stop", &[], stop),
    ("export", &["--output"], write_export),
    (
        "replay",
        &[
            "--sha256",
            "--instance",
            "--seed",
            "--max-evaluations",
            "--time-limit",
        ],
        replay,
    ),
    (
        "batch-authorize",
        &[
            "--config",
            "--attempts",
            "--cpu-seconds",
            "--elapsed-seconds",
            "--run-without-review",
        ],
        batch::authorize,
    ),
    ("batch-next", &[], batch::next),
    (
        "batch-submit",
        &[
            "--request",
            "--source",
            "--hypothesis",
            "--provider",
            "--harness",
            "--model",
            "--temperature",
            "--usage",
        ],
        batch::submit,
    ),
    ("batch-status", &[], batch::status),
    ("batch-stop", &[], batch::stop),
    ("batch-export", &["--output"], batch::write_export),
    ("random-edit", &["--seed"], study::random_edit),
    (
        "study-freeze",
        &["--config", "--reviewed-local-work"],
        study::freeze,
    ),
    ("study-cohort", &["--seed-file"], study::draw_cohort),
    (
        "study-run",
        &["--sha256", "--max-cells", "--confirmed-stopped"],
        study::run_study,
    ),
    ("study-status", &[], study::study_status),
    ("study-report", &["--output"], study::write_report),
];

/// Options without a value.
const CONFIRMATIONS: [&str; 3] = [
    "--reviewed-local-work",
    "--confirmed-stopped",
    "--run-without-review",
];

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
    pub(crate) fn usage(message: impl AsRef<str>) -> Self {
        Self {
            code: 2,
            message: format!("{}\n{USAGE}", message.as_ref()),
        }
    }

    /// Any other error.
    pub fn run(message: impl Into<String>) -> Self {
        Self {
            code: 1,
            message: message.into(),
        }
    }
}

/// Parsed options of one command.
pub(crate) struct Options(HashMap<&'static str, OsString>);

impl Options {
    /// Reads the options, accepting only the names in `allowed`.
    fn parse(arguments: &[OsString], allowed: &[&'static str]) -> Result<Self, Failure> {
        let mut values = HashMap::new();
        let mut rest = arguments.iter();
        while let Some(argument) = rest.next() {
            let Some(name) = allowed.iter().copied().find(|name| argument == *name) else {
                let message = format!("unknown argument '{}'", argument.display());
                return Err(Failure::usage(message));
            };
            let value = if CONFIRMATIONS.contains(&name) {
                OsString::new()
            } else {
                let value = rest.next();
                value
                    .cloned()
                    .ok_or_else(|| Failure::usage(format!("{name} needs a value")))?
            };
            if values.insert(name, value).is_some() {
                return Err(Failure::usage(format!("{name} given twice")));
            }
        }
        Ok(Self(values))
    }

    /// Value of a mandatory option.
    pub(crate) fn required(&self, name: &str) -> Result<&OsString, Failure> {
        self.0
            .get(name)
            .ok_or_else(|| Failure::usage(format!("{name} is required")))
    }

    /// Mandatory option as text.
    pub(crate) fn text(&self, name: &str) -> Result<&str, Failure> {
        self.required(name)?
            .to_str()
            .ok_or_else(|| Failure::usage(format!("{name} must be UTF-8")))
    }

    /// Parsed value of an optional option, when it was given.
    pub(crate) fn given<T: FromStr>(&self, name: &str) -> Result<Option<T>, Failure> {
        if !self.0.contains_key(name) {
            return Ok(None);
        }
        self.text(name)?
            .parse()
            .map(Some)
            .map_err(|_| Failure::usage(format!("invalid value for {name}")))
    }

    /// Parsed value of an optional option or its default.
    pub(crate) fn optional<T: FromStr>(&self, name: &str, default: T) -> Result<T, Failure> {
        self.given(name).map(|value| value.unwrap_or(default))
    }

    /// Parsed value of a mandatory option.
    pub(crate) fn number(&self, name: &str) -> Result<u64, Failure> {
        self.text(name)?
            .parse()
            .map_err(|_| Failure::usage(format!("invalid value for {name}")))
    }

    /// Whether a confirmation was given.
    pub(crate) fn confirmed(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
}

/// Opens the campaign and applies one operation to it.
fn operate(
    directory: &Path,
    operation: impl FnOnce(&mut Campaign) -> Result<Value, String>,
) -> Result<Value, Failure> {
    Campaign::open(directory)
        .and_then(|mut campaign| operation(&mut campaign))
        .map_err(Failure::run)
}

/// Checks the runtime without running a candidate.
fn qualify(directory: &Path, _: &Options, runner: &mut dyn Runner) -> Result<Value, Failure> {
    operate(directory, |campaign| {
        campaign.check_runtime(runner).map(|runtime| json!(runtime))
    })
}

/// Freezes a configuration.
fn create(directory: &Path, options: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    let configuration = Path::new(options.required("--config")?);
    Campaign::create(directory, configuration)
        .map(|campaign| campaign.status())
        .map_err(Failure::run)
}

/// Measures the seed.
fn calibrate(directory: &Path, _: &Options, runner: &mut dyn Runner) -> Result<Value, Failure> {
    operate(directory, |campaign| campaign.calibrate(runner))
}

/// Reserves an attempt.
fn request(directory: &Path, _: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    operate(directory, Campaign::request)
}

/// Declared origin of a proposal.
pub(crate) fn provenance(options: &Options) -> Result<Provenance, Failure> {
    let unknown = || "unknown".to_owned();
    Ok(Provenance {
        hypothesis: options.text("--hypothesis")?.to_owned(),
        provider: options.optional("--provider", unknown())?,
        harness: options.optional("--harness", unknown())?,
        model: options.optional("--model", unknown())?,
        temperature: options.optional("--temperature", unknown())?,
        usage: options.optional("--usage", unknown())?,
    })
}

/// Hands a source file to the open request.
fn submit(directory: &Path, options: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    let provenance = provenance(options)?;
    let request = options.text("--request")?;
    let path = Path::new(options.required("--source")?);
    operate(directory, |campaign| {
        let bytes = read_file(path, 32 * MAX_BYTES as u64)
            .map_err(|error| format!("cannot read the source: {error}"))?;
        campaign.submit(request, &bytes, provenance)
    })
}

/// Runs the submitted source, once the review is confirmed.
fn approve(directory: &Path, options: &Options, runner: &mut dyn Runner) -> Result<Value, Failure> {
    let sha256 = options.text("--sha256")?;
    if !options.confirmed("--reviewed-local-work") {
        let message = "--reviewed-local-work must confirm that the owner read this source";
        return Err(Failure::usage(message));
    }
    operate(directory, |campaign| campaign.approve(sha256, runner))
}

/// Closes the open attempt.
fn reject(directory: &Path, options: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    let reason = options.text("--reason")?.to_owned();
    let confirmed = options.confirmed("--confirmed-stopped");
    operate(directory, |campaign| campaign.reject(reason, confirmed))
}

/// Describes the campaign.
fn status(directory: &Path, _: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    operate(directory, |campaign| Ok(campaign.status()))
}

/// Ends the campaign.
fn stop(directory: &Path, _: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    operate(directory, Campaign::stop)
}

/// Writes the incumbent to a new directory.
fn write_export(directory: &Path, options: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    let output = Path::new(options.required("--output")?);
    operate(directory, |campaign| export::export(campaign, output))
}

/// Settings of a replay.
fn replay_settings(options: &Options) -> Result<Replay, Failure> {
    let settings = Replay {
        seed: options.optional("--seed", 0)?,
        max_evaluations: options.given("--max-evaluations")?,
        seconds: options.optional("--time-limit", 60)?,
        compile_seconds: 300,
    };
    if (1..=3600).contains(&settings.seconds) {
        Ok(settings)
    } else {
        Err(Failure::usage("--time-limit must be from 1 to 3600"))
    }
}

/// Runs an exported decoder on one instance.
fn replay(directory: &Path, options: &Options, runner: &mut dyn Runner) -> Result<Value, Failure> {
    let settings = replay_settings(options)?;
    let sha256 = options.text("--sha256")?;
    let instance = Path::new(options.required("--instance")?);
    read_file(instance, MAX_FILE_BYTES)
        .map_err(|error| format!("cannot read the instance: {error}"))
        .and_then(|bytes| export::replay(directory, sha256, &bytes, &settings, runner))
        .map_err(Failure::run)
}

/// Executes one command line.
///
/// # Errors
///
/// Returns `Failure` for usage errors and for operations that were refused or failed.
pub fn run(arguments: &[OsString], runner: &mut dyn Runner) -> Result<String, Failure> {
    let help = |item: &OsString| ["--help", "-h"].iter().any(|name| item == name);
    if arguments.iter().any(help) {
        return Ok(USAGE.to_owned());
    }
    let [command, directory, rest @ ..] = arguments else {
        return Err(Failure::usage("a command and a directory are required"));
    };
    let Some((_, allowed, operation)) = COMMANDS.iter().find(|(name, ..)| command == name) else {
        let message = format!("unknown command '{}'", command.display());
        return Err(Failure::usage(message));
    };
    let options = Options::parse(rest, allowed)?;
    operation(Path::new(directory), &options, runner).map(|document| document.to_string())
}
