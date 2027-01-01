//! Commands of authorized batches.
//!
//! Objective:
//! - Offer a batch as one authorization followed by unprompted requests and submissions.
//!
//! Technical approach:
//! - Each command opens the batch, applies one operation and returns one JSON document.
//!
//! Flow (pseudocode):
//! 1. Read the options.
//! 2. Open the batch and run the operation.
//!
//! Important criteria:
//! - `batch-authorize` needs `--run-without-review`; no default grants it.
//!
//! Inputs/Outputs:
//! - Input: the batch directory, options and a `Runner`.
//! - Output: a JSON document or a `Failure`.

use crate::batch::Batch;
use crate::batch::Bounds;
use crate::cli::Failure;
use crate::cli::Options;
use crate::cli::provenance;
use crate::runner::Runner;
use crate::source::MAX_BYTES;
use crate::timeline;
use problem_package::input::read_file;
use serde_json::Value;
use std::path::Path;

/// Opens the batch and applies one operation to it.
fn operate(
    directory: &Path,
    operation: impl FnOnce(&mut Batch) -> Result<Value, String>,
) -> Result<Value, Failure> {
    Batch::open(directory)
        .and_then(|mut batch| operation(&mut batch))
        .map_err(Failure::run)
}

/// Optional budget in seconds.
fn seconds(options: &Options, name: &str) -> Result<Option<u64>, Failure> {
    let value: u64 = options.optional(name, 0)?;
    Ok(options.confirmed(name).then_some(value))
}

/// The bounds that the owner asks for.
fn bounds(options: &Options) -> Result<Bounds, Failure> {
    Ok(Bounds {
        attempts: u32::try_from(options.number("--attempts")?)
            .map_err(|_| Failure::usage("invalid value for --attempts"))?,
        cpu_seconds: seconds(options, "--cpu-seconds")?,
        elapsed_seconds: seconds(options, "--elapsed-seconds")?,
    })
}

/// Freezes an authorization and its first campaign.
pub(crate) fn authorize(
    directory: &Path,
    options: &Options,
    _: &mut dyn Runner,
) -> Result<Value, Failure> {
    if !options.confirmed("--run-without-review") {
        let message = "--run-without-review must confirm that candidates run unread";
        return Err(Failure::usage(message));
    }
    let bounds = bounds(options)?;
    let configuration = Path::new(options.required("--config")?);
    Batch::authorize(directory, configuration, bounds).map_err(Failure::run)?;
    operate(directory, |batch| batch.status())
}

/// Calibrates, resumes or links, then hands out the open request.
pub(crate) fn next(
    directory: &Path,
    _: &Options,
    runner: &mut dyn Runner,
) -> Result<Value, Failure> {
    operate(directory, |batch| batch.advance(runner))
}

/// Screens a source and runs it under the authorization.
pub(crate) fn submit(
    directory: &Path,
    options: &Options,
    runner: &mut dyn Runner,
) -> Result<Value, Failure> {
    let provenance = provenance(options)?;
    let request = options.text("--request")?;
    let path = Path::new(options.required("--source")?);
    operate(directory, |batch| {
        let bytes = read_file(path, 32 * MAX_BYTES as u64)
            .map_err(|error| format!("cannot read the source: {error}"))?;
        batch.submit(request, &bytes, provenance, runner)
    })
}

/// Describes the batch.
pub(crate) fn status(directory: &Path, _: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    operate(directory, |batch| batch.status())
}

/// Ends the batch.
pub(crate) fn stop(directory: &Path, _: &Options, _: &mut dyn Runner) -> Result<Value, Failure> {
    operate(directory, Batch::stop)
}

/// Writes the timeline, the decoders and the plot.
pub(crate) fn write_export(
    directory: &Path,
    options: &Options,
    _: &mut dyn Runner,
) -> Result<Value, Failure> {
    let output = Path::new(options.required("--output")?);
    operate(directory, |batch| timeline::export(batch, output))
}
