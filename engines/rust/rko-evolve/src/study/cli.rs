//! Commands of the sealed study and of the random-edit control.
//!
//! Objective:
//! - Offer each step of the study as one command with one JSON document as its result.
//!
//! Technical approach:
//! - `cli` parses the options; these operations read them and call the study modules.
//!
//! Flow (pseudocode):
//! 1. Read the options of the command.
//! 2. Open the study or campaign and apply the operation.
//!
//! Important criteria:
//! - The secret seed is read from a file or standard input, never from the command line, and
//!   no document repeats it.
//! - Freezing needs the confirmation of a review and collection the manifest hash.
//!
//! Inputs/Outputs:
//! - Input: a directory, options and a `Runner`.
//! - Output: a JSON document or a `Failure`.

use crate::campaign::Campaign;
use crate::cli::Failure;
use crate::cli::Options;
use crate::edit::submit_random_edit;
use crate::runner::Runner;
use crate::study::cohort;
use crate::study::collector::Collection;
use crate::study::collector::Panel;
use crate::study::collector::collect;
use crate::study::collector::ledger;
use crate::study::collector::progress;
use crate::study::design::Design;
use crate::study::manifest::Study;
use crate::study::report;
use problem_package::input::read_file;
use serde_json::Value;
use serde_json::json;
use std::path::Path;

/// Largest accepted seed file.
const MAX_SEED_BYTES: u64 = 64;

/// Opens a study and applies one operation to it.
fn operate(
    directory: &Path,
    operation: impl FnOnce(&Study) -> Result<Value, String>,
) -> Result<Value, Failure> {
    Study::open(directory)
        .and_then(|study| operation(&study))
        .map_err(Failure::run)
}

/// Reads a decimal 64-bit seed.
fn read_seed(path: &Path) -> Result<u64, String> {
    let bytes = read_file(path, MAX_SEED_BYTES)
        .map_err(|error| format!("cannot read the seed file: {error}"))?;
    std::str::from_utf8(&bytes)
        .ok()
        .and_then(|text| text.trim().parse().ok())
        .ok_or_else(|| "the seed file must hold one decimal 64-bit integer".to_owned())
}

/// Describes a frozen study.
fn describe(study: &Study) -> Value {
    json!({
        "status": "frozen",
        "manifest_sha256": study.digest(),
        "manifest": study.manifest(),
    })
}

/// Submits a random edit to a campaign.
pub(crate) fn random_edit(
    directory: &Path,
    options: &Options,
    _: &mut dyn Runner,
) -> Result<Value, Failure> {
    let seed = options.number("--seed")?;
    Campaign::open(directory)
        .and_then(|mut campaign| submit_random_edit(&mut campaign, seed))
        .map_err(Failure::run)
}

/// Freezes the arms of the registered study.
pub(crate) fn freeze(
    directory: &Path,
    options: &Options,
    _: &mut dyn Runner,
) -> Result<Value, Failure> {
    let configuration = Path::new(options.required("--config")?);
    if !options.confirmed("--reviewed-local-work") {
        let message = "--reviewed-local-work must confirm that the owner read every decoder";
        return Err(Failure::usage(message));
    }
    Study::freeze(directory, configuration, Design::registered())
        .map(|study| describe(&study))
        .map_err(Failure::run)
}

/// Draws the sealed cohort.
pub(crate) fn draw_cohort(
    directory: &Path,
    options: &Options,
    _: &mut dyn Runner,
) -> Result<Value, Failure> {
    let path = Path::new(options.required("--seed-file")?);
    operate(directory, |study| {
        let cohort = cohort::generate(study, read_seed(path)?)?;
        Ok(json!({ "status": "sealed", "instances": cohort.len() }))
    })
}

/// Collects cells.
pub(crate) fn run_study(
    directory: &Path,
    options: &Options,
    runner: &mut dyn Runner,
) -> Result<Value, Failure> {
    let approved = options.text("--sha256")?;
    let settings = Collection {
        approved,
        max_cells: options.optional("--max-cells", usize::MAX)?,
        confirmed_stopped: options.confirmed("--confirmed-stopped"),
    };
    operate(directory, |study| {
        collect(study, settings, runner).map(|progress| json!(progress))
    })
}

/// Describes a study and its collection.
pub(crate) fn study_status(
    directory: &Path,
    _: &Options,
    _: &mut dyn Runner,
) -> Result<Value, Failure> {
    operate(directory, |study| {
        let mut document = describe(study);
        if let Ok(panel) = Panel::load(study) {
            let ledger = ledger(study, &panel)?;
            document["progress"] = json!(progress(study, &panel, &ledger));
        }
        Ok(document)
    })
}

/// Writes the report.
pub(crate) fn write_report(
    directory: &Path,
    options: &Options,
    _: &mut dyn Runner,
) -> Result<Value, Failure> {
    let output = Path::new(options.required("--output")?);
    operate(directory, |study| report::write(study, output))
}
