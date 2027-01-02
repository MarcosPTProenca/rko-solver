//! Portable result of a campaign and its replay without a harness.
//!
//! Objective:
//! - Let the retained decoder be checked and used again from its exact source.
//!
//! Technical approach:
//! - An export directory holds the unchanged decoder and a manifest with its hash, lineage,
//!   runtime and score. Replay compiles that source in the same image and verifies the witness.
//!
//! Flow (pseudocode):
//! 1. `export` writes the incumbent, or the seed when nothing beat it, with its identity.
//! 2. `replay` checks the hash named by the caller, the manifest and the runtime.
//! 3. It compiles, solves one instance and verifies the result here.
//!
//! Important criteria:
//! - Replay needs neither the campaign, a coding harness nor a network.
//! - An export is experimental evidence from development instances, not a quality claim.
//!
//! Inputs/Outputs:
//! - Input: a `Campaign`, or an export directory and one instance.
//! - Output: a new directory, or a verified JSON document.

use crate::campaign::Campaign;
use crate::evaluation::verified_external;
use crate::evaluation::verified_profit;
use crate::runner::Job;
use crate::runner::RunError;
use crate::runner::Runner;
use crate::runner::Runtime;
use crate::source::MAX_BYTES;
use crate::source::Source;
use crate::source::sha256;
use crate::spec::Direction;
use crate::spec::MAX_SPEC_BYTES;
use crate::spec::SCHEMA_VERSION;
use problem_package::input::Object;
use problem_package::input::read_file;
use problem_package::instance::Instance;
use problem_package::report;
use problem_package::telemetry;
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;
use std::fs;
use std::path::Path;

/// Default family for manifests created before external packages were added.
fn default_family() -> String {
    "knapsack".to_owned()
}

/// Default direction for manifests created before external packages were added.
fn default_direction() -> Direction {
    Direction::Maximize
}

/// Facts that a replay takes from the manifest.
#[derive(Deserialize)]
struct Manifest {
    /// Version of the document.
    schema_version: u64,
    /// Problem family.
    #[serde(default = "default_family")]
    family: String,
    /// Optimization direction of the verified objective.
    #[serde(default = "default_direction")]
    direction: Direction,
    /// Hash of `decoder.rs`.
    source_sha256: String,
    /// Content id of the image that evaluated it.
    image: String,
    /// Identity of the core that evaluated it.
    core: Value,
    /// Evaluations per search of the campaign that evaluated it.
    max_evaluations: u64,
}

/// Settings of a replay.
#[derive(Clone, Copy, Debug)]
pub struct Replay {
    /// Seed of the solver.
    pub seed: u64,
    /// Evaluations after which each search stops; `None` takes the budget of the campaign.
    pub max_evaluations: Option<u64>,
    /// Search seconds, a safety ceiling.
    pub seconds: u64,
    /// Compilation seconds.
    pub compile_seconds: u64,
}

/// Writes the incumbent of a campaign into a new directory.
///
/// # Errors
///
/// Returns a message before calibration, for an existing directory or a failed write.
pub fn export(campaign: &Campaign, directory: &Path) -> Result<Value, String> {
    let (spec, state) = (campaign.spec(), campaign.state());
    let incumbent = state.incumbent()?;
    let source = campaign.source(&incumbent.sha256)?;
    let panel: Vec<Value> = spec
        .panel
        .iter()
        .map(|entry| json!({ "name": entry.name, "sha256": entry.sha256 }))
        .collect();
    let manifest = json!({
        "schema_version": SCHEMA_VERSION,
        "status": "experimental",
        "family": spec.family,
        "direction": spec.direction,
        "source_sha256": source.sha256(),
        "development_loss": incumbent.loss,
        "is_seed": incumbent.sha256 == spec.seed_sha256,
        "lineage": state.lineage,
        "attempts": state.attempts,
        "image": spec.image,
        "core": spec.core,
        "panel": panel,
        "solver_seeds": spec.solver_seeds,
        "max_evaluations": spec.max_evaluations,
        "min_improvement": spec.min_improvement,
    });
    let mut manifest = manifest;
    if state.grant.is_some() {
        manifest["review"] = json!(
            "pending: decoders of this batch campaign ran without an owner review; read the \
             source before adopting it"
        );
    }
    let text = serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?;
    fs::create_dir(directory)
        .and_then(|()| fs::write(directory.join("decoder.rs"), source.text()))
        .and_then(|()| fs::write(directory.join("manifest.json"), text))
        .map_err(|error| format!("cannot write '{}': {error}", directory.display()))?;
    Ok(manifest)
}

/// Reads the manifest of an export written by this controller.
fn load_manifest(directory: &Path) -> Result<Manifest, String> {
    let bytes = read_file(&directory.join("manifest.json"), MAX_SPEC_BYTES)
        .map_err(|error| format!("cannot read the manifest: {error}"))?;
    let Object(manifest): Object<Manifest> =
        serde_json::from_slice(&bytes).map_err(|error| format!("malformed manifest: {error}"))?;
    if manifest.schema_version == SCHEMA_VERSION && manifest.core == telemetry::core_identity() {
        Ok(manifest)
    } else {
        Err("the export needs the controller that wrote it".to_owned())
    }
}

/// Reads the decoder of an export, which must have the hash named by the caller.
fn load_source(directory: &Path, manifest: &Manifest, expected: &str) -> Result<Source, String> {
    let bytes = read_file(&directory.join("decoder.rs"), MAX_BYTES as u64)
        .map_err(|error| format!("cannot read the decoder: {error}"))?;
    let source = Source::parse(&bytes)?;
    if [source.sha256(), &manifest.source_sha256] == [expected, expected] {
        Ok(source)
    } else {
        Err("the exported decoder does not have the expected hash".to_owned())
    }
}

/// Requires the image that evaluated the decoder.
fn check_runtime(manifest: &Manifest, runner: &mut dyn Runner) -> Result<Runtime, String> {
    let runtime = runner.qualify(&manifest.image)?;
    if manifest.core["git_revision"] == runtime.revision.as_str() {
        Ok(runtime)
    } else {
        Err("the image holds other sources than the export".to_owned())
    }
}

/// Reason of failed isolated work.
fn describe(error: RunError) -> String {
    match error {
        RunError::Candidate(reason) | RunError::Infrastructure(reason) => reason,
    }
}

/// Compiles and runs a source on one job, returning the executable hash and the document.
fn execute(
    image: &str,
    source: &Source,
    job: &Job,
    compile_seconds: u64,
    runner: &mut dyn Runner,
) -> Result<(String, Vec<u8>), String> {
    let binary = runner
        .compile(image, source.text(), compile_seconds)
        .map_err(describe)?;
    let document = runner.solve(image, &binary, job).map_err(describe)?;
    Ok((sha256(&binary), document))
}

/// Verifies a Knapsack document in-process and describes the solution.
fn verified_knapsack(document: &[u8], job: &Job) -> Result<Value, String> {
    verified_profit(document, job)?;
    let instance = Instance::parse(job.instance).map_err(|error| error.to_string())?;
    let claim = report::saved_claim(&instance, document)?;
    Ok(report::verification(&instance, &claim))
}

/// Verifies an external-package document through the image's immutable verifier.
fn verified_package(
    manifest: &Manifest,
    document: &[u8],
    job: &Job,
    runner: &mut dyn Runner,
) -> Result<Value, String> {
    let verification = runner
        .verify(&manifest.image, job.instance, document)
        .map_err(describe)?;
    verified_external(&verification, document, job, manifest.direction)?;
    serde_json::from_slice(&verification)
        .map_err(|error| format!("malformed verification: {error}"))
}

/// Verifies a replayed solve document according to the manifest's problem family.
fn verify_replay(
    manifest: &Manifest,
    document: &[u8],
    job: &Job,
    runner: &mut dyn Runner,
) -> Result<Value, String> {
    if manifest.family == "knapsack" {
        verified_knapsack(document, job)
    } else {
        verified_package(manifest, document, job, runner)
    }
}

/// Pre-validates a Knapsack instance before compiling or running the exported decoder.
fn check_instance(manifest: &Manifest, instance: &[u8]) -> Result<(), String> {
    if manifest.family == "knapsack" {
        Instance::parse(instance).map_err(|error| error.to_string())?;
    }
    Ok(())
}

/// Compiles an exported decoder in its image and verifies one solve.
///
/// # Errors
///
/// Returns a message for a changed export, an unqualified runtime, failed isolated work or a
/// result that does not verify.
pub fn replay(
    directory: &Path,
    expected: &str,
    instance: &[u8],
    settings: &Replay,
    runner: &mut dyn Runner,
) -> Result<Value, String> {
    let manifest = load_manifest(directory)?;
    let source = load_source(directory, &manifest, expected)?;
    check_instance(&manifest, instance)?;
    let runtime = check_runtime(&manifest, runner)?;
    let job = Job {
        instance,
        seed: settings.seed,
        max_evaluations: settings.max_evaluations.unwrap_or(manifest.max_evaluations),
        seconds: settings.seconds,
    };
    let (binary_sha256, document) = execute(
        &manifest.image,
        &source,
        &job,
        settings.compile_seconds,
        runner,
    )?;
    let mut result = verify_replay(&manifest, &document, &job, runner)?;
    result["source_sha256"] = json!(source.sha256());
    result["binary_sha256"] = json!(binary_sha256);
    result["seed"] = json!(settings.seed);
    result["max_evaluations_per_search"] = json!(job.max_evaluations);
    result["runtime"] = json!(runtime);
    Ok(result)
}
