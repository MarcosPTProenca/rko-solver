//! Tests of authorized batches with a mock proposer and runner.
//!
//! Objective:
//! - Prove the ceilings, the linking, the recovery and the timeline without generated code.
//!
//! Technical approach:
//! - Choices of the five-item instance of `common` produce known losses.
//!
//! Flow (pseudocode):
//! 1. Authorize a batch.
//! 2. Take requests and submit accepted, rejected and interrupted sources.
//! 3. Export the timeline and read only the export.
//!
//! Important criteria:
//! - No test starts a process, a container or a model.
//!
//! Inputs/Outputs:
//! - Input: fixtures of `common`.
//! - Output: test verdicts.

mod common;

use common::Mock;
use common::Workspace;
use common::provenance;
use common::rewrite;
use common::source;
use rko_evolve::batch::Batch;
use rko_evolve::batch::Bounds;
use rko_evolve::cli;
use rko_evolve::export::export;
use rko_evolve::runner::Job;
use rko_evolve::runner::RunError;
use rko_evolve::runner::Runner;
use rko_evolve::runner::Runtime;
use rko_evolve::timeline;
use serde_json::Value;
use serde_json::json;
use std::ffi::OsString;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;

/// Runner whose runtime does not qualify.
struct Unqualified;

impl Runner for Unqualified {
    fn qualify(&mut self, _: &str) -> Result<Runtime, String> {
        Err("no memory controller".to_owned())
    }

    fn compile(&mut self, _: &str, _: &str, _: u64) -> Result<Vec<u8>, RunError> {
        panic!("nothing may be compiled")
    }

    fn solve(&mut self, _: &str, _: &[u8], _: &Job) -> Result<Vec<u8>, RunError> {
        panic!("nothing may run")
    }

    fn verify(&mut self, _: &str, _: &[u8], _: &[u8]) -> Result<Vec<u8>, RunError> {
        panic!("nothing may run")
    }
}

/// Authorizes a batch next to the configuration of the workspace.
fn batch(workspace: &Workspace, attempts: u32, limits: Value) -> Batch {
    drop(workspace.campaign(limits));
    let directory = workspace.0.join("batch");
    let bounds = Bounds {
        attempts,
        ..Bounds::default()
    };
    Batch::authorize(&directory, &workspace.0.join("config.json"), bounds).unwrap();
    Batch::open(&directory).unwrap()
}

/// Takes the open request and submits one source.
fn attempt(batch: &mut Batch, text: &str, runner: &mut dyn Runner) -> Value {
    let request = batch.advance(runner).unwrap();
    assert_eq!(request["status"], "requested", "{request}");
    let hash = request["request_sha256"].as_str().unwrap();
    batch
        .submit(hash, text.as_bytes(), provenance(), runner)
        .unwrap()
}

/// A source that is new to the batch and keeps the loss of `p70`.
fn worse(number: u32) -> String {
    format!("{}// {number}\n", source("p70"))
}

#[test]
fn twenty_attempts_run_over_two_linked_campaigns_without_review() {
    let workspace = Workspace::new("batch-twenty");
    let mut batch = batch(&workspace, 20, json!({}));
    let mut runner = Mock::default();
    assert_eq!(
        attempt(&mut batch, &source("p80"), &mut runner)["status"],
        "advanced"
    );
    for number in 0..10 {
        let result = attempt(&mut batch, &worse(number), &mut runner);
        assert_eq!(result["status"], "rejected", "{result}");
    }
    let repeated = attempt(&mut batch, &worse(0), &mut runner);
    assert_eq!(repeated["reason"], "source was already submitted");
    assert_eq!(
        attempt(&mut batch, &source("p85"), &mut runner)["status"],
        "advanced"
    );
    for number in 20..27 {
        attempt(&mut batch, &worse(number), &mut runner);
    }
    let end = batch.advance(&mut runner).unwrap();
    assert_eq!(end["status"], "finished");
    assert_eq!(end["attempts"]["used"], 20);
    assert_eq!(end["campaigns"], 2);
    assert_eq!(runner.solved, 4 * (2 + 19));

    let output = workspace.0.join("history");
    timeline::export(&batch, &output).unwrap();
    let text = fs::read(output.join("timeline.json")).unwrap();
    let history: Value = serde_json::from_slice(&text).unwrap();
    let entries = history["entries"].as_array().unwrap();
    assert_eq!(history["timeline_version"], 1);
    assert_eq!(history["review"], "pending");
    assert_eq!(entries.len(), 22);
    assert_eq!(entries[0]["kind"], "calibration");
    assert_eq!(entries[1]["authorization"], "batch");
    assert_eq!(entries.last().unwrap()["attempt"], 20);
    let losses: Vec<f64> = entries
        .iter()
        .map(|entry| entry["incumbent_loss"].as_f64().unwrap())
        .collect();
    assert!(
        losses.windows(2).all(|pair| pair[1] <= pair[0]),
        "{losses:?}"
    );
    assert_eq!((losses[0], losses[21]), (0.30, 0.15));
    for entry in entries {
        assert!(entry["elapsed_seconds"].is_u64(), "{entry}");
        if let Some(hash) = entry["source_sha256"].as_str() {
            assert!(output.join("decoders").join(format!("{hash}.rs")).is_file());
        }
    }
    let plot = fs::read_to_string(output.join("incumbent-loss.svg")).unwrap();
    assert_eq!(plot, timeline::plot(&history));
    assert_eq!(plot.matches("<circle").count(), 22);
}

#[test]
fn interruption_resumes_without_running_an_attempt_twice() {
    let workspace = Workspace::new("batch-resume");
    let mut batch = batch(&workspace, 3, json!({}));
    let mut runner = Mock::default();
    let first = batch.advance(&mut runner).unwrap();
    let again = batch.advance(&mut runner).unwrap();
    assert_eq!(first, again);
    assert_eq!(first["request"]["attempt"], 1);

    let hash = first["request_sha256"].as_str().unwrap().to_owned();
    let failed = batch.submit(
        &hash,
        source("p80").as_bytes(),
        provenance(),
        &mut Unqualified,
    );
    assert!(failed.unwrap_err().contains("memory controller"));
    assert_eq!(
        batch.advance(&mut Unqualified).unwrap()["status"],
        "blocked"
    );
    let solved = runner.solved;
    assert_eq!(batch.advance(&mut runner).unwrap()["request"]["attempt"], 2);
    assert_eq!(runner.solved, solved + 4);

    let crashed = catch_unwind(AssertUnwindSafe(|| {
        attempt(&mut batch, &source("crash"), &mut Mock::default())
    }));
    assert!(crashed.is_err());
    let blocked = batch.advance(&mut runner).unwrap();
    assert_eq!(blocked["status"], "blocked");
    assert_eq!(runner.solved, solved + 4);

    let history = timeline::timeline(&batch).unwrap();
    let last = &history["entries"][2];
    assert_eq!(last["verdict"], "unknown_end");
    assert_eq!(last["loss"], Value::Null);
    assert_eq!(last["elapsed_seconds"], Value::Null);
    assert_eq!(last["incumbent_loss"], 0.2);

    batch
        .campaign(1)
        .unwrap()
        .reject("container gone".to_owned(), true)
        .unwrap();
    assert_eq!(batch.advance(&mut runner).unwrap()["request"]["attempt"], 3);
    assert_eq!(runner.solved, solved + 4);
}

#[test]
fn an_interrupted_calibration_is_preserved_as_unknown() {
    let workspace = Workspace::new("batch-calibration");
    let mut batch = batch(&workspace, 2, json!({}));
    let mut runner = Mock::default();
    batch.advance(&mut runner).unwrap();
    let journal = workspace.0.join("batch/campaigns/1/journal.jsonl");
    let text = fs::read_to_string(&journal).unwrap();
    let started: Vec<&str> = text.lines().take(3).collect();
    fs::write(&journal, started.join("\n") + "\n").unwrap();
    assert_eq!(batch.advance(&mut runner).unwrap()["status"], "blocked");
    let history = timeline::timeline(&batch).unwrap();
    assert_eq!(history["entries"][0]["verdict"], "unknown_end");
    assert_eq!(history["entries"][0]["loss"], Value::Null);
}

#[test]
fn patience_budget_and_stop_end_the_whole_batch() {
    let workspace = Workspace::new("batch-patience");
    let mut patient = batch(&workspace, 20, json!({ "patience": 10 }));
    let mut runner = Mock::default();
    for number in 0..10 {
        attempt(&mut patient, &worse(number), &mut runner);
    }
    let end = patient.advance(&mut runner).unwrap();
    assert_eq!(end["reason"], "the declared patience was reached");
    assert_eq!(end["campaigns"], 1);

    let workspace = Workspace::new("batch-halt");
    let mut halted = batch(&workspace, 5, json!({}));
    let failed = attempt(&mut halted, &source("infrastructure"), &mut runner);
    assert_eq!(failed["status"], "halted");
    assert_eq!(halted.advance(&mut runner).unwrap()["status"], "finished");

    let workspace = Workspace::new("batch-stop");
    let mut stopped = batch(&workspace, 5, json!({}));
    stopped.advance(&mut runner).unwrap();
    stopped.stop().unwrap();
    assert_eq!(stopped.advance(&mut runner).unwrap()["status"], "finished");
    let history = timeline::timeline(&stopped).unwrap();
    assert_eq!(history["entries"][1]["verdict"], "open");

    let workspace = Workspace::new("batch-budget");
    drop(workspace.campaign(json!({})));
    let directory = workspace.0.join("batch");
    let bounds = |cpu_seconds| Bounds {
        attempts: 5,
        cpu_seconds: Some(cpu_seconds),
        elapsed_seconds: None,
    };
    let configuration = workspace.0.join("config.json");
    assert!(Batch::authorize(&directory, &configuration, bounds(1801)).is_err());
    let error = Batch::authorize(&directory, &configuration, bounds(579)).unwrap_err();
    assert!(error.contains("4 cells reserves 580 s"), "{error}");
    assert!(!directory.exists());
    Batch::authorize(&directory, &configuration, bounds(580)).unwrap();
}

#[test]
fn authorization_is_explicit_frozen_and_marks_exports() {
    let workspace = Workspace::new("batch-explicit");
    drop(workspace.campaign(json!({})));
    let directory = workspace.0.join("batch");
    let line = |extra: &[&str]| {
        let mut arguments: Vec<OsString> = vec!["batch-authorize".into(), directory.clone().into()];
        arguments.push("--config".into());
        arguments.push(workspace.0.join("config.json").into());
        arguments.extend(extra.iter().map(OsString::from));
        cli::run(&arguments, &mut Mock::default())
    };
    let refused = line(&["--attempts", "10"]).unwrap_err();
    assert_eq!(refused.code, 2);
    assert!(line(&["--attempts", "21", "--run-without-review"]).is_err());
    assert!(!directory.exists());
    line(&["--attempts", "2", "--run-without-review"]).unwrap();

    let mut batch = Batch::open(&directory).unwrap();
    attempt(&mut batch, &source("p80"), &mut Mock::default());
    let exported = export(&batch.campaign(1).unwrap(), &workspace.0.join("best")).unwrap();
    assert!(exported["review"].as_str().unwrap().starts_with("pending"));
    drop(batch);
    rewrite(
        &directory.join("batch.json"),
        "\"attempts\": 2",
        "\"attempts\": 9",
    );
    let mut tampered = Batch::open(&directory).unwrap();
    let error = tampered.advance(&mut Mock::default()).unwrap_err();
    assert!(error.contains("authorization differs"), "{error}");
}
