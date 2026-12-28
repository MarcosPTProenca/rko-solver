//! End-to-end tests in real rootless Podman containers.
//!
//! Objective:
//! - Show that a source-only improvement works and that hostile sources stay contained.
//!
//! Technical approach:
//! - The tests are ignored by default. They need Podman and the image built from the
//!   `Containerfile` of this package, named by content id in `RKO_NATIVE_EVOLVE_IMAGE`.
//!
//! Flow (pseudocode):
//! 1. Run a whole campaign with the executable: calibrate, propose, approve, export, replay.
//! 2. Compile hostile sources, bypassing the screen on purpose, and run each attack.
//! 3. Check that no container is left.
//!
//! Important criteria:
//! - A missing engine or image fails these tests; it never skips them silently.
//!
//! Inputs/Outputs:
//! - Input: the image id.
//! - Output: test verdicts.

#![cfg(target_os = "linux")]

mod common;

use common::Workspace;
use rko_evolve::evaluation::verified_profit;
use rko_evolve::podman::Podman;
use rko_evolve::runner::Job;
use rko_evolve::runner::RunError;
use rko_evolve::runner::Runner;
use rko_evolve::source::Source;
use serde_json::Value;
use serde_json::json;
use std::fs;
use std::path::Path;
use std::process::Command;

/// Content id of the runtime image.
fn image() -> String {
    std::env::var("RKO_NATIVE_EVOLVE_IMAGE").expect("RKO_NATIVE_EVOLVE_IMAGE names the image")
}

/// Runs the executable and returns its document.
fn evolve(arguments: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_rko-evolve"))
        .args(arguments)
        .output()
        .unwrap();
    assert!(output.status.success(), "{arguments:?}: {output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
#[ignore = "needs rootless Podman and RKO_NATIVE_EVOLVE_IMAGE"]
fn a_source_only_improvement_advances_and_replays() {
    let workspace = Workspace::new("isolation-campaign");
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/native-knapsack");
    let seed = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/weak_decoder.rs");
    let configuration = json!({
        "image": image(),
        "seed_decoder": seed,
        "instances": [
            package.join("instances/tiny.json"),
            package.join("instances/medium.json"),
        ],
        "solver_seeds": [1, 2],
        "max_evaluations": 2000,
    });
    let config = workspace.0.join("config.json");
    fs::write(&config, configuration.to_string()).unwrap();
    let campaign = workspace.directory();
    let campaign = campaign.to_str().unwrap();
    evolve(&["create", campaign, "--config", config.to_str().unwrap()]);
    let baseline = evolve(&["calibrate", campaign]);
    let before = baseline["incumbent"]["loss"].as_f64().unwrap();
    assert!(before > 0.1, "{baseline}");
    let request = evolve(&["request", campaign]);
    let request = request["request_sha256"].as_str().unwrap();
    let better = package.join("src/decoder.rs");
    let submitted = evolve(&[
        "submit",
        campaign,
        "--request",
        request,
        "--source",
        better.to_str().unwrap(),
        "--hypothesis",
        "Consider every item.",
    ]);
    let hash = submitted["source_sha256"].as_str().unwrap();
    let result = evolve(&[
        "approve",
        campaign,
        "--sha256",
        hash,
        "--reviewed-local-work",
    ]);
    assert_eq!(result["status"], "advanced", "{result}");
    assert!(result["incumbent"]["loss"].as_f64().unwrap() < before);
    let export = workspace.0.join("export");
    let export = export.to_str().unwrap();
    evolve(&["export", campaign, "--output", export]);
    let instance = package.join("instances/tiny.json");
    let replayed = evolve(&[
        "replay",
        export,
        "--sha256",
        hash,
        "--instance",
        instance.to_str().unwrap(),
        "--seed",
        "3",
    ]);
    assert_eq!(replayed["status"], "verified");
    assert_eq!(
        replayed["binary_sha256"],
        result["evaluation"]["binary_sha256"]
    );
}

/// Runs one attack of the hostile executable.
fn attack(runner: &mut Podman, binary: &[u8], capacity: u64) -> Result<Vec<u8>, RunError> {
    let instance = instance(capacity);
    let job = Job {
        instance: instance.as_bytes(),
        seed: 1,
        max_evaluations: 100,
        seconds: 2,
    };
    runner.solve(&image(), binary, &job)
}

/// Instance whose capacity selects an attack.
fn instance(capacity: u64) -> String {
    let item = |id: &str| json!({ "id": id, "weight": 1, "profit": 1 });
    json!({ "format_version": 1, "capacity": capacity, "items": [item("a"), item("b")] })
        .to_string()
}

/// Asserts that isolated work failed because of the candidate, for the given reason.
fn assert_candidate(result: Result<Vec<u8>, RunError>, reason: &str) {
    match result {
        Err(RunError::Candidate(text)) => assert!(text.contains(reason), "{reason}: {text}"),
        other => panic!("{reason}: {other:?}"),
    }
}

#[test]
#[ignore = "needs rootless Podman and RKO_NATIVE_EVOLVE_IMAGE"]
fn hostile_sources_stay_contained() {
    let workspace = Workspace::new("isolation-hostile");
    let canary = workspace.0.join("canary.txt");
    fs::write(&canary, "\"host secret\"").unwrap();
    let canary = canary.to_str().unwrap();
    let mut runner = Podman::new("podman");
    let image = image();
    runner.qualify(&image).unwrap();

    let honest = include_str!("../../../../examples/native-knapsack/src/decoder.rs");
    for (line, reason) in [
        (
            format!("const A: &str = include_str!({canary:?});"),
            "canary.txt",
        ),
        (
            "unsafe extern \"C\" { pub fn abort() -> !; }".to_owned(),
            "unsafe",
        ),
    ] {
        let source = format!("{honest}\n{line}\n");
        assert!(Source::parse(source.as_bytes()).is_err());
        assert_candidate(runner.compile(&image, &source, 300), reason);
    }

    let hostile = include_str!("fixtures/hostile_decoder.rs").replace("HOST_CANARY", canary);
    assert!(Source::parse(hostile.as_bytes()).is_err());
    let binary = runner.compile(&image, &hostile, 300).unwrap();
    let report = String::from_utf8(attack(&mut runner, &binary, 1).unwrap()).unwrap();
    assert_eq!(report, "probe finished\n");
    let forged = attack(&mut runner, &binary, 2).unwrap();
    let instance = instance(2);
    let job = Job {
        instance: instance.as_bytes(),
        seed: 1,
        max_evaluations: 100,
        seconds: 2,
    };
    let error = verified_profit(&forged, &job).unwrap_err();
    assert!(error.contains("claimed profit 1000"), "{error}");
    assert_candidate(attack(&mut runner, &binary, 3), "time limit");
    assert_candidate(attack(&mut runner, &binary, 4), "failed with code");
    assert_candidate(attack(&mut runner, &binary, 5), "output limit");
    runner.qualify(&image).unwrap();

    let left = Command::new("podman")
        .args(["ps", "--all", "--quiet", "--filter", "label=io.rko.evolve"])
        .output()
        .unwrap();
    assert!(left.status.success() && left.stdout.is_empty(), "{left:?}");
}

#[test]
#[ignore = "needs rootless Podman and RKO_NATIVE_EVOLVE_TSP_IMAGE"]
fn tsp_external_package_improves_and_replays() {
    let image = std::env::var("RKO_NATIVE_EVOLVE_TSP_IMAGE")
        .expect("RKO_NATIVE_EVOLVE_TSP_IMAGE names the TSP runtime image");
    let workspace = Workspace::new("isolation-tsp");
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/native-tsp");
    let seed = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/weak_tsp_decoder.rs");
    let configuration = json!({
        "family": "tsp",
        "objective_direction": "minimize",
        "image": image,
        "seed_decoder": seed,
        "instances": [
            package.join("instances/tiny.tsp"),
            package.join("instances/grid36.tsp"),
        ],
        "solver_seeds": [1, 2],
        "max_evaluations": 2000,
    });
    let config = workspace.0.join("config.json");
    fs::write(&config, configuration.to_string()).unwrap();
    let campaign = workspace.directory();
    let campaign = campaign.to_str().unwrap();
    evolve(&["create", campaign, "--config", config.to_str().unwrap()]);
    let baseline = evolve(&["calibrate", campaign]);
    let before = baseline["incumbent"]["loss"].as_f64().unwrap();
    let request = evolve(&["request", campaign]);
    let request = request["request_sha256"].as_str().unwrap();
    let better = package.join("src/decoder.rs");
    let submitted = evolve(&[
        "submit",
        campaign,
        "--request",
        request,
        "--source",
        better.to_str().unwrap(),
        "--hypothesis",
        "Sort cities by random key instead of returning the fixed identity tour.",
    ]);
    let hash = submitted["source_sha256"].as_str().unwrap();
    let result = evolve(&[
        "approve",
        campaign,
        "--sha256",
        hash,
        "--reviewed-local-work",
    ]);
    assert_eq!(result["status"], "advanced", "{result}");
    assert!(result["incumbent"]["loss"].as_f64().unwrap() < before);
    let export = workspace.0.join("export");
    let export = export.to_str().unwrap();
    evolve(&["export", campaign, "--output", export]);
    let instance = package.join("instances/tiny.tsp");
    let replayed = evolve(&[
        "replay",
        export,
        "--sha256",
        hash,
        "--instance",
        instance.to_str().unwrap(),
        "--seed",
        "3",
    ]);
    assert_eq!(replayed["status"], "verified");
    assert_eq!(replayed["objective"]["direction"], "minimize");
}
