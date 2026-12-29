//! End-to-end rootless Podman isolation test for an external TSP package.
//!
//! Objective:
//! - Verify that `rko-evolve` calibrates, advances, exports and replays a decoder improvement on
//!   `examples/native-tsp` inside a real rootless Podman image built with `PACKAGE_DIR` and
//!   `PACKAGE_BIN`.
//!
//! Technical approach:
//! - Ignored by default; requires rootless Podman and `RKO_NATIVE_EVOLVE_TSP_IMAGE` built from
//!   `engines/rust/rko-evolve/Containerfile` targeting `examples/native-tsp` (`rko-tsp`).
//!
//! Flow (pseudocode):
//! 1. Create and calibrate a TSP campaign with the weak identity-tour seed decoder.
//! 2. Submit and approve `examples/native-tsp/src/decoder.rs` and assert strict loss reduction.
//! 3. Export the campaign and replay the improved decoder on `instances/tiny.tsp`.
//!
//! Important criteria:
//! - Fails closed if `RKO_NATIVE_EVOLVE_TSP_IMAGE` is missing when invoked explicitly with
//!   `--test isolation_tsp -- --ignored`.
//!
//! Inputs/Outputs:
//! - Input: `RKO_NATIVE_EVOLVE_TSP_IMAGE` environment variable.
//! - Output: test verdict.

#![cfg(target_os = "linux")]

mod common;

use common::Workspace;
use serde_json::Value;
use serde_json::json;
use std::fs;
use std::path::Path;
use std::process::Command;

/// Runs the `rko-evolve` executable and parses its JSON output.
fn evolve(arguments: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_rko-evolve"))
        .args(arguments)
        .output()
        .expect("rko-evolve runs");
    assert!(
        output.status.success(),
        "rko-evolve {:?} failed:\nstdout: {}\nstderr: {}",
        arguments,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    serde_json::from_slice(&output.stdout).expect("rko-evolve outputs JSON")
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
