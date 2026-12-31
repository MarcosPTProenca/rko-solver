//! Tiny sealed study in real rootless Podman containers, with a fake seed.
//!
//! Objective:
//! - Show that frozen decoders of both families are compiled, run and verified by the
//!   collector inside the isolation of the campaigns.
//!
//! Technical approach:
//! - Ignored by default; requires rootless Podman and both runtime images. The campaigns are
//!   run with the executable, the study with a tiny design and an obviously fake seed.
//!
//! Flow (pseudocode):
//! 1. Run one evolution and one random-edit campaign per family.
//! 2. Freeze them, draw one tiny instance per family, collect every cell and report.
//!
//! Important criteria:
//! - A missing engine or image fails this test; it never skips it silently.
//! - The result is technical evidence, not a measurement of decoder quality.
//!
//! Inputs/Outputs:
//! - Input: `RKO_NATIVE_EVOLVE_IMAGE` and `RKO_NATIVE_EVOLVE_TSP_IMAGE`.
//! - Output: test verdict.

#![cfg(target_os = "linux")]

mod common;

use common::Workspace;
use rko_evolve::podman::Podman;
use rko_evolve::study::cohort;
use rko_evolve::study::collector::Collection;
use rko_evolve::study::collector::collect;
use rko_evolve::study::design::Design;
use rko_evolve::study::design::Family;
use rko_evolve::study::manifest::Study;
use rko_evolve::study::report;
use serde_json::Value;
use serde_json::json;
use std::fs;
use std::path::Path;
use std::process::Command;

/// Runs the executable and returns its document.
fn evolve(arguments: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_rko-evolve"))
        .args(arguments)
        .output()
        .unwrap();
    assert!(output.status.success(), "{arguments:?}: {output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Approves a pending submission; a refused one already used its attempt.
fn approve(campaign: &str, submitted: &Value) {
    if submitted["status"] != "pending_review" {
        assert_eq!(submitted["status"], "rejected", "{submitted}");
        return;
    }
    let hash = submitted["source_sha256"].as_str().unwrap();
    evolve(&[
        "approve",
        campaign,
        "--sha256",
        hash,
        "--reviewed-local-work",
    ]);
}

/// Runs both campaigns of a family with one proposal each.
fn campaigns(workspace: &Workspace, family: Family) -> Value {
    let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (package, fixture, variable) = match family {
        Family::Knapsack => (
            "../../../examples/native-knapsack",
            "tests/fixtures/weak_decoder.rs",
            "RKO_NATIVE_EVOLVE_IMAGE",
        ),
        Family::Tsp => (
            "../../../examples/native-tsp",
            "tests/fixtures/weak_tsp_decoder.rs",
            "RKO_NATIVE_EVOLVE_TSP_IMAGE",
        ),
    };
    let package = repository.join(package);
    let instance = match family {
        Family::Knapsack => "instances/tiny.json",
        Family::Tsp => "instances/tiny.tsp",
    };
    let mut configuration = json!({
        "image": std::env::var(variable).expect("the runtime image is named"),
        "seed_decoder": repository.join(fixture),
        "instances": [package.join(instance)],
        "solver_seeds": [1],
        "max_evaluations": 500,
    });
    if family == Family::Tsp {
        configuration["family"] = json!("tsp");
        configuration["objective_direction"] = json!("minimize");
    }
    let config = workspace.0.join(format!("{}.json", family.label()));
    fs::write(&config, configuration.to_string()).unwrap();
    let directory = |arm: &str| {
        let path = workspace.0.join(format!("{}-{arm}", family.label()));
        let path = path.to_str().unwrap().to_owned();
        evolve(&["create", &path, "--config", config.to_str().unwrap()]);
        evolve(&["calibrate", &path]);
        path
    };
    let evolved = directory("evolved");
    let request = evolve(&["request", &evolved]);
    let better = package.join("src/decoder.rs");
    let submitted = evolve(&[
        "submit",
        &evolved,
        "--request",
        request["request_sha256"].as_str().unwrap(),
        "--source",
        better.to_str().unwrap(),
        "--hypothesis",
        "Declared for the test; no model was called.",
        "--model",
        "gpt-6-luna",
    ]);
    approve(&evolved, &submitted);
    let random = directory("random");
    approve(&random, &evolve(&["random-edit", &random, "--seed", "7"]));
    json!({ "evolved": evolved, "random": random })
}

#[test]
#[ignore = "needs rootless Podman, RKO_NATIVE_EVOLVE_IMAGE and RKO_NATIVE_EVOLVE_TSP_IMAGE"]
fn a_tiny_study_collects_both_families_in_isolation() {
    let workspace = Workspace::new("isolation-study");
    let configuration = json!({
        "knapsack": campaigns(&workspace, Family::Knapsack),
        "tsp": campaigns(&workspace, Family::Tsp),
    });
    let config = workspace.0.join("study.json");
    fs::write(&config, configuration.to_string()).unwrap();
    let design = Design {
        knapsack_sizes: vec![20],
        tsp_sizes: vec![12],
        instances_per_size: 1,
        solver_seeds: vec![1],
        evaluations_per_unit: 50,
        cell_seconds: 30,
        resamples: 100,
        ..Design::registered()
    };
    let study = Study::freeze(&workspace.0.join("study"), &config, design).unwrap();
    cohort::generate(&study, 1_111_111_111_111).unwrap();
    let settings = Collection {
        approved: study.digest(),
        max_cells: usize::MAX,
        confirmed_stopped: false,
    };
    let progress = collect(&study, settings, &mut Podman::new("podman")).unwrap();
    assert_eq!(progress.finished, 8);
    let output = workspace.0.join("report");
    report::write(&study, &output).unwrap();
    let cells = fs::read_to_string(output.join("cells.csv")).unwrap();
    let evolved: Vec<&str> = cells
        .lines()
        .filter(|line| line.contains(",evolved,"))
        .collect();
    assert_eq!(evolved.len(), 2, "{cells}");
    assert!(
        evolved.iter().all(|line| line.contains(",\"\",false,")),
        "{cells}"
    );
}
