//! Process-level tests of the `rko-knapsack` executable.
//!
//! Objective:
//! - Check exit codes, stream separation, the JSON schema and witness replay.
//!
//! Technical approach:
//! - Spawn the built binary with fixtures and temporary files.
//!
//! Flow (pseudocode):
//! 1. Run a command.
//! 2. Inspect status, standard output and standard error.
//!
//! Important criteria:
//! - Failures write nothing to standard output.
//!
//! Inputs/Outputs:
//! - Input: command lines.
//! - Output: test verdicts.

use serde_json::Value;
use serde_json::json;
use std::path::PathBuf;
use std::process::Command;
use std::process::Output;

/// Path of a fixture.
fn fixture(name: &str) -> String {
    format!("{}/instances/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// Writes a temporary file unique to this test process.
fn temporary(name: &str, content: &str) -> PathBuf {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{}-{name}", std::process::id()));
    std::fs::write(&path, content).unwrap();
    path
}

/// Runs the binary.
fn run(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rko-knapsack"))
        .args(arguments)
        .output()
        .unwrap()
}

/// Runs a command expected to succeed and parses its document.
fn success(arguments: &[&str]) -> Value {
    let output = run(arguments);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Runs a command expected to fail with `code` and returns its diagnostic.
fn failure(arguments: &[&str], code: i32) -> String {
    let output = run(arguments);
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn validates_both_fixtures() {
    for (name, items) in [("tiny.json", 10), ("medium.json", 200)] {
        let document = success(&["validate", "--instance", &fixture(name)]);
        assert_eq!(document["schema_version"], 1);
        assert_eq!(document["status"], "valid");
        assert_eq!(document["items"], items);
    }
}

#[test]
fn solves_reports_and_replays() {
    let instance = fixture("tiny.json");
    let document = success(&[
        "solve",
        "--instance",
        &instance,
        "--seed",
        "5",
        "--max-evaluations",
        "500",
        "--threads",
        "1",
        "--format",
        "json",
    ]);
    assert_eq!(document["status"], "ok");
    assert_eq!(document["feasible"], true);
    assert_eq!(document["seed"], 5);
    assert_eq!(document["objective"]["direction"], "maximize");
    assert_eq!(document["objective"]["value"], document["profit"]);
    assert_eq!(
        document["evaluations"],
        json!({"total": 1000, "initialization": 0, "per_search": [500, 500]})
    );
    assert_eq!(document["searches"][0]["stop_reason"], "max_evaluations");
    assert_eq!(document["configuration"]["workers"], 1);
    assert_eq!(document["configuration"]["max_evaluations_per_search"], 500);
    assert_eq!(document["core"]["name"], "rko-core");
    assert_ne!(document["core"]["version"], "unknown");
    assert!(document["timings"]["solve_seconds"].is_number());
    let saved = temporary("solution.json", &document.to_string());
    let replay = success(&[
        "verify",
        "--instance",
        &instance,
        "--solution",
        saved.to_str().unwrap(),
    ]);
    assert_eq!(replay["status"], "verified");
    assert_eq!(replay["profit"], document["profit"]);
    let mut forged = document.clone();
    forged["profit"] = json!(1);
    forged["objective"]["value"] = json!(1);
    let forged = temporary("forged.json", &forged.to_string());
    let message = failure(
        &[
            "verify",
            "--instance",
            &instance,
            "--solution",
            forged.to_str().unwrap(),
        ],
        1,
    );
    assert!(message.contains("verification failed"), "{message}");
    for (field, value) in [
        ("feasible", json!(false)),
        (
            "objective",
            json!({"direction": "maximize", "value": 99_999}),
        ),
        (
            "objective",
            json!({"direction": "minimize", "value": document["profit"]}),
        ),
        ("objective", Value::Null),
    ] {
        let mut forged = document.clone();
        forged[field] = value;
        let forged = temporary("contradiction.json", &forged.to_string());
        let arguments = [
            "verify",
            "--instance",
            &instance,
            "--solution",
            forged.to_str().unwrap(),
        ];
        assert!(failure(&arguments, 1).contains("contradicts"), "{field}");
    }
    let other = failure(
        &[
            "verify",
            "--instance",
            &fixture("medium.json"),
            "--solution",
            saved.to_str().unwrap(),
        ],
        1,
    );
    assert!(other.contains("capacity differs"), "{other}");
}

#[test]
fn reports_data_errors_with_exit_one() {
    let broken = temporary("broken.json", "{");
    let broken = broken.to_str().unwrap();
    assert!(failure(&["validate", "--instance", broken], 1).contains("malformed"));
    assert!(failure(&["solve", "--instance", "/nonexistent"], 1).contains("cannot read"));
    let tiny = fixture("tiny.json");
    let budget = ["solve", "--instance", &tiny, "--max-evaluations", "0"];
    assert!(failure(&budget, 1).contains("max_evaluations"));
    let unsolved = temporary(
        "none.json",
        r#"{"schema_version":1,"status":"no_result","selected":null,"profit":null,"weight":null,"capacity":67}"#,
    );
    let replay = [
        "verify",
        "--instance",
        &tiny,
        "--solution",
        unsolved.to_str().unwrap(),
    ];
    assert!(failure(&replay, 1).contains("no witness"));
}

#[test]
fn reports_usage_errors_with_exit_two() {
    let tiny = fixture("tiny.json");
    let cases: [&[&str]; 9] = [
        &[],
        &["optimize"],
        &["validate"],
        &["validate", "--instance"],
        &["validate", "--instance", &tiny, "--seed", "1"],
        &["solve", "--instance", &tiny, "--instance", &tiny],
        &["solve", "--instance", &tiny, "--seed", "-1"],
        &["solve", "--instance", &tiny, "--threads", "0"],
        &["solve", "--instance", &tiny, "--format", "yaml"],
    ];
    for arguments in cases {
        assert!(failure(arguments, 2).contains("usage:"), "{arguments:?}");
    }
}
