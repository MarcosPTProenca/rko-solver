//! Tests of the commands documented in the skill and in the documentation.
//!
//! Objective:
//! - Keep the texts that agents and owners follow in step with the command line.
//!
//! Technical approach:
//! - Every documented `rko-evolve` line is parsed by the real command line against a campaign
//!   that does not exist. A usage error then means that the text is wrong.
//!
//! Flow (pseudocode):
//! 1. Collect the command lines of both files.
//! 2. Expect a missing campaign and not a usage error.
//!
//! Important criteria:
//! - Every command of the executable is documented in the skill.
//!
//! Inputs/Outputs:
//! - Input: `SKILL.md` and `docs/self-evolve.md`.
//! - Output: test verdicts.

mod common;

use common::Mock;
use common::Workspace;
use common::provenance;
use common::source;
use rko_evolve::cli;
use rko_evolve::source::sha256;
use serde_json::Value;
use serde_json::json;
use std::ffi::OsString;
use std::path::Path;

/// Runs one command line with the mock runner.
fn run(arguments: &[&str]) -> Result<Value, cli::Failure> {
    let arguments: Vec<OsString> = arguments.iter().map(OsString::from).collect();
    cli::run(&arguments, &mut Mock::default())
        .map(|text| serde_json::from_str(&text).unwrap_or(Value::Null))
}

/// Command lines of a repository file, without the program name.
fn documented(file: &str) -> Vec<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(file);
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .filter_map(|line| line.strip_prefix("rko-evolve "))
        .map(str::to_owned)
        .collect()
}

#[test]
fn documented_commands_are_accepted() {
    for file in ["skills/rko-evolve/SKILL.md", "docs/self-evolve.md"] {
        let lines = documented(file);
        for command in [
            "qualify",
            "create",
            "calibrate",
            "request",
            "submit",
            "approve",
            "reject",
            "status",
            "stop",
            "export",
            "replay",
        ] {
            assert!(
                lines.iter().any(|line| line.starts_with(command)),
                "{file}: {command}"
            );
        }
        for line in lines {
            let words: Vec<&str> = line.split_whitespace().collect();
            let failure = run(&words).unwrap_err();
            assert_eq!(failure.code, 1, "{file}: {line}: {}", failure.message);
        }
    }
}

#[test]
fn usage_errors_and_missing_reviews_are_refused() {
    for arguments in [
        &["status"][..],
        &["launch", "x"],
        &["create", "x"],
        &["status", "x", "--raw"],
        &["calibrate", "x", "--unsafe-host"],
    ] {
        assert_eq!(run(arguments).unwrap_err().code, 2, "{arguments:?}");
    }
    assert!(run(&["--help"]).is_ok());
    let workspace = Workspace::new("cli");
    let mut campaign = workspace.campaign(json!({}));
    campaign.calibrate(&mut Mock::default()).unwrap();
    let request = campaign.request().unwrap();
    let text = source("p80");
    campaign
        .submit(
            request["request_sha256"].as_str().unwrap(),
            text.as_bytes(),
            provenance(),
        )
        .unwrap();
    drop(campaign);
    let directory = workspace.directory();
    let directory = directory.to_str().unwrap();
    let hash = sha256(text.as_bytes());
    let approval = ["approve", directory, "--sha256", &hash];
    let failure = run(&approval).unwrap_err();
    assert_eq!(failure.code, 2);
    assert!(failure.message.contains("owner"), "{}", failure.message);
    let reviewed = [&approval[..], &["--reviewed-local-work"]].concat();
    assert_eq!(run(&reviewed).unwrap()["status"], "advanced");
    assert_eq!(run(&["status", directory]).unwrap()["attempts"]["used"], 1);
}

#[test]
fn the_skill_has_portable_metadata() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../skills/rko-evolve/SKILL.md");
    let text = std::fs::read_to_string(path).unwrap();
    let header = text.split("---").nth(1).unwrap();
    assert!(header.contains("\nname: rko-evolve\n"));
    let description = header.split("description: ").nth(1).unwrap();
    assert!(description.lines().next().unwrap().len() <= 1024);
}
