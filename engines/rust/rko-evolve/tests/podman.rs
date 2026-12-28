//! Tests of the container driver with a stand-in for the engine.
//!
//! Objective:
//! - Prove that the driver fails closed and that no candidate byte is executed on the host.
//!
//! Technical approach:
//! - `fixtures/podman` answers like the engine but starts nothing. The image id selects how it
//!   behaves, and it echoes its environment, arguments and input as the "executable".
//!
//! Flow (pseudocode):
//! 1. Qualify against correct, missing and unsuitable engines.
//! 2. Classify the exit codes of a container.
//! 3. Break each limit of a plain command.
//!
//! Important criteria:
//! - The stand-in proves nothing about isolation; `tests/isolation.rs` does.
//!
//! Inputs/Outputs:
//! - Input: image ids.
//! - Output: test verdicts.

#![cfg(unix)]

use rko_evolve::podman::Podman;
use rko_evolve::process;
use rko_evolve::process::Bounds;
use rko_evolve::process::End;
use rko_evolve::runner::RunError;
use rko_evolve::runner::Runner;
use std::process::Command;
use std::time::Duration;
use std::time::Instant;

/// Stand-in for the engine.
const FAKE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/podman");

/// Image id that selects a behavior.
fn image(behavior: &str) -> String {
    format!("{behavior}{}", "0".repeat(64 - behavior.len()))
}

/// Compiles a fixed source with the stand-in.
fn compile(behavior: &str) -> Result<Vec<u8>, RunError> {
    Podman::new(FAKE).compile(&image(behavior), "const MARK: u8 = 1;", 1)
}

#[test]
fn qualification_fails_closed() {
    let runtime = Podman::new(FAKE).qualify(&image("a")).unwrap();
    assert_eq!(runtime.revision, "0123456789abcdef0123456789abcdef01234567");
    let error = Podman::new(FAKE).qualify(&image("bad")).unwrap_err();
    assert!(error.contains("/home/user"), "{error}");
    let error = Podman::new(FAKE).qualify(&image("dead")).unwrap_err();
    assert!(error.contains("full commit"), "{error}");
    assert!(Podman::new(FAKE).qualify("rko-evolve:latest").is_err());
    for program in ["/nonexistent/podman", "/bin/false", "/bin/true"] {
        assert!(Podman::new(program).qualify(&image("a")).is_err());
        let result = Podman::new(program).compile(&image("a"), "const MARK: u8 = 1;", 1);
        assert!(result.is_err(), "{program}");
    }
}

#[test]
fn the_engine_gets_the_source_by_input_and_a_minimal_environment() {
    let text = String::from_utf8(compile("a").unwrap()).unwrap();
    assert!(text.ends_with("const MARK: u8 = 1;"), "{text}");
    assert!(!text.contains("CARGO_MANIFEST_DIR="), "{text}");
    for argument in ["--network=none", "--read-only", "--user=65534:65534"] {
        assert!(text.contains(argument), "{argument}");
    }
    let arguments = text.split("arguments: ").nth(1).unwrap();
    assert!(!arguments.contains("--volume") && !arguments.contains("--mount"));
}

#[test]
fn exits_are_classified() {
    let candidate = |behavior: &str, reason: &str| match compile(behavior) {
        Err(RunError::Candidate(text)) => assert!(text.contains(reason), "{text}"),
        other => panic!("{behavior}: {other:?}"),
    };
    candidate("c64", "time limit");
    candidate("c65", "E0425");
    candidate("c137", "137");
    candidate("ddd", "no executable");
    candidate("fff", "output");
    assert!(matches!(compile("c125"), Err(RunError::Infrastructure(_))));
}

#[test]
fn verify_runs_isolated_with_instance_and_solution_on_stdin() {
    let text = String::from_utf8(
        Podman::new(FAKE)
            .verify(&image("a"), b"INST_DATA", b"{\"status\":\"ok\"}")
            .unwrap(),
    )
    .unwrap();
    assert!(text.contains("/opt/rko/bin/verifier verify"), "{text}");
    assert!(text.ends_with("INST_DATA{\"status\":\"ok\"}"), "{text}");
    for argument in ["--network=none", "--read-only", "--user=65534:65534"] {
        assert!(text.contains(argument), "{argument}");
    }
    assert!(matches!(
        Podman::new(FAKE).verify(&image("c65"), b"INST", b"{}"),
        Err(RunError::Candidate(_))
    ));
    assert!(matches!(
        Podman::new(FAKE).verify(&image("c125"), b"INST", b"{}"),
        Err(RunError::Infrastructure(_))
    ));
}

/// Runs a shell command within short bounds.
fn shell(script: &str) -> Result<process::Finished, String> {
    let bounds = Bounds {
        deadline: Duration::from_millis(500),
        output: 1000,
        diagnostics: 1000,
    };
    let mut command = Command::new("sh");
    process::run(
        command.args(["-c", script]),
        vec![b'x'; 1 << 20],
        &bounds,
        || Ok(()),
    )
}

#[test]
fn commands_cannot_hang_or_flood() {
    let started = Instant::now();
    assert_eq!(shell("exec sleep 60").unwrap().end, End::Deadline);
    assert_eq!(shell("exec yes").unwrap().end, End::Flood);
    assert_eq!(shell("exec yes >&2").unwrap().end, End::Flood);
    let finished = shell("echo out; echo err >&2; exit 3").unwrap();
    assert_eq!(finished.end, End::Exited(Some(3)));
    assert_eq!(finished.output, b"out\n");
    assert_eq!(finished.diagnostics, b"err\n");
    assert!(started.elapsed() < Duration::from_secs(30));
    let mut command = Command::new("true");
    let bounds = Bounds {
        deadline: Duration::from_secs(5),
        output: 1,
        diagnostics: 1,
    };
    let failed = process::run(&mut command, Vec::new(), &bounds, || Err("rm".to_owned()));
    assert_eq!(failed.unwrap_err(), "rm");
}
