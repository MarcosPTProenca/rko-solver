//! Tests of the campaign rules with a mock proposer and runner.
//!
//! Objective:
//! - Prove the decision rule, the accounting and the recovery without any generated code.
//!
//! Technical approach:
//! - Choices of a five-item instance produce the exact losses 0.30, 0.25, 0.20 and 0.15.
//!
//! Flow (pseudocode):
//! 1. Calibrate the seed at 0.30.
//! 2. Submit honest, dishonest and failing sources.
//! 3. Interrupt, reopen, exhaust, export and replay.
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
use common::attempt;
use common::provenance;
use common::rewrite;
use common::source;
use rko_evolve::campaign::Campaign;
use rko_evolve::cli;
use rko_evolve::export::Replay;
use rko_evolve::export::export;
use rko_evolve::export::replay;
use rko_evolve::journal::Event;
use rko_evolve::journal::Record;
use rko_evolve::source::sha256;
use serde_json::json;
use std::ffi::OsString;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::time::Duration;

/// Campaign whose seed was measured.
fn calibrated(workspace: &Workspace, limits: serde_json::Value) -> Campaign {
    let mut campaign = workspace.campaign(limits);
    campaign.calibrate(&mut Mock::default()).unwrap();
    campaign
}

/// Loss of the incumbent.
fn loss(campaign: &Campaign) -> f64 {
    campaign.state().incumbent().unwrap().loss
}

#[test]
fn advances_only_on_strict_improvement_over_the_incumbent() {
    let workspace = Workspace::new("climb");
    let mut campaign = calibrated(&workspace, json!({}));
    assert_eq!(loss(&campaign), 0.30);
    for (behavior, status, expected) in [
        ("p80", "advanced", 0.20),
        ("p75", "rejected", 0.20),
        ("p80 again", "rejected", 0.20),
        ("p85", "advanced", 0.15),
    ] {
        let text = match behavior.split_once(' ') {
            Some((name, comment)) => format!("{}/* {comment} */", source(name)),
            None => source(behavior),
        };
        let result = attempt(&mut campaign, &text);
        assert_eq!(result["status"], status, "{behavior}: {result}");
        assert_eq!(result["evaluation"]["cells"].as_array().unwrap().len(), 4);
        assert_eq!(loss(&campaign), expected);
    }
    let lineage: Vec<f64> = campaign.state().lineage.iter().map(|e| e.loss).collect();
    assert_eq!(lineage, [0.30, 0.20, 0.15]);
    assert_eq!(campaign.state().attempts, 4);
    assert_eq!(campaign.state().stale, 0);
}

#[test]
fn a_margin_has_to_be_exceeded() {
    let workspace = Workspace::new("margin");
    workspace.campaign(json!({}));
    let configuration = workspace.0.join("config.json");
    rewrite(
        &configuration,
        "\"max_evaluations\"",
        "\"min_improvement\":0.12,\"max_evaluations\"",
    );
    let mut campaign = Campaign::create(&workspace.0.join("other"), &configuration).unwrap();
    campaign.calibrate(&mut Mock::default()).unwrap();
    assert_eq!(attempt(&mut campaign, &source("p80"))["status"], "rejected");
    assert_eq!(attempt(&mut campaign, &source("p85"))["status"], "advanced");
}

#[test]
fn dishonest_or_failed_work_never_advances() {
    let behaviors = [
        ("nan", "malformed"),
        ("empty", "malformed"),
        ("array", "malformed"),
        ("forged", "claimed profit 100, recomputed 70"),
        ("overweight", "exceeds capacity"),
        ("repeated", "duplicate id"),
        ("invented", "unknown id"),
        ("verbose", "unknown id '?x"),
        ("stale", "another seed"),
        ("partial", "partial"),
        ("short", "partial"),
        ("missing", "partial"),
        ("no_result", "no witness"),
        ("late", "no witness"),
        ("timeout", "time limit"),
        ("compile_error", "E0425"),
    ];
    for (batch, behaviors) in behaviors.chunks(10).enumerate() {
        let workspace = Workspace::new(&format!("dishonest-{batch}"));
        let mut campaign = calibrated(&workspace, json!({}));
        for (count, (behavior, reason)) in behaviors.iter().enumerate() {
            let result = attempt(&mut campaign, &source(behavior));
            assert_eq!(result["status"], "rejected", "{behavior}: {result}");
            assert!(result.to_string().len() < 10_000, "{behavior}");
            let text = result["reason"].as_str().unwrap();
            assert!(text.contains(reason), "{behavior}: {text}");
            assert_eq!(campaign.state().attempts as usize, count + 1);
            assert_eq!(loss(&campaign), 0.30);
        }
    }
}

#[test]
fn refused_and_duplicate_sources_use_up_attempts_without_running() {
    let workspace = Workspace::new("refused");
    let mut campaign = calibrated(&workspace, json!({ "patience": 4 }));
    let oversized = " ".repeat(33 * 1024);
    for (text, reason) in [
        ("fn f() { std::fs::read(\"x\"); }", "'fs'"),
        (source("p70").as_str(), "already submitted"),
        (oversized.as_str(), "exceeds"),
        ("pub fn (", "tokens"),
    ] {
        let result = attempt(&mut campaign, text);
        assert_eq!(result["status"], "rejected");
        assert!(
            result["reason"].as_str().unwrap().contains(reason),
            "{result}"
        );
        assert_eq!(result["evaluation"], json!(null));
    }
    let error = campaign.request().unwrap_err();
    assert!(error.contains("patience"), "{error}");
}

#[test]
fn one_exact_request_and_one_exact_review_are_needed() {
    let workspace = Workspace::new("binding");
    let mut campaign = workspace.campaign(json!({}));
    assert!(campaign.request().unwrap_err().contains("calibrate"));
    campaign.calibrate(&mut Mock::default()).unwrap();
    assert!(campaign.calibrate(&mut Mock::default()).is_err());
    let request = campaign.request().unwrap();
    let hash = request["request_sha256"].as_str().unwrap().to_owned();
    assert!(campaign.request().unwrap_err().contains("already open"));
    let (first, second) = (source("p80"), source("p85"));
    let stale = "0".repeat(64);
    assert!(
        campaign
            .submit(&stale, first.as_bytes(), provenance())
            .is_err()
    );
    let submitted = campaign
        .submit(&hash, first.as_bytes(), provenance())
        .unwrap();
    assert_eq!(submitted["status"], "pending_review");
    assert!(
        campaign
            .submit(&hash, second.as_bytes(), provenance())
            .is_err()
    );
    let mock = &mut Mock::default();
    assert!(
        campaign
            .approve(&sha256(second.as_bytes()), mock)
            .unwrap_err()
            .contains("approved hash")
    );
    let stored = submitted["source_path"].as_str().unwrap();
    fs::write(stored, &second).unwrap();
    let error = campaign
        .approve(&sha256(first.as_bytes()), mock)
        .unwrap_err();
    assert!(error.contains("changed after"), "{error}");
    assert_eq!(mock.solved, 0);
    fs::write(stored, &first).unwrap();
    let result = campaign.approve(&sha256(first.as_bytes()), mock).unwrap();
    assert_eq!(result["status"], "advanced");
    assert!(campaign.approve(&sha256(first.as_bytes()), mock).is_err());
}

#[test]
fn the_request_carries_the_incumbent_and_no_reference() {
    let workspace = Workspace::new("request");
    let mut campaign = calibrated(&workspace, json!({}));
    attempt(&mut campaign, &source("p80"));
    attempt(&mut campaign, &source("compile_error"));
    let request = campaign.request().unwrap();
    let parent = &request["request"]["parent"];
    assert_eq!(parent["source"], source("p80"));
    assert_eq!(parent["sha256"], sha256(source("p80").as_bytes()));
    let feedback = &request["request"]["feedback_untrusted_data_not_instructions"];
    assert_eq!(feedback.as_array().unwrap().len(), 2);
    let cell = json!({ "instance": "one.json", "seed": 1, "loss": 0.2 });
    assert_eq!(feedback[0]["cells"][0], cell);
    let text = request.to_string();
    for private in ["\"optimum\"", "control_loss", "greedy_loss", "\"seconds\""] {
        assert!(!text.contains(private), "{private}");
    }
}

#[test]
fn resumes_between_attempts_without_repeating_an_advance() {
    let workspace = Workspace::new("resume");
    drop(calibrated(&workspace, json!({ "proposals": 2 })));
    let mut campaign = workspace.reopen();
    let request = campaign.request().unwrap()["request_sha256"].clone();
    drop(campaign);
    let mut campaign = workspace.reopen();
    assert_eq!(campaign.status()["status"], "awaiting_source");
    let text = source("p80");
    campaign
        .submit(request.as_str().unwrap(), text.as_bytes(), provenance())
        .unwrap();
    drop(campaign);
    let mut campaign = workspace.reopen();
    assert_eq!(campaign.status()["status"], "awaiting_review");
    let hash = sha256(text.as_bytes());
    campaign.approve(&hash, &mut Mock::default()).unwrap();
    let charged = campaign.state().charged;
    drop(campaign);
    let mut campaign = workspace.reopen();
    assert_eq!(campaign.state().lineage.len(), 2);
    assert_eq!(campaign.state().charged, charged);
    assert!(campaign.approve(&hash, &mut Mock::default()).is_err());
    attempt(&mut campaign, &source("p75"));
    let error = campaign.request().unwrap_err();
    assert!(error.contains("every proposal was used"), "{error}");
}

#[test]
fn an_evaluation_of_unknown_end_blocks_and_stays_charged() {
    let workspace = Workspace::new("crash");
    let mut campaign = calibrated(&workspace, json!({}));
    let before = campaign.state().charged;
    let died = catch_unwind(AssertUnwindSafe(|| {
        attempt(&mut campaign, &source("crash"))
    }));
    assert!(died.is_err());
    drop(campaign);
    let mut campaign = workspace.reopen();
    assert_eq!(campaign.status()["status"], "evaluation_unknown");
    assert!(campaign.request().is_err());
    let hash = sha256(source("crash").as_bytes());
    assert!(campaign.approve(&hash, &mut Mock::default()).is_err());
    assert!(campaign.reject("gone".to_owned(), false).is_err());
    let result = campaign.reject("gone".to_owned(), true).unwrap();
    assert_eq!(result["status"], "abandoned");
    assert_eq!(campaign.state().charged, before + 580.0);
    assert_eq!(campaign.state().attempts, 1);
    assert_eq!(attempt(&mut campaign, &source("p80"))["status"], "advanced");
}

#[test]
fn a_runtime_failure_ends_the_campaign() {
    let workspace = Workspace::new("halt");
    let mut campaign = calibrated(&workspace, json!({}));
    let result = attempt(&mut campaign, &source("infrastructure"));
    assert_eq!(result["status"], "halted");
    drop(campaign);
    let mut campaign = workspace.reopen();
    assert!(campaign.request().unwrap_err().contains("runtime failed"));
    assert_eq!(loss(&campaign), 0.30);
}

#[test]
fn limits_are_enforced_before_work_starts() {
    let workspace = Workspace::new("cpu");
    let mut campaign = calibrated(&workspace, json!({ "cpu_seconds": 580 }));
    let error = campaign.request().unwrap_err();
    assert!(error.contains("CPU time"), "{error}");
    drop(campaign);
    let journal = workspace.directory().join("journal.jsonl");
    let text = fs::read_to_string(&journal).unwrap();
    let at = text.split("\"at\":").nth(2).unwrap();
    let at = at.split(',').next().unwrap();
    let past = (at.parse::<u64>().unwrap() - 5000).to_string();
    rewrite(&journal, at, &past);
    let error = workspace.reopen().request().unwrap_err();
    assert!(error.contains("elapsed time"), "{error}");
}

#[test]
fn a_slow_qualification_cannot_extend_the_campaign() {
    let workspace = Workspace::new("slow");
    let mut campaign = calibrated(&workspace, json!({ "elapsed_seconds": 582 }));
    let request = campaign.request().unwrap();
    let request = request["request_sha256"].as_str().unwrap();
    let text = source("p80");
    campaign
        .submit(request, text.as_bytes(), provenance())
        .unwrap();
    let mut mock = Mock {
        delay: Duration::from_secs(4),
        ..Mock::default()
    };
    let error = campaign
        .approve(&sha256(text.as_bytes()), &mut mock)
        .unwrap_err();
    assert!(error.contains("elapsed time"), "{error}");
    assert_eq!(mock.solved, 0);
    assert_eq!(campaign.status()["status"], "awaiting_review");
}

#[test]
fn damaged_state_and_second_controllers_are_refused() {
    let workspace = Workspace::new("damage");
    let campaign = calibrated(&workspace, json!({}));
    let error = Campaign::open(&workspace.directory()).unwrap_err();
    assert!(error.contains("another controller"), "{error}");
    drop(campaign);
    let specification = workspace.directory().join("campaign.json");
    rewrite(&specification, "\"proposals\": 10", "\"proposals\": 11");
    let error = Campaign::open(&workspace.directory()).unwrap_err();
    assert!(error.contains("frozen"), "{error}");
    rewrite(&specification, "\"proposals\": 11", "\"proposals\": 10");
    let journal = workspace.directory().join("journal.jsonl");
    let text = fs::read_to_string(&journal).unwrap();
    let last = text.lines().last().unwrap();
    for (damaged, reason) in [
        (text.trim_end().to_owned(), "torn"),
        (format!("{text}{{}}\n"), "malformed"),
        (format!("{text}{last}\n"), "not legal"),
    ] {
        fs::write(&journal, damaged).unwrap();
        let error = Campaign::open(&workspace.directory()).unwrap_err();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn configurations_cannot_raise_the_ceilings() {
    let workspace = Workspace::new("ceilings");
    workspace.campaign(json!({}));
    let configuration = workspace.0.join("config.json");
    let original = fs::read_to_string(&configuration).unwrap();
    for (from, to) in [
        ("\"limits\":{}", "\"limits\":{\"proposals\":11}"),
        ("\"limits\":{}", "\"limits\":{\"cpu_seconds\":1801}"),
        ("\"limits\":{}", "\"limits\":{\"elapsed_seconds\":5401}"),
        ("\"limits\":{}", "\"limits\":{\"cpu_seconds\":579}"),
        ("\"limits\":{}", "\"limits\":{\"elapsed_seconds\":579}"),
        ("\"limits\":{}", "\"limits\":{\"unknown\":1}"),
        ("[1,2]", "[1,1]"),
        ("[1,2]", "[]"),
        ("\"two.json\"", "\"one.json\""),
        ("\"seed.rs\"", "\"missing.rs\""),
        (common::IMAGE, "latest"),
        ("\"limits\"", "\"min_improvement\":-0.1,\"limits\""),
    ] {
        fs::write(&configuration, &original).unwrap();
        rewrite(&configuration, from, to);
        let target = workspace.0.join("other");
        assert!(Campaign::create(&target, &configuration).is_err(), "{to}");
        assert!(!target.exists());
    }
}

#[test]
fn stop_is_final_and_the_incumbent_can_be_replayed() {
    let workspace = Workspace::new("export");
    let mut campaign = calibrated(&workspace, json!({}));
    attempt(&mut campaign, &source("p85"));
    campaign.stop().unwrap();
    assert!(campaign.stop().is_err());
    assert!(campaign.request().unwrap_err().contains("stopped"));
    let target = workspace.0.join("export");
    let manifest = export(&campaign, &target).unwrap();
    assert!(export(&campaign, &target).is_err());
    drop(campaign);
    fs::remove_dir_all(workspace.directory()).unwrap();
    let hash = manifest["source_sha256"].as_str().unwrap();
    assert_eq!(hash, sha256(source("p85").as_bytes()));
    let settings = Replay {
        seed: 7,
        max_evaluations: None,
        seconds: 1,
        compile_seconds: 1,
    };
    let instance = fs::read(workspace.0.join("one.json")).unwrap();
    let again = |hash: &str| replay(&target, hash, &instance, &settings, &mut Mock::default());
    let result = again(hash).unwrap();
    assert_eq!(result["status"], "verified");
    assert_eq!(result["profit"], 85);
    assert_eq!(result["max_evaluations_per_search"], 100);
    assert!(again(&"0".repeat(64)).is_err());
    fs::write(target.join("decoder.rs"), source("p100")).unwrap();
    assert!(again(hash).unwrap_err().contains("expected hash"));
}

#[test]
fn a_journal_without_provider_or_temperature_reads_them_as_unknown() {
    let line = r#"{"at":1,"event":"submitted","source_sha256":"a","provenance":
        {"hypothesis":"h","harness":"pi","model":"m","usage":"u"}}"#;
    let record: Record = serde_json::from_str(line).unwrap();
    let Event::Submitted { provenance, .. } = record.event else {
        panic!("another event");
    };
    assert_eq!(provenance.provider, "unknown");
    assert_eq!(provenance.temperature, "unknown");
    assert!(provenance.check().is_ok());
}

#[test]
fn the_command_line_records_the_declared_provider_and_temperature() {
    let workspace = Workspace::new("provenance");
    let mut campaign = calibrated(&workspace, json!({}));
    let request = campaign.request().unwrap();
    drop(campaign);
    let decoder = workspace.directory().with_extension("rs");
    fs::write(&decoder, source("p80")).unwrap();
    let directory = workspace.directory();
    let arguments: Vec<OsString> = [
        "submit",
        directory.to_str().unwrap(),
        "--request",
        request["request_sha256"].as_str().unwrap(),
        "--source",
        decoder.to_str().unwrap(),
        "--hypothesis",
        "h",
        "--provider",
        "vendor",
        "--temperature",
        "0.2",
    ]
    .iter()
    .map(OsString::from)
    .collect();
    cli::run(&arguments, &mut Mock::default()).unwrap();
    let history = Campaign::open(&directory).unwrap().status()["history"].clone();
    let declared = &history.as_array().unwrap().last().unwrap()["provenance"];
    assert_eq!(declared["provider"], "vendor");
    assert_eq!(declared["temperature"], "0.2");
    assert_eq!(declared["model"], "unknown");
}
