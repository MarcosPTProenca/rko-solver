//! End-to-end tests of the sealed study with a test runner, fake seeds and tiny sizes.
//!
//! Objective:
//! - Show the freeze, the one-time collection, the analysis and their refusals without a
//!   container, a model or any sealed data.
//!
//! Technical approach:
//! - `Runtime` never executes a source: a string in the source names the behavior of its arm.
//!
//! Flow (pseudocode):
//! 1. Run tiny evolution and random-edit campaigns for both families.
//! 2. Freeze them, draw a cohort from an obviously fake seed, collect and report.
//!
//! Important criteria:
//! - The registered sizes and any real seed never appear here.
//!
//! Inputs/Outputs:
//! - Input: none.
//! - Output: test verdicts.

mod common;

use common::Workspace;
use common::provenance;
use problem_package::telemetry;
use rko_evolve::campaign::Campaign;
use rko_evolve::cli;
use rko_evolve::edit::submit_random_edit;
use rko_evolve::runner::Job;
use rko_evolve::runner::RunError;
use rko_evolve::runner::Runner;
use rko_evolve::source::sha256;
use rko_evolve::study::analysis::holm;
use rko_evolve::study::analysis::sign_test;
use rko_evolve::study::cohort;
use rko_evolve::study::collector::Collection;
use rko_evolve::study::collector::collect;
use rko_evolve::study::collector::study_loss;
use rko_evolve::study::design::Design;
use rko_evolve::study::design::Family;
use rko_evolve::study::manifest::Study;
use rko_evolve::study::report;
use serde_json::Value;
use serde_json::json;
use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;

/// Image named by both campaigns.
const IMAGE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
/// Seed that is obviously not a sealed one.
const FAKE_SEED: u64 = 1_111_111_111_111;

/// Decoder text whose behavior is `name`, with sites for the random edits.
fn decoder(name: &str) -> String {
    format!("pub const BEHAVIOR: &str = \"{name}\";\npub fn decode() {{ let _ = 4 < 8; }}\n")
}

/// Runner whose documents depend only on the named behavior.
#[derive(Default)]
struct Scripted {
    /// Behavior that makes the runtime fail once when solving.
    break_solve: Option<String>,
    /// Solves so far.
    solved: usize,
}

/// Behavior named by a binary.
fn behavior(binary: &[u8]) -> String {
    let text = String::from_utf8_lossy(binary);
    text.split('"').nth(1).unwrap_or_default().to_owned()
}

/// Solve document with the shared fields.
fn solved(job: &Job, objective: Value, fields: Value) -> Value {
    let search = json!({ "evaluations": job.max_evaluations, "stop_reason": "max_evaluations" });
    let mut document = json!({
        "schema_version": 2,
        "status": "ok",
        "feasible": true,
        "objective": objective,
        "seed": job.seed,
        "searches": [search, search],
    });
    for (name, value) in fields.as_object().unwrap() {
        document[name] = value.clone();
    }
    document
}

/// Knapsack document that takes items in file order, at most `limit` of them.
fn knapsack(job: &Job, limit: usize) -> Value {
    let instance: Value = serde_json::from_slice(job.instance).unwrap();
    let capacity = instance["capacity"].as_u64().unwrap();
    let items = instance["items"].as_array().unwrap();
    let (mut ids, mut weight, mut profit) = (Vec::new(), 0, 0);
    for item in items {
        let next = weight + item["weight"].as_u64().unwrap();
        if next <= capacity && ids.len() < limit {
            weight = next;
            profit += item["profit"].as_u64().unwrap();
            ids.push(item["id"].clone());
        }
    }
    let objective = json!({ "direction": "maximize", "value": profit });
    let fields = json!({
        "items": items.len(), "capacity": capacity,
        "selected": ids, "profit": profit, "weight": weight,
    });
    solved(job, objective, fields)
}

/// TSP document with a long claimed length.
fn tsp(job: &Job, length: u64) -> Value {
    let objective = json!({ "direction": "minimize", "value": length });
    solved(job, objective, json!({}))
}

impl Runner for Scripted {
    fn qualify(&mut self, image: &str) -> Result<rko_evolve::runner::Runtime, String> {
        let core = telemetry::core_identity();
        Ok(rko_evolve::runner::Runtime {
            image: image.to_owned(),
            revision: core["git_revision"].as_str().unwrap().to_owned(),
            engine: "scripted".to_owned(),
        })
    }

    fn compile(&mut self, _: &str, source: &str, _: u64) -> Result<Vec<u8>, RunError> {
        match behavior(source.as_bytes()).as_str() {
            "broken" => Err(RunError::Candidate("error[E0425]".to_owned())),
            _ => Ok(source.as_bytes().to_vec()),
        }
    }

    fn solve(&mut self, _: &str, binary: &[u8], job: &Job) -> Result<Vec<u8>, RunError> {
        self.solved += 1;
        let behavior = behavior(binary);
        if self.break_solve.take_if(|name| *name == behavior).is_some() {
            return Err(RunError::Infrastructure("cleanup".to_owned()));
        }
        let good = behavior == "good";
        let document = if job.instance.starts_with(b"{") {
            knapsack(job, if good { usize::MAX } else { 1 })
        } else {
            tsp(job, if good { 40_000 } else { 90_000 })
        };
        Ok(document.to_string().into_bytes())
    }

    fn verify(&mut self, _: &str, _: &[u8], document: &[u8]) -> Result<Vec<u8>, RunError> {
        let parsed: Value = serde_json::from_slice(document).unwrap();
        Ok(json!({
            "schema_version": 2,
            "status": "verified",
            "feasible": true,
            "objective": parsed["objective"],
        })
        .to_string()
        .into_bytes())
    }
}

/// Tiny design with fake sizes.
fn design() -> Design {
    Design {
        knapsack_sizes: vec![12],
        tsp_sizes: vec![8],
        instances_per_size: 3,
        solver_seeds: vec![1, 2],
        evaluations_per_unit: 10,
        cell_seconds: 5,
        compile_seconds: 5,
        resamples: 200,
        ..Design::registered()
    }
}

/// Creates and calibrates one campaign of a family.
fn campaign(workspace: &Workspace, family: Family, name: &str, seed: &str) -> Campaign {
    let base = &workspace.0;
    let (file, content) = match family {
        Family::Knapsack => (
            "panel.json",
            r#"{"format_version":1,"capacity":10,"items":[
            {"id":"a","weight":5,"profit":3},{"id":"b","weight":5,"profit":9},
            {"id":"c","weight":5,"profit":5}]}"#,
        ),
        Family::Tsp => ("panel.tsp", "not parsed by the controller"),
    };
    fs::write(base.join(file), content).unwrap();
    let seed_file = format!("{name}-seed.rs");
    fs::write(base.join(&seed_file), decoder(seed)).unwrap();
    let mut configuration = json!({
        "image": IMAGE,
        "seed_decoder": seed_file,
        "instances": [file],
        "solver_seeds": [1],
        "max_evaluations": 100,
    });
    if family == Family::Tsp {
        configuration["family"] = json!("tsp");
        configuration["objective_direction"] = json!("minimize");
    }
    let path = base.join(format!("{name}.json"));
    fs::write(&path, configuration.to_string()).unwrap();
    let mut campaign = Campaign::create(&base.join(name), &path).unwrap();
    campaign.calibrate(&mut Scripted::default()).unwrap();
    campaign
}

/// Submits and approves one proposal of the registered model.
fn propose(campaign: &mut Campaign, source: &str, model: &str) {
    let request = campaign.request().unwrap();
    let mut declared = provenance();
    declared.model = model.to_owned();
    let submitted = campaign
        .submit(
            request["request_sha256"].as_str().unwrap(),
            source.as_bytes(),
            declared,
        )
        .unwrap();
    assert_eq!(submitted["status"], "pending_review", "{submitted}");
    campaign
        .approve(&sha256(source.as_bytes()), &mut Scripted::default())
        .unwrap();
}

/// Options of one family's campaigns.
struct Arms<'a> {
    /// First and second proposal of the evolution campaign.
    proposals: [&'a str; 2],
    /// Declared model.
    model: &'a str,
}

/// Runs the four campaigns and writes the freeze configuration.
fn campaigns(workspace: &Workspace, arms: &Arms, exposed: &[&str]) -> PathBuf {
    let mut configuration = json!({ "exposed": exposed });
    for family in Family::ALL {
        let label = family.label();
        let evolved_name = format!("{label}-evolved");
        let random_name = format!("{label}-random");
        let mut evolved = campaign(workspace, family, &evolved_name, "weak");
        for proposal in arms.proposals {
            propose(&mut evolved, &decoder(proposal), arms.model);
        }
        let mut random = campaign(workspace, family, &random_name, "weak");
        for _ in arms.proposals {
            let submitted = submit_random_edit(&mut random, 7).unwrap();
            match submitted["status"].as_str().unwrap() {
                "pending_review" => {
                    let hash = submitted["source_sha256"].as_str().unwrap().to_owned();
                    random.approve(&hash, &mut Scripted::default()).unwrap();
                }
                status => assert_eq!(status, "rejected"),
            }
        }
        configuration[label] = json!({ "evolved": evolved_name, "random": random_name });
    }
    let path = workspace.0.join("study-config.json");
    fs::write(&path, configuration.to_string()).unwrap();
    path
}

/// Frozen study with a cohort of the fake seed.
fn sealed(workspace: &Workspace, proposals: [&str; 2]) -> Study {
    let arms = Arms {
        proposals,
        model: "gpt-6-luna",
    };
    let configuration = campaigns(workspace, &arms, &[]);
    let study = Study::freeze(&workspace.0.join("study"), &configuration, design()).unwrap();
    cohort::generate(&study, FAKE_SEED).unwrap();
    study
}

/// Runs the collector on the approved manifest.
fn run(study: &Study, runner: &mut Scripted, max_cells: usize) -> Result<usize, String> {
    let settings = Collection {
        approved: study.digest(),
        max_cells,
        confirmed_stopped: false,
    };
    collect(study, settings, runner).map(|progress| progress.finished)
}

/// Rows of a CSV file without its header, split into columns.
fn rows(path: PathBuf) -> Vec<Vec<String>> {
    let text = fs::read_to_string(path).unwrap();
    text.lines()
        .skip(1)
        .map(|line| line.split(',').map(str::to_owned).collect())
        .collect()
}

/// Cells of the tiny design: two families, three instances, two seeds, four arms.
const CELLS: usize = 2 * 3 * 2 * 4;

#[test]
fn a_study_collects_every_cell_once_and_reports() {
    let workspace = Workspace::new("study-complete");
    let study = sealed(&workspace, ["good", "other"]);
    let mut runner = Scripted::default();
    let wrong = Collection {
        approved: "0",
        max_cells: 1,
        confirmed_stopped: false,
    };
    assert!(collect(&study, wrong, &mut runner).is_err());
    assert!(cohort::generate(&study, FAKE_SEED).is_err());
    assert_eq!(run(&study, &mut runner, 5).unwrap(), 5);
    let output = workspace.0.join("report");
    let refused = report::write(&study, &output).unwrap_err();
    assert!(refused.contains("incomplete"), "{refused}");
    assert_eq!(run(&study, &mut runner, usize::MAX).unwrap(), CELLS);
    assert_eq!(run(&study, &mut runner, usize::MAX).unwrap(), CELLS);
    assert_eq!(runner.solved, CELLS);
    let summary = report::write(&study, &output).unwrap();
    let cells = rows(output.join("cells.csv"));
    assert_eq!(cells.len(), CELLS);
    for block in cells.chunks(4) {
        let arms: std::collections::BTreeSet<&str> =
            block.iter().map(|row| row[5].as_str()).collect();
        assert_eq!(arms.len(), 4, "{block:?}");
        assert!(block.iter().all(|row| row[2] == block[0][2]));
    }
    let comparisons = summary["comparisons"].as_array().unwrap();
    assert_eq!(comparisons.len(), 6);
    assert!(comparisons[0]["mean"].as_f64().unwrap() < -0.001);
    assert_eq!(comparisons[0]["wins"], 3);
    assert_eq!(comparisons[0]["p_value"], 0.125);
    assert_eq!(comparisons[0]["verdict"], "inconclusive");
    assert_eq!(comparisons[4]["verdict"], "descriptive");
    for name in [
        "analysis.json",
        "comparisons.csv",
        "differences.svg",
        "section.tex",
    ] {
        assert!(!fs::read_to_string(output.join(name)).unwrap().is_empty());
    }
    let ledger = fs::read_to_string(study.path("ledger.jsonl")).unwrap();
    let cohort = fs::read_to_string(study.path("cohort.json")).unwrap();
    let manifest = fs::read_to_string(study.path("study.json")).unwrap();
    for text in [ledger, cohort, manifest] {
        assert!(!text.contains(&FAKE_SEED.to_string()));
    }
}

#[test]
fn a_lost_cell_needs_confirmation_and_counts_one() {
    let workspace = Workspace::new("study-lost");
    let study = sealed(&workspace, ["good", "other"]);
    let mut runner = Scripted {
        break_solve: Some("good".to_owned()),
        solved: 0,
    };
    let error = run(&study, &mut runner, usize::MAX).unwrap_err();
    assert!(error.contains("runtime"), "{error}");
    let error = run(&study, &mut runner, usize::MAX).unwrap_err();
    assert!(error.contains("unknown end"), "{error}");
    let settings = Collection {
        approved: study.digest(),
        max_cells: usize::MAX,
        confirmed_stopped: true,
    };
    assert_eq!(
        collect(&study, settings, &mut runner).unwrap().finished,
        CELLS
    );
    let output = workspace.0.join("report");
    report::write(&study, &output).unwrap();
    let lost: Vec<_> = rows(output.join("cells.csv"))
        .into_iter()
        .filter(|row| row[10] == "true")
        .collect();
    assert_eq!(lost.len(), 1);
    assert_eq!(lost[0][6], "1");
}

#[test]
fn an_arm_that_does_not_compile_loses_every_cell() {
    let workspace = Workspace::new("study-broken");
    let study = sealed(&workspace, ["broken", "good"]);
    run(&study, &mut Scripted::default(), usize::MAX).unwrap();
    let output = workspace.0.join("report");
    report::write(&study, &output).unwrap();
    let first: Vec<_> = rows(output.join("cells.csv"))
        .into_iter()
        .filter(|row| row[5] == "first")
        .collect();
    assert_eq!(first.len(), CELLS / 4);
    assert!(first.iter().all(|row| row[6] == "1"));
}

#[test]
fn an_exhausted_budget_stops_before_work() {
    let workspace = Workspace::new("study-budget");
    let arms = Arms {
        proposals: ["good", "other"],
        model: "gpt-6-luna",
    };
    let configuration = campaigns(&workspace, &arms, &[]);
    let small = Design {
        budget_seconds: 1,
        ..design()
    };
    let study = Study::freeze(&workspace.0.join("study"), &configuration, small).unwrap();
    cohort::generate(&study, FAKE_SEED).unwrap();
    let mut runner = Scripted::default();
    assert_eq!(run(&study, &mut runner, usize::MAX).unwrap(), 0);
    assert_eq!(runner.solved, 0);
}

#[test]
fn freeze_refuses_another_model_and_cohorts_refuse_exposed_instances() {
    let workspace = Workspace::new("study-model");
    let arms = Arms {
        proposals: ["good", "other"],
        model: "another",
    };
    let configuration = campaigns(&workspace, &arms, &[]);
    let error = Study::freeze(&workspace.0.join("study"), &configuration, design()).unwrap_err();
    assert!(error.contains("gpt-6-luna"), "{error}");
    let workspace = Workspace::new("study-exposed");
    let study = sealed(&workspace, ["good", "other"]);
    let cohort = study.path("cohort").join("tsp-8-01.tsp");
    fs::copy(cohort, workspace.0.join("seen.tsp")).unwrap();
    let path = workspace.0.join("study-config.json");
    let mut configuration: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    configuration["exposed"] = json!(["seen.tsp"]);
    fs::write(&path, configuration.to_string()).unwrap();
    let second = Study::freeze(&workspace.0.join("second"), &path, design()).unwrap();
    let error = cohort::generate(&second, FAKE_SEED).unwrap_err();
    assert!(error.contains("exposed"), "{error}");
}

#[test]
fn the_registered_statistics_are_exact() {
    assert_eq!(sign_test(3, 0), 0.125);
    assert_eq!(sign_test(0, 0), 1.0);
    assert!((sign_test(30, 10) - 0.001_111).abs() < 1e-5);
    let adjusted = holm(&[0.01, 0.04, 0.03, 0.005]);
    for (value, expected) in adjusted.iter().zip([0.03, 0.06, 0.06, 0.02]) {
        assert!((value - expected).abs() < 1e-12, "{adjusted:?}");
    }
    assert_eq!(study_loss(Family::Tsp, 100, 90.0).unwrap(), 0.0);
    assert_eq!(study_loss(Family::Tsp, 100, 200.0).unwrap(), 0.25);
    assert_eq!(study_loss(Family::Knapsack, 100, 0.0).unwrap(), 0.25);
    assert!(study_loss(Family::Knapsack, 100, 101.0).is_err());
    let registered = Design::registered();
    assert_eq!(registered.solver_seeds.len(), 10);
    assert_eq!(registered.knapsack_sizes, [200, 500]);
    assert_eq!(registered.tsp_sizes, [100, 200]);
    assert_eq!(registered.instances_per_size, 20);
}

/// Exit code of one command line.
fn command(arguments: &[&str]) -> u8 {
    let arguments: Vec<OsString> = arguments.iter().map(OsString::from).collect();
    cli::run(&arguments, &mut Scripted::default()).map_or_else(|failure| failure.code, |_| 0)
}

#[test]
fn the_documented_study_commands_parse() {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../docs/confirmation-study.md");
    let text = fs::read_to_string(path).unwrap();
    let lines: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("rko-evolve "))
        .collect();
    for name in [
        "random-edit",
        "study-freeze",
        "study-cohort",
        "study-run",
        "study-status",
        "study-report",
    ] {
        assert!(lines.iter().any(|line| line.starts_with(name)), "{name}");
    }
    for line in lines
        .iter()
        .filter(|line| line.starts_with("study-") || line.starts_with("random-edit"))
    {
        let words: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(command(&words), 1, "{line}");
    }
    assert_eq!(command(&["study-freeze", "x", "--config", "y"]), 2);
    assert_eq!(command(&["study-run", "x"]), 2);
}
