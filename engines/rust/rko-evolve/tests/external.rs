//! Deterministic tests for arbitrary external native Rust problem packages.
//!
//! Objective:
//! - Prove that `rko-evolve` supports external packages (such as `examples/native-tsp`) with
//!   both minimization and maximization objectives, with or without per-instance references,
//!   while enforcing immutable verification and strict configuration validation.
//!
//! Technical approach:
//! - A mock `Runner` simulates an external TSP package's `compile`, `solve`, and immutable
//!   `verify` containers without starting Podman or executing untrusted code.
//!
//! Flow (pseudocode):
//! 1. Run a full TSP minimization campaign with references: calibrate, advance, reject ties,
//!    reject forged/wrong-direction/partial witnesses, export and replay.
//! 2. Run an unreferenced minimization campaign and a maximization campaign.
//! 3. Check configuration validation for external package rules.
//!
//! Important criteria:
//! - No test requires Podman, network access, or an LLM.
//! - Private references never leak into proposer request documents.
//!
//! Inputs/Outputs:
//! - Input: synthetic TSP instances and mock verifier behaviors.
//! - Output: deterministic test verdicts.

mod common;

use common::IMAGE;
use common::Workspace;
use common::provenance;
use common::source;
use problem_package::telemetry;
use rko_evolve::campaign::Campaign;
use rko_evolve::export::Replay;
use rko_evolve::export::export;
use rko_evolve::export::replay;
use rko_evolve::runner::Job;
use rko_evolve::runner::RunError;
use rko_evolve::runner::Runner;
use rko_evolve::runner::Runtime;
use rko_evolve::source::sha256;
use serde_json::Value;
use serde_json::json;
use std::fs;

/// Minimal TSPLIB-like instance text.
const TSP_ONE: &str =
    "NAME: tri1\nTYPE: TSP\nDIMENSION: 3\nNODE_COORD_SECTION\n1 0 0\n2 3 0\n3 3 4\nEOF\n";
/// Second distinct instance text.
const TSP_TWO: &str =
    "NAME: tri2\nTYPE: TSP\nDIMENSION: 3\nNODE_COORD_SECTION\n1 0 0\n2 6 0\n3 6 8\nEOF\n";

/// Mock runner simulating an external package with an immutable in-image `verify` binary.
#[derive(Default)]
struct ExternalMock {
    /// Objective direction emitted by the mock package.
    direction: &'static str,
    /// Number of `verify` calls performed.
    verified: usize,
}

impl ExternalMock {
    /// Creates a mock runner for the given direction (`"minimize"` or `"maximize"`).
    fn new(direction: &'static str) -> Self {
        Self {
            direction,
            verified: 0,
        }
    }

    /// Parses the behavior tag from a mock source.
    fn tag(binary: &[u8]) -> String {
        let text = String::from_utf8(binary.to_vec()).unwrap();
        text.split('"').nth(1).unwrap_or_default().to_owned()
    }
}

impl Runner for ExternalMock {
    fn qualify(&mut self, image: &str) -> Result<Runtime, String> {
        let core = telemetry::core_identity();
        Ok(Runtime {
            image: image.to_owned(),
            revision: core["git_revision"].as_str().unwrap().to_owned(),
            engine: "mock-external".to_owned(),
        })
    }

    fn compile(&mut self, _: &str, source: &str, _: u64) -> Result<Vec<u8>, RunError> {
        Ok(source.as_bytes().to_vec())
    }

    fn solve(&mut self, _: &str, binary: &[u8], job: &Job) -> Result<Vec<u8>, RunError> {
        let tag = Self::tag(binary);
        let search =
            json!({ "evaluations": job.max_evaluations, "stop_reason": "max_evaluations" });
        let (value, direction, seed, searches, forged) = match tag.as_str() {
            "wrong_dir" => (110.0, "maximize", job.seed, json!([search, search]), false),
            "forged" => (
                100.0,
                self.direction,
                job.seed,
                json!([search, search]),
                true,
            ),
            "partial" => (
                110.0,
                self.direction,
                job.seed,
                json!([{ "evaluations": 50, "stop_reason": "time_limit" }]),
                false,
            ),
            "wrong_seed" => (110.0, self.direction, job.seed + 1, json!([search]), false),
            other => {
                let value: f64 = other.strip_prefix('v').unwrap_or("130").parse().unwrap();
                (
                    value,
                    self.direction,
                    job.seed,
                    json!([search, search]),
                    false,
                )
            }
        };
        Ok(json!({
            "schema_version": 2,
            "status": "ok",
            "feasible": true,
            "objective": { "direction": direction, "value": value },
            "tour": [1, 2, 3],
            "length": value as u64,
            "seed": seed,
            "searches": searches,
            "forged": forged,
        })
        .to_string()
        .into_bytes())
    }

    fn verify(&mut self, _: &str, _: &[u8], document: &[u8]) -> Result<Vec<u8>, RunError> {
        self.verified += 1;
        let parsed: Value = serde_json::from_slice(document)
            .map_err(|error| RunError::Candidate(format!("malformed solution: {error}")))?;
        if parsed["forged"] == true {
            return Err(RunError::Candidate(
                "verification failed: claimed length 100, recomputed 150".to_owned(),
            ));
        }
        Ok(json!({
            "schema_version": 2,
            "status": "verified",
            "feasible": true,
            "objective": parsed["objective"],
            "tour": parsed["tour"],
            "length": parsed["length"],
        })
        .to_string()
        .into_bytes())
    }
}

/// Runs one request/submit/approve cycle against an `ExternalMock`.
fn run_attempt(campaign: &mut Campaign, text: &str, mock: &mut ExternalMock) -> Value {
    let request = campaign.request().unwrap();
    let req_hash = request["request_sha256"].as_str().unwrap();
    let submitted = campaign
        .submit(req_hash, text.as_bytes(), provenance())
        .unwrap();
    if submitted["status"] == "rejected" {
        return submitted;
    }
    campaign.approve(&sha256(text.as_bytes()), mock).unwrap()
}

/// Writes two TSP fixtures and a config, returning the created campaign.
fn tsp_campaign(workspace: &Workspace, references: Option<Value>, seed_val: &str) -> Campaign {
    fs::write(workspace.0.join("one.tsp"), TSP_ONE).unwrap();
    fs::write(workspace.0.join("two.tsp"), TSP_TWO).unwrap();
    fs::write(workspace.0.join("seed.rs"), source(seed_val)).unwrap();
    let mut cfg = json!({
        "family": "tsp",
        "objective_direction": "minimize",
        "image": IMAGE,
        "seed_decoder": "seed.rs",
        "instances": ["one.tsp", "two.tsp"],
        "solver_seeds": [1, 2],
        "max_evaluations": 100,
    });
    if let Some(refs) = references {
        cfg["references"] = refs;
    }
    let path = workspace.0.join("config.json");
    fs::write(&path, cfg.to_string()).unwrap();
    Campaign::create(&workspace.directory(), &path).unwrap()
}

#[test]
fn tsp_minimize_campaign_climbs_verifies_and_replays() {
    let workspace = Workspace::new("ext-tsp-ref");
    let mut campaign = tsp_campaign(&workspace, Some(json!([100.0, 100.0])), "v130");
    let mut mock = ExternalMock::new("minimize");
    let cal = campaign.calibrate(&mut mock).unwrap();
    assert_eq!(cal["incumbent"]["loss"], 0.30);
    assert_eq!(mock.verified, 4);

    let req = campaign.request().unwrap();
    assert_eq!(req["request"]["family"], "tsp");
    assert_eq!(req["request"]["objective_direction"], "minimize");
    assert!(!req.to_string().contains("\"reference\""));
    let req_hash = req["request_sha256"].as_str().unwrap().to_owned();
    let better = source("v120");
    campaign
        .submit(&req_hash, better.as_bytes(), provenance())
        .unwrap();
    let advanced = campaign
        .approve(&sha256(better.as_bytes()), &mut mock)
        .unwrap();
    assert_eq!(advanced["status"], "advanced");
    assert!((advanced["incumbent"]["loss"].as_f64().unwrap() - 0.20).abs() < 1e-12);

    for (tag, expected_reason) in [
        ("v125", "does not improve"),
        ("forged", "claimed length 100, recomputed 150"),
        ("wrong_dir", "differs from campaign direction"),
        ("partial", "partial"),
        ("wrong_seed", "another seed"),
    ] {
        let result = run_attempt(&mut campaign, &source(tag), &mut mock);
        assert_eq!(result["status"], "rejected", "{tag}: {result}");
        assert!(
            result["reason"].as_str().unwrap().contains(expected_reason),
            "{tag}: {result}"
        );
    }

    let exported_dir = workspace.0.join("export");
    let manifest = export(&campaign, &exported_dir).unwrap();
    assert_eq!(manifest["family"], "tsp");
    assert_eq!(manifest["direction"], "minimize");
    let hash = manifest["source_sha256"].as_str().unwrap();
    let settings = Replay {
        seed: 9,
        max_evaluations: Some(100),
        seconds: 1,
        compile_seconds: 1,
    };
    let replayed = replay(
        &exported_dir,
        hash,
        TSP_ONE.as_bytes(),
        &settings,
        &mut mock,
    )
    .unwrap();
    assert_eq!(replayed["status"], "verified");
    assert_eq!(replayed["objective"]["direction"], "minimize");
    assert_eq!(replayed["objective"]["value"], 120.0);
}

#[test]
fn external_unreferenced_minimize_and_maximize_work() {
    let workspace = Workspace::new("ext-tsp-raw");
    let mut campaign = tsp_campaign(&workspace, None, "v130");
    let mut mock = ExternalMock::new("minimize");
    campaign.calibrate(&mut mock).unwrap();
    assert_eq!(campaign.state().incumbent().unwrap().loss, 130.0);
    let advanced = run_attempt(&mut campaign, &source("v115"), &mut mock);
    assert_eq!(advanced["status"], "advanced");
    assert_eq!(campaign.state().incumbent().unwrap().loss, 115.0);

    let max_ws = Workspace::new("ext-max-raw");
    fs::write(max_ws.0.join("a.txt"), "instance-a\n").unwrap();
    fs::write(max_ws.0.join("seed.rs"), source("v50")).unwrap();
    let cfg = json!({
        "family": "custom_max",
        "objective_direction": "maximize",
        "image": IMAGE,
        "seed_decoder": "seed.rs",
        "instances": ["a.txt"],
        "solver_seeds": [1],
        "max_evaluations": 100,
    });
    let path = max_ws.0.join("config.json");
    fs::write(&path, cfg.to_string()).unwrap();
    let mut max_campaign = Campaign::create(&max_ws.directory(), &path).unwrap();
    let mut max_mock = ExternalMock::new("maximize");
    max_campaign.calibrate(&mut max_mock).unwrap();
    assert_eq!(max_campaign.state().incumbent().unwrap().loss, -50.0);
    assert!(max_campaign.stop_reason().is_none());
    let up = run_attempt(&mut max_campaign, &source("v75"), &mut max_mock);
    assert_eq!(up["status"], "advanced");
    assert_eq!(max_campaign.state().incumbent().unwrap().loss, -75.0);
}

#[test]
fn external_configuration_rules_are_enforced() {
    let workspace = Workspace::new("ext-rules");
    fs::write(workspace.0.join("a.tsp"), TSP_ONE).unwrap();
    fs::write(workspace.0.join("seed.rs"), source("v100")).unwrap();
    let invalid = [
        json!({
            "family": "tsp",
            "image": IMAGE,
            "seed_decoder": "seed.rs",
            "instances": ["a.tsp"],
            "solver_seeds": [1],
            "max_evaluations": 100,
        }),
        json!({
            "family": "BAD FAMILY!",
            "objective_direction": "minimize",
            "image": IMAGE,
            "seed_decoder": "seed.rs",
            "instances": ["a.tsp"],
            "solver_seeds": [1],
            "max_evaluations": 100,
        }),
        json!({
            "family": "tsp",
            "objective_direction": "minimize",
            "references": [100.0, 200.0],
            "image": IMAGE,
            "seed_decoder": "seed.rs",
            "instances": ["a.tsp"],
            "solver_seeds": [1],
            "max_evaluations": 100,
        }),
        json!({
            "family": "tsp",
            "objective_direction": "minimize",
            "references": [0.0],
            "image": IMAGE,
            "seed_decoder": "seed.rs",
            "instances": ["a.tsp"],
            "solver_seeds": [1],
            "max_evaluations": 100,
        }),
        json!({
            "family": "knapsack",
            "objective_direction": "minimize",
            "image": IMAGE,
            "seed_decoder": "seed.rs",
            "instances": ["a.tsp"],
            "solver_seeds": [1],
            "max_evaluations": 100,
        }),
        json!({
            "family": "knapsack",
            "references": [100.0],
            "image": IMAGE,
            "seed_decoder": "seed.rs",
            "instances": ["a.tsp"],
            "solver_seeds": [1],
            "max_evaluations": 100,
        }),
    ];
    for (index, cfg) in invalid.iter().enumerate() {
        let cfg_path = workspace.0.join(format!("bad-{index}.json"));
        let out_dir = workspace.0.join(format!("out-{index}"));
        fs::write(&cfg_path, cfg.to_string()).unwrap();
        assert!(
            Campaign::create(&out_dir, &cfg_path).is_err(),
            "{index}: {cfg}"
        );
        assert!(!out_dir.exists());
    }
}

#[test]
fn a_panel_that_can_never_calibrate_is_refused_before_it_is_frozen() {
    let workspace = Workspace::new("ext-capacity");
    fs::write(workspace.0.join("seed.rs"), source("v130")).unwrap();
    let names: Vec<String> = (1..=8).map(|index| format!("{index}.tsp")).collect();
    for name in &names {
        fs::write(workspace.0.join(name), format!("{TSP_ONE}{name}\n")).unwrap();
    }
    let create = |seeds: Value, directory: &str| {
        let configuration = json!({
            "family": "tsp",
            "objective_direction": "minimize",
            "image": IMAGE,
            "seed_decoder": "seed.rs",
            "instances": names,
            "solver_seeds": seeds,
            "max_evaluations": 100,
        });
        let path = workspace.0.join("config.json");
        fs::write(&path, configuration.to_string()).unwrap();
        Campaign::create(&workspace.0.join(directory), &path)
    };
    let error = create(json!([1, 2]), "large").unwrap_err();
    assert!(error.contains("16 cells reserves 2180 s"), "{error}");
    assert!(!workspace.0.join("large").exists());
    assert!(create(json!([1]), "small").is_ok());
}
