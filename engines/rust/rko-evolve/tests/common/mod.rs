//! Shared fixtures of the integration tests.
//!
//! Objective:
//! - Drive campaigns deterministically without a container, a model or a network.
//!
//! Technical approach:
//! - `Mock` implements the runner boundary. It never executes a source: a string inside the
//!   source names the document that it returns.
//!
//! Flow (pseudocode):
//! 1. Write one instance in which exactly one item fits, so a choice fixes the loss.
//! 2. Freeze a campaign on it with a seed that chooses a given item.
//! 3. Return documents, honest or not, for later sources.
//!
//! Important criteria:
//! - Only tests can construct a `Mock`; the executable always uses Podman.
//!
//! Inputs/Outputs:
//! - Input: a behavior name.
//! - Output: sources, campaigns and documents.

#![allow(dead_code)]

use problem_package::telemetry;
use rko_evolve::campaign::Campaign;
use rko_evolve::journal::Provenance;
use rko_evolve::runner::Job;
use rko_evolve::runner::RunError;
use rko_evolve::runner::Runner;
use rko_evolve::runner::Runtime;
use rko_evolve::source::sha256;
use serde_json::Value;
use serde_json::json;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

/// Image named by the test campaigns.
pub const IMAGE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

/// Instance whose optimum is 100 and in which any single item fits, but no two.
const INSTANCE: &str = r#"{"format_version":1,"capacity":1,"items":[
{"id":"p70","weight":1,"profit":70},{"id":"p75","weight":1,"profit":75},
{"id":"p80","weight":1,"profit":80},{"id":"p85","weight":1,"profit":85},
{"id":"p100","weight":1,"profit":100}]}"#;

/// Directory removed when the test ends.
pub struct Workspace(pub PathBuf);

impl Workspace {
    /// Creates an empty directory for the named test.
    pub fn new(name: &str) -> Self {
        let process = std::process::id();
        let path = std::env::temp_dir().join(format!("rko-evolve-{process}-{name}"));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    /// Freezes a campaign with two instances, two seeds and a seed decoder of loss 0.30.
    pub fn campaign(&self, limits: Value) -> Campaign {
        let second = INSTANCE.replace("\"format_version\":1,", "\"format_version\": 1,");
        fs::write(self.0.join("one.json"), INSTANCE).unwrap();
        fs::write(self.0.join("two.json"), second).unwrap();
        fs::write(self.0.join("seed.rs"), source("p70")).unwrap();
        let configuration = json!({
            "image": IMAGE,
            "seed_decoder": "seed.rs",
            "instances": ["one.json", "two.json"],
            "solver_seeds": [1, 2],
            "max_evaluations": 100,
            "limits": limits,
        });
        let path = self.0.join("config.json");
        fs::write(&path, configuration.to_string()).unwrap();
        Campaign::create(&self.directory(), &path).unwrap()
    }

    /// Directory of the campaign.
    pub fn directory(&self) -> PathBuf {
        self.0.join("campaign")
    }

    /// Opens the campaign again, as another process would.
    pub fn reopen(&self) -> Campaign {
        Campaign::open(&self.directory()).unwrap()
    }
}

impl Drop for Workspace {
    /// Removes the directory.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Source that makes `Mock` behave as named.
pub fn source(behavior: &str) -> String {
    format!("pub const BEHAVIOR: &str = \"{behavior}\";\n")
}

/// Declared origin of the test proposals.
pub fn provenance() -> Provenance {
    Provenance {
        hypothesis: "test".to_owned(),
        provider: "none".to_owned(),
        harness: "mock".to_owned(),
        model: "none".to_owned(),
        temperature: "none".to_owned(),
        usage: "0".to_owned(),
    }
}

/// Requests, submits and approves one source.
pub fn attempt(campaign: &mut Campaign, source: &str) -> Value {
    let request = campaign.request().unwrap();
    let request = request["request_sha256"].as_str().unwrap();
    let submitted = campaign
        .submit(request, source.as_bytes(), provenance())
        .unwrap();
    if submitted["status"] == "rejected" {
        return submitted;
    }
    campaign
        .approve(&sha256(source.as_bytes()), &mut Mock::default())
        .unwrap()
}

/// Solve document that claims the given items.
pub fn document(selected: &[&str], profit: u64, seed: u64) -> Value {
    let search = json!({ "evaluations": 100, "stop_reason": "max_evaluations" });
    json!({
        "schema_version": 2,
        "status": "ok",
        "feasible": true,
        "objective": { "direction": "maximize", "value": profit },
        "items": 5,
        "capacity": 1,
        "selected": selected,
        "profit": profit,
        "weight": selected.len(),
        "seed": seed,
        "searches": [search, search],
    })
}

/// Runner that returns prepared documents.
#[derive(Default)]
pub struct Mock {
    /// Number of cells solved so far.
    pub solved: usize,
    /// Pause of every qualification.
    pub delay: Duration,
}

impl Mock {
    /// Document of one cell, honest or not.
    fn answer(&self, behavior: &str, seed: u64) -> String {
        let mut honest = document(&["p100"], 100, seed);
        match behavior {
            "nan" => return honest.to_string().replace("100,", "NaN,"),
            "empty" => return String::new(),
            "array" => return "[]".to_owned(),
            "forged" => honest = document(&["p70"], 100, seed),
            "overweight" => honest = document(&["p85", "p100"], 185, seed),
            "repeated" => honest = document(&["p100", "p100"], 200, seed),
            "invented" => honest = document(&["p999"], 999, seed),
            "verbose" => honest = document(&[&"\u{1b}x".repeat(100_000)], 100, seed),
            "stale" => honest = document(&["p100"], 100, seed + 1),
            "partial" => honest["searches"][1]["stop_reason"] = json!("time_limit"),
            "short" => honest["searches"][0]["evaluations"] = json!(99),
            "missing" => honest["searches"] = json!([]),
            "no_result" => honest["status"] = json!("no_result"),
            "late" if self.solved == 4 => honest["status"] = json!("no_result"),
            _ => {}
        }
        if let Some(profit) = behavior.strip_prefix('p') {
            honest = match profit.parse() {
                Ok(profit) => document(&[behavior], profit, seed),
                Err(_) => honest,
            };
        }
        honest.to_string()
    }
}

/// Behavior named by a source.
fn behavior(binary: &[u8]) -> String {
    let text = String::from_utf8(binary.to_vec()).unwrap();
    text.split('"').nth(1).unwrap_or_default().to_owned()
}

impl Runner for Mock {
    fn qualify(&mut self, image: &str) -> Result<Runtime, String> {
        std::thread::sleep(self.delay);
        let core = telemetry::core_identity();
        Ok(Runtime {
            image: image.to_owned(),
            revision: core["git_revision"].as_str().unwrap().to_owned(),
            engine: "mock".to_owned(),
        })
    }

    fn compile(&mut self, _: &str, source: &str, _: u64) -> Result<Vec<u8>, RunError> {
        match behavior(source.as_bytes()).as_str() {
            "compile_error" => Err(RunError::Candidate("error[E0425]".to_owned())),
            "infrastructure" => Err(RunError::Infrastructure("cleanup".to_owned())),
            "crash" => panic!("the controller died"),
            _ => Ok(source.as_bytes().to_vec()),
        }
    }

    fn solve(&mut self, _: &str, binary: &[u8], job: &Job) -> Result<Vec<u8>, RunError> {
        self.solved += 1;
        let behavior = behavior(binary);
        if behavior == "timeout" {
            return Err(RunError::Candidate("time limit exceeded".to_owned()));
        }
        Ok(self.answer(&behavior, job.seed).into_bytes())
    }

    fn verify(&mut self, _: &str, _: &[u8], document: &[u8]) -> Result<Vec<u8>, RunError> {
        let parsed: Value = serde_json::from_slice(document)
            .map_err(|error| RunError::Candidate(format!("malformed solution: {error}")))?;
        if parsed["status"] != "ok" {
            return Err(RunError::Candidate(
                "solution has no witness to verify".to_owned(),
            ));
        }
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

/// Rewrites a text file of a campaign.
pub fn rewrite(path: &Path, from: &str, to: &str) {
    let text = fs::read_to_string(path).unwrap();
    let altered = text.replace(from, to);
    assert_ne!(altered, text);
    fs::write(path, altered).unwrap();
}
