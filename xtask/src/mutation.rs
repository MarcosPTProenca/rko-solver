//! Mutation scores with a floor per source file.
//!
//! Objective: fail when the tests stop detecting changes to a core module.
//!
//! Approach: a mutant is a small deliberate change to the code, and the tests kill it by failing.
//! The score of a file is killed over killed plus survived mutants in the `outcomes.json` of
//! `cargo-mutants`.
//!
//! Flow: count outcomes by file, print the table, compare each score with its recorded floor, or
//! raise the floors when asked to tighten.
//!
//! Criteria: a timeout counts as killed. Mutants that do not compile count neither way. A recorded
//! file without results fails, so a shrinking run cannot pass, and so does a missing baseline. Tightening puts a floor five points
//! below the score and never lowers one.
//!
//! Inputs/outputs: outcomes and floors in; a Markdown table with the verdict out.

use crate::cargo::{items, text};
use crate::ratchet::{read_json, read_section, write_json};
use crate::{Report, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// File that records the floors.
pub const BASELINE: &str = ".quality/mutation-baseline.json";
const MARGIN: u64 = 5;

/// Killed and survived mutants of one file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Mutants that the tests detected.
    pub killed: u64,
    /// Mutants that no test detected.
    pub survived: u64,
}

impl Counts {
    /// Percentage of viable mutants that the tests killed.
    pub fn score(&self) -> f64 {
        match self.killed + self.survived {
            0 => 100.0,
            viable => 100.0 * self.killed as f64 / viable as f64,
        }
    }
}

/// Counts by source file.
pub type Scores = BTreeMap<String, Counts>;
/// Recorded minimum score by source file.
pub type Floors = BTreeMap<String, u64>;

/// Report the scores of an outcomes file against the floors, or raise the floors.
pub fn check(outcomes: &Path, baseline: &Path, tighten: bool) -> Result<Report> {
    let scores = count(&read_existing(outcomes)?);
    let floors: Floors = read_section(baseline, "rust")?;
    let table = table(&scores);
    if tighten {
        write_json(baseline, &json!({"rust": raised(&scores, floors)}))?;
        return Ok(Report::pass(table));
    }
    let found = failures(&scores, &floors);
    if found.is_empty() {
        return Ok(Report::pass(table));
    }
    Ok(Report::fail(
        &format!("{table}\nMutation floors missed"),
        &found,
    ))
}

fn read_existing(path: &Path) -> Result<Value> {
    match read_json(path)? {
        Value::Null => Err(format!("{}: no mutation outcomes", path.display()).into()),
        outcomes => Ok(outcomes),
    }
}

/// Count the outcomes of `cargo-mutants` by source file.
pub fn count(outcomes: &Value) -> Scores {
    let mut scores = Scores::new();
    for entry in items(outcomes, "outcomes") {
        let file = text(&entry["scenario"]["Mutant"], "file");
        let (killed, survived) = match text(entry, "summary") {
            "CaughtMutant" | "Timeout" => (1, 0),
            "MissedMutant" => (0, 1),
            _ => continue,
        };
        if !file.is_empty() {
            let counts = scores.entry(file.to_string()).or_default();
            counts.killed += killed;
            counts.survived += survived;
        }
    }
    scores
}

/// List files below their floor or missing from the results. Having no floors is a failure too.
pub fn failures(scores: &Scores, floors: &Floors) -> Vec<String> {
    if floors.is_empty() {
        return vec![format!("{BASELINE}: no recorded floors")];
    }
    let mut found = Vec::new();
    for (file, floor) in floors {
        match scores.get(file).map(Counts::score) {
            None => found.push(format!("{file}: missing from the results")),
            Some(score) if score < *floor as f64 => found.push(format!(
                "{file}: score {score:.1}% is below its floor of {floor}%"
            )),
            Some(_) => {}
        }
    }
    found
}

/// Raise each floor to a margin below the measured score.
pub fn raised(scores: &Scores, mut floors: Floors) -> Floors {
    for (file, counts) in scores {
        let floor = (counts.score().floor() as u64).saturating_sub(MARGIN);
        let recorded = floors.entry(file.clone()).or_default();
        *recorded = floor.max(*recorded);
    }
    floors
}

fn table(scores: &Scores) -> String {
    let mut lines = vec![
        "| File | Killed | Survived | Score |".to_string(),
        "| --- | ---: | ---: | ---: |".to_string(),
    ];
    let mut total = Counts::default();
    for (file, counts) in scores {
        total.killed += counts.killed;
        total.survived += counts.survived;
        lines.push(row(file, counts));
    }
    lines.push(row("**total**", &total));
    lines.join("\n") + "\n"
}

fn row(name: &str, counts: &Counts) -> String {
    let (killed, survived) = (counts.killed, counts.survived);
    format!(
        "| {name} | {killed} | {survived} | {:.1}% |",
        counts.score()
    )
}
