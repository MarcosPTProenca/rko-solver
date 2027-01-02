//! Aggregate counters of tolerated code debt.
//!
//! Objective: keep complexity, duplication and dead code from growing across the repository.
//!
//! Approach: count functions near the complexity limit, clones, cloned lines and dead-code
//! candidates, and compare each counter with its recorded value.
//!
//! Flow: read the sources, count, render a Markdown table, then enforce or lower the baseline.
//!
//! Criteria: a missing baseline allows no debt. Tightening never raises a counter.
//!
//! Inputs/outputs: the repository in; a Markdown report, also appended to the GitHub Actions job
//! summary, out.

use crate::dead_code::candidates;
use crate::duplication::clones;
use crate::quality::Snapshot;
use crate::ratchet::{read_section, write_json};
use crate::repository::{Repository, Source};
use crate::{Report, Result};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::Write;

/// File that records the accepted counters.
pub const BASELINE: &str = ".quality/debt-baseline.json";
const COMPLEXITY: u64 = 8;
const LISTED: usize = 10;

/// Findings of every counter.
pub struct Debt {
    complex: Vec<(u64, String)>,
    clones: Vec<String>,
    cloned_lines: u64,
    dead: Vec<String>,
}

/// Counter values by name.
pub type Counts = BTreeMap<String, u64>;

impl Debt {
    /// Measure the debt of `measured`, where `all` holds every source that may use its items.
    pub fn of(measured: &[Source], all: &[Source]) -> Self {
        let snapshot = Snapshot::of(measured);
        let mut complex: Vec<(u64, String)> = snapshot
            .functions
            .into_iter()
            .map(|(key, metrics)| (metrics["cyclomatic_complexity"], key))
            .filter(|(complexity, _)| *complexity >= COMPLEXITY)
            .collect();
        complex.sort_by_key(|(complexity, key)| (u64::MAX - complexity, key.clone()));
        let clones = clones(measured);
        Self {
            complex,
            cloned_lines: clones.iter().map(|clone| clone.lines as u64).sum(),
            clones: clones.iter().map(ToString::to_string).collect(),
            dead: candidates(measured, all),
        }
    }

    /// Counter values by baseline name.
    pub fn counts(&self) -> Counts {
        let values = [
            ("complex_functions", self.complex.len() as u64),
            ("dead_code_candidates", self.dead.len() as u64),
            ("duplicate_clones", self.clones.len() as u64),
            ("duplicated_lines", self.cloned_lines),
        ];
        values
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect()
    }

    /// Compare the counters with their recorded values.
    pub fn report(&self, baseline: &Counts) -> Report {
        let text = self.render(baseline);
        let found = exceeding(&self.counts(), baseline);
        if found.is_empty() {
            return Report::pass(format!("{text}\nDebt counter: OK"));
        }
        Report::fail(&format!("{text}\nDebt counter failed"), &found)
    }

    fn render(&self, baseline: &Counts) -> String {
        let mut text = "## Technical debt counters\n\n\
                        | Counter | Baseline | Current |\n| --- | ---: | ---: |\n"
            .to_string();
        for (name, value) in self.counts() {
            let recorded = baseline.get(&name).unwrap_or(&0);
            text += &format!("| {} | {recorded} | {value} |\n", name.replace('_', " "));
        }
        let complex: Vec<String> = self
            .complex
            .iter()
            .map(|(complexity, key)| format!("`{key}`: {complexity}"))
            .collect();
        for (title, findings) in [
            ("Most complex functions", &complex),
            ("Duplicate code", &self.clones),
            ("Dead-code candidates", &self.dead),
        ] {
            if !findings.is_empty() {
                let listed = &findings[..findings.len().min(LISTED)];
                text += &format!(
                    "\n### {title} (top {LISTED})\n\n- {}\n",
                    listed.join("\n- ")
                );
            }
        }
        text
    }
}

/// Enforce the recorded counters, or lower them.
pub fn run(repository: &Repository, tighten: bool) -> Result<Report> {
    let path = repository.root.join(BASELINE);
    let baseline: Counts = read_section(&path, "counts")?;
    let debt = Debt::of(&repository.sources()?, &repository.rust_sources()?);
    if tighten {
        let counts = lowered(debt.counts(), &baseline);
        write_json(&path, &json!({"counts": counts, "version": 1}))?;
        return Ok(Report::pass("Debt baseline tightened"));
    }
    let report = debt.report(&baseline);
    append_summary(&report.text)?;
    Ok(report)
}

/// Keep the lower of each counter and its recorded value.
pub fn lowered(mut counts: Counts, baseline: &Counts) -> Counts {
    for (name, value) in &mut counts {
        *value = (*value).min(baseline.get(name).copied().unwrap_or(0));
    }
    counts
}

/// List the counters above their recorded value.
pub fn exceeding(counts: &Counts, baseline: &Counts) -> Vec<String> {
    let mut found = Vec::new();
    for (name, value) in counts {
        let recorded = baseline.get(name).copied().unwrap_or(0);
        if *value > recorded {
            found.push(format!("{name}: {value} exceeds baseline {recorded}"));
        }
    }
    found
}

fn append_summary(text: &str) -> Result<()> {
    if let Some(path) = std::env::var_os("GITHUB_STEP_SUMMARY") {
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)?;
        file.write_all(text.as_bytes())?;
    }
    Ok(())
}
