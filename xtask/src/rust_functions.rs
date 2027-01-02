//! Function complexity, length and arguments as Clippy measures them.
//!
//! Objective: hold every workspace function to the Clippy function limits, with recorded debt.
//!
//! Approach: run Clippy in JSON mode with `tools/rust-clippy/clippy.toml`, whose thresholds equal
//! the limits here, and read the measured value from each diagnostic.
//!
//! Flow: run Clippy, keep the tracked lints outside test files, name the function at the reported
//! line, keep its largest value, apply the [`Ratchet`].
//!
//! Criteria: functions with the same name in one file share a key. Test files are not measured.
//!
//! Inputs/outputs: the workspace in; a report and, when tightening, a smaller baseline out.

use crate::cargo::{events, items, text};
use crate::ratchet::{Measurements, Ratchet};
use crate::repository::Repository;
use crate::{Report, Result};
use serde_json::Value;
use std::process::Command;

/// File that records the accepted debt.
pub const BASELINE: &str = ".quality/rust-function-baseline.json";
const LIMITS: [(&str, u64); 3] = [
    ("cognitive_complexity", 10),
    ("too_many_arguments", 6),
    ("too_many_lines", 100),
];
const SEARCH_DEPTH: usize = 6;

/// Check the workspace, or lower its recorded debt.
pub fn run(repository: &Repository, tighten: bool) -> Result<Report> {
    let ratchet = Ratchet::load(repository.root.join(BASELINE), &LIMITS)?;
    let events = clippy(repository)?;
    let measured = measure(&events, |path| repository.read(path))?;
    if tighten {
        ratchet.tighten(&measured)?;
        return Ok(Report::pass("Rust function baseline tightened"));
    }
    let found = ratchet.violations(&measured);
    if !found.is_empty() {
        return Ok(Report::fail("Rust function gate failed", &found));
    }
    let note = ratchet.improvement(&measured);
    Ok(Report::pass(format!("Rust function gate: OK{note}")))
}

fn clippy(repository: &Repository) -> Result<Vec<Value>> {
    let mut command = Command::new("cargo");
    command
        .args(["clippy", "--workspace", "--all-targets", "--locked"])
        .args(["--message-format=json", "--"])
        .current_dir(&repository.root)
        .env("CLIPPY_CONF_DIR", repository.root.join("tools/rust-clippy"));
    for (lint, _) in LIMITS {
        command.args(["-W", &format!("clippy::{lint}")]);
    }
    let output = command.output()?;
    if !output.status.success() {
        let error = String::from_utf8_lossy(&output.stderr);
        return Err(format!("cargo clippy failed: {}", error.trim()).into());
    }
    events(&String::from_utf8(output.stdout)?)
}

/// Turn Cargo events into measurements, reading sources through `read`.
pub fn measure(events: &[Value], read: impl Fn(&str) -> Result<String>) -> Result<Measurements> {
    let mut measured = Measurements::new();
    for message in events.iter().map(|event| &event["message"]) {
        let lint = text(&message["code"], "code").strip_prefix("clippy::");
        let limit = LIMITS.iter().find(|(name, _)| Some(*name) == lint);
        let span = items(message, "spans").find(|span| span["is_primary"] == true);
        let (Some((metric, _)), Some(span)) = (limit, span) else {
            continue;
        };
        let path = text(span, "file_name").replace('\\', "/");
        let value = measured_value(text(message, "message"));
        if is_test(&path) {
            continue;
        }
        let line = span["line_start"].as_u64().unwrap_or(0) as usize;
        if let (Some(name), Some(value)) = (function_name(&read(&path)?, line), value) {
            let entry = measured.entry(format!("{path}::{name}")).or_default();
            let recorded = entry.entry(metric.to_string()).or_default();
            *recorded = value.max(*recorded);
        }
    }
    Ok(measured)
}

fn measured_value(message: &str) -> Option<u64> {
    let (_, tail) = message.rsplit_once('(')?;
    tail.split_once('/')?.0.parse().ok()
}

fn is_test(path: &str) -> bool {
    let (directories, name) = path.rsplit_once('/').unwrap_or(("", path));
    let stem = name.strip_suffix(".rs").unwrap_or(name);
    let is_marker = |part: &str| matches!(part, "test" | "tests");
    directories.split('/').any(is_marker) || stem.split('_').any(is_marker)
}

/// Name the function declared at or just above a one-based line.
pub fn function_name(source: &str, line: usize) -> Option<String> {
    let lines: Vec<&str> = source.lines().take(line).collect();
    let recent = lines.iter().rev().take(SEARCH_DEPTH);
    recent.copied().find_map(declared_name)
}

fn declared_name(line: &str) -> Option<String> {
    let mut words = line
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|word| !word.is_empty());
    words.find(|word| *word == "fn")?;
    words.next().map(str::to_string)
}
