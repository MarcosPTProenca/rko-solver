//! Scientific-claim declaration of a pull request.
//!
//! Objective: stop a pull request from claiming performance, quality or promotion without naming
//! the committed protocol, experiment, table, plot and report that support it.
//!
//! Approach: require exactly one `Scientific claim: none|yes` line outside fenced code blocks. A
//! `yes` claim names one artifact of each kind.
//!
//! Flow: read the body, drop fenced blocks, parse the declaration, check each artifact path.
//!
//! Criteria: this is a presence check. It cannot find an undeclared claim or judge the evidence.
//! Artifact paths are relative, have no parent reference and resolve inside the repository.
//!
//! Inputs/outputs: the description text and the repository root in; a report out.

use crate::{Report, Result};
use std::collections::BTreeMap;
use std::path::Path;

const DECLARATION: &str = "Scientific claim: ";
const ARTIFACTS: [(&str, &[&str]); 5] = [
    ("Experiment", &["py"]),
    ("Plot", &["png", "svg", "pdf"]),
    ("Protocol", &["md"]),
    ("Report", &["tex"]),
    ("Table", &["csv", "md"]),
];

/// Artifact paths by kind; empty when nothing is claimed.
pub type Artifacts = BTreeMap<String, String>;

/// Check the description of a pull request.
pub fn check(root: &Path, body: &str) -> Result<Report> {
    let artifacts = match parse(body) {
        Ok(artifacts) => artifacts,
        Err(error) => return Ok(Report::fail("Scientific claim gate failed", &[error])),
    };
    let found = violations(root, &artifacts)?;
    if !found.is_empty() {
        return Ok(Report::fail("Scientific claim gate failed", &found));
    }
    let claim = if artifacts.is_empty() { "none" } else { "yes" };
    Ok(Report::pass(format!("Scientific claim gate: OK ({claim})")))
}

/// Parse the single declaration of a description.
pub fn parse(body: &str) -> std::result::Result<Artifacts, String> {
    let lines = visible_lines(body);
    let claims: Vec<&str> = lines
        .iter()
        .filter_map(|line| line.strip_prefix(DECLARATION))
        .filter(|claim| matches!(*claim, "none" | "yes"))
        .collect();
    match claims[..] {
        [] => Err("missing 'Scientific claim: none|yes' declaration outside code blocks".into()),
        ["none"] => Ok(Artifacts::new()),
        [_] => complete(collect(&lines)?),
        _ => Err("the scientific-claim declaration appears more than once".into()),
    }
}

fn visible_lines(body: &str) -> Vec<&str> {
    let mut fenced = false;
    let mut lines = Vec::new();
    for line in body.lines().map(str::trim) {
        if line.starts_with("```") || line.starts_with("~~~") {
            fenced = !fenced;
        } else if !fenced {
            lines.push(line);
        }
    }
    lines
}

fn collect(lines: &[&str]) -> std::result::Result<Artifacts, String> {
    let mut artifacts = Artifacts::new();
    for line in lines {
        let kind = line.split(':').next().unwrap_or_default();
        if suffixes(kind).is_empty() {
            continue;
        }
        let path = line[kind.len()..].strip_prefix(": ");
        let path = path.filter(|path| !path.is_empty() && !path.contains(char::is_whitespace));
        let problem = format!("malformed or repeated '{kind}' artifact line: {line}");
        let path = path.ok_or(&problem)?.to_string();
        if artifacts.insert(kind.to_string(), path).is_some() {
            return Err(problem);
        }
    }
    Ok(artifacts)
}

fn complete(artifacts: Artifacts) -> std::result::Result<Artifacts, String> {
    let missing: Vec<&str> = ARTIFACTS
        .iter()
        .map(|(kind, _)| *kind)
        .filter(|kind| !artifacts.contains_key(*kind))
        .collect();
    if missing.is_empty() {
        return Ok(artifacts);
    }
    Err(format!(
        "'Scientific claim: yes' requires artifacts: {}",
        missing.join(", ")
    ))
}

fn suffixes(kind: &str) -> &'static [&'static str] {
    ARTIFACTS
        .iter()
        .find(|(name, _)| *name == kind)
        .map_or(&[], |(_, suffixes)| suffixes)
}

/// List the declared artifacts that are not repository files of the expected type.
pub fn violations(root: &Path, artifacts: &Artifacts) -> Result<Vec<String>> {
    let base = std::fs::canonicalize(root)?;
    Ok(artifacts
        .iter()
        .filter_map(|(kind, path)| Some(format!("{kind}: {}: {path}", problem(&base, kind, path)?)))
        .collect())
}

fn problem(base: &Path, kind: &str, declared: &str) -> Option<String> {
    let outside = |part: &str| matches!(part, "" | "..");
    if declared.contains([':', '\\']) || declared.split('/').any(outside) {
        return Some("path must be relative and stay in the repository".into());
    }
    let target = std::fs::canonicalize(base.join(declared)).ok();
    let Some(target) = target.filter(|target| target.is_file()) else {
        return Some("file does not exist".into());
    };
    if !target.starts_with(base) {
        return Some("path escapes the repository".into());
    }
    let suffix = target.extension().unwrap_or_default().to_string_lossy();
    let expected = suffixes(kind);
    let wrong = !expected.contains(&&*suffix);
    wrong.then(|| format!("expected one of .{}", expected.join(", .")))
}
