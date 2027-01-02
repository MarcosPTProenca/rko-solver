//! Structure and comment limits with a legacy-debt ratchet.
//!
//! Objective: keep files and functions inside objective limits and explanatory comments out of
//! function bodies.
//!
//! Approach: measure every unignored Rust source outside tests, benchmarks and research with the
//! token scanner, and compare each value with its [`Ratchet`] allowance.
//!
//! Flow: read the sources, measure files, functions and comments, list what exceeds an allowance,
//! or lower the recorded baselines when asked to tighten.
//!
//! Criteria: a function key is `path::name`, with `#N` for the N-th function of that name in a
//! file. Documentation comments are not explanatory comments. A Python source in the measured tree
//! is a violation, because nothing measures it.
//!
//! Inputs/outputs: the repository in; a report and, when tightening, smaller baselines out.

use crate::lexer::{Kind, Token, tokenize};
use crate::ratchet::{Measurements, Metrics, Ratchet, read_json, read_section, write_json};
use crate::repository::{Repository, Source, in_measured_tree};
use crate::structure::{Function, functions};
use crate::{Report, Result};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Baseline of file and function debt.
pub const STRUCTURE_BASELINE: &str = ".quality/quality-baseline.json";
/// Baseline of comment debt.
pub const COMMENT_BASELINE: &str = ".quality/comment-baseline.json";
/// Maximum lines of a source file.
pub const FILE_LIMIT: u64 = 600;

const FUNCTION_LIMITS: [(&str, u64); 3] = [
    ("cyclomatic_complexity", 10),
    ("nloc", 100),
    ("parameter_count", 6),
];
const COMMENT_LIMITS: [(&str, u64); 5] = [
    ("comment_chars", 600),
    ("comment_lines", 8),
    ("comment_percent", 50),
    ("max_consecutive_comments", 5),
    ("max_inline_comment_chars", 120),
];
const PENDING_PYTHON: [&str; 1] = ["tools/docs_hooks.py"];

/// Everything the gate measures.
#[derive(Default)]
pub struct Snapshot {
    /// Lines by file.
    pub files: BTreeMap<String, u64>,
    /// Structure metrics by function key.
    pub functions: Measurements,
    /// Comment metrics by function key.
    pub comments: Measurements,
}

impl Snapshot {
    /// Measure a set of sources.
    pub fn of(sources: &[Source]) -> Self {
        let mut snapshot = Self::default();
        for source in sources {
            snapshot.add(source);
        }
        snapshot
    }

    fn add(&mut self, source: &Source) {
        let lines = source.text.lines().count() as u64;
        self.files.insert(source.path.clone(), lines);
        let tokens = tokenize(&source.text);
        let mut measured = functions(&tokens);
        measured.sort_by_key(|function| function.line);
        let mut seen: BTreeMap<String, u64> = BTreeMap::new();
        for function in measured {
            let count = seen.entry(function.name.clone()).or_default();
            *count += 1;
            let suffix = if *count > 1 {
                format!("#{count}")
            } else {
                String::new()
            };
            let key = format!("{}::{}{suffix}", source.path, function.name);
            self.comments
                .insert(key.clone(), comment_metrics(&function, &tokens));
            self.functions.insert(key, structure_metrics(&function));
        }
    }
}

fn structure_metrics(function: &Function) -> Metrics {
    named([
        ("cyclomatic_complexity", function.complexity),
        ("nloc", function.code_lines),
        ("parameter_count", function.parameters),
    ])
}

fn comment_metrics(function: &Function, tokens: &[Token<'_>]) -> Metrics {
    let inside = |token: &&Token<'_>| (function.line..=function.end_line).contains(&token.line);
    let code: BTreeSet<usize> = tokens
        .iter()
        .filter(inside)
        .filter(|token| token.kind != Kind::Comment)
        .flat_map(|token| token.line..=token.end_line)
        .collect();
    let comments: Vec<&Token<'_>> = tokens
        .iter()
        .filter(inside)
        .filter(|token| token.kind == Kind::Comment && !token.is_doc_comment())
        .collect();
    let lines: BTreeSet<usize> = comments
        .iter()
        .flat_map(|token| token.line..=token.end_line)
        .collect();
    let length = |token: &&Token<'_>| body(token.text).chars().count() as u64;
    let inline = comments.iter().filter(|token| code.contains(&token.line));
    named([
        ("comment_chars", comments.iter().map(length).sum()),
        ("comment_lines", lines.len() as u64),
        (
            "comment_percent",
            (100 * lines.len()).div_ceil(code.len().max(1)) as u64,
        ),
        ("max_consecutive_comments", longest_run(&lines)),
        (
            "max_inline_comment_chars",
            inline.map(length).max().unwrap_or(0),
        ),
    ])
}

fn body(comment: &str) -> &str {
    comment[2..].trim_end_matches("*/").trim()
}

fn longest_run(lines: &BTreeSet<usize>) -> u64 {
    let (mut longest, mut run, mut previous) = (0, 0, 0);
    for &line in lines {
        run = if line == previous + 1 { run + 1 } else { 1 };
        previous = line;
        longest = longest.max(run);
    }
    longest
}

fn named<const N: usize>(values: [(&str, u64); N]) -> Metrics {
    values
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// Quality gate of one repository.
pub struct QualityGate<'a> {
    repository: &'a Repository,
    structure: Ratchet,
    comments: Ratchet,
    files: BTreeMap<String, u64>,
}

impl<'a> QualityGate<'a> {
    /// Load the recorded debt of a repository.
    pub fn new(repository: &'a Repository) -> Result<Self> {
        let root = &repository.root;
        let path = root.join(STRUCTURE_BASELINE);
        let files = read_section(&path, "files")?;
        Ok(Self {
            repository,
            structure: Ratchet::load(path, &FUNCTION_LIMITS)?,
            comments: Ratchet::load(root.join(COMMENT_BASELINE), &COMMENT_LIMITS)?,
            files,
        })
    }

    /// List everything above its allowance.
    pub fn violations(&self, snapshot: &Snapshot) -> Result<Vec<String>> {
        let mut found = self.unmeasured_python()?;
        for (path, lines) in &snapshot.files {
            let allowed = FILE_LIMIT.max(self.files.get(path).copied().unwrap_or(0));
            if *lines > allowed {
                found.push(format!("{path}: {lines} lines exceeds {allowed}"));
            }
        }
        found.extend(self.structure.violations(&snapshot.functions));
        found.extend(self.comments.violations(&snapshot.comments));
        Ok(found)
    }

    fn unmeasured_python(&self) -> Result<Vec<String>> {
        let files = self.repository.files()?;
        Ok(files
            .iter()
            .filter(|path| path.ends_with(".py") && in_measured_tree(path))
            .filter(|path| !PENDING_PYTHON.contains(&path.as_str()))
            .map(|path| format!("{path}: developer tooling is Rust; move it to xtask"))
            .collect())
    }

    /// Check the repository.
    pub fn check(&self) -> Result<Report> {
        let snapshot = Snapshot::of(&self.repository.sources()?);
        let found = self.violations(&snapshot)?;
        if !found.is_empty() {
            return Ok(Report::fail("Quality gate failed", &found));
        }
        let note = self.structure.improvement(&snapshot.functions);
        Ok(Report::pass(format!("Quality gate: OK{note}")))
    }

    /// Lower the recorded baselines to the current measurements.
    pub fn tighten(&self) -> Result<Report> {
        let snapshot = Snapshot::of(&self.repository.sources()?);
        self.structure.tighten(&snapshot.functions)?;
        self.comments.tighten(&snapshot.comments)?;
        let path = self.repository.root.join(STRUCTURE_BASELINE);
        let mut document: Value = read_json(&path)?;
        document["files"] = json!(self.tightened_files(&snapshot));
        write_json(&path, &document)?;
        Ok(Report::pass(
            "Baselines tightened; review the diff before committing.",
        ))
    }

    fn tightened_files(&self, snapshot: &Snapshot) -> BTreeMap<String, u64> {
        let mut kept = self.files.clone();
        kept.retain(|path, lines| {
            *lines = (*lines).min(snapshot.files.get(path).copied().unwrap_or(0));
            *lines > FILE_LIMIT
        });
        kept
    }
}
