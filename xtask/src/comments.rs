//! Explanatory comments added by a change.
//!
//! Objective: keep sources free of comments that restate code or narrate changes.
//!
//! Approach: read the added lines of each changed source from a base-to-HEAD diff and look for
//! comments on those lines at HEAD.
//!
//! Flow: diff `BASE...HEAD`, map added lines by file, scan each file, list the comments found.
//!
//! Criteria: `///` and `//!` documentation is required by the project and allowed. Python files
//! remain only until their port, so a small scanner finds `#` comments outside strings and allows
//! tool pragmas and the interpreter line.
//!
//! Inputs/outputs: the repository and a base revision in; `path:line: text` findings out.

use crate::lexer::{Kind, tokenize};
use crate::repository::Repository;
use crate::{Report, Result};
use std::collections::{BTreeMap, BTreeSet};

const PYTHON_PRAGMAS: [&str; 9] = [
    "noqa",
    "type: ignore",
    "pragma:",
    "nosec",
    "pylint:",
    "pyright:",
    "ruff:",
    "fmt:",
    "isort:",
];

/// Line number and text of a comment.
pub type Comment = (usize, String);

/// Check the comments added since a base revision.
pub fn check(repository: &Repository, base: Option<&str>, require_base: bool) -> Result<Report> {
    let Some(base) = base else {
        if require_base {
            return Err("comment gate: a base revision is required; set BASE_REF".into());
        }
        return Ok(Report::pass("Comment gate: skipped (no base revision)"));
    };
    let found = added_comments(repository, base)?;
    if found.is_empty() {
        return Ok(Report::pass("Comment gate: OK"));
    }
    let title = "Comment gate failed: remove added comments and let names, types and \
                 documentation carry the meaning";
    Ok(Report::fail(title, &found))
}

fn added_comments(repository: &Repository, base: &str) -> Result<Vec<String>> {
    let range = format!("{base}...HEAD");
    let quoting = ["-c", "core.quotepath=off"];
    let arguments = ["diff", "-U0", "--no-ext-diff", &range, "--", "*.py", "*.rs"];
    let diff = repository.git(&[&quoting[..], &arguments[..]].concat())?;
    let mut found = Vec::new();
    for (path, lines) in added_lines(&diff) {
        let source = repository.git(&["show", &format!("HEAD:{path}")])?;
        let comments = if path.ends_with(".py") {
            python_comments(&source, &lines)
        } else {
            rust_comments(&source, &lines)
        };
        for (line, text) in comments {
            found.push(format!("{path}:{line}: {text}"));
        }
    }
    Ok(found)
}

/// Map each file of a zero-context diff to its added lines.
pub fn added_lines(diff: &str) -> BTreeMap<String, BTreeSet<usize>> {
    let mut added: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let (mut path, mut content) = ("", 0);
    for line in diff.lines() {
        if content > 0 && line.starts_with(['+', '-']) {
            content -= 1;
        } else if let Some(name) = line.strip_prefix("+++ ") {
            path = name.strip_prefix("b/").unwrap_or(name);
        } else if let Some((removed, first, count)) = hunk(line) {
            content = removed + count;
            let lines = first..first + count;
            added.entry(path.to_string()).or_default().extend(lines);
        }
    }
    added.retain(|_, lines| !lines.is_empty());
    added
}

fn hunk(line: &str) -> Option<(usize, usize, usize)> {
    let (old, rest) = line.strip_prefix("@@ -")?.split_once(" +")?;
    let (_, removed) = line_range(old)?;
    let (first, count) = line_range(rest.split_once(" @@")?.0)?;
    Some((removed, first, count))
}

fn line_range(text: &str) -> Option<(usize, usize)> {
    let (first, count) = text.split_once(',').unwrap_or((text, "1"));
    Some((first.parse().ok()?, count.parse().ok()?))
}

/// List the comments of a Rust source that touch an added line, documentation excluded.
pub fn rust_comments(source: &str, added: &BTreeSet<usize>) -> Vec<Comment> {
    tokenize(source)
        .iter()
        .filter(|token| token.kind == Kind::Comment && !token.is_doc_comment())
        .filter(|token| added.range(token.line..=token.end_line).next().is_some())
        .map(|token| {
            (
                token.line,
                token.text.lines().next().unwrap_or("").to_string(),
            )
        })
        .collect()
}

/// List the comments of a Python source on added lines, tool pragmas excluded.
pub fn python_comments(source: &str, added: &BTreeSet<usize>) -> Vec<Comment> {
    let (mut rest, mut line, mut found) = (source, 1, Vec::new());
    while let Some(at) = rest.find(['#', '"', '\'', '\n']) {
        rest = &rest[at..];
        let token = &rest[..python_token(rest)];
        let shebang = line == 1 && token.starts_with("#!");
        if token.starts_with('#') && !shebang && added.contains(&line) && !is_pragma(token) {
            found.push((line, token.to_string()));
        }
        line += token.matches('\n').count();
        rest = &rest[token.len()..];
    }
    found
}

fn python_token(rest: &str) -> usize {
    match rest.as_bytes()[0] {
        b'#' => rest.find('\n').unwrap_or(rest.len()),
        b'\n' => 1,
        _ => python_string(rest),
    }
}

fn is_pragma(comment: &str) -> bool {
    let text = comment.trim_start_matches('#').trim().to_lowercase();
    PYTHON_PRAGMAS.iter().any(|pragma| text.starts_with(pragma))
}

fn python_string(rest: &str) -> usize {
    let quote = &rest[..1];
    let triple = quote.repeat(3);
    let (close, line_end) = if rest.starts_with(&triple) {
        (triple.as_str(), triple.as_str())
    } else {
        (quote, "\n")
    };
    let mut escaped = false;
    let end = rest.char_indices().skip(close.len()).find(|(at, c)| {
        let tail = &rest[*at..];
        let ends = tail.starts_with(close) || tail.starts_with(line_end);
        let found = ends && !escaped;
        escaped = !escaped && *c == '\\';
        found
    });
    match end {
        Some((at, '\n')) => at,
        Some((at, _)) => at + close.len(),
        None => rest.len(),
    }
}
