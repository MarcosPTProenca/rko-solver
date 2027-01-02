//! Cargo invocations whose output is expressed as repository paths.
//!
//! Objective: give the gates the locked dependency graph and the files each artifact compiled.
//!
//! Approach: call `cargo metadata --locked` and `cargo check --message-format=json`, then read the
//! dep-info that `rustc` writes next to every artifact.
//!
//! Flow: run Cargo from the repository root, parse its JSON output, normalize every path.
//!
//! Criteria: build artifacts stay under `target/architecture`.
//!
//! Inputs/outputs: manifest paths in; metadata, events and repository-relative files out.

use crate::Result;
use crate::repository::Repository;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

/// Cargo runner of one repository.
pub struct Cargo<'a> {
    repository: &'a Repository,
    /// Directory of build artifacts and generated crates.
    pub output: PathBuf,
}

/// Events of a `cargo check` and the standard error of a failed one.
pub struct Checked {
    /// JSON events in emission order.
    pub events: Vec<Value>,
    /// Standard error when the check failed.
    pub failure: Option<String>,
}

impl<'a> Cargo<'a> {
    /// Bind Cargo to a repository.
    pub fn new(repository: &'a Repository) -> Self {
        Self {
            repository,
            output: repository.root.join("target").join("architecture"),
        }
    }

    /// Express a path, relative to `base` unless absolute, as a repository path.
    pub fn relative(&self, path: &Path, base: &Path) -> String {
        let target = normalized(&base.join(path));
        let root = &self.repository.root;
        let shared = target
            .components()
            .zip(root.components())
            .take_while(|(left, right)| left == right)
            .count();
        let up = root.components().skip(shared).map(|_| "..".to_string());
        let down = target
            .components()
            .skip(shared)
            .map(|part| part.as_os_str().to_string_lossy().into_owned());
        let parts: Vec<String> = up.chain(down).collect();
        if parts.is_empty() {
            ".".to_string()
        } else {
            parts.join("/")
        }
    }

    /// Express an absolute or root-relative path as a repository path.
    pub fn from_root(&self, path: &str) -> String {
        self.relative(Path::new(path), &self.repository.root)
    }

    /// Load the locked dependency graph of the workspace that owns a manifest.
    pub fn metadata(&self, manifest: &str, extra: &[&str]) -> Result<Value> {
        let mut arguments = vec!["metadata", "--locked", "--format-version", "1"];
        arguments.extend(["--manifest-path", manifest]);
        arguments.extend(extra);
        let output = self.repository.output("cargo", &arguments)?;
        if !output.status.success() {
            let error = String::from_utf8_lossy(&output.stderr);
            return Err(format!("cargo metadata failed for {manifest}: {}", error.trim()).into());
        }
        Ok(serde_json::from_slice(&output.stdout)?)
    }

    /// Type-check a workspace with its artifacts in a subdirectory of the output directory.
    pub fn check(&self, manifest: &str, target: &str, flags: &[&str]) -> Result<Checked> {
        let directory = self.output.join(target);
        let directory = directory.to_string_lossy();
        let mut arguments = vec!["check", "--manifest-path", manifest, "--target-dir"];
        arguments.extend([&*directory, "--message-format=json"]);
        arguments.extend(flags);
        let output = self.repository.output("cargo", &arguments)?;
        let failure = (!output.status.success())
            .then(|| String::from_utf8_lossy(&output.stderr).trim().to_string());
        Ok(Checked {
            events: events(&String::from_utf8(output.stdout)?)?,
            failure,
        })
    }

    /// List the repository files that `rustc` read to build one artifact.
    pub fn compiled(&self, event: &Value, base: &Path) -> Result<BTreeSet<String>> {
        let mut files = BTreeSet::new();
        for info in dep_infos(event)? {
            let text = std::fs::read_to_string(&info)
                .map_err(|error| format!("{}: {error}", info.display()))?;
            files.extend(
                phony_rules(&text)
                    .iter()
                    .map(|rule| self.relative(Path::new(rule), base))
                    .filter(|name| !name.starts_with("target/")),
            );
        }
        Ok(files)
    }
}

/// Parse the JSON lines that Cargo prints.
pub fn events(output: &str) -> Result<Vec<Value>> {
    let lines = output.lines().filter(|line| line.starts_with('{'));
    Ok(lines
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?)
}

/// Borrow a text field, or an empty string when it is absent.
pub fn text<'v>(value: &'v Value, field: &str) -> &'v str {
    value[field].as_str().unwrap_or_default()
}

/// Iterate over an array field, or nothing when it is absent.
pub fn items<'v>(value: &'v Value, field: &str) -> std::slice::Iter<'v, Value> {
    value[field]
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
}

fn normalized(path: &Path) -> PathBuf {
    let mut kept = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => {
                kept.pop();
            }
            Component::CurDir => {}
            part => kept.push(part),
        }
    }
    kept
}

fn dep_infos(event: &Value) -> Result<Vec<PathBuf>> {
    let artifact = Path::new(event["filenames"][0].as_str().unwrap_or_default());
    let directory = artifact.parent().unwrap_or(Path::new("."));
    if items(&event["target"], "kind").any(|kind| kind == "custom-build") {
        let mut found = Vec::new();
        for entry in std::fs::read_dir(directory)? {
            let path = entry?.path();
            if path.extension().is_some_and(|extension| extension == "d") {
                found.push(path);
            }
        }
        return Ok(found);
    }
    let stem = artifact.file_stem().unwrap_or_default().to_string_lossy();
    let name = stem.strip_prefix("lib").unwrap_or(&stem);
    Ok(vec![directory.join(format!("{name}.d"))])
}

fn phony_rules(dep_info: &str) -> Vec<String> {
    dep_info
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.strip_suffix(':'))
        .map(|path| path.replace("\\ ", " "))
        .collect()
}
