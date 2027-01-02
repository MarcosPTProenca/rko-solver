//! Package and module boundaries of the Rust sources.
//!
//! Objective: fail when a package gains a dependency, compiles a file of another package or breaks
//! a module boundary that `architecture.toml` does not authorize.
//!
//! Approach: take packages and dependencies from `cargo metadata --locked` and compiled files from
//! the dep-info of `cargo check`, which covers `#[path]`, `include!` and `include_str!`. Prove a
//! module boundary by compiling a generated crate that holds only the allowed modules.
//!
//! Flow: read the contract, visit every Cargo workspace once, compare packages, dependencies and
//! layer direction, compare the compiled files of product packages, compile the boundary crates.
//!
//! Criteria: contract entries that nothing uses are violations. Isolated layers are read through
//! metadata and never compiled, and no exception lets a product package reach them.
//!
//! Inputs/outputs: the repository in; sorted violations naming rule, source, target and file out.

mod boundary;
pub mod contract;

use crate::cargo::{Cargo, items, text};
use crate::repository::Repository;
use crate::{Report, Result};
use contract::{CONTRACT, Contract};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";

/// One broken rule.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Violation {
    /// Name of the rule.
    pub rule: String,
    /// Package or contract entry that breaks it.
    pub source: String,
    /// Dependency, file or module reached without authorization.
    pub target: String,
    /// Repository file that has to change.
    pub file: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "rule={} source={} target={} file={}",
            self.rule, self.source, self.target, self.file
        )
    }
}

/// Compiled repository files by package directory.
type Compiled = BTreeMap<String, BTreeSet<String>>;

/// Comparison of the real Cargo graph and compiled files with the contract.
pub struct ArchitectureGate<'a> {
    repository: &'a Repository,
    cargo: Cargo<'a>,
    contract: Contract,
    violations: BTreeSet<Violation>,
    packages: BTreeSet<String>,
    boundary_crates: usize,
    compiled_files: usize,
}

/// Check a repository against its contract.
pub fn check(repository: &Repository) -> Result<Report> {
    let started = std::time::Instant::now();
    let mut gate = ArchitectureGate::new(repository)?;
    let found: Vec<String> = gate.run()?.iter().map(Violation::to_string).collect();
    let mut report = if found.is_empty() {
        Report::pass("Architecture gate: OK")
    } else {
        Report::fail("Architecture gate failed", &found)
    };
    report.text += &format!(
        "\nChecked: {} packages, {} boundary crates, {} compiled files\nDuration: {:.1} s",
        gate.packages.len(),
        gate.boundary_crates,
        gate.compiled_files,
        started.elapsed().as_secs_f64()
    );
    Ok(report)
}

impl<'a> ArchitectureGate<'a> {
    /// Read the contract of a repository.
    pub fn new(repository: &'a Repository) -> Result<Self> {
        Ok(Self {
            repository,
            cargo: Cargo::new(repository),
            contract: Contract::parse(&repository.read(CONTRACT)?)?,
            violations: BTreeSet::new(),
            packages: BTreeSet::new(),
            boundary_crates: 0,
            compiled_files: 0,
        })
    }

    /// Check the whole repository and return the sorted violations.
    pub fn run(&mut self) -> Result<Vec<Violation>> {
        let mut covered = BTreeSet::new();
        for manifest in self.manifests()? {
            if covered.contains(&manifest) {
                continue;
            }
            let graph = self.cargo.metadata(&manifest, &[])?;
            covered.insert(manifest);
            let members = members(&graph);
            covered.extend(
                members
                    .iter()
                    .map(|package| self.cargo.from_root(text(package, "manifest_path"))),
            );
            self.check_workspace(&graph, &members)?;
        }
        let mut unused: BTreeSet<String> = self.contract.packages.keys().cloned().collect();
        unused.retain(|path| !self.packages.contains(path));
        for path in unused {
            self.report("stale-allowance", &path, "package", CONTRACT);
        }
        Ok(self.violations.iter().cloned().collect())
    }

    fn report(&mut self, rule: &str, source: &str, target: &str, file: &str) {
        self.violations.insert(Violation {
            rule: rule.to_string(),
            source: source.to_string(),
            target: target.to_string(),
            file: file.to_string(),
        });
    }

    fn manifests(&self) -> Result<Vec<String>> {
        let mut found = self.repository.files()?;
        found.retain(|name| name.rsplit('/').next() == Some("Cargo.toml"));
        found.sort_by_key(|name| (name.matches('/').count(), name.clone()));
        Ok(found)
    }

    fn directory(&self, package: &Value) -> String {
        let manifest = Path::new(text(package, "manifest_path"));
        let directory = manifest.parent().unwrap_or(manifest);
        self.cargo.relative(directory, &self.repository.root)
    }

    fn check_workspace(&mut self, graph: &Value, members: &[&Value]) -> Result<()> {
        self.report_undeclared(graph);
        let declared = self.check_members(members);
        let isolated = |(path, _): &(String, &Value)| self.contract.isolated(&format!("{path}/"));
        if declared.iter().all(isolated) {
            return Ok(());
        }
        let Some(files) = self.sources(graph, members)? else {
            return Ok(());
        };
        self.compiled_files += files.values().flatten().collect::<BTreeSet<_>>().len();
        for (path, compiled) in &files {
            self.check_sources(path, compiled);
        }
        let none = BTreeSet::new();
        for (path, package) in declared {
            self.check_boundaries(&path, package, files.get(&path).unwrap_or(&none))?;
        }
        Ok(())
    }

    fn check_members<'v>(&mut self, members: &[&'v Value]) -> Vec<(String, &'v Value)> {
        let mut declared: Vec<(String, &Value)> = members
            .iter()
            .map(|package| (self.directory(package), *package))
            .collect();
        declared.retain(|(path, _)| self.contract.packages.contains_key(path));
        for (path, package) in &declared {
            self.check_root(path);
            self.check_dependencies(path, package);
            self.packages.insert(path.clone());
        }
        declared
    }

    fn report_undeclared(&mut self, graph: &Value) {
        for package in items(graph, "packages").filter(|package| package["source"].is_null()) {
            let path = self.directory(package);
            if !self.contract.packages.contains_key(&path) {
                let file = format!("{path}/Cargo.toml");
                self.report("undeclared-package", &path, text(package, "name"), &file);
            }
        }
    }

    fn check_root(&mut self, path: &str) {
        let layer = self.contract.packages[path].layer.clone();
        if !format!("{path}/").starts_with(&self.contract.layers[&layer].root) {
            self.report("layer-root", path, &layer, CONTRACT);
        }
    }

    fn check_dependencies(&mut self, path: &str, package: &Value) {
        let file = format!("{path}/Cargo.toml");
        let allowed = self.contract.packages[path].dependencies.clone();
        let actual: BTreeSet<String> = items(package, "dependencies")
            .map(|declared| self.dependency(declared))
            .collect();
        for extra in actual.difference(&allowed) {
            self.report("unauthorized-dependency", path, extra, &file);
        }
        for stale in allowed.difference(&actual) {
            self.report("stale-allowance", path, stale, CONTRACT);
        }
        for declared in items(package, "dependencies") {
            if let Some(target) = declared["path"].as_str() {
                self.check_direction(path, &self.cargo.from_root(target), &file);
            }
        }
    }

    fn dependency(&self, declared: &Value) -> String {
        let kind = declared["kind"].as_str().unwrap_or("normal");
        let source = match declared["path"].as_str() {
            Some(path) => format!("path:{}", self.cargo.from_root(path)),
            None if text(declared, "source") == CRATES_IO => "crates.io".to_string(),
            None => text(declared, "source").to_string(),
        };
        format!("{kind} {} {source}", text(declared, "name"))
    }

    fn check_direction(&mut self, path: &str, target: &str, file: &str) {
        let layer = &self.contract.layers[&self.contract.packages[path].layer];
        let reached = self.contract.packages.get(target);
        let authorized = reached.is_some_and(|found| layer.may_depend_on.contains(&found.layer));
        if self.contract.isolated(target) && !self.contract.isolated(&format!("{path}/")) {
            self.report("research-isolation", path, target, file);
        } else if !authorized {
            self.report("layer-direction", path, target, file);
        }
    }

    fn sources(&mut self, graph: &Value, members: &[&Value]) -> Result<Option<Compiled>> {
        let base = Path::new(text(graph, "workspace_root"));
        let manifest = self.cargo.relative(Path::new("Cargo.toml"), base);
        let flags = ["--workspace", "--all-targets", "--locked"];
        let checked = self.cargo.check(&manifest, "workspaces", &flags)?;
        if let Some(failure) = checked.failure {
            eprintln!("{failure}");
            self.report("build", &manifest, "cargo check", &manifest);
            return Ok(None);
        }
        let mut files = Compiled::new();
        for event in checked.events.iter().filter(|event| is_artifact(event)) {
            let owner = members
                .iter()
                .find(|package| package["id"] == event["package_id"]);
            if let Some(package) = owner {
                let compiled = self.cargo.compiled(event, base)?;
                let entry = files.entry(self.directory(package)).or_default();
                entry.extend(compiled);
            }
        }
        Ok(Some(files))
    }

    fn check_sources(&mut self, path: &str, compiled: &BTreeSet<String>) {
        let exceptions = self.contract.exceptions.get(path);
        let mut stale = exceptions.cloned().unwrap_or_default();
        let own = format!("{path}/");
        for name in compiled.iter().filter(|name| !name.starts_with(&own)) {
            let allowed = stale.remove(name);
            if self.contract.isolated(name) {
                self.report("research-isolation", path, name, name);
            } else if !allowed {
                self.report("unauthorized-source", path, name, name);
            }
        }
        for name in stale {
            self.report("stale-exception", path, &name, CONTRACT);
        }
    }
}

fn members(graph: &Value) -> Vec<&Value> {
    let ids: BTreeSet<&str> = items(graph, "workspace_members")
        .filter_map(Value::as_str)
        .collect();
    items(graph, "packages")
        .filter(|package| ids.contains(text(package, "id")))
        .collect()
}

fn is_artifact(event: &Value) -> bool {
    event["reason"] == "compiler-artifact"
}
