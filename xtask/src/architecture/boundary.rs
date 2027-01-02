//! Compiler proof of module independence.
//!
//! Objective: show that a set of modules compiles without the rest of its package.
//!
//! Approach: generate a crate whose root declares only the allowed modules by `#[path]`, with the
//! normal dependencies of the package, and check it offline.
//!
//! Flow: confirm that the modules exist, write the crate, run `cargo check`, translate compiler
//! errors and foreign dep-info files into violations.
//!
//! Criteria: a path that reaches another module fails to compile; textual inclusion compiles, so
//! the dep-info has to catch it.
//!
//! Inputs/outputs: one package and its compiled files in, violations out.

use super::contract::CONTRACT;
use super::{ArchitectureGate, is_artifact};
use crate::Result;
use crate::cargo::{items, text};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Source file by allowed module.
type Modules = BTreeMap<String, String>;

impl ArchitectureGate<'_> {
    pub(super) fn check_boundaries(
        &mut self,
        path: &str,
        package: &Value,
        compiled: &BTreeSet<String>,
    ) -> Result<()> {
        let layer = &self.contract.packages[path].layer;
        if !self.contract.layers[layer].module_boundaries {
            return Ok(());
        }
        for index in 0..self.contract.boundaries.len() {
            let rule = self.contract.boundaries[index].rule.clone();
            let (allowed, missing) = self.resolve(path, index, compiled);
            for module in &missing {
                self.report("missing-module", path, module, CONTRACT);
            }
            if missing.is_empty() {
                let name = format!("probe-{}-{rule}", path.replace('/', "-"));
                let directory = self.probe(&name, package, &allowed)?;
                self.check_probe(path, &rule, &directory, &allowed)?;
            }
        }
        Ok(())
    }

    fn resolve(
        &self,
        path: &str,
        boundary: usize,
        compiled: &BTreeSet<String>,
    ) -> (Modules, Vec<String>) {
        let declared = &self.contract.packages[path].modules;
        let (mut allowed, mut missing) = (Modules::new(), Vec::new());
        for module in &self.contract.boundaries[boundary].modules {
            let file = declared.get(module).filter(|file| compiled.contains(*file));
            match file {
                Some(file) => drop(allowed.insert(module.clone(), file.clone())),
                None => missing.push(module.clone()),
            }
        }
        (allowed, missing)
    }

    fn probe(&self, name: &str, package: &Value, modules: &Modules) -> Result<PathBuf> {
        let directory = self.cargo.output.join("probes").join(name);
        std::fs::create_dir_all(&directory)?;
        std::fs::write(directory.join("Cargo.toml"), manifest(name, package))?;
        std::fs::write(directory.join("lib.rs"), self.crate_root(modules))?;
        let lock = Path::new(text(package, "manifest_path")).with_file_name("Cargo.lock");
        if lock.is_file() {
            std::fs::copy(lock, directory.join("Cargo.lock"))?;
        }
        Ok(directory)
    }

    fn crate_root(&self, modules: &Modules) -> String {
        let mut source = "//! Generated module boundary.\n".to_string();
        for (module, file) in modules {
            let file = self.repository.root.join(file);
            let file = file.to_string_lossy().replace('\\', "/");
            source += &format!("#[path = {file:?}]\npub mod {module};\n");
        }
        source
    }

    fn check_probe(
        &mut self,
        path: &str,
        rule: &str,
        directory: &Path,
        modules: &Modules,
    ) -> Result<()> {
        self.boundary_crates += 1;
        let manifest = directory.join("Cargo.toml");
        let manifest = manifest.to_string_lossy();
        let checked = self.cargo.check(&manifest, "boundaries", &["--offline"])?;
        if let Some(failure) = checked.failure {
            self.report_errors(path, rule, &checked.events, &failure);
            return Ok(());
        }
        let mut reached = BTreeSet::new();
        for event in checked.events.iter().filter(|event| is_probe(event)) {
            reached.extend(self.cargo.compiled(event, directory)?);
        }
        reached.remove(&self.cargo.relative(Path::new("lib.rs"), directory));
        reached.retain(|name| !modules.values().any(|file| file == name));
        for name in reached {
            self.report(rule, path, &name, &name);
        }
        Ok(())
    }

    fn report_errors(&mut self, path: &str, rule: &str, events: &[Value], failure: &str) {
        let mut located = false;
        for message in events.iter().map(|event| &event["message"]) {
            let span = items(message, "spans").find(|span| span["is_primary"] == true);
            let Some(span) = span.filter(|_| message["level"] == "error") else {
                continue;
            };
            located = true;
            let problem = text(message, "message");
            let target = problem.split('`').nth(1).unwrap_or(problem);
            let file = self.cargo.from_root(text(span, "file_name"));
            self.report(
                rule,
                path,
                target,
                &format!("{file}:{}", span["line_start"]),
            );
        }
        if !located {
            eprintln!("{failure}");
            self.report(rule, path, "cargo check", CONTRACT);
        }
    }
}

fn is_probe(event: &Value) -> bool {
    is_artifact(event) && text(&event["target"], "name").starts_with("probe")
}

fn manifest(name: &str, package: &Value) -> String {
    let edition = text(package, "edition");
    let mut manifest = format!(
        "[workspace]\n[package]\nname = {name:?}\nversion = \"0.0.0\"\nedition = {edition:?}\n\
         [lib]\npath = \"lib.rs\"\n[dependencies]\n"
    );
    for declared in items(package, "dependencies").filter(|found| found["kind"].is_null()) {
        manifest += &requirement(declared);
    }
    manifest
}

fn requirement(declared: &Value) -> String {
    let (field, value) = match declared["path"].as_str() {
        Some(path) => ("path", path.replace('\\', "/")),
        None => ("version", text(declared, "req").to_string()),
    };
    let package = text(declared, "name");
    let name = declared["rename"].as_str().unwrap_or(package);
    let features = &declared["features"];
    let defaults = &declared["uses_default_features"];
    format!(
        "{name} = {{ package = {package:?}, features = {features}, {field} = {value:?}, \
         default-features = {defaults} }}\n"
    )
}
