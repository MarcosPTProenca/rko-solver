//! Local Git hooks that mirror the hosted quality job.
//!
//! Objective: fail before a push on every hosted check that needs no network.
//!
//! Approach: keep the steps of each hook in one table and run them as commands from the repository
//! root. The installed script only calls `cargo xtask hook <name>`.
//!
//! Flow: list the files of the change, run each step that one of them triggers, stop at the first
//! failure.
//!
//! Criteria: the commit hook holds only fast steps. Installation never replaces a hook that it did
//! not write and never writes to a directory shared with other repositories.
//!
//! Inputs/outputs: a hook name in; the output and verdict of its steps out.

use crate::repository::Repository;
use crate::{Report, Result};
use std::path::Path;
use std::process::Command;

/// Hook names that [`install`] writes.
pub const NAMES: [&str; 2] = ["pre-commit", "pre-push"];

/// One command of a hook.
pub struct Step {
    /// Hook that runs the step.
    pub hook: &'static str,
    /// Program and arguments.
    pub command: &'static [&'static str],
    /// Suffixes of the files that trigger the step.
    pub suffixes: &'static [&'static str],
}

const RUST: &[&str] = &[".rs", ".toml", ".lock"];
const PYTHON: &[&str] = &[".py"];

/// Every step, in execution order.
pub const STEPS: [Step; 10] = [
    step("pre-commit", &["cargo", "fmt", "--all", "--check"], RUST),
    step(
        "pre-commit",
        &["cargo", "xtask", "quality"],
        &[".rs", ".py"],
    ),
    step(
        "pre-commit",
        &["cargo", "xtask", "document-noise", "--staged"],
        &[".md"],
    ),
    step(
        "pre-commit",
        &["uvx", "ruff@0.15.7", "check", "tools", "tests"],
        PYTHON,
    ),
    step(
        "pre-commit",
        &["uvx", "ruff@0.15.7", "format", "--check", "tools", "tests"],
        PYTHON,
    ),
    step(
        "pre-push",
        &[
            "cargo",
            "clippy",
            "--workspace",
            "--all-targets",
            "--release",
            "--locked",
            "--",
            "-D",
            "warnings",
        ],
        RUST,
    ),
    step("pre-push", &["cargo", "xtask", "rust-functions"], RUST),
    step("pre-push", &["cargo", "xtask", "architecture"], RUST),
    step("pre-push", &["cargo", "xtask", "debt"], RUST),
    step("pre-push", &["cargo", "xtask", "quality"], RUST),
];

impl Step {
    fn is_triggered(&self, changed: &str) -> bool {
        let matches = |path: &str| self.suffixes.iter().any(|suffix| path.ends_with(suffix));
        changed.lines().any(matches)
    }
}

const fn step(
    hook: &'static str,
    command: &'static [&'static str],
    suffixes: &'static [&'static str],
) -> Step {
    Step {
        hook,
        command,
        suffixes,
    }
}

/// Run the steps of a hook.
pub fn run(repository: &Repository, hook: &str) -> Result<Report> {
    if !NAMES.contains(&hook) {
        return Err(format!("unknown hook `{hook}`; expected one of {NAMES:?}").into());
    }
    let changed = changed_files(repository, hook)?;
    let steps = STEPS.iter().filter(|step| step.hook == hook);
    for step in steps.filter(|step| step.is_triggered(&changed)) {
        if !succeeds(repository, step.command)? {
            let command = step.command.join(" ");
            return Ok(Report::fail(&format!("{hook} failed"), &[command]));
        }
    }
    Ok(Report::pass(format!("{hook}: OK")))
}

fn changed_files(repository: &Repository, hook: &str) -> Result<String> {
    if hook == "pre-commit" {
        return repository.git(&["diff", "--cached", "--name-only"]);
    }
    Ok(repository.files()?.join("\n"))
}

fn succeeds(repository: &Repository, command: &[&str]) -> Result<bool> {
    println!("$ {}", command.join(" "));
    let status = Command::new(command[0])
        .args(&command[1..])
        .current_dir(&repository.root)
        .status()
        .map_err(|error| format!("{} cannot run: {error}", command[0]))?;
    Ok(status.success())
}

/// Install both hooks into the hook directory of the repository.
pub fn install(repository: &Repository) -> Result<Report> {
    let configured = repository.output("git", &["config", "--get", "core.hooksPath"])?;
    if !configured.stdout.is_empty() {
        let directory = String::from_utf8_lossy(&configured.stdout);
        return Err(format!(
            "core.hooksPath is {}; call `cargo xtask hook <name>` from the hooks there",
            directory.trim()
        )
        .into());
    }
    let directory = repository.git(&["rev-parse", "--git-path", "hooks"])?;
    let directory = repository.root.join(directory.trim());
    std::fs::create_dir_all(&directory)?;
    for name in NAMES {
        write_script(&directory.join(name), name)?;
    }
    Ok(Report::pass(format!("Installed {}", NAMES.join(" and "))))
}

fn write_script(path: &Path, name: &str) -> Result<()> {
    let current = std::fs::read_to_string(path).unwrap_or_default();
    let replaceable = ["cargo xtask", "generated by pre-commit"]
        .iter()
        .any(|mark| current.to_lowercase().contains(mark));
    if !current.is_empty() && !replaceable {
        return Err(format!("{} exists; remove it first", path.display()).into());
    }
    std::fs::write(path, format!("#!/bin/sh\nexec cargo xtask hook {name}\n"))?;
    make_executable(path)
}

#[cfg(unix)]
fn make_executable(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    Ok(std::fs::set_permissions(
        path,
        std::fs::Permissions::from_mode(0o755),
    )?)
}

#[cfg(not(unix))]
fn make_executable(_: &Path) -> Result<()> {
    Ok(())
}
