//! Records the identity of the `rko-core` sources linked into this package.
//!
//! Objective:
//! - Let every result name the exact search core that produced it.
//!
//! Technical approach:
//! - `Cargo.lock` gives the core version and, for a Git dependency, the pinned revision.
//! - For a path dependency, Git gives the revision and dirtiness of that directory, and
//!   `RKO_CORE_REVISION` replaces Git where no repository or Git executable is available.
//!
//! Flow (pseudocode):
//! 1. Find the `rko-core` entry of `Cargo.lock`.
//! 2. Use its pinned revision, else the override, else ask Git about the core directory.
//! 3. Export the three values as compile-time environment variables.
//!
//! Important criteria:
//! - A missing fact is reported as `unknown`; it never fails the build.
//! - Dirtiness refers to the core directory only; it is `unknown` under the override and
//!   `false` for a pinned revision, which Cargo checks out itself.
//!
//! Inputs/Outputs:
//! - Input: `Cargo.toml`, `Cargo.lock`, Git metadata and `RKO_CORE_REVISION`.
//! - Output: `RKO_CORE_VERSION`, `RKO_CORE_REVISION` and `RKO_CORE_DIRTY` for `env!`.

use std::path::Path;
use std::process::Command;

/// Quoted value of `key` in one `Cargo.lock` package entry.
fn field<'a>(entry: &'a str, key: &str) -> Option<&'a str> {
    entry
        .lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix(" = "))
        .map(|value| value.trim_matches('"'))
}

/// Version and, for a Git dependency, revision of the locked core.
fn locked_core() -> (Option<String>, Option<String>) {
    let lock = std::fs::read_to_string("Cargo.lock").unwrap_or_default();
    let entry = lock
        .split("[[package]]")
        .find(|entry| field(entry, "name") == Some("rko-core"))
        .unwrap_or_default();
    let revision = field(entry, "source").and_then(|source| source.split_once('#'));
    (
        field(entry, "version").map(str::to_owned),
        revision.map(|(_, revision)| revision.to_owned()),
    )
}

/// Directory of the core when `Cargo.toml` declares it by path.
fn core_directory() -> Option<String> {
    let manifest = std::fs::read_to_string("Cargo.toml").ok()?;
    let line = manifest
        .lines()
        .find(|line| line.starts_with("rko-core = "))?;
    let value = line.split_once("path = ")?.1;
    let quote = value.chars().next()?;
    value.split(quote).nth(1).map(str::to_owned)
}

/// Runs Git inside `directory` and returns its trimmed standard output on success.
fn git(directory: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(directory)
        .args(arguments)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// Asks Cargo to rerun this script when the core sources, revision or index change.
fn watch(directory: &str) {
    println!("cargo:rerun-if-changed={directory}/Cargo.toml");
    println!("cargo:rerun-if-changed={directory}/src");
    let branch = git(directory, &["symbolic-ref", "-q", "HEAD"]);
    let names = ["HEAD", "index", "packed-refs"].map(str::to_owned);
    for name in names.into_iter().chain(branch) {
        let arguments = ["rev-parse", "--path-format=absolute", "--git-path", &name];
        let path = git(directory, &arguments);
        if let Some(path) = path.filter(|path| Path::new(path).exists()) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}

/// Revision and dirtiness of a core linked by path.
fn checkout(directory: &str) -> (Option<String>, Option<bool>) {
    watch(directory);
    let forced = std::env::var("RKO_CORE_REVISION").unwrap_or_default();
    if !forced.is_empty() {
        return (Some(forced), None);
    }
    let changes = git(directory, &["status", "--porcelain", "--", "."]);
    (
        git(directory, &["rev-parse", "HEAD"]),
        changes.map(|text| !text.is_empty()),
    )
}

/// Exports the core identity to the compiler.
fn main() {
    println!("cargo:rerun-if-env-changed=RKO_CORE_REVISION");
    for file in ["build.rs", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={file}");
    }
    let (version, pinned) = locked_core();
    let (revision, dirty) = match (pinned, core_directory()) {
        (Some(revision), _) => (Some(revision), Some(false)),
        (None, Some(directory)) => checkout(&directory),
        (None, None) => (None, None),
    };
    let dirty = dirty.map(|value| value.to_string());
    for (name, value) in [
        ("VERSION", version),
        ("REVISION", revision),
        ("DIRTY", dirty),
    ] {
        let value = value.unwrap_or_else(|| "unknown".to_owned());
        println!("cargo:rustc-env=RKO_CORE_{name}={value}");
    }
}
