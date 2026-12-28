//! Records the identity of the `rko-core` sources linked into this package.
//!
//! Objective:
//! - Let every result name the exact search core that produced it.
//!
//! Technical approach:
//! - Read the version from the core manifest and the revision and dirtiness from Git.
//! - `RKO_CORE_REVISION` overrides Git for builds without a repository or a Git executable.
//!
//! Flow (pseudocode):
//! 1. Parse the `version` line of the core `Cargo.toml`.
//! 2. Take the override revision, or ask Git for `HEAD` and the core path status.
//! 3. Export the three values as compile-time environment variables.
//!
//! Important criteria:
//! - A missing fact is reported as `unknown`; it never fails the build.
//! - Dirtiness refers to the core directory only and is `unknown` under the override.
//!
//! Inputs/Outputs:
//! - Input: the core directory, Git metadata and `RKO_CORE_REVISION`.
//! - Output: `RKO_CORE_VERSION`, `RKO_CORE_REVISION` and `RKO_CORE_DIRTY` for `env!`.

use std::path::Path;
use std::process::Command;

/// Location of the core package relative to this manifest.
const CORE: &str = "../../engines/rust/rko-core";

/// Runs Git inside the core directory and returns its trimmed standard output on success.
fn git(arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(CORE)
        .args(arguments)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// Reads the package version declared by the core manifest.
fn core_version() -> Option<String> {
    let manifest = std::fs::read_to_string(Path::new(CORE).join("Cargo.toml")).ok()?;
    let line = manifest.lines().find(|line| line.starts_with("version"))?;
    line.split('"').nth(1).map(str::to_owned)
}

/// Asks Cargo to rerun this script when the checked-out revision or index changes.
fn watch_git() {
    let branch = git(&["symbolic-ref", "-q", "HEAD"]);
    let names = ["HEAD", "index", "packed-refs"].map(str::to_owned);
    for name in names.into_iter().chain(branch) {
        let path = git(&["rev-parse", "--path-format=absolute", "--git-path", &name]);
        if let Some(path) = path.filter(|path| Path::new(path).exists()) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}

/// Exports the core identity to the compiler.
fn main() {
    println!("cargo:rerun-if-env-changed=RKO_CORE_REVISION");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={CORE}/Cargo.toml");
    println!("cargo:rerun-if-changed={CORE}/src");
    watch_git();
    let forced = std::env::var("RKO_CORE_REVISION")
        .ok()
        .filter(|value| !value.is_empty());
    let dirty = match &forced {
        Some(_) => None,
        None => git(&["status", "--porcelain", "--", "."]).map(|text| !text.is_empty()),
    };
    let revision = forced.or_else(|| git(&["rev-parse", "HEAD"]));
    let unknown = || "unknown".to_owned();
    println!(
        "cargo:rustc-env=RKO_CORE_VERSION={}",
        core_version().unwrap_or_else(unknown)
    );
    println!(
        "cargo:rustc-env=RKO_CORE_REVISION={}",
        revision.unwrap_or_else(unknown)
    );
    println!(
        "cargo:rustc-env=RKO_CORE_DIRTY={}",
        dirty.map_or_else(unknown, |value| value.to_string())
    );
}
