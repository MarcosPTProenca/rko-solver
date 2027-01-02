//! Access to the files, history and measured sources of a repository.
//!
//! Objective: give every gate the same view of the repository.
//!
//! Approach: list files with `git ls-files`, so ignored files never count, and run every command
//! from the repository root.
//!
//! Flow: resolve the root, list files, filter the measured Rust sources.
//!
//! Criteria: paths are repository-relative with `/` separators on every platform. Tests, research,
//! benchmarks and vendored code are not measured.
//!
//! Inputs/outputs: a root directory in; paths, file contents and command output out.

use crate::Result;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const UNMEASURED: [&str; 10] = [
    ".git",
    ".venv",
    "benchmarks",
    "build",
    "dist",
    "node_modules",
    "research",
    "target",
    "tests",
    "vendor",
];

/// One Git repository.
pub struct Repository {
    /// Absolute root directory.
    pub root: PathBuf,
}

/// A measured source file.
pub struct Source {
    /// Repository-relative path.
    pub path: String,
    /// File content.
    pub text: String,
}

impl Repository {
    /// Resolve a root directory.
    pub fn new(root: &Path) -> Result<Self> {
        let resolved = std::fs::canonicalize(root)?;
        let plain = resolved.to_string_lossy();
        let root = PathBuf::from(plain.strip_prefix(r"\\?\").unwrap_or(&plain));
        Ok(Self { root })
    }

    /// Run a program from the root and capture its output, whatever its status.
    pub fn output(&self, program: &str, arguments: &[&str]) -> Result<Output> {
        Command::new(program)
            .args(arguments)
            .current_dir(&self.root)
            .output()
            .map_err(|error| format!("{program} cannot run: {error}").into())
    }

    /// Run Git and return its standard output, or its standard error as a failure.
    ///
    /// Paths outside ASCII are printed as they are, so a suffix test sees their real end.
    pub fn git(&self, arguments: &[&str]) -> Result<String> {
        let unquoted = ["-c", "core.quotepath=off"];
        let output = self.output("git", &[&unquoted[..], arguments].concat())?;
        if !output.status.success() {
            let error = String::from_utf8_lossy(&output.stderr);
            return Err(format!("git {}: {}", arguments.join(" "), error.trim()).into());
        }
        Ok(String::from_utf8(output.stdout)?)
    }

    /// List tracked and unignored files that exist, sorted by path.
    pub fn files(&self) -> Result<Vec<String>> {
        let listing = self.git(&[
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ])?;
        let mut files: Vec<String> = listing
            .split('\0')
            .filter(|name| !name.is_empty() && self.root.join(name).is_file())
            .map(str::to_string)
            .collect();
        files.sort();
        files.dedup();
        Ok(files)
    }

    /// Read a repository file as text.
    pub fn read(&self, path: &str) -> Result<String> {
        std::fs::read_to_string(self.root.join(path))
            .map_err(|error| format!("{path}: {error}").into())
    }

    /// Read every measured Rust source.
    pub fn sources(&self) -> Result<Vec<Source>> {
        let mut sources = self.rust_sources()?;
        sources.retain(|source| is_measured(&source.path));
        Ok(sources)
    }

    /// Read every Rust source, tests and benchmarks included.
    pub fn rust_sources(&self) -> Result<Vec<Source>> {
        let mut sources = Vec::new();
        for path in self.files()? {
            if path.ends_with(".rs") {
                let text = self.read(&path)?;
                sources.push(Source { path, text });
            }
        }
        Ok(sources)
    }
}

/// Tell whether the limits apply to a path.
pub fn is_measured(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    !name.starts_with("test_") && in_measured_tree(path)
}

/// Tell whether a path is outside tests, benchmarks, research and vendored code.
pub fn in_measured_tree(path: &str) -> bool {
    !path.split('/').any(|part| UNMEASURED.contains(&part))
}
