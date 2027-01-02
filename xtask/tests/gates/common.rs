//! Temporary Git repositories for the gate tests.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use xtask::repository::Repository;

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A Git repository removed when dropped.
pub struct Scratch {
    /// Gate view of the repository.
    pub repository: Repository,
}

impl Scratch {
    /// Create a repository holding the given files, none of them committed.
    pub fn new(files: &[(&str, &str)]) -> Self {
        let name = format!(
            "xtask-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let root = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&root).expect("create the scratch directory");
        let scratch = Self {
            repository: Repository::new(&root).expect("resolve the scratch directory"),
        };
        scratch.git(&["init", "-q", "-b", "main"]);
        scratch.git(&["config", "core.hooksPath", ""]);
        scratch.git(&["config", "core.autocrlf", "false"]);
        for (path, text) in files {
            scratch.write(path, text);
        }
        scratch
    }

    /// Root directory.
    pub fn root(&self) -> &Path {
        &self.repository.root
    }

    /// Write one file, creating its directory.
    pub fn write(&self, path: &str, text: &str) {
        let target = self.root().join(path);
        std::fs::create_dir_all(target.parent().expect("parent directory"))
            .expect("create the parent directory");
        std::fs::write(target, text).expect("write a scratch file");
    }

    /// Append to one file.
    pub fn append(&self, path: &str, text: &str) {
        let current = self.repository.read(path).expect("read a scratch file");
        self.write(path, &(current + text));
    }

    /// Run Git and return its output.
    pub fn git(&self, arguments: &[&str]) -> String {
        self.repository.git(arguments).expect("run git")
    }

    /// Commit every file and return the revision.
    pub fn commit(&self) -> String {
        self.git(&["add", "--all"]);
        let identity = [
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
        ];
        let commit = ["commit", "-q", "--allow-empty", "-m", "change"];
        self.git(&[&identity[..], &commit[..]].concat());
        self.git(&["rev-parse", "HEAD"]).trim().to_string()
    }

    /// Run the command line against this repository and return its status and output.
    pub fn xtask(&self, arguments: &[&str]) -> (i32, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
            .args(arguments)
            .arg("--root")
            .arg(self.root())
            .env_remove("BASE_REF")
            .env_remove("PR_BODY")
            .env_remove("GITHUB_STEP_SUMMARY")
            .output()
            .expect("run xtask");
        let text = [output.stdout, output.stderr].concat();
        let status = output.status.code().expect("exit status");
        (status, String::from_utf8_lossy(&text).into_owned())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(self.root());
    }
}

/// Root of this repository.
pub fn project() -> PathBuf {
    let crate_directory = Path::new(env!("CARGO_MANIFEST_DIR"));
    crate_directory
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

/// Read a file of this repository with Unix line endings.
pub fn read(path: &str) -> String {
    let text = std::fs::read_to_string(project().join(path));
    text.unwrap_or_else(|error| panic!("{path}: {error}"))
        .replace("\r\n", "\n")
}
