//! Creation of a standalone problem package from a template.
//!
//! Objective:
//! - Write a package that builds and passes its tests before any edit.
//!
//! Technical approach:
//! - Replace the package name everywhere and the `rko-core` source in `Cargo.toml` and
//!   `Cargo.lock`; every other byte is the tested example.
//!
//! Flow (pseudocode):
//! 1. Check the package name and the core source.
//! 2. Create the destination directory, which must not exist.
//! 3. Write every file and a `.gitignore`.
//!
//! Important criteria:
//! - Nothing is written when a check fails, and nothing existing is ever overwritten.
//! - `Cargo.lock` stays valid for `--locked`: it keeps Cargo's order by package name and
//!   records the pinned commit.
//!
//! Inputs/Outputs:
//! - Input: a destination, a `Template` and a `Core`.
//! - Output: the package directory, or a message naming the violated rule.

use crate::template::Template;
use std::fs;
use std::path::Path;

/// Repository of a core pinned by commit.
const REPOSITORY: &str = "https://github.com/MarcosPTProenca/rko-solver";
/// Longest accepted package name.
const MAX_NAME: usize = 40;
/// Names that Cargo or the template already use for something else.
const RESERVED: [&str; 10] = [
    "alloc",
    "build",
    "core",
    "deps",
    "examples",
    "incremental",
    "proc-macro",
    "problem-package",
    "std",
    "test",
];

/// Where the package takes `rko-core` from.
pub enum Core<'a> {
    /// Directory of the core in a local checkout.
    Path(&'a Path),
    /// Full commit id of the public repository.
    Revision(&'a str),
}

impl Core<'_> {
    /// Value of the `rko-core` entry of `Cargo.toml`.
    fn dependency(&self) -> Result<String, String> {
        match self {
            Self::Path(path) => {
                let manifest = fs::read_to_string(path.join("Cargo.toml")).unwrap_or_default();
                if !manifest.lines().any(|line| line == "name = \"rko-core\"") {
                    return Err(format!("'{}' is not the rko-core package", path.display()));
                }
                let path = std::path::absolute(path).map_err(|error| error.to_string())?;
                let text = path.to_str().filter(|text| {
                    !text.contains(|letter: char| letter == '\'' || letter.is_control())
                });
                text.map(|text| format!("{{ path = '{text}' }}"))
                    .ok_or_else(|| "the core path cannot be written in Cargo.toml".to_owned())
            }
            Self::Revision(revision) => {
                let digits = |byte: u8| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte);
                if revision.len() != 40 || !revision.bytes().all(digits) {
                    return Err("--core-rev needs a full 40-digit lowercase commit id".to_owned());
                }
                Ok(format!(
                    "{{ git = \"{REPOSITORY}\", rev = \"{revision}\" }}"
                ))
            }
        }
    }

    /// Text after the name of the core in `Cargo.lock`, given its version line.
    fn locked(&self, version: &str) -> String {
        match self {
            Self::Path(_) => version.to_owned(),
            Self::Revision(revision) => {
                format!("{version}source = \"git+{REPOSITORY}?rev={revision}#{revision}\"\n")
            }
        }
    }
}

/// Package name taken from the last component of the destination.
fn package_name<'a>(directory: &'a Path, template: &Template) -> Result<&'a str, String> {
    let name = directory
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let allowed = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-';
    let starts_with_letter = name.starts_with(|first: char| first.is_ascii_lowercase());
    if !starts_with_letter || name.len() > MAX_NAME || !name.bytes().all(allowed) {
        return Err(format!(
            "the directory name must be 1 to {MAX_NAME} lowercase letters, digits or '-', \
             starting with a letter"
        ));
    }
    let quoted = format!("name = \"{name}\"\n");
    let taken = template.package != name
        && template
            .files
            .iter()
            .any(|(file, content)| *file == "Cargo.lock" && content.contains(&quoted));
    if taken || RESERVED.contains(&name) {
        return Err(format!("the package name '{name}' is reserved"));
    }
    Ok(name)
}

/// Replaces the core dependency line of `Cargo.toml`.
fn manifest(content: &str, dependency: &str) -> String {
    content
        .lines()
        .map(|line| match line.starts_with("rko-core = ") {
            true => format!("rko-core = {dependency}\n"),
            false => format!("{line}\n"),
        })
        .collect()
}

/// Restores the package order of `Cargo.lock` after renaming and records the core source.
fn lock(content: &str, core: &Core) -> String {
    const SEPARATOR: &str = "\n[[package]]\n";
    let mut parts = content.trim_end().split(SEPARATOR);
    let header = parts.next().unwrap_or_default().to_owned();
    let mut packages: Vec<String> = parts
        .map(|package| {
            let version = package.strip_prefix("name = \"rko-core\"\n");
            match version {
                Some(version) => {
                    let version = format!("{}\n", version.trim_end());
                    format!("name = \"rko-core\"\n{}", core.locked(&version))
                }
                None => format!("{}\n", package.trim_end()),
            }
        })
        .collect();
    packages.sort_unstable();
    packages.insert(0, format!("{}\n", header.trim_end()));
    packages.join(SEPARATOR)
}

/// Writes one file, creating its parent directory.
fn write(path: &Path, content: &str) -> Result<(), String> {
    path.parent()
        .map_or(Ok(()), fs::create_dir_all)
        .and_then(|()| fs::write(path, content))
        .map_err(|error| format!("cannot write '{}': {error}", path.display()))
}

/// Creates the package.
///
/// # Errors
///
/// Returns a message for an invalid name or core, an existing destination or a failed write.
pub fn create(directory: &Path, template: &Template, core: &Core) -> Result<(), String> {
    let name = package_name(directory, template)?;
    let dependency = core.dependency()?;
    fs::create_dir(directory)
        .map_err(|error| format!("cannot create '{}': {error}", directory.display()))?;
    for (file, content) in template.files {
        let content = content.replace(template.package, name);
        let content = match *file {
            "Cargo.toml" => manifest(&content, &dependency),
            "Cargo.lock" => lock(&content, core),
            _ => content,
        };
        write(&directory.join(file), &content)?;
    }
    write(&directory.join(".gitignore"), "/target/\n")
}
