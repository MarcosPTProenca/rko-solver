//! Creation of a standalone problem package from a template.
//!
//! Objective:
//! - Write a package that builds and passes its tests before any edit.
//!
//! Technical approach:
//! - Replace the package name, drop the lines by which an example refers to the common files
//!   of another one, and set the `rko-core` source in `Cargo.toml` and `Cargo.lock`. Every
//!   other byte is the tested example.
//!
//! Flow (pseudocode):
//! 1. Check the package name and the core source.
//! 2. Create the destination directory, which must not exist.
//! 3. Write every file and a `.gitignore`.
//!
//! Important criteria:
//! - Nothing is written when a check fails, and nothing existing is ever overwritten.
//! - The new directory is removed when one of its files cannot be written.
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
/// Path by which an example refers to common files, which a package has itself.
const COMMON_REFERENCE: &str = "../native-knapsack/";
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

/// Manifest value of a core linked by path.
fn path_dependency(directory: &Path) -> Result<String, String> {
    let manifest = fs::read_to_string(directory.join("Cargo.toml")).unwrap_or_default();
    if !manifest.lines().any(|line| line == "name = \"rko-core\"") {
        let shown = directory.display();
        return Err(format!("'{shown}' is not the rko-core package"));
    }
    let absolute = std::path::absolute(directory).map_err(|error| error.to_string())?;
    let writable = |text: &&str| !text.contains(|c: char| c == '\'' || c.is_control());
    let text = absolute.to_str().filter(writable);
    text.map(|text| format!("{{ path = '{text}' }}"))
        .ok_or_else(|| "the core path cannot be written in Cargo.toml".to_owned())
}

/// Manifest value of a core pinned by commit.
fn revision_dependency(revision: &str) -> Result<String, String> {
    let is_digit = |byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
    if revision.len() != 40 || !revision.bytes().all(is_digit) {
        return Err("--core-rev needs a full 40-digit lowercase commit id".to_owned());
    }
    Ok(format!(
        "{{ git = \"{REPOSITORY}\", rev = \"{revision}\" }}"
    ))
}

impl Core<'_> {
    /// Value of the `rko-core` entry of `Cargo.toml`.
    fn dependency(&self) -> Result<String, String> {
        match self {
            Self::Path(directory) => path_dependency(directory),
            Self::Revision(revision) => revision_dependency(revision),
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

/// Whether Cargo and the template tests accept the shape of a package name.
fn is_well_formed(name: &str) -> bool {
    let is_allowed = |byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'-');
    name.starts_with(|first: char| first.is_ascii_lowercase())
        && name.len() <= MAX_NAME
        && name.bytes().all(is_allowed)
}

/// Whether a name is reserved or belongs to a locked dependency.
fn is_taken(name: &str, template: &Template) -> bool {
    let entry = format!("name = \"{name}\"\n");
    let mut lock = template.files().filter(|(file, _)| *file == "Cargo.lock");
    RESERVED.contains(&name)
        || name != template.package && lock.any(|(_, content)| content.contains(&entry))
}

/// Package name taken from the last component of the destination.
fn package_name<'a>(directory: &'a Path, template: &Template) -> Result<&'a str, String> {
    let name = directory.file_name().and_then(|name| name.to_str());
    let name = name.filter(|name| is_well_formed(name)).ok_or_else(|| {
        format!(
            "the directory name must be 1 to {MAX_NAME} lowercase letters, digits or '-', \
             starting with a letter"
        )
    })?;
    if is_taken(name, template) {
        return Err(format!("the package name '{name}' is reserved"));
    }
    Ok(name)
}

/// Copy of an example file for a package that has every common file itself.
fn adapt(content: &str, package: &str, name: &str) -> String {
    content
        .split_inclusive('\n')
        .filter(|line| !line.contains(COMMON_REFERENCE))
        .collect::<String>()
        .replace(package, name)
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

/// Writes every template file for a package called `name`.
fn write_files(
    directory: &Path,
    name: &str,
    template: &Template,
    core: &Core,
    dependency: &str,
) -> Result<(), String> {
    for (file, content) in template.files() {
        let content = adapt(content, template.package, name);
        let content = match *file {
            "Cargo.toml" => manifest(&content, dependency),
            "Cargo.lock" => lock(&content, core),
            _ => content,
        };
        write(&directory.join(file), &content)?;
    }
    write(&directory.join(".gitignore"), "/target/\n")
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
    write_files(directory, name, template, core, &dependency).inspect_err(|_| {
        let _ = fs::remove_dir_all(directory);
    })
}
