//! Documentation site: publication allowlist, development banner and link integrity.
//!
//! Objective: publish only the maintained pages, each marked as development documentation, with no
//! broken local link.
//!
//! Approach: mdBook copies every file of its source directory, so stage the pages that
//! `docs/SUMMARY.md` lists in a fresh directory and build from there. Check the rendered HTML
//! rather than the Markdown, so the check also covers theme assets, redirects and the anchors that
//! mdBook generates.
//!
//! Flow: read the navigation, compare it with the tracked pages, stage the listed pages with the
//! banner, run mdBook, resolve every local link of the output.
//!
//! Criteria: a page outside the navigation is never staged, and a tracked page missing from it is
//! an error. A local link stays under the project prefix and names an existing file and anchor.
//! Nothing imports the optimizer or executes an example.
//!
//! Inputs/outputs: `docs/`, `book.toml` and the core manifest in; `target/docs-source`, `site/`
//! and a report out.

use crate::repository::Repository;
use crate::{Report, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use toml::{Table, Value};

/// Navigation and publication allowlist.
pub const NAVIGATION: &str = "docs/SUMMARY.md";
/// Staged source directory that `book.toml` names.
pub const STAGE: &str = "target/docs-source";

const SITE: &str = "site";
const PREFIX: &str = "/rko-solver/";
const MANIFEST: &str = "engines/rust/rko-core/Cargo.toml";
const PRIVATE: [&str; 4] = ["/home/marcos", "/mnt/c/Users", "RKO_Python", "RKO Python"];

/// Stage the public pages and, unless only staging, build and check the site.
pub fn run(repository: &Repository, only_stage: bool) -> Result<Report> {
    let pages = stage(repository)?;
    if only_stage {
        let text = format!("Staged {} pages in {STAGE}", pages.len());
        return Ok(Report::pass(text));
    }
    let output = repository.output("mdbook", &["build"])?;
    let log = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() || log.contains("WARN") || log.contains("ERROR") {
        return Ok(Report::fail("mdBook failed or warned", &[log]));
    }
    let found = broken(&read_site(&repository.root.join(SITE))?);
    if !found.is_empty() {
        return Ok(Report::fail("Documentation site failed", &found));
    }
    let text = format!("Documentation site: OK ({} pages in {SITE}/)", pages.len());
    Ok(Report::pass(text))
}

/// Copy the listed pages, with the banner, to an empty staging directory.
pub fn stage(repository: &Repository) -> Result<Vec<String>> {
    let navigation = repository.read(NAVIGATION)?;
    let pages = listed(&navigation);
    let tracked = repository.git(&["ls-files", "--", "docs/*.md"])?;
    for path in tracked.lines().filter(|path| *path != NAVIGATION) {
        let page = path.trim_start_matches("docs/");
        if repository.root.join(path).is_file() && !pages.iter().any(|listed| listed == page) {
            return Err(format!("{path} is missing from {NAVIGATION}").into());
        }
    }
    let target = repository.root.join(STAGE);
    if target.exists() {
        std::fs::remove_dir_all(&target)?;
    }
    std::fs::create_dir_all(&target)?;
    std::fs::write(target.join("SUMMARY.md"), navigation)?;
    let banner = banner(&repository.read(MANIFEST)?)?;
    for page in &pages {
        let text = repository.read(&format!("docs/{page}"))?;
        std::fs::write(target.join(page), format!("{banner}{text}"))?;
    }
    Ok(pages)
}

/// List the pages of a navigation file.
pub fn listed(navigation: &str) -> Vec<String> {
    let links = navigation.split("](").skip(1);
    links
        .filter_map(|rest| rest.split_once(')'))
        .map(|(page, _)| page.to_string())
        .collect()
}

/// Render the notice that precedes every page.
pub fn banner(manifest: &str) -> Result<String> {
    let manifest: Table = manifest.parse()?;
    let package = manifest.get("package").and_then(Value::as_table);
    let version = package
        .and_then(|package| package.get("version")?.as_str())
        .ok_or("the core manifest has no version")?;
    Ok(format!(
        "> [!WARNING]\n\
         > **Development documentation — {version} / main**\n\
         >\n\
         > This is the development branch, not a published stable release. Use the \
         [source installation guide](installation.md). Functional checks cover Ubuntu and Windows; \
         macOS has no hosted check; toolchain and artifact limits still apply. Read \
         [support, release gates and known limitations](status.md) before relying on results.\n\n"
    ))
}

/// Text of every site file by its `/`-separated path; binary files map to an empty text.
pub type Site = BTreeMap<String, String>;

fn read_site(root: &Path) -> Result<Site> {
    let mut site = Site::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(directory)? {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let name = path.strip_prefix(root)?.to_string_lossy();
            let text = String::from_utf8(std::fs::read(&path)?).unwrap_or_default();
            site.insert(name.replace('\\', "/"), text);
        }
    }
    Ok(site)
}

/// List the private strings and broken local links of a rendered site.
pub fn broken(site: &Site) -> Vec<String> {
    let html = |name: &&String| name.ends_with(".html");
    let anchors: BTreeMap<&str, BTreeSet<&str>> = site
        .iter()
        .filter(|(name, _)| html(name))
        .map(|(name, text)| (name.as_str(), attributes(text, &["id"]).collect()))
        .collect();
    let mut found = Vec::new();
    for (name, text) in site {
        let private = PRIVATE.iter().filter(|mark| text.contains(**mark));
        found.extend(private.map(|mark| format!("{name}: contains {mark}")));
        if !html(&name) {
            continue;
        }
        let base = tag_attribute(text, "base", "href").unwrap_or_default();
        for link in attributes(text, &["href", "src"]) {
            if let Some(problem) = problem(name, base, link, site, &anchors) {
                found.push(format!("{name}: {link}: {problem}"));
            }
        }
    }
    found
}

fn problem(
    page: &str,
    base: &str,
    link: &str,
    site: &Site,
    anchors: &BTreeMap<&str, BTreeSet<&str>>,
) -> Option<&'static str> {
    if is_external(link) {
        return None;
    }
    let (path, anchor) = link.split_once('#').unwrap_or((link, ""));
    let current = if base.is_empty() {
        format!("{PREFIX}{page}")
    } else {
        base.to_string()
    };
    let Some(target) = resolve(&current, path) else {
        return Some("leaves the project prefix");
    };
    if !site.contains_key(&target) {
        return Some("missing file");
    }
    let known = anchors.get(target.as_str());
    let missing = !anchor.is_empty() && known.is_some_and(|known| !known.contains(anchor));
    missing.then_some("missing anchor")
}

fn is_external(link: &str) -> bool {
    let scheme = link.split(['/', '#', '?']).next().unwrap_or_default();
    scheme.contains(':') || link.starts_with("//")
}

fn resolve(current: &str, path: &str) -> Option<String> {
    let joined = match (path.starts_with('/'), path.is_empty()) {
        (true, _) => path.to_string(),
        (_, true) => current.to_string(),
        _ => format!("{}/{path}", current.rsplit_once('/')?.0),
    };
    let mut parts = Vec::new();
    for part in joined.split('/').skip(1) {
        match part {
            "." => {}
            ".." => drop(parts.pop()?),
            part => parts.push(part),
        }
    }
    let target = format!("/{}", parts.join("/"));
    let inside = target.strip_prefix(PREFIX)?;
    if inside.is_empty() || inside.ends_with('/') {
        return Some(format!("{inside}index.html"));
    }
    Some(inside.to_string())
}

fn tags(html: &str) -> impl Iterator<Item = &str> {
    let chunks = html.split('<').skip(1);
    chunks.filter_map(|chunk| chunk.split_once('>').map(|(tag, _)| tag))
}

fn attributes<'h>(html: &'h str, names: &'h [&'h str]) -> impl Iterator<Item = &'h str> {
    tags(html).flat_map(move |tag| names.iter().filter_map(move |name| value(tag, name)))
}

fn tag_attribute<'h>(html: &'h str, element: &str, name: &str) -> Option<&'h str> {
    let found = tags(html).find(|tag| tag.split_whitespace().next() == Some(element))?;
    value(found, name)
}

fn value<'t>(tag: &'t str, name: &str) -> Option<&'t str> {
    let mark = format!(" {name}=\"");
    let (_, rest) = tag.split_once(&mark)?;
    rest.split_once('"').map(|(value, _)| value)
}
