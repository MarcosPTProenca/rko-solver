//! Documentation site: publication allowlist, development banner and link integrity.
//!
//! Objective: publish only the maintained pages, each marked as development documentation, with no
//! broken local link.
//!
//! Approach: mdBook copies every file of its source directory, so stage the pages that
//! `docs/SUMMARY.md` lists in a fresh directory and build from there. Check the rendered HTML
//! rather than the Markdown, so the check also covers theme assets, redirects and the anchors that
//! mdBook generates. A link that is only an anchor names its own page, also where mdBook sets a base.
//! A link to the published address of the site is local too.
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
use std::path::{Path, PathBuf};
use toml::{Table, Value};

/// Navigation and publication allowlist.
pub const NAVIGATION: &str = "docs/SUMMARY.md";
/// Staged source directory that `book.toml` names.
pub const STAGE: &str = "target/docs-source";

const SITE: &str = "site";
const ORIGIN: &str = "https://marcosptproenca.github.io";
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
    if let Some(log) = build(repository)? {
        return Ok(Report::fail("mdBook failed or warned", &[log]));
    }
    let found = broken(&read_site(&repository.root.join(SITE))?);
    if !found.is_empty() {
        return Ok(Report::fail("Documentation site failed", &found));
    }
    let text = format!("Documentation site: OK ({} pages in {SITE}/)", pages.len());
    Ok(Report::pass(text))
}

fn build(repository: &Repository) -> Result<Option<String>> {
    let output = repository.output("mdbook", &["build"])?;
    let log = String::from_utf8_lossy(&output.stderr).into_owned();
    let failed = !output.status.success() || log.contains("WARN") || log.contains("ERROR");
    Ok(failed.then_some(log))
}

/// Copy the listed pages, with the banner, to an empty staging directory.
pub fn stage(repository: &Repository) -> Result<Vec<String>> {
    let navigation = repository.read(NAVIGATION)?;
    let pages = listed(&navigation);
    require_listed(repository, &pages)?;
    let target = repository.root.join(STAGE);
    if target.exists() {
        std::fs::remove_dir_all(&target)?;
    }
    write_pages(repository, &target, &pages)?;
    std::fs::write(target.join("SUMMARY.md"), navigation)?;
    Ok(pages)
}

fn write_pages(repository: &Repository, target: &Path, pages: &[String]) -> Result<()> {
    let banner = banner(&repository.read(MANIFEST)?)?;
    std::fs::create_dir_all(target)?;
    for page in pages {
        let text = repository.read(&format!("docs/{page}"))?;
        std::fs::write(target.join(page), format!("{banner}{text}"))?;
    }
    Ok(())
}

fn require_listed(repository: &Repository, pages: &[String]) -> Result<()> {
    let tracked = repository.git(&["ls-files", "--", "docs/*.md"])?;
    let is_listed = |path: &str| pages.iter().any(|page| path == format!("docs/{page}"));
    let missing = tracked.lines().find(|path| {
        *path != NAVIGATION && !is_listed(path) && repository.root.join(path).is_file()
    });
    match missing {
        Some(path) => Err(format!("{path} is missing from {NAVIGATION}").into()),
        None => Ok(()),
    }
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

/// Text of every site file by its `/`-separated path; invalid UTF-8 is replaced.
pub type Site = BTreeMap<String, String>;

fn read_site(root: &Path) -> Result<Site> {
    let mut site = Site::new();
    for path in files(root)? {
        let name = path
            .strip_prefix(root)?
            .to_string_lossy()
            .replace('\\', "/");
        let text = String::from_utf8_lossy(&std::fs::read(&path)?).into_owned();
        site.insert(name, text);
    }
    Ok(site)
}

fn files(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.is_dir() {
            found.extend(files(&path)?);
        } else {
            found.push(path);
        }
    }
    Ok(found)
}

/// List the private strings and broken local links of a rendered site.
pub fn broken(site: &Site) -> Vec<String> {
    let pages = || site.iter().filter(|(name, _)| name.ends_with(".html"));
    let anchors: Anchors = pages()
        .map(|(name, text)| (name.as_str(), attributes(text, &["id"]).collect()))
        .collect();
    let mut found = Vec::new();
    for (name, text) in site {
        let private = PRIVATE.iter().filter(|mark| text.contains(**mark));
        found.extend(private.map(|mark| format!("{name}: contains {mark}")));
    }
    for (name, text) in pages() {
        let base =
            tag_attribute(text, "base", "href").map_or(format!("{PREFIX}{name}"), str::to_string);
        let links = attributes(text, &["href", "src"]).map(on_site);
        for link in links.filter(|link| !is_external(link)) {
            let problem = match link.strip_prefix('#') {
                Some(anchor) => missing_anchor(&anchors, name, anchor),
                None => problem(&base, link, site, &anchors),
            };
            found.extend(problem.map(|problem| format!("{name}: {link}: {problem}")));
        }
    }
    found
}

/// Anchors by page.
type Anchors<'s> = BTreeMap<&'s str, BTreeSet<&'s str>>;

fn missing_anchor(anchors: &Anchors<'_>, page: &str, anchor: &str) -> Option<&'static str> {
    let known = anchors.get(page)?;
    (!anchor.is_empty() && !known.contains(anchor)).then_some("missing anchor")
}

fn problem(base: &str, link: &str, site: &Site, anchors: &Anchors<'_>) -> Option<&'static str> {
    let (path, anchor) = link.split_once('#').unwrap_or((link, ""));
    match resolve(base, path) {
        None => Some("leaves the project prefix"),
        Some(target) if !site.contains_key(&target) => Some("missing file"),
        Some(target) => missing_anchor(anchors, &target, anchor),
    }
}

fn on_site(link: &str) -> &str {
    let path = link.strip_prefix(ORIGIN);
    path.filter(|path| path.starts_with('/')).unwrap_or(link)
}

fn is_external(link: &str) -> bool {
    let scheme = link.split(['/', '#', '?']).next().unwrap_or_default();
    scheme.contains(':') || link.starts_with("//")
}

fn resolve(base: &str, path: &str) -> Option<String> {
    let joined = if path.starts_with('/') {
        path.to_string()
    } else {
        format!("{}/{path}", base.rsplit_once('/')?.0)
    };
    let target = without_dots(&joined)?;
    let inside = target.strip_prefix(PREFIX)?;
    let directory = inside.is_empty() || inside.ends_with('/');
    Some(format!(
        "{inside}{}",
        if directory { "index.html" } else { "" }
    ))
}

fn without_dots(path: &str) -> Option<String> {
    let mut parts = Vec::new();
    for part in path.split('/').skip(1).filter(|part| *part != ".") {
        if part == ".." {
            parts.pop()?;
        } else {
            parts.push(part);
        }
    }
    Some(format!("/{}", parts.join("/")))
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
