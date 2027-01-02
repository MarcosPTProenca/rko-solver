//! Contract of the documentation site: allowlist, banner, links and deployment permissions.

use crate::common::{Scratch, project, read};
use xtask::docs::{NAVIGATION, STAGE, Site, banner, broken, listed, stage};
use yaml_rust2::{Yaml, YamlLoader};

const MANIFEST: &str = "[package]\nversion = \"1.2.3\"\n";
const CORE: &str = "engines/rust/rko-core/Cargo.toml";

fn documents() -> Scratch {
    let scratch = Scratch::new(&[
        (
            NAVIGATION,
            "# Summary\n\n# Start\n\n- [Overview](index.md)\n- [Use](use.md)\n",
        ),
        ("docs/index.md", "# Overview\n"),
        ("docs/use.md", "# Use\n"),
        (CORE, MANIFEST),
    ]);
    scratch.git(&["add", "--all"]);
    scratch
}

fn site(body: &str) -> Site {
    let files = [
        ("index.html", "<h1 id=\"top\">RKO</h1>"),
        ("use/index.html", ""),
        ("css/base.css", ""),
        ("page.html", body),
    ];
    let named = files
        .into_iter()
        .map(|(name, text)| (name.to_string(), text.to_string()));
    named.collect()
}

#[test]
fn only_listed_pages_are_staged() {
    let scratch = documents();
    for name in [
        "ROOT-LOCAL-AUDIT.md",
        "plans/private.md",
        "audits/private.html",
        "secret.json",
        "css/private.css",
        "js/private.js",
    ] {
        scratch.write(&format!("docs/{name}"), "PRIVATE");
    }
    scratch.write(&format!("{STAGE}/old.md"), "PRIVATE");
    assert_eq!(stage(&scratch.repository).unwrap(), ["index.md", "use.md"]);
    let staged = std::fs::read_dir(scratch.root().join(STAGE)).unwrap();
    let mut staged: Vec<_> = staged.map(|entry| entry.unwrap().file_name()).collect();
    staged.sort();
    assert_eq!(staged, ["SUMMARY.md", "index.md", "use.md"]);
    let page = scratch.repository.read(&format!("{STAGE}/use.md")).unwrap();
    assert!(page.contains("1.2.3 / main") && page.ends_with("# Use\n"));
}

#[test]
fn a_tracked_page_outside_the_navigation_is_an_error() {
    let scratch = documents();
    scratch.write("docs/new.md", "# New\n");
    assert!(stage(&scratch.repository).is_ok());
    scratch.git(&["add", "docs/new.md"]);
    let error = stage(&scratch.repository).unwrap_err().to_string();
    assert!(error.contains("docs/new.md is missing"), "{error}");
}

#[test]
fn a_listed_page_must_exist() {
    let scratch = documents();
    std::fs::remove_file(scratch.root().join("docs/use.md")).unwrap();
    assert!(stage(&scratch.repository).is_err());
}

#[test]
fn the_banner_states_version_and_limits() {
    let text = banner(MANIFEST).unwrap();
    for required in [
        "Development documentation — 1.2.3 / main",
        "not a published stable release",
        "[source installation guide](installation.md)",
        "Functional checks cover Ubuntu and Windows",
    ] {
        assert!(text.contains(required), "{required}");
    }
    assert!(banner("[package]\n").is_err() && banner("").is_err());
}

#[test]
fn links_may_reach_assets_pages_anchors_and_other_sites() {
    for link in [
        "css/base.css",
        "/rko-solver/css/base.css",
        "/rko-solver/",
        "./",
        "use/",
        "use/../index.html#top",
        "#here",
        "https://github.com/example",
        "//example.com/x",
        "https://marcosptproenca.github.io/rko-solver/use/",
        "mailto:someone",
    ] {
        let body = format!("<p id=\"here\"><a class=\"x\" href=\"{link}\">Link</a>");
        assert!(broken(&site(&body)).is_empty(), "{link}");
    }
}

#[test]
fn broken_links_escapes_and_private_text_are_reported() {
    for (link, problem) in [
        ("/getting-started/", "leaves the project prefix"),
        ("../outside/", "leaves the project prefix"),
        ("../../../outside/", "leaves the project prefix"),
        ("missing.css", "missing file"),
        ("index.html#gone", "missing anchor"),
        ("#gone", "missing anchor"),
    ] {
        let found = broken(&site(&format!("<img src=\"{link}\">")));
        assert_eq!(found, [format!("page.html: {link}: {problem}")]);
    }
    let published = "<a href=\"https://marcosptproenca.github.io/rko-solver/gone.html\">";
    assert_eq!(
        broken(&site(published)),
        ["page.html: /rko-solver/gone.html: missing file"]
    );
    let based = "<base href=\"/rko-solver/\"><a href=\"css/gone.css\">";
    assert_eq!(
        broken(&site(based)),
        ["page.html: css/gone.css: missing file"]
    );
    let own = "<base href=\"/rko-solver/\"><h1 id=\"lost\"><a href=\"#lost\">";
    assert!(broken(&site(own)).is_empty());
    assert_eq!(
        broken(&site("/mnt/c/Users")),
        ["page.html: contains /mnt/c/Users"]
    );
}

#[test]
fn old_page_addresses_redirect_to_listed_pages() {
    let pages = listed(&read(NAVIGATION));
    assert!(pages.len() >= 29);
    let book: toml::Table = read("book.toml").parse().unwrap();
    assert_eq!(book["book"]["src"].as_str(), Some(STAGE));
    let html = &book["output"]["html"];
    assert_eq!(html["site-url"].as_str(), Some("/rko-solver/"));
    let redirects = html["redirect"].as_table().unwrap();
    assert!(redirects.len() >= 28);
    for (old, new) in redirects {
        let name = old.trim_matches('/').strip_suffix("/index.html").unwrap();
        assert_eq!(new.as_str(), Some(format!("../{name}.html").as_str()));
        assert!(pages.contains(&format!("{name}.md")), "{name}");
    }
    assert!(
        pages
            .iter()
            .all(|page| project().join("docs").join(page).is_file())
    );
}

fn steps(job: &Yaml) -> &Vec<Yaml> {
    job["steps"].as_vec().unwrap()
}

#[test]
fn only_the_main_branch_job_may_deploy() {
    let text = read(".github/workflows/docs.yml");
    let workflow = &YamlLoader::load_from_str(&text).unwrap()[0];
    let permissions = workflow["permissions"].as_hash().unwrap();
    assert_eq!(permissions.len(), 1);
    assert_eq!(workflow["permissions"]["contents"].as_str(), Some("read"));
    let branches = workflow["on"]["push"]["branches"].as_vec().unwrap();
    assert_eq!(branches, &[Yaml::String("main".to_string())]);
    assert!(text.contains("\n  pull_request:\n") && !text.contains("pull_request_target"));
    let build = &workflow["jobs"]["documentation"];
    assert!(build["permissions"].is_badvalue());
    let checkout = &steps(build)[0]["with"]["persist-credentials"];
    assert_eq!(checkout.as_bool(), Some(false));
    let deploy = &workflow["jobs"]["deploy"];
    assert_eq!(deploy["permissions"].as_hash().unwrap().len(), 2);
    assert_eq!(deploy["permissions"]["pages"].as_str(), Some("write"));
    assert_eq!(deploy["permissions"]["id-token"].as_str(), Some("write"));
    let condition = deploy["if"].as_str().unwrap();
    assert!(condition.contains("refs/heads/main") && condition.contains("pull_request"));
    assert_eq!(deploy["environment"]["name"].as_str(), Some("github-pages"));
    assert_eq!(deploy["needs"].as_str(), Some("documentation"));
    assert!(!text.contains("enablement"));
    for step in steps(build).iter().chain(steps(deploy)) {
        if let Some(action) = step["uses"].as_str() {
            let revision = action.split('@').nth(1).unwrap();
            assert_eq!(revision.len(), 40, "{action}");
            assert!(revision.chars().all(|c| c.is_ascii_hexdigit()), "{action}");
        }
    }
}
