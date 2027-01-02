//! Contract of the scientific reference index `docs/references.md`.
//!
//! Every algorithm, local search operator and experiment appears on the page; every entry cites a
//! source or says that none exists; local papers carry their hash and licence; module headers
//! point at existing sections; machine-generated proposals are never presented as literature.

use crate::common::{project, read};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

const PAGE: &str = "docs/references.md";
const PAPERS: &str = "docs/references/papers";
const CORE: &str = "engines/rust/rko-core/src";
const ALGORITHMS: [&str; 17] = [
    "acor",
    "brkga",
    "brkga_cs",
    "de",
    "eda",
    "eils",
    "ga",
    "grasp",
    "ils",
    "ipr",
    "lns",
    "multi_start",
    "pso",
    "sa",
    "ts",
    "vns",
    "../local_search",
];
const EXPERIMENTS: [&str; 22] = [
    "benchmarks/engines/priority_decoder_study.py",
    "benchmarks/engines/surrogate_seed_study.py",
    "benchmarks/engines/mlp_surrogate.py",
    "benchmarks/engines/neural_adapter_study.py",
    "benchmarks/engines/neural_key_adapter.py",
    "benchmarks/engines/coupled_key_distribution.py",
    "benchmarks/engines/packing_problems.py",
    "benchmarks/engines/priority_scorer.py",
    "benchmarks/engines/learned_priority_study.py",
    "benchmarks/engines/decoder_form_study.py",
    "benchmarks/engines/form_study.py",
    "benchmarks/engines/form_decision.py",
    "benchmarks/engines/solver_run.py",
    "benchmarks/engines/tsp_problems.py",
    "benchmarks/engines/tsp_decoder_form_study.py",
    "benchmarks/engines/report_sink.py",
    "benchmarks/engines/tsp_quantile_study.py",
    "benchmarks/engines/tsp_learned_study.py",
    "benchmarks/engines/shake_sensitivity_study.py",
    "benchmarks/quantile/codec.py",
    "benchmarks/quantile/study.py",
    "benchmarks/quantile/confirm.py",
];
const PROPOSALS: [&str; 3] = [
    "Neural Decoders for Automatic Random-Key Optimization",
    "RKO-SR",
    "Decoder-aware convergence bounds for random-key metaheuristics",
];

type Sections = BTreeMap<String, BTreeMap<String, String>>;

fn modules() -> Vec<String> {
    let path = |name: &str| match name.strip_prefix("../") {
        Some(name) => format!("{CORE}/{name}.rs"),
        None => format!("{CORE}/mh/{name}.rs"),
    };
    ALGORITHMS.into_iter().map(path).collect()
}

fn slug(heading: &str) -> String {
    let kept = |c: &char| c.is_alphanumeric() || matches!(c, '_' | '-') || c.is_whitespace();
    let text: String = heading.chars().filter(kept).collect();
    text.trim().to_lowercase().replace(char::is_whitespace, "-")
}

fn sections() -> Sections {
    let mut groups = Sections::new();
    let (mut group, mut entry) = (String::new(), String::new());
    for line in read(PAGE).lines() {
        if let Some(name) = line.strip_prefix("## ") {
            (group, entry) = (name.trim().to_string(), String::new());
            groups.entry(group.clone()).or_default();
        } else if let Some(name) = line.strip_prefix("### ") {
            entry = name.trim().to_string();
            groups
                .entry(group.clone())
                .or_default()
                .insert(entry.clone(), String::new());
        } else if !entry.is_empty() {
            let body = groups
                .get_mut(&group)
                .and_then(|group| group.get_mut(&entry));
            *body.unwrap() += &format!("{line}\n");
        }
    }
    groups
}

fn anchors() -> BTreeSet<String> {
    let page = read(PAGE);
    let headings = page.lines().filter_map(|line| {
        line.strip_prefix("### ")
            .or_else(|| line.strip_prefix("## "))
    });
    headings.map(slug).collect()
}

fn cited<'t>(text: &'t str, mark: &str) -> Vec<&'t str> {
    let end = |c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-'));
    let anchors = text
        .split(mark)
        .skip(1)
        .map(|rest| rest.split(end).next().unwrap());
    anchors.filter(|anchor| !anchor.is_empty()).collect()
}

#[test]
fn the_page_is_linked_from_navigation_and_index() {
    for path in ["docs/SUMMARY.md", "docs/index.md"] {
        assert!(read(path).contains("references.md"), "{path}");
    }
}

#[test]
fn every_algorithm_and_experiment_is_listed() {
    let page = read(PAGE);
    for path in modules() {
        assert!(project().join(&path).is_file(), "{path}");
        let name = path.rsplit('/').next().unwrap();
        assert!(page.contains(name), "{path}");
    }
    for path in EXPERIMENTS {
        assert!(page.contains(&format!("`{path}`")), "{path}");
    }
}

#[test]
fn every_backticked_repository_path_exists() {
    let page = read(PAGE);
    let roots = [
        "src",
        "benchmarks",
        "examples",
        "engines",
        "docs",
        "tests",
        "tools",
    ];
    let mut checked = 0;
    for code in page
        .split('`')
        .filter(|code| !code.contains(char::is_whitespace))
    {
        let Some((root, rest)) = code.split_once('/') else {
            continue;
        };
        if roots.contains(&root) && !rest.is_empty() {
            let path = code.split('#').next().unwrap();
            assert!(project().join(path).exists(), "{code}");
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn every_entry_cites_a_source_or_says_none_exists() {
    let sections = sections();
    for group in [
        "Algorithms",
        "Shared components",
        "Learning components",
        "Convergence",
    ] {
        let entries = &sections[group];
        assert!(!entries.is_empty(), "{group}");
        for (heading, body) in entries {
            let sourced = body.contains("https://") || body.contains("No published reference");
            assert!(sourced, "{group}/{heading}");
        }
    }
}

#[test]
fn links_use_https_and_dois_are_well_formed() {
    let page = read(PAGE);
    assert!(!page.contains("http://"));
    for doi in page.split("https://doi.org/").skip(1) {
        let doi = doi.split(char::is_whitespace).next().unwrap();
        let (registrant, suffix) = doi.split_once('/').unwrap_or_else(|| panic!("{doi}"));
        let digits = registrant
            .strip_prefix("10.")
            .unwrap_or_else(|| panic!("{doi}"));
        let numeric = digits.chars().all(|c| c.is_ascii_digit());
        assert!(
            numeric && (4..=9).contains(&digits.len()) && suffix.len() > 1,
            "{doi}"
        );
    }
}

#[test]
fn proposals_are_labelled_unpublished_and_machine_generated() {
    let body: String = sections()["Unpublished proposals"]
        .values()
        .cloned()
        .collect();
    for required in PROPOSALS
        .iter()
        .chain(&["machine-generated", "not peer reviewed"])
    {
        assert!(body.contains(required), "{required}");
    }
    assert!(!body.contains("https://"));
}

#[test]
fn local_papers_carry_their_hash_and_a_redistribution_licence() {
    let page = read(PAGE);
    let mut checked = 0;
    for entry in std::fs::read_dir(project().join(PAPERS)).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|extension| extension != "pdf") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(b"%PDF-"), "{name}");
        assert!(
            page.contains(&format!("{:x}", Sha256::digest(&bytes))),
            "{name}"
        );
        let line = page.lines().find(|line| line.contains(&name)).unwrap();
        assert!(line.contains("CC BY 4.0"), "{name}");
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn module_headers_point_at_existing_sections() {
    let anchors = anchors();
    for path in modules()
        .into_iter()
        .chain([format!("{CORE}/qlearning.rs")])
    {
        let source = read(&path);
        let found = cited(&source, "docs/references.md, section ");
        assert!(!found.is_empty(), "{path}");
        for anchor in found {
            assert!(anchors.contains(anchor), "{path}: {anchor}");
        }
    }
}

#[test]
fn every_anchor_link_into_the_page_resolves() {
    let anchors = anchors();
    let page = read(PAGE);
    let internal = cited(&page, "](#");
    assert!(!internal.is_empty());
    for anchor in internal {
        assert!(anchors.contains(anchor), "{anchor}");
    }
    let documents = std::fs::read_dir(project().join("docs")).unwrap();
    let mut paths: Vec<String> = documents
        .map(|entry| format!("docs/{}", entry.unwrap().file_name().to_string_lossy()))
        .filter(|path| path.ends_with(".md"))
        .collect();
    paths.push("benchmarks/README.md".to_string());
    for path in paths {
        for anchor in cited(&read(&path), "references.md#") {
            assert!(anchors.contains(anchor), "{path}: {anchor}");
        }
    }
}
