//! Repository automation, policy and distribution contracts.
//!
//! Hosted checks, dependency automation, contributor policy, the release scripts and the README
//! quickstart must agree with each other.

use crate::common::{project, read};
use std::collections::BTreeMap;
use yaml_rust2::{Yaml, YamlLoader};

fn yaml(path: &str) -> Yaml {
    let mut documents = YamlLoader::load_from_str(&read(path)).unwrap();
    documents.remove(0)
}

fn digits_after(text: &str, mark: &str) -> u32 {
    let rest = text.split(mark).nth(1).unwrap_or_else(|| panic!("{mark}"));
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().unwrap()
}

fn lock_directories(parent: &str) -> Vec<String> {
    let entries = std::fs::read_dir(project().join(parent)).unwrap();
    let mut found: Vec<String> = entries
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.path().join("Cargo.lock").is_file())
        .map(|entry| format!("/{parent}/{}", entry.file_name().to_string_lossy()))
        .collect();
    found.sort();
    found
}

#[test]
fn dependency_automation_covers_every_lock_without_rewriting_pins() {
    let config = yaml(".github/dependabot.yml");
    assert_eq!(config["version"].as_i64(), Some(2));
    let updates: BTreeMap<&str, &Yaml> = config["updates"]
        .as_vec()
        .unwrap()
        .iter()
        .map(|item| (item["package-ecosystem"].as_str().unwrap(), item))
        .collect();
    assert_eq!(
        updates.keys().copied().collect::<Vec<_>>(),
        ["cargo", "github-actions"]
    );
    let mut expected = vec!["/".to_string()];
    expected.extend(lock_directories("examples"));
    expected.extend(lock_directories("engines/rust"));
    let directories = updates["cargo"]["directories"].as_vec().unwrap();
    let directories: Vec<&str> = directories
        .iter()
        .map(|item| item.as_str().unwrap())
        .collect();
    assert_eq!(directories, expected);
    assert_eq!(updates["github-actions"]["directory"].as_str(), Some("/"));
    assert_eq!(
        updates["cargo"]["versioning-strategy"].as_str(),
        Some("lockfile-only")
    );
    for (ecosystem, item) in updates {
        assert_eq!(item["schedule"]["interval"].as_str(), Some("weekly"));
        assert!(item["cooldown"]["default-days"].as_i64().unwrap() >= 7);
        assert!(item["open-pull-requests-limit"].as_i64().unwrap() <= 3);
        assert!(!item["groups"].as_hash().unwrap().is_empty(), "{ecosystem}");
        let prefix = item["commit-message"]["prefix"].as_str().unwrap();
        let level = ["[L1]", "[L2]", "[L3]"]
            .iter()
            .find_map(|level| prefix.strip_prefix(level));
        let scope = level
            .and_then(|rest| rest.strip_prefix(" chore(deps-"))
            .unwrap();
        let scope = scope.strip_suffix(')').unwrap();
        assert!(!scope.is_empty() && scope.chars().all(|c| c.is_ascii_lowercase()));
    }
}

#[test]
fn the_pull_request_template_keeps_its_sections() {
    let text = read(".github/pull_request_template.md");
    let headings: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("## "))
        .collect();
    let expected = [
        "Why",
        "Summary",
        "Delivery type and scientific status",
        "Evidence",
        "Tests executed",
        "How to validate",
        "Merge risk",
        "Checklist",
    ];
    assert_eq!(headings, expected);
    for required in [
        "Reversal",
        "Blast radius",
        "NOT RUN",
        "[L1]",
        "[L2]",
        "[L3]",
    ] {
        assert!(text.contains(required), "{required}");
    }
}

#[test]
fn the_security_policy_states_scope_route_and_limits() {
    let text = read("SECURITY.md");
    for required in [
        "## Supported versions",
        "## Reporting a vulnerability",
        "## Scope",
        "docs/status.md",
    ] {
        assert!(text.contains(required), "{required}");
    }
    let text = text.to_lowercase();
    assert!(text.contains("private") && text.contains("do not"));
}

#[test]
fn the_documented_coverage_floor_is_the_enforced_one() {
    let enforced = digits_after(&read(".github/workflows/ci.yml"), "--fail-under-lines ");
    let guide = read("CONTRIBUTING.md");
    let guide = guide.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(guide.contains(&format!("at least {enforced} percent line coverage")));
    assert!(enforced >= 93);
}

#[test]
fn the_readme_quickstart_uses_the_native_workflow() {
    let text = read("README.md");
    let code = text.split("```bash\n").nth(1).unwrap();
    let code = code.split("```").next().unwrap();
    for command in [
        "cargo install --locked --path engines/rust/rko-cli",
        "rko new my-knapsack --family knapsack --core-path",
        "cargo test --release --locked",
        "cargo build --release --locked",
        "target/release/my-knapsack solve --instance instances/tiny.json",
    ] {
        assert!(code.contains(command), "{command}");
    }
    assert!(!text.contains("from rko_solver import"));
}

#[test]
fn the_committed_licence_inventory_names_its_generator() {
    let text = read("engines/NATIVE_THIRD_PARTY_LICENSES.txt");
    assert!(text.contains("Generated by `cargo xtask licenses`"));
}

#[cfg(target_os = "linux")]
mod release_scripts {
    use crate::common::{Scratch, project, read};
    use std::process::{Command, Output};

    fn run(script: &std::path::Path, arguments: &[&str]) -> Output {
        Command::new("sh")
            .arg(script)
            .args(arguments)
            .output()
            .unwrap()
    }

    #[test]
    fn missing_arguments_exit_with_the_usage_code() {
        for script in ["native_release.sh", "native_smoke.sh"] {
            let output = run(&project().join("tools").join(script), &[]);
            assert_eq!(output.status.code(), Some(2), "{script}");
            assert!(output.stderr.starts_with(b"usage:"), "{script}");
        }
    }

    #[test]
    fn a_release_refuses_pending_changes() {
        let script = read("tools/native_release.sh");
        let scratch = Scratch::new(&[("tools/native_release.sh", &script)]);
        let out = scratch.root().join("out");
        let script = scratch.root().join("tools/native_release.sh");
        let output = run(&script, &[out.to_str().unwrap()]);
        assert_eq!(output.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&output.stderr).contains("built from a commit"));
        assert!(!out.exists());
    }
}
