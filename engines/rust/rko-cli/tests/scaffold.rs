//! Tests of `rko new` and of the commands documented in the authoring skill.
//!
//! Objective:
//! - Prove that a scaffolded package equals the tested example and works on its own.
//!
//! Technical approach:
//! - Run the built executable in fresh directories outside the repository and compare the
//!   result with `examples/native-*`; run the shell blocks of `SKILL.md` as written.
//!
//! Flow (pseudocode):
//! 1. Scaffold a family.
//! 2. Compare its files, or build, test, solve and verify it.
//! 3. Replace its decoder with a wrong one and check that no result is accepted.
//!
//! Important criteria:
//! - The end-to-end test needs Cargo and the locked `serde` crates, never Python or an LLM.
//!
//! Inputs/Outputs:
//! - Input: the repository sources.
//! - Output: test verdicts.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::process::Output;

/// Family, example directory and package name of every template.
const FAMILIES: [(&str, &str, &str); 2] = [
    ("knapsack", "native-knapsack", "rko-knapsack"),
    ("tsp", "native-tsp", "rko-tsp"),
];
/// Path by which an example refers to the common files of the Knapsack example.
const COMMON_REFERENCE: &str = "../native-knapsack/";

/// Temporary directory removed at the end of a test.
struct Workspace(PathBuf);

impl Workspace {
    /// Creates an empty directory outside the repository.
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("rko-cli-{}-{name}", std::process::id()));
        fs::create_dir(&path).unwrap();
        assert!(!path.starts_with(root()), "{}", path.display());
        Self(path)
    }

    /// Runs `rko` inside the directory with space-separated arguments.
    fn rko(&self, arguments: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rko"))
            .args(arguments.split(' ').filter(|item| !item.is_empty()))
            .current_dir(&self.0)
            .output()
            .unwrap()
    }

    /// Scaffolds a package linked to the core of this checkout and returns its files.
    fn package(&self, name: &str, family: &str) -> BTreeMap<String, String> {
        let output = Command::new(env!("CARGO_BIN_EXE_rko"))
            .args(["new", name, "--family", family, "--core-path"])
            .arg(core())
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        files(&self.0.join(name))
    }
}

impl Drop for Workspace {
    /// Removes the directory.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Repository root.
fn root() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    root.canonicalize().unwrap()
}

/// Core package of this checkout.
fn core() -> PathBuf {
    root().join("engines/rust/rko-core")
}

/// Text files of a package by relative path, without its build output.
fn files(directory: &Path) -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    let mut pending = vec![directory.to_path_buf()];
    while let Some(current) = pending.pop() {
        for entry in fs::read_dir(current).unwrap() {
            let path = entry.unwrap().path();
            let relative = path.strip_prefix(directory).unwrap();
            if relative == Path::new("target") {
                continue;
            }
            if path.is_dir() {
                pending.push(path);
            } else {
                let name = relative.to_str().unwrap().replace('\\', "/");
                found.insert(name, fs::read_to_string(&path).unwrap());
            }
        }
    }
    found
}

/// Checks a failure with `code` and returns its diagnostic.
fn failure(output: Output, code: i32) -> String {
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn copies_every_file_of_the_tested_examples() {
    let workspace = Workspace::new("copies");
    let common = files(&root().join("examples/native-knapsack"));
    for (family, example, package) in FAMILIES {
        let mut expected = files(&root().join("examples").join(example));
        let mut created = workspace.package("zz-mine", family);
        fs::remove_dir_all(workspace.0.join("zz-mine")).unwrap();
        assert_eq!(created.remove(".gitignore").unwrap(), "/target/\n");
        for name in ["Cargo.toml", "Cargo.lock"] {
            expected.remove(name).unwrap();
            let content = created.remove(name).unwrap();
            assert!(!content.contains(package), "{content}");
            assert!(!content.contains(COMMON_REFERENCE), "{content}");
        }
        for (name, content) in &common {
            let is_module = name == "build.rs" || name.starts_with("src/");
            if is_module && !expected.contains_key(name) {
                expected.insert(name.clone(), content.clone());
            }
        }
        for content in expected.values_mut() {
            let lines = content.split_inclusive('\n');
            let own = lines.filter(|line| !line.contains(COMMON_REFERENCE));
            *content = own.collect::<String>().replace(package, "zz-mine");
        }
        assert_eq!(created, expected);
    }
}

#[test]
fn keeps_the_command_line_tests_identical() {
    let [first, second] = FAMILIES.map(|(_, example, package)| {
        let files = files(&root().join("examples").join(example));
        files["tests/cli.rs"].replace(package, "NAME")
    });
    assert_eq!(first, second);
}

#[test]
fn pins_a_commit_in_the_manifest_and_the_lock() {
    let workspace = Workspace::new("pins");
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let output = workspace.rko(&format!("new aa --family tsp --core-rev {revision}"));
    assert!(output.status.success(), "{output:?}");
    let created = files(&workspace.0.join("aa"));
    let url = "https://github.com/MarcosPTProenca/rko-solver";
    let dependency = format!("rko-core = {{ git = \"{url}\", rev = \"{revision}\" }}\n");
    assert!(created["Cargo.toml"].contains(&dependency));
    let source = format!("source = \"git+{url}?rev={revision}#{revision}\"\n\n");
    assert!(created["Cargo.lock"].contains(&source));
    let names: Vec<&str> = created["Cargo.lock"]
        .lines()
        .filter(|line| line.starts_with("name = "))
        .collect();
    assert!(names.is_sorted(), "{names:?}");
    assert_eq!(names[0], "name = \"aa\"");
}

#[test]
fn rejects_wrong_requests_without_writing() {
    let workspace = Workspace::new("rejects");
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let long = "a".repeat(41);
    let rest = format!("--family tsp --core-rev {revision}");
    for (arguments, code, reason) in [
        ("".to_owned(), 2, "a command is required"),
        ("make".to_owned(), 2, "unknown command"),
        (format!("new {rest}"), 2, "new needs a directory"),
        ("new mine --family tsp".to_owned(), 2, "exactly one of"),
        (format!("new mine {rest} --core-path /x"), 2, "exactly one"),
        (format!("new mine {rest} --family tsp"), 2, "given twice"),
        (format!("new mine {rest} --force"), 2, "unknown argument"),
        ("new mine --family".to_owned(), 2, "needs a value"),
        (format!("new mine --core-rev {revision}"), 2, "is required"),
        (
            "new mine --family sat --core-path /x".to_owned(),
            2,
            "unknown family",
        ),
        (
            "new mine --family tsp --core-path .".to_owned(),
            1,
            "not the rko-core",
        ),
        (
            "new mine --family tsp --core-rev main".to_owned(),
            1,
            "40-digit",
        ),
        (format!("new Mine {rest}"), 1, "directory name"),
        (format!("new 1mine {rest}"), 1, "directory name"),
        (format!("new {long} {rest}"), 1, "directory name"),
        (format!("new serde {rest}"), 1, "reserved"),
        (format!("new rko-core {rest}"), 1, "reserved"),
        (format!("new problem-package {rest}"), 1, "reserved"),
        (format!("new absent/mine {rest}"), 1, "cannot create"),
    ] {
        let message = failure(workspace.rko(&arguments), code);
        assert!(message.contains(reason), "{arguments}: {message}");
        assert_eq!(message.contains("usage:"), code == 2, "{arguments}");
    }
    assert!(files(&workspace.0).is_empty());
}

#[test]
fn never_overwrites_an_existing_directory() {
    let workspace = Workspace::new("overwrites");
    fs::create_dir(workspace.0.join("mine")).unwrap();
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let output = workspace.rko(&format!("new mine --family tsp --core-rev {revision}"));
    assert!(failure(output, 1).contains("cannot create"));
    assert!(files(&workspace.0).is_empty());
}

#[cfg(target_os = "linux")]
#[test]
fn reports_failed_writes_without_leaving_a_package() {
    let workspace = Workspace::new("partial");
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let limited = |limit: &str, target: &str| {
        let command = format!(
            "trap '' XFSZ; {limit} \"$0\" new mine --family tsp --core-rev {revision} {target}"
        );
        let mut shell = Command::new("sh");
        shell.args(["-c", &command, env!("CARGO_BIN_EXE_rko")]);
        failure(shell.current_dir(&workspace.0).output().unwrap(), 1)
    };
    let message = limited("ulimit -f 4;", "");
    assert!(message.contains("cannot write 'mine/"), "{message}");
    assert!(!workspace.0.join("mine").exists());
    let message = limited("", "> /dev/full");
    assert!(message.contains("cannot write to standard"), "{message}");
}

#[test]
fn prints_help_with_exit_zero() {
    let output = Workspace::new("help").rko("new --help");
    assert!(output.status.success());
    assert!(output.stdout.starts_with(b"usage:"));
}

/// The skill, run by a shell instead of an agent.
#[cfg(unix)]
mod skill {
    use super::*;

    /// Decoders that keep the interface but ignore the constraint.
    const FLAWED: [&str; 2] = [
        "use crate::instance::Instance;
#[derive(Default)]
pub struct Scratch {}
pub fn decode(_: &Instance, _: &[f64], _: &mut Scratch, selected: &mut [bool]) {
    selected.fill(true);
}
",
        "use crate::instance::Instance;
#[derive(Default)]
pub struct Scratch {}
pub fn decode(_: &Instance, _: &[f64], _: &mut Scratch, tour: &mut [usize]) {
    tour.fill(0);
}
",
    ];

    /// Content of the skill file.
    fn text() -> String {
        fs::read_to_string(root().join("skills/rko-problem/SKILL.md")).unwrap()
    }

    /// Runs a script with the variables the skill documents.
    fn shell(directory: &Path, script: &str, family: &str, instance: &str) -> Output {
        let binary = Path::new(env!("CARGO_BIN_EXE_rko")).parent().unwrap();
        let path = std::env::var("PATH").unwrap();
        Command::new("sh")
            .args(["-euc", script])
            .current_dir(directory)
            .env_remove("CARGO_TARGET_DIR")
            .env("PATH", format!("{}:{path}", binary.display()))
            .env("CARGO_PROFILE_RELEASE_LTO", "false")
            .env("NAME", "my-problem")
            .env("FAMILY", family)
            .env("RKO", root())
            .env("INSTANCE", instance)
            .output()
            .unwrap()
    }

    #[test]
    fn has_portable_metadata() {
        let text = text();
        let metadata = text.split("---\n").nth(1).unwrap();
        assert!(metadata.contains("name: rko-problem\n"));
        let description = metadata
            .lines()
            .find_map(|line| line.strip_prefix("description: "))
            .unwrap();
        assert!((1..=1024).contains(&description.len()));
        assert!(!description.contains(": "));
    }

    /// Checks the documents left by the commands of the skill.
    fn check_result(output: Output, package: &Path) {
        assert!(output.status.success(), "{output:?}");
        let output = String::from_utf8(output.stdout).unwrap();
        assert!(output.contains("\"status\":\"verified\""), "{output}");
        let solution = fs::read_to_string(package.join("solution.json")).unwrap();
        for expected in [
            "\"status\":\"ok\"",
            "\"evaluations\":{\"initialization\":0,\"per_search\":[2000,2000],\"total\":4000}",
        ] {
            assert!(solution.contains(expected), "{solution}");
        }
    }

    /// Checks that a solve with a flawed decoder reports no solution, for the right reason.
    fn check_rejection(output: Output, family: &str) {
        if family == "tsp" {
            let error = failure(output, 1);
            assert!(error.contains("city 1 visited twice"), "{error}");
        } else {
            let document = String::from_utf8(output.stdout).unwrap();
            assert!(document.contains("\"status\":\"no_result\""), "{document}");
            assert!(document.contains("\"selected\":null"), "{document}");
        }
    }

    #[test]
    fn commands_build_solve_and_verify_both_families() {
        let text = text();
        let blocks = text.split("```bash\n").skip(1);
        let script: String = blocks.map(|b| b.split("```").next().unwrap()).collect();
        assert_eq!(script.matches("cargo ").count(), 3, "{script}");
        let instances = ["instances/tiny.json", "instances/tiny.tsp"];
        for (((family, _, _), instance), flawed) in FAMILIES.iter().zip(instances).zip(FLAWED) {
            let workspace = Workspace::new(&format!("skill-{family}"));
            let package = workspace.0.join("my-problem");
            check_result(shell(&workspace.0, &script, family, instance), &package);
            fs::write(package.join("src/decoder.rs"), flawed).unwrap();
            let build = "cargo build --release --locked --quiet";
            assert!(shell(&package, build, family, instance).status.success());
            let solve = "target/release/$NAME solve --instance $INSTANCE --max-evaluations 100";
            check_rejection(shell(&package, solve, family, instance), family);
        }
    }
}
