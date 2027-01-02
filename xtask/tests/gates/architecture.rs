//! Positive and negative fixtures of the architecture contract.
//!
//! Each case generates a small repository of dependency-free crates with the layers of this one,
//! applies one mutation and runs the gate with the real Cargo and `rustc`. No case needs the
//! network or a registry crate.

use crate::common;
use crate::common::Scratch;
use xtask::architecture::ArchitectureGate;
use xtask::architecture::contract::Contract;

const CORE: &str = "engines/rust/rko-core";
const CLI: &str = "engines/rust/rko-cli";
const PROBLEM: &str = "examples/native-demo";
const RESEARCH: &str = "research/reference";
const VERIFY: &str = "examples/native-demo/src/verify.rs";
const TO_CORE: [(&str, &str); 1] = [("rko-core", "../../engines/rust/rko-core")];

const CONTRACT: &str = r#"
version = 1

[layers]
core = { root = "engines/", may_depend_on = [] }
cli = { root = "engines/", may_depend_on = [] }
problem = { root = "examples/", may_depend_on = ["core"], module_boundaries = true }
research = { root = "research/", may_depend_on = ["core"], isolated = true }

[[package]]
path = "engines/rust/rko-core"
layer = "core"

[[package]]
path = "engines/rust/rko-cli"
layer = "cli"

[[package]]
path = "examples/native-demo"
layer = "problem"
dependencies = ["normal rko-core path:engines/rust/rko-core"]

[package.modules]
instance = "examples/native-demo/src/instance.rs"
decoder = "examples/native-demo/src/decoder.rs"
objective = "examples/native-demo/src/objective.rs"
verify = "examples/native-demo/src/verify.rs"

[[package]]
path = "research/reference"
layer = "research"
dependencies = ["normal rko-core path:engines/rust/rko-core"]

[[boundary]]
rule = "verifier-independence"
modules = ["instance", "verify"]

[[exception]]
package = "engines/rust/rko-cli"
reason = "The scaffold embeds the example."
files = ["examples/native-demo/src/decoder.rs"]
"#;

const SOURCES: [(&str, &str); 8] = [
    ("engines/rust/rko-core/src/lib.rs", "//! Core.\n"),
    (
        "engines/rust/rko-cli/src/main.rs",
        "//! CLI.\nfn main() {\n    print!(\"{}\", \
         include_str!(\"../../../../examples/native-demo/src/decoder.rs\"));\n}\n",
    ),
    (
        "examples/native-demo/src/lib.rs",
        "//! Problem.\npub mod decoder;\npub mod instance;\npub mod objective;\npub mod verify;\n",
    ),
    (
        "examples/native-demo/src/instance.rs",
        "//! Instance.\n/// Data.\npub struct Instance;\n",
    ),
    (
        "examples/native-demo/src/decoder.rs",
        "//! Decoder.\n/// Decodes.\npub fn decode() {}\n",
    ),
    (
        "examples/native-demo/src/objective.rs",
        "//! Objective.\n/// Scores.\npub fn score() {}\n",
    ),
    (
        VERIFY,
        "//! Verifier.\n/// Checks.\npub fn verify(_: &crate::instance::Instance) {}\n",
    ),
    ("research/reference/src/lib.rs", "//! Reference.\n"),
];

fn conforming() -> Scratch {
    let scratch = Scratch::new(&SOURCES);
    scratch.write("architecture.toml", CONTRACT);
    scratch.write(".gitignore", "target/\n");
    manifest(&scratch, CORE, "rko-core", &[]);
    manifest(&scratch, CLI, "rko-cli", &[]);
    manifest(&scratch, PROBLEM, "rko-demo", &TO_CORE);
    manifest(&scratch, RESEARCH, "reference", &TO_CORE);
    scratch
}

fn manifest(scratch: &Scratch, path: &str, name: &str, dependencies: &[(&str, &str)]) {
    let mut text = format!(
        "[workspace]\n[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
         [dependencies]\n"
    );
    for (name, path) in dependencies {
        text += &format!("{name} = {{ path = \"{path}\" }}\n");
    }
    scratch.write(&format!("{path}/Cargo.toml"), &text);
}

fn run(scratch: &Scratch) -> xtask::Result<Vec<String>> {
    let found = ArchitectureGate::new(&scratch.repository)?.run()?;
    Ok(found.iter().map(ToString::to_string).collect())
}

fn violations(scratch: &Scratch) -> Vec<String> {
    for path in scratch.repository.files().unwrap() {
        if path.ends_with("Cargo.toml") {
            let lock = ["generate-lockfile", "--offline", "--manifest-path", &path];
            let output = scratch.repository.output("cargo", &lock).unwrap();
            assert!(output.status.success(), "{path}");
        }
    }
    run(scratch).unwrap()
}

fn expect(found: &[String], violation: &str) {
    assert!(
        found.iter().any(|item| item == violation),
        "{violation} not in {found:#?}"
    );
}

#[test]
fn a_conforming_repository_passes() {
    let scratch = conforming();
    assert_eq!(violations(&scratch), [""; 0]);
    let (status, output) = scratch.xtask(&["architecture"]);
    assert_eq!(status, 0, "{output}");
    assert!(
        output.contains("Checked: 4 packages, 1 boundary crates"),
        "{output}"
    );
}

#[test]
fn the_core_depends_on_neither_the_cli_nor_a_problem() {
    for (name, path) in [("rko-cli", CLI), ("rko-demo", PROBLEM)] {
        let scratch = conforming();
        scratch.write(&format!("{CLI}/src/lib.rs"), "//! CLI library.\n");
        if path == PROBLEM {
            manifest(&scratch, PROBLEM, "rko-demo", &[]);
            scratch.write(VERIFY, "//! Verifier.\n");
        }
        manifest(
            &scratch,
            CORE,
            "rko-core",
            &[(name, &format!("../../../{path}"))],
        );
        let violation =
            format!("rule=layer-direction source={CORE} target={path} file={CORE}/Cargo.toml");
        expect(&violations(&scratch), &violation);
    }
}

#[test]
fn the_verifier_uses_neither_the_decoder_nor_the_objective() {
    for (module, function) in [("decoder", "decode"), ("objective", "score")] {
        let scratch = conforming();
        let reuse = format!("/// Reuses.\npub fn reuse() {{ crate::{module}::{function}() }}\n");
        scratch.append(VERIFY, &reuse);
        let found = violations(&scratch);
        assert!(!found.is_empty());
        for violation in &found {
            assert!(
                violation.starts_with("rule=verifier-independence"),
                "{violation}"
            );
        }
        assert!(found[0].contains(module) && found[0].contains(&format!("file={VERIFY}:")));
    }
}

#[test]
fn the_verifier_cannot_include_the_decoder_source() {
    let scratch = conforming();
    let copy = "/// Copy.\npub const COPY: &str = include_str!(\"decoder.rs\");\n";
    scratch.append(VERIFY, copy);
    let decoder = format!("{PROBLEM}/src/decoder.rs");
    let violation =
        format!("rule=verifier-independence source={PROBLEM} target={decoder} file={decoder}");
    assert_eq!(violations(&scratch), [violation]);
}

#[test]
fn a_new_package_and_its_edge_need_entries() {
    let scratch = conforming();
    manifest(&scratch, "extra", "extra", &[]);
    scratch.write("extra/src/lib.rs", "//! Extra.\n");
    manifest(&scratch, CORE, "rko-core", &[("extra", "../../../extra")]);
    let found = violations(&scratch);
    let edge = format!("source={CORE} target=normal extra path:extra file={CORE}/Cargo.toml");
    expect(&found, &format!("rule=unauthorized-dependency {edge}"));
    expect(
        &found,
        "rule=undeclared-package source=extra target=extra file=extra/Cargo.toml",
    );
}

#[test]
fn a_product_package_cannot_depend_on_research() {
    let scratch = conforming();
    manifest(
        &scratch,
        CLI,
        "rko-cli",
        &[("reference", "../../../research/reference")],
    );
    let violation =
        format!("rule=research-isolation source={CLI} target={RESEARCH} file={CLI}/Cargo.toml");
    expect(&violations(&scratch), &violation);
}

#[test]
fn no_exception_authorizes_research_sources() {
    let scratch = conforming();
    let file = format!("{RESEARCH}/src/lib.rs");
    let leak = format!("/// Leak.\npub const LEAK: &str = include_str!(\"../../../../{file}\");\n");
    scratch.append(&format!("{CORE}/src/lib.rs"), &leak);
    let exception =
        format!("[[exception]]\npackage = \"{CORE}\"\nreason = \"No.\"\nfiles = [\"{file}\"]\n");
    scratch.append("architecture.toml", &exception);
    let violation = format!("rule=research-isolation source={CORE} target={file} file={file}");
    expect(&violations(&scratch), &violation);
}

#[test]
fn a_source_of_another_package_needs_an_exception() {
    let scratch = conforming();
    let include = "#[path = \"../../../../examples/native-demo/src/decoder.rs\"]\nmod decoder;\n";
    scratch.append(&format!("{CORE}/src/lib.rs"), include);
    let file = format!("{PROBLEM}/src/decoder.rs");
    let violation = format!("rule=unauthorized-source source={CORE} target={file} file={file}");
    assert_eq!(violations(&scratch), [violation]);
}

#[test]
fn unused_allowances_and_exceptions_fail() {
    let scratch = conforming();
    scratch.write(&format!("{CLI}/src/main.rs"), "//! CLI.\nfn main() {}\n");
    manifest(&scratch, RESEARCH, "reference", &[]);
    assert_eq!(
        violations(&scratch),
        [
            format!(
                "rule=stale-allowance source={RESEARCH} target=normal rko-core path:{CORE} \
                 file=architecture.toml"
            ),
            format!(
                "rule=stale-exception source={CLI} target={PROBLEM}/src/decoder.rs \
                 file=architecture.toml"
            ),
        ]
    );
}

#[test]
fn a_boundary_names_existing_modules() {
    let scratch = conforming();
    let contract = CONTRACT.replace("modules = [\"instance\"", "modules = [\"reader\"");
    scratch.write("architecture.toml", &contract);
    let violation =
        format!("rule=missing-module source={PROBLEM} target=reader file=architecture.toml");
    assert_eq!(violations(&scratch), [violation]);
}

#[test]
fn a_package_that_does_not_compile_fails() {
    let scratch = conforming();
    scratch.append(&format!("{CORE}/src/lib.rs"), "fn broken( {}\n");
    let manifest = format!("{CORE}/Cargo.toml");
    let violation = format!("rule=build source={manifest} target=cargo check file={manifest}");
    expect(&violations(&scratch), &violation);
}

#[test]
fn an_unsound_contract_is_rejected() {
    let error = |text: &str| Contract::parse(text).err().unwrap().to_string();
    let exception =
        "[[exception]]\npackage = \"engines/rust/rko-core\"\nreason = \" \"\nfiles = []\n";
    assert!(error(&format!("{CONTRACT}{exception}")).contains("reason"));
    assert!(error(&CONTRACT.replace("version = 1", "version = 2")).contains("version"));
    assert!(error(&CONTRACT.replace("layer = \"cli\"", "layer = \"x\"")).contains("unknown layer"));
    for (entry, field) in [
        ("[[boundary]]\nrule = \"r\"\n", "modules"),
        (
            "[[boundary]]\nrule = \"r\"\nmodules = \"input\"\n",
            "modules",
        ),
        ("[layers.x]\nroot = \"x/\"\n", "may_depend_on"),
        (
            "[layers.x]\nroot = \"x/\"\nmay_depend_on = []\nisolated = \"true\"\n",
            "isolated",
        ),
        (
            "[layers.x]\nroot = \"x/\"\nmay_depend_on = []\nmodule_boundaries = 1\n",
            "module_boundaries",
        ),
    ] {
        let message = error(&format!("{CONTRACT}{entry}"));
        assert!(message.contains(&format!("`{field}`")), "{message}");
    }
    let message = error("version = 1\nboundary = \"none\"\n[layers]\n");
    assert!(message.contains("`boundary`"), "{message}");
}

#[test]
fn a_stale_lock_file_stops_the_gate() {
    let scratch = conforming();
    violations(&scratch);
    manifest(&scratch, CLI, "rko-cli", &[("rko-core", "../rko-core")]);
    assert!(
        run(&scratch)
            .unwrap_err()
            .to_string()
            .contains("cargo metadata")
    );
}

#[test]
fn the_committed_contract_keeps_its_invariants() {
    let contract = Contract::parse(&common::read("architecture.toml")).unwrap();
    let layers = &contract.layers;
    assert!(layers["core"].may_depend_on.is_empty() && layers["cli"].may_depend_on.is_empty());
    assert!(layers["research"].isolated && layers["benchmark"].isolated);
    assert!(layers["problem"].module_boundaries);
    for (rule, modules) in [
        (
            "verifier-independence",
            &["input", "instance", "verify"][..],
        ),
        ("decoder-independence", &["input", "instance", "decoder"]),
        (
            "objective-independence",
            &["input", "instance", "verify", "objective"],
        ),
        ("reader-independence", &["input", "instance"]),
    ] {
        let boundary = contract
            .boundaries
            .iter()
            .find(|boundary| boundary.rule == rule);
        assert_eq!(boundary.unwrap().modules, modules, "{rule}");
    }
}
