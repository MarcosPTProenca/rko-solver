//! Contract of the Clippy function ratchet.

use crate::common;
use crate::common::Scratch;
use serde_json::{Value, json};
use xtask::ratchet::{Measurements, Metrics, Ratchet};
use xtask::rust_functions::{function_name, measure};

fn diagnostic(lint: &str, path: &str, line: usize, value: u64) -> Value {
    json!({
        "reason": "compiler-message",
        "message": {
            "message": format!("this function has a value of ({value}/10)"),
            "code": {"code": format!("clippy::{lint}")},
            "spans": [{"file_name": path, "line_start": line, "is_primary": true}],
        },
    })
}

fn measured(events: &[Value], source: &str) -> Measurements {
    measure(events, |_| Ok(source.to_string())).unwrap()
}

fn one(key: &str, metric: &str, value: u64) -> Measurements {
    Measurements::from([(
        key.to_string(),
        Metrics::from([(metric.to_string(), value)]),
    )])
}

#[test]
fn a_diagnostic_is_keyed_by_path_and_function() {
    let source = "fn small() {}\n\npub fn heavy(a: u8) {\n    let x = 1;\n}\n";
    let events = [diagnostic("too_many_lines", "src/lib.rs", 3, 129)];
    let expected = one("src/lib.rs::heavy", "too_many_lines", 129);
    assert_eq!(measured(&events, source), expected);
}

#[test]
fn repeated_diagnostics_keep_the_largest_value() {
    let events = [
        diagnostic("cognitive_complexity", "src\\a.rs", 1, 15),
        diagnostic("cognitive_complexity", "src/a.rs", 1, 13),
    ];
    let expected = one("src/a.rs::f", "cognitive_complexity", 15);
    assert_eq!(measured(&events, "fn f() {}\n"), expected);
}

#[test]
fn test_files_and_other_lints_are_ignored() {
    for path in [
        "src/tests.rs",
        "src/program/tests/runtime.rs",
        "src/decoder/tests_slice2.rs",
        "src/local_search_tests.rs",
    ] {
        let events = [diagnostic("too_many_arguments", path, 1, 7)];
        assert!(measured(&events, "fn f() {}\n").is_empty(), "{path}");
    }
    let events = [
        diagnostic("needless_return", "src/a.rs", 1, 1),
        json!({"reason": "build-finished"}),
    ];
    assert!(measured(&events, "fn f() {}\n").is_empty());
}

#[test]
fn a_line_without_a_declaration_names_no_function() {
    assert_eq!(function_name("const X: u8 = 1;\n", 1), None);
    let far = format!("fn f() {{\n{}", "    x();\n".repeat(6));
    assert_eq!(function_name(&far, 7), None);
    assert_eq!(function_name(&far, 6).as_deref(), Some("f"));
}

#[test]
fn recorded_debt_passes_at_its_value_and_fails_above_it() {
    let scratch = Scratch::new(&[(
        "baseline.json",
        r#"{"functions": {"src/a.rs::f": {"too_many_lines": 120}}, "version": 1}"#,
    )]);
    let limits = &[("too_many_arguments", 6), ("too_many_lines", 100)];
    let ratchet = Ratchet::load(scratch.root().join("baseline.json"), limits).unwrap();
    let violations = |measured: Measurements| ratchet.violations(&measured);
    assert!(violations(one("src/a.rs::f", "too_many_lines", 120)).is_empty());
    assert_eq!(
        violations(one("src/a.rs::f", "too_many_lines", 121)),
        ["src/a.rs::f: too_many_lines=121 exceeds 120"]
    );
    assert_eq!(
        violations(one("src/b.rs::g", "too_many_arguments", 7)),
        ["src/b.rs::g: too_many_arguments=7 exceeds 6"]
    );
}

#[test]
fn the_real_clippy_reports_and_the_baseline_tightens() {
    let arguments: Vec<String> = (0..7).map(|index| format!("a{index}: u8")).collect();
    let library = format!(
        "//! Crate.\n\n/// Heavy.\npub fn heavy({}) {{}}\n",
        arguments.join(", ")
    );
    let scratch = Scratch::new(&[
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        ),
        (
            "Cargo.lock",
            "version = 4\n\n[[package]]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        ("src/lib.rs", &library.replace("a0: u8", "_a: u8")),
        (
            "tools/rust-clippy/clippy.toml",
            &common::read("tools/rust-clippy/clippy.toml"),
        ),
    ]);
    let (status, output) = scratch.xtask(&["rust-functions"]);
    assert_eq!(status, 1, "{output}");
    assert!(
        output.contains("src/lib.rs::heavy: too_many_arguments=7 exceeds 6"),
        "{output}"
    );
    let path = ".quality/rust-function-baseline.json";
    let recorded =
        r#"{"functions": {"src/lib.rs::heavy": {"too_many_arguments": 9}}, "version": 1}"#;
    scratch.write(path, recorded);
    assert_eq!(scratch.xtask(&["rust-functions", "--tighten"]).0, 0);
    let text = scratch.repository.read(path).unwrap();
    assert!(text.contains("\"too_many_arguments\": 7"), "{text}");
    assert_eq!(scratch.xtask(&["rust-functions"]).0, 0);
}
