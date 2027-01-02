//! Contract of the structure and comment ratchet.
//!
//! Limits are strict without a baseline, recorded debt may stay but never grow, and tightening only
//! lowers recorded values.

use crate::common::Scratch;
use xtask::lexer::tokenize;
use xtask::quality::{QualityGate, STRUCTURE_BASELINE, Snapshot};
use xtask::ratchet::read_json;
use xtask::repository::Source;
use xtask::structure::{Function, functions};

fn measure(text: &str) -> Vec<Function> {
    functions(&tokenize(text))
}

fn complexity(body: &str) -> u64 {
    let found = measure(&format!("fn work() {{ {body} }}"));
    assert_eq!(found.len(), 1, "{body}");
    found[0].complexity
}

fn with_parameters(count: usize) -> String {
    let list: Vec<String> = (0..count).map(|index| format!("a{index}: i32")).collect();
    format!("fn work({}) -> i32 {{\n    0\n}}\n", list.join(", "))
}

fn violations(scratch: &Scratch) -> Vec<String> {
    let snapshot = Snapshot::of(&scratch.repository.sources().unwrap());
    let gate = QualityGate::new(&scratch.repository).unwrap();
    gate.violations(&snapshot).unwrap()
}

fn recorded(scratch: &Scratch) -> serde_json::Value {
    read_json(&scratch.root().join(STRUCTURE_BASELINE)).unwrap()
}

fn record(scratch: &Scratch, key: &str, parameters: u64) {
    let document = format!(
        r#"{{"files": {{}}, "functions": {{"{key}": {{"parameter_count": {parameters}}}}}, "version": 1}}"#
    );
    scratch.write(STRUCTURE_BASELINE, &document);
}

#[test]
fn every_branch_construct_counts_once() {
    for (body, expected) in [
        ("x();", 1),
        ("if a { b() } else { c() }", 2),
        ("if a { b() } else if c { d() } else { e() }", 3),
        ("for x in y {} while z {}", 3),
        ("loop { break; }", 1),
        ("a && b || c;", 3),
        ("let x = y()?;", 2),
        ("let Some(x) = y else { return };", 2),
        ("if (if a { b } else { c }) { d() } else { e() }", 3),
        ("match x { A => 1, B => 2, _ => 3 };", 3),
        (
            "match x { A if y => { 1 } _ => match z { C => 1, _ => 2 } };",
            4,
        ),
        ("run(|| 1); let f = || 2; a.map(|x| x);", 1),
        ("a(b || c);", 2),
        ("match matches!(x, 1 if y) { A => 1, B => 2, _ => 3 };", 4),
        (
            "match matches! { x, 1 if y } { A => 1, B => 2, _ => 3 };",
            4,
        ),
        ("match unsafe { y() } { A => 1, B => 2, _ => 3 };", 3),
        (
            "match { let z = P { a }; z } { A => 1, B => 2, _ => 3 };",
            3,
        ),
        ("match if y { 1 } else { 2 } { A => 1, _ => 2 };", 3),
        ("if matches!(x, 1 if y) { a() } else { b() }", 3),
        ("let s = \"if a && b { for }\"; /* if && || */", 1),
    ] {
        assert_eq!(complexity(body), expected, "{body}");
    }
}

#[test]
fn code_lines_exclude_blanks_and_comments_but_include_literals() {
    let text =
        "fn work() {\n\n    // note\n    /* two\n       lines */\n    let s = \"a\n b\n c\";\n}\n";
    assert_eq!(measure(text)[0].code_lines, 5);
}

#[test]
fn nested_functions_and_bodiless_declarations_are_kept_apart() {
    let text = "trait T { fn a(&self) -> [u8; 2]; fn b(&self) { if x {} } }\n\
                type F = fn(u8) -> u8;\n\
                fn outer() { fn inner() { if a {} if b {} } if c {} }\n";
    let found: Vec<(String, u64)> = measure(text)
        .into_iter()
        .map(|function| (function.name, function.complexity))
        .collect();
    let expected = [("b", 2), ("inner", 3), ("outer", 2)];
    assert_eq!(
        found,
        expected.map(|(name, value)| (name.to_string(), value))
    );
}

#[test]
fn a_const_argument_is_not_a_function_body() {
    let text = "trait T { fn a() -> P<{ 1 }>; }\n\
                fn b() -> P<{ 1 }> { if x {} }\n\
                fn c<U>() where U: V, { if x {} }\n\
                fn d() -> ! { if x {} }\n\
                trait U { fn e() -> !; }\n";
    let found: Vec<(String, u64)> = measure(text)
        .into_iter()
        .map(|function| (function.name, function.complexity))
        .collect();
    let expected = [("b", 2), ("c", 3), ("d", 2)];
    assert_eq!(
        found,
        expected.map(|(name, value)| (name.to_string(), value))
    );
}

#[test]
fn parameters_ignore_generics_and_trailing_commas() {
    for (signature, expected) in [
        ("fn f()", 0),
        ("fn f(&self, a: u8,)", 2),
        ("fn f<T: P<<A as B>::C>, U: Fn(u8)>(a: T, b: U, c: u8)", 3),
        (
            "fn f<'a, T: Fn(u8, u8) -> u8>(a: &'a T, b: HashMap<K, V>)",
            2,
        ),
        (
            "fn f(a: &mut [f64; 3], b: std::io::Error) -> Result<(), E> where E: X",
            2,
        ),
    ] {
        let found = measure(&format!("{signature} {{}}"));
        assert_eq!(found[0].parameters, expected, "{signature}");
    }
}

#[test]
fn lexer_classifies_quotes_and_raw_strings() {
    let text = r###"'a 'b' '\'' b'{' "}\"" r#"{"}"# br"\" r#fn /* /* } */ */ 1.5e-3 0..2 x.0"###;
    let found: Vec<&str> = tokenize(text).iter().map(|token| token.text).collect();
    let expected = [
        "'a",
        "'b'",
        r"'\''",
        "b'{'",
        r#""}\"""#,
        r##"r#"{"}"#"##,
        r#"br"\""#,
        "r#fn",
        "/* /* } */ */",
        "1.5e-3",
        "0",
        "..",
        "2",
        "x",
        ".",
        "0",
    ];
    assert_eq!(found, expected);
}

#[test]
fn limits_are_strict_without_a_baseline() {
    let branches = "    if a { b() }\n".repeat(10);
    let lines = "    let x = 1;\n".repeat(99);
    let scratch = Scratch::new(&[
        ("src/parameters.rs", &with_parameters(7)),
        ("src/branches.rs", &format!("fn work() {{\n{branches}}}\n")),
        ("src/function.rs", &format!("fn work() {{\n{lines}}}\n")),
        ("src/file.rs", &"const X: i32 = 1;\n".repeat(601)),
        ("src/allowed.rs", &with_parameters(6)),
    ]);
    assert_eq!(
        violations(&scratch),
        [
            "src/file.rs: 601 lines exceeds 600",
            "src/branches.rs::work: cyclomatic_complexity=11 exceeds 10",
            "src/function.rs::work: nloc=101 exceeds 100",
            "src/parameters.rs::work: parameter_count=7 exceeds 6",
        ]
    );
    let (status, output) = scratch.xtask(&["quality"]);
    assert_eq!(status, 1);
    assert!(output.contains("parameter_count=7 exceeds 6"));
}

#[test]
fn tests_vendored_code_and_ignored_files_are_not_measured() {
    let heavy = with_parameters(9);
    let scratch = Scratch::new(&[
        ("pkg/test_things.rs", &heavy),
        ("pkg/tests/helpers.rs", &heavy),
        ("vendor/lib.rs", &heavy),
        ("benchmarks/run.rs", &heavy),
        ("ignored.rs", &heavy),
        (".gitignore", "ignored.rs\n"),
        ("real.rs", &with_parameters(2)),
    ]);
    let sources = scratch.repository.sources().unwrap();
    let paths: Vec<&str> = sources.iter().map(|source| source.path.as_str()).collect();
    assert_eq!(paths, ["real.rs"]);
    assert_eq!(scratch.xtask(&["quality"]).0, 0);
}

#[test]
fn recorded_debt_may_stay_but_not_grow_or_spread() {
    let scratch = Scratch::new(&[
        ("legacy.rs", &with_parameters(8)),
        ("other.rs", &with_parameters(2)),
    ]);
    record(&scratch, "legacy.rs::work", 8);
    assert!(violations(&scratch).is_empty());
    scratch.write("legacy.rs", &with_parameters(9));
    assert_eq!(
        violations(&scratch),
        ["legacy.rs::work: parameter_count=9 exceeds 8"]
    );
    scratch.write("legacy.rs", &with_parameters(8));
    scratch.write("other.rs", &with_parameters(7));
    assert_eq!(
        violations(&scratch),
        ["other.rs::work: parameter_count=7 exceeds 6"]
    );
}

#[test]
fn tightening_lowers_values_and_never_admits_debt() {
    let scratch = Scratch::new(&[
        ("a.rs", &with_parameters(7)),
        ("b.rs", &with_parameters(11)),
    ]);
    record(&scratch, "a.rs::work", 9);
    let (status, output) = scratch.xtask(&["quality"]);
    assert_eq!(status, 1, "{output}");
    assert_eq!(scratch.xtask(&["quality", "--tighten"]).0, 0);
    let functions = serde_json::json!({"a.rs::work": {"parameter_count": 7}});
    assert_eq!(recorded(&scratch)["functions"], functions);
    scratch.write("b.rs", "");
    scratch.write("a.rs", &with_parameters(6));
    assert!(scratch.xtask(&["quality"]).1.contains("run --tighten"));
    scratch.write("a.rs", &with_parameters(10));
    assert_eq!(scratch.xtask(&["quality", "--tighten"]).0, 0);
    assert_eq!(recorded(&scratch)["functions"], functions);
}

#[test]
fn tightening_keeps_the_lower_file_length() {
    let scratch = Scratch::new(&[("a.rs", &"const X: i32 = 1;\n".repeat(650))]);
    let document = r#"{"files": {"a.rs": 700, "gone.rs": 900}, "functions": {}, "version": 1}"#;
    scratch.write(STRUCTURE_BASELINE, document);
    assert!(violations(&scratch).is_empty());
    assert_eq!(scratch.xtask(&["quality", "--tighten"]).0, 0);
    assert_eq!(
        recorded(&scratch)["files"],
        serde_json::json!({"a.rs": 650})
    );
}

#[test]
fn same_named_functions_have_their_own_keys() {
    let text = "impl A { fn run() {} }\nimpl B { fn run() {} }\n".to_string();
    let path = "twins.rs".to_string();
    let snapshot = Snapshot::of(&[Source { path, text }]);
    let keys: Vec<&String> = snapshot.functions.keys().collect();
    assert_eq!(keys, ["twins.rs::run", "twins.rs::run#2"]);
}

#[test]
fn comment_volume_is_limited_and_documentation_is_not_counted() {
    let notes = "    // note\n".repeat(9);
    let code = "    x();\n".repeat(20);
    let scratch = Scratch::new(&[
        ("chatty.rs", &format!("fn talk() {{\n{notes}{code}}}\n")),
        ("quiet.rs", "fn quiet() {\n    /// Doc.\n    struct S;\n}\n"),
        (
            "inline.rs",
            &format!("fn f() {{\n    a(); // {}\n}}\n", "x".repeat(121)),
        ),
    ]);
    assert_eq!(
        violations(&scratch),
        [
            "chatty.rs::talk: comment_lines=9 exceeds 8",
            "chatty.rs::talk: max_consecutive_comments=9 exceeds 5",
            "inline.rs::f: max_inline_comment_chars=121 exceeds 120",
        ]
    );
}

#[test]
fn python_cannot_return_to_the_measured_tree() {
    let scratch = Scratch::new(&[("tools/gate.py", "x = 1\n"), ("tests/test_a.py", "x = 1\n")]);
    let found = violations(&scratch);
    assert_eq!(found.len(), 1);
    assert!(found[0].starts_with("tools/gate.py: "));
}
