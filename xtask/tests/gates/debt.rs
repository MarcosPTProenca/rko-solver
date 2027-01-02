//! Contract of the duplication, dead-code and aggregate debt counters.

use crate::common::Scratch;
use xtask::dead_code::candidates;
use xtask::debt::{BASELINE, Counts, exceeding, lowered};
use xtask::duplication::clones;
use xtask::ratchet::read_json;
use xtask::repository::Source;

fn source(path: &str, text: &str) -> Source {
    Source {
        path: path.to_string(),
        text: text.to_string(),
    }
}

fn block(names: std::ops::Range<usize>) -> String {
    names
        .map(|index| format!("    let value{index} = input + {index} * 2;\n"))
        .collect()
}

fn counts(value: u64) -> Counts {
    Counts::from([("duplicate_clones".to_string(), value)])
}

#[test]
fn repeated_code_is_one_clone_whatever_its_indentation() {
    let first = source("a.rs", &format!("fn a() {{\n{}}}\n", block(0..12)));
    let indented = block(0..12).replace("    ", "        ");
    let second = source("b.rs", &format!("fn b() {{\n    x();\n{indented}}}\n"));
    let found = clones(&[first, second]);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].copy, ("a.rs".to_string(), 2));
    assert_eq!(found[0].original, ("b.rs".to_string(), 3));
    assert!(found[0].lines >= 11);
}

#[test]
fn short_or_different_code_is_not_a_clone() {
    let short = block(0..5);
    let sources = [
        source("a.rs", &format!("{short}{}", block(20..30))),
        source("b.rs", &format!("{short}{}", block(40..50))),
    ];
    assert!(clones(&sources).is_empty());
    let one_line = block(0..12).replace('\n', " ");
    assert!(clones(&[source("a.rs", &one_line), source("b.rs", &one_line)]).is_empty());
}

#[test]
fn unnamed_public_items_are_candidates() {
    let library = source(
        "lib.rs",
        "pub fn used() {}\npub fn unused() {}\npub const LIMIT: u8 = 1;\npub struct Gone;\n\
         impl Display for Used {\n    fn fmt() {}\n    type Output = u8;\n}\n\
         impl Used {\n    pub fn lost() {}\n}\n\
         #[test]\nfn checks() {}\nfn main() {}\nconst _: u8 = 0;\n\
         #[global_allocator]\nstatic ALLOCATOR: A = A;\n\
         #[serde(default = \"fallback\")]\nfn fallback() {}\n",
    );
    let caller = source("tests/a.rs", "fn call() { used(); print!(\"{LIMIT}\"); }");
    let measured = [library];
    let found = candidates(&measured, &[source("lib.rs", &measured[0].text), caller]);
    assert_eq!(
        found,
        ["lib.rs:2: unused", "lib.rs:4: Gone", "lib.rs:10: lost"]
    );
}

#[test]
fn a_higher_ranked_bound_does_not_hide_an_inherent_method() {
    let text = "impl<F: for<'a> Fn(&'a u8)> Holder<F> { pub fn lost() {} }\n\
                impl<F: for<'a> Fn(&'a u8)> Display for Holder<F> { fn fmt() {} }";
    let sources = [source("a.rs", text)];
    assert_eq!(candidates(&sources, &sources), ["a.rs:1: lost"]);
}

#[test]
fn a_name_shared_by_two_dead_items_is_still_dead() {
    let sources = [
        source("a.rs", "fn twin() {}"),
        source("b.rs", "fn twin() {}"),
    ];
    assert_eq!(candidates(&sources, &sources).len(), 2);
}

#[test]
fn a_mention_in_a_comment_is_not_a_use() {
    let sources = [source("a.rs", "/// See [`gone`].\nfn gone() {}")];
    assert_eq!(candidates(&sources, &sources), ["a.rs:2: gone"]);
}

#[test]
fn counters_ratchet_down_only() {
    assert!(exceeding(&counts(2), &counts(2)).is_empty());
    let found = exceeding(&counts(3), &counts(2));
    assert_eq!(found, ["duplicate_clones: 3 exceeds baseline 2"]);
    assert_eq!(exceeding(&counts(1), &Counts::new()).len(), 1);
    assert_eq!(lowered(counts(1), &counts(2)), counts(1));
    assert_eq!(lowered(counts(3), &counts(2)), counts(2));
}

#[test]
fn command_reports_enforces_and_tightens() {
    let scratch = Scratch::new(&[("lib.rs", "pub fn unused() {}\n")]);
    let (status, output) = scratch.xtask(&["debt"]);
    assert_eq!(status, 1);
    assert!(
        output.contains("dead_code_candidates: 1 exceeds baseline 0"),
        "{output}"
    );
    assert!(output.contains("- lib.rs:1: unused"), "{output}");
    let recorded =
        r#"{"counts": {"dead_code_candidates": 2, "duplicate_clones": 4}, "version": 1}"#;
    scratch.write(BASELINE, recorded);
    assert_eq!(scratch.xtask(&["debt"]).0, 0);
    assert_eq!(scratch.xtask(&["debt", "--tighten"]).0, 0);
    let document = read_json(&scratch.root().join(BASELINE)).unwrap();
    assert_eq!(document["counts"]["dead_code_candidates"], 1);
    assert_eq!(document["counts"]["duplicate_clones"], 0);
}
