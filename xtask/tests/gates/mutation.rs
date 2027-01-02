//! Contract of the mutation score report.

use crate::common::Scratch;
use serde_json::{Value, json};
use xtask::mutation::{BASELINE, Counts, Floors, count, failures, raised};

fn outcome(file: &str, summary: &str) -> Value {
    json!({"scenario": {"Mutant": {"file": file}}, "summary": summary})
}

fn outcomes() -> Value {
    json!({"outcomes": [
        {"scenario": "Baseline", "summary": "Success"},
        outcome("a.rs", "CaughtMutant"),
        outcome("a.rs", "Timeout"),
        outcome("a.rs", "MissedMutant"),
        outcome("a.rs", "Unviable"),
        outcome("b.rs", "MissedMutant"),
    ]})
}

fn floors(values: &[(&str, u64)]) -> Floors {
    let named = values
        .iter()
        .map(|(file, floor)| (file.to_string(), *floor));
    named.collect()
}

#[test]
fn outcomes_are_counted_by_file() {
    let scores = count(&outcomes());
    let expected = Counts {
        killed: 2,
        survived: 1,
    };
    assert_eq!(scores["a.rs"], expected);
    assert_eq!(scores["b.rs"].score(), 0.0);
    assert_eq!(scores.len(), 2);
    assert!((expected.score() - 66.666).abs() < 0.01);
    assert_eq!(Counts::default().score(), 100.0);
}

#[test]
fn floors_fail_below_the_score_and_for_missing_files() {
    let scores = count(&outcomes());
    assert!(failures(&scores, &floors(&[("a.rs", 66), ("b.rs", 0)])).is_empty());
    assert_eq!(
        failures(&scores, &floors(&[("a.rs", 90), ("gone.rs", 10)])),
        [
            "a.rs: score 66.7% is below its floor of 90%",
            "gone.rs: missing from the results",
        ]
    );
}

#[test]
fn floors_only_rise() {
    let scores = count(&outcomes());
    let found = raised(&scores, floors(&[("a.rs", 50), ("gone.rs", 10)]));
    assert_eq!(found, floors(&[("a.rs", 61), ("b.rs", 0), ("gone.rs", 10)]));
    assert_eq!(raised(&scores, floors(&[("a.rs", 64)]))["a.rs"], 64);
}

#[test]
fn command_writes_floors_then_passes_and_fails() {
    let scratch = Scratch::new(&[("outcomes.json", &outcomes().to_string())]);
    let path = scratch.root().join("outcomes.json");
    let arguments = ["mutation", "--outcomes", path.to_str().unwrap()];
    let (status, output) = scratch.xtask(&arguments);
    assert_eq!(status, 1);
    assert!(output.contains("no recorded floors"), "{output}");
    assert_eq!(
        scratch.xtask(&[&arguments[..], &["--tighten"]].concat()).0,
        0
    );
    assert!(
        scratch
            .repository
            .read(BASELINE)
            .unwrap()
            .contains("\"a.rs\": 61")
    );
    let (status, output) = scratch.xtask(&arguments);
    assert_eq!(status, 0);
    assert!(output.contains("| a.rs | 2 | 1 | 66.7% |"), "{output}");
    assert!(output.contains("| **total** | 2 | 2 | 50.0% |"), "{output}");
    scratch.write(
        "outcomes.json",
        &outcomes()
            .to_string()
            .replace("CaughtMutant", "MissedMutant"),
    );
    assert_eq!(scratch.xtask(&arguments).0, 1);
    scratch.write("outcomes.json", "");
    assert_eq!(scratch.xtask(&arguments).0, 1);
    assert_eq!(scratch.xtask(&["mutation"]).0, 1);
}
