//! Library tests of the Knapsack package.
//!
//! Objective:
//! - Check reader, decoder, objective, verifier and solve behaviour.
//!
//! Technical approach:
//! - Small literal instances, seeded random keys and an exhaustive optimum of the tiny
//!   fixture computed from its own copy of the numbers.
//!
//! Flow (pseudocode):
//! 1. Build instances.
//! 2. Exercise one module at a time, then the whole solve.
//!
//! Important criteria:
//! - Runs are bounded by evaluation limits wherever determinism is asserted.
//!
//! Inputs/Outputs:
//! - Input: literal documents and the files in `instances/`.
//! - Output: test verdicts.

use problem_package::input::InstanceError;
use problem_package::input::load;
use problem_package::input::read_bounded;
use problem_package::instance::Instance;
use problem_package::objective;
use problem_package::problem::PackageProblem;
use problem_package::report;
use problem_package::solve::Settings;
use problem_package::solve::Solution;
use problem_package::solve::solve;
use problem_package::solve::witness;
use problem_package::verify::Claim;
use problem_package::verify::VerifyError;
use problem_package::verify::verify;
use rko_core::problem::Problem;
use rko_core::rng::Rng;
use std::io::Read;
use std::path::Path;

/// Builds a document from `(id, weight, profit)` triples.
fn document(capacity: u64, items: &[(&str, u64, u64)]) -> String {
    let items: Vec<String> = items
        .iter()
        .map(|(id, weight, profit)| {
            format!(r#"{{"id":"{id}","weight":{weight},"profit":{profit}}}"#)
        })
        .collect();
    format!(
        r#"{{"format_version":1,"capacity":{capacity},"items":[{}]}}"#,
        items.join(",")
    )
}

/// Parses a valid literal instance.
fn instance(capacity: u64, items: &[(&str, u64, u64)]) -> Instance {
    Instance::parse(document(capacity, items).as_bytes()).unwrap()
}

/// Loads a fixture from `instances/`.
fn fixture(name: &str) -> Instance {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("instances");
    load(&root.join(name)).unwrap()
}

/// Decodes keys into the indices of the selected items.
fn selected(problem: &PackageProblem, keys: &[f64]) -> Vec<usize> {
    problem.with_decision(keys, |mask| {
        (0..mask.len()).filter(|&index| mask[index]).collect()
    })
}

/// `(weight, profit)` of the items of `tiny.json`, copied so the oracle reads no package code.
const TINY: [(u64, u64); 10] = [
    (23, 92),
    (31, 57),
    (29, 49),
    (44, 68),
    (5, 60),
    (38, 43),
    (13, 67),
    (17, 84),
    (21, 87),
    (8, 72),
];

/// Best profit and one optimal subset of `TINY` for capacity 67, by enumerating every subset.
fn exhaustive() -> (u64, u32) {
    (0_u32..1 << TINY.len())
        .filter_map(|set| {
            let chosen = || (0..TINY.len()).filter(|i| set >> i & 1 == 1);
            let weight: u64 = chosen().map(|i| TINY[i].0).sum();
            (weight <= 67).then(|| (chosen().map(|i| TINY[i].1).sum(), set))
        })
        .max()
        .unwrap()
}

/// Solves with a fixed evaluation budget.
fn bounded(problem: &PackageProblem, threads: usize, seed: u64) -> Solution {
    let settings = Settings {
        seed,
        time_limit: 600.0,
        max_evaluations: Some(2_000),
        threads: Some(threads),
        ..Settings::default()
    };
    solve(problem, &settings).unwrap()
}

#[test]
fn rejects_malformed_documents() {
    let extra = r#"{"format_version":1,"capacity":1,"items":[],"x":1}"#;
    let extra_item =
        r#"{"format_version":1,"capacity":1,"items":[{"id":"a","weight":1,"profit":1,"x":1}]}"#;
    let negative =
        r#"{"format_version":1,"capacity":1,"items":[{"id":"a","weight":-1,"profit":1}]}"#;
    let fraction =
        r#"{"format_version":1,"capacity":1.5,"items":[{"id":"a","weight":1,"profit":1}]}"#;
    let missing = r#"{"format_version":1,"items":[]}"#;
    let duplicate = r#"{"format_version":1,"capacity":1,"capacity":2,"items":[]}"#;
    let array = r#"[1,1,[{"id":"a","weight":1,"profit":1}]]"#;
    let array_item = r#"{"format_version":1,"capacity":1,"items":[["a",1,1]]}"#;
    for text in [
        "", "{", "[]", extra, extra_item, negative, fraction, missing, duplicate, array, array_item,
    ] {
        let outcome = Instance::parse(text.as_bytes());
        assert!(
            matches!(outcome, Err(InstanceError::Malformed(_))),
            "{text}"
        );
    }
}

#[test]
fn rejects_invalid_data() {
    let long = "a".repeat(129);
    let half = 1_u64 << 52;
    let cases = [
        document(1, &[]),
        document(1, &[("", 1, 1)]),
        document(1, &[(&long, 1, 1)]),
        document(1, &[("a", 1, 1), ("a", 2, 2)]),
        document(1, &[("a", half, 1), ("b", half + 1, 1)]),
        document(1, &[("a", 1, half), ("b", 1, half + 1)]),
        document(1, &[("a", u64::MAX, 1), ("b", 2, 1)]),
        document(1, &[("a", 1, 1)]).replace("\"format_version\":1", "\"format_version\":2"),
    ];
    for text in cases {
        let outcome = Instance::parse(text.as_bytes());
        assert!(matches!(outcome, Err(InstanceError::Invalid(_))), "{text}");
    }
}

#[test]
fn enforces_item_limits_and_accepts_boundaries() {
    let many: Vec<String> = (0..100_001).map(|index| index.to_string()).collect();
    let items: Vec<(&str, u64, u64)> = many.iter().map(|id| (id.as_str(), 0, 0)).collect();
    assert!(Instance::parse(document(0, &items).as_bytes()).is_err());
    assert!(Instance::parse(document(0, &items[1..]).as_bytes()).is_ok());
    let long = "a".repeat(128);
    instance(0, &[(&long, 1 << 53, 1 << 53)]);
    assert!(matches!(
        load(Path::new("/nonexistent")),
        Err(InstanceError::Io(_))
    ));
}

#[test]
fn stops_reading_after_the_limit() {
    let mut source = std::io::repeat(b' ').take(1_000);
    assert!(read_bounded(&mut source, 10).is_err());
    assert_eq!(source.limit(), 989);
    assert_eq!(read_bounded(&b"0123456789"[..], 10).unwrap(), b"0123456789");
}

#[test]
fn random_and_boundary_keys_always_decode_to_verified_claims() {
    let problem = PackageProblem::new(fixture("medium.json"));
    let mut rng = Rng::new(1);
    for round in 0..500 {
        let levels = [0.0, 0.5, 1.0_f64.next_down()];
        let keys: Vec<f64> = (0..problem.dimension())
            .map(|_| {
                if round % 2 == 0 {
                    rng.f64()
                } else {
                    levels[rng.below(3)]
                }
            })
            .collect();
        let (claim, cost) = problem.claim(&keys);
        assert_eq!(verify(problem.instance(), &claim), Ok(()));
        assert_eq!(cost, -(claim.profit as f64));
        assert_eq!(problem.evaluate(&keys), cost);
    }
}

#[test]
fn decodes_ties_and_boundary_keys_deterministically() {
    let items = [("a", 1, 1), ("b", 1, 2), ("c", 1, 3)];
    let problem = PackageProblem::new(instance(2, &items));
    assert_eq!(selected(&problem, &[0.5, 0.5, 0.5]), [0, 1]);
    assert_eq!(selected(&problem, &[0.0, 0.0, 0.0]), [0, 1]);
    assert_eq!(selected(&problem, &[0.0, 0.5, 0.999_999]), [1, 2]);
    let empty = PackageProblem::new(instance(0, &[("a", 1, 9), ("free", 0, 0)]));
    assert_eq!(selected(&empty, &[0.9, 0.1]), [1]);
}

#[test]
fn converts_maximization_and_penalizes_excess() {
    let data = instance(10, &[("a", 6, 100), ("b", 7, 200)]);
    assert_eq!(objective::cost(&data, &[false, false]), 0.0);
    assert_eq!(objective::cost(&data, &[true, false]), -100.0);
    assert_eq!(objective::cost(&data, &[true, true]), 3.0);
    let problem = PackageProblem::new(data);
    assert_eq!(problem.evaluate(&[0.1, 0.9]), -200.0);
}

#[test]
fn verifies_and_rejects_claims() {
    let data = instance(10, &[("a", 6, 100), ("b", 7, 200), ("c", 4, 5)]);
    let claim = |ids: &[&str], profit, weight| Claim {
        selected: ids.iter().map(|id| (*id).to_owned()).collect(),
        profit,
        weight,
    };
    assert_eq!(verify(&data, &claim(&["a", "c"], 105, 10)), Ok(()));
    assert_eq!(verify(&data, &claim(&[], 0, 0)), Ok(()));
    assert!(matches!(
        verify(&data, &claim(&["z"], 0, 0)),
        Err(VerifyError::UnknownId(_))
    ));
    assert!(matches!(
        verify(&data, &claim(&["c", "c"], 10, 8)),
        Err(VerifyError::DuplicateId(_))
    ));
    assert!(matches!(
        verify(&data, &claim(&["a", "b"], 300, 13)),
        Err(VerifyError::OverCapacity { .. })
    ));
    for wrong in [claim(&["a"], 101, 6), claim(&["a"], 100, 5)] {
        assert!(matches!(
            verify(&data, &wrong),
            Err(VerifyError::Mismatch { .. })
        ));
    }
}

#[test]
fn reports_no_result_without_a_witness() {
    let problem = PackageProblem::new(instance(1, &[("a", 1, 1)]));
    let mut outcome = bounded(&problem, 1, 0);
    outcome.witness = None;
    let document = report::solution(problem.instance(), &Settings::default(), &outcome, 0.0);
    assert_eq!(document["status"], "no_result");
    for field in ["feasible", "selected", "profit", "weight"] {
        assert!(document[field].is_null(), "{field}");
    }
    assert!(report::saved_claim(problem.instance(), document.to_string().as_bytes()).is_err());
}

#[test]
fn never_fabricates_a_witness() {
    let problem = PackageProblem::new(instance(1, &[("a", 1, 1)]));
    for cost in [f64::INFINITY, f64::NAN, 1.0] {
        assert!(witness(&problem, &[], cost).unwrap().is_none());
    }
    assert!(witness(&problem, &[0.5], -7.0).is_err());
}

#[test]
fn tiny_fixture_respects_the_exhaustive_optimum() {
    let data = fixture("tiny.json");
    let (optimum, set) = exhaustive();
    assert_eq!(optimum, 375);
    let keys: Vec<f64> = (0..data.items().len())
        .map(|i| if set >> i & 1 == 1 { 0.9 } else { 0.1 })
        .collect();
    let problem = PackageProblem::new(data);
    assert_eq!(problem.evaluate(&keys), -(optimum as f64));
    let claim = bounded(&problem, 1, 1).witness.unwrap();
    assert!(claim.profit <= optimum);
    assert_eq!(verify(problem.instance(), &claim), Ok(()));
}

#[test]
fn solves_both_sizes_within_the_evaluation_budget() {
    for name in ["tiny.json", "medium.json"] {
        let problem = PackageProblem::new(fixture(name));
        let outcome = bounded(&problem, 2, 3);
        assert_eq!(outcome.result.workers, 2);
        for report in &outcome.result.reports {
            assert_eq!(report.evaluations, 2_000);
            assert_eq!(report.stop.label(), "max_evaluations");
        }
        let claim = outcome.witness.unwrap();
        assert_eq!(verify(problem.instance(), &claim), Ok(()));
    }
}

#[test]
fn repeats_single_worker_runs() {
    let problem = PackageProblem::new(fixture("medium.json"));
    let first = bounded(&problem, 1, 11);
    let second = bounded(&problem, 1, 11);
    assert_eq!(first.result.best_keys, second.result.best_keys);
    assert_eq!(first.witness, second.witness);
    let other = bounded(&problem, 1, 12);
    assert_ne!(first.result.best_keys, other.result.best_keys);
}

#[test]
fn solves_a_single_item() {
    for (capacity, profit) in [(5, 7), (4, 0)] {
        let problem = PackageProblem::new(instance(capacity, &[("only", 5, 7)]));
        let claim = bounded(&problem, 2, 0).witness.unwrap();
        assert_eq!(claim.profit, profit);
    }
}

#[test]
fn stops_at_the_time_limit_and_rejects_bad_settings() {
    let problem = PackageProblem::new(fixture("medium.json"));
    let settings = Settings {
        time_limit: 0.2,
        ..Settings::default()
    };
    let outcome = solve(&problem, &settings).unwrap();
    assert!(outcome.solve_seconds < 5.0);
    for report in &outcome.result.reports {
        assert_eq!(report.stop.label(), "time_limit");
    }
    for time_limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let bad = Settings {
            time_limit,
            ..settings.clone()
        };
        assert!(solve(&problem, &bad).is_err());
    }
    let zero = Settings {
        max_evaluations: Some(0),
        ..settings
    };
    assert!(solve(&problem, &zero).is_err());
}
