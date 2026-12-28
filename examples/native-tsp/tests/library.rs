//! Library tests of the TSP package.
//!
//! Objective:
//! - Check reader, decoder, objective, verifier and solve behaviour.
//!
//! Technical approach:
//! - Small literal instances, seeded random keys, an exhaustive optimum of the tiny fixture
//!   computed from its own copy of the numbers and a grid whose optimum is known.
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
use rko_core::tsp::Tsp;
use std::io::Read;
use std::path::Path;

/// Three cities at the corners of a 3-4-5 triangle.
const TRIANGLE: &str = "NAME : tri
TYPE : TSP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
1 0 0
2 3 0
3 0 4
EOF
";

/// Coordinates of `tiny.tsp`, copied so the oracle reads no package code.
const TINY: [(i32, i32); 8] = [
    (12, 40),
    (55, 8),
    (31, 27),
    (60, 45),
    (4, 9),
    (38, 52),
    (22, 5),
    (47, 30),
];

/// Loads a fixture from `instances/`.
fn fixture(name: &str) -> PackageProblem {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("instances");
    PackageProblem::new(load(&root.join(name)).unwrap())
}

/// The triangle instance.
fn triangle() -> Instance {
    Instance::parse(TRIANGLE.as_bytes()).unwrap()
}

/// Shortest completion of a partial tour of `TINY` that starts at city zero, with its order.
fn exhaustive(tour: &mut Vec<usize>, length: i64) -> (i64, Vec<usize>) {
    let leg = |from: usize, to: usize| {
        let (dx, dy) = (TINY[from].0 - TINY[to].0, TINY[from].1 - TINY[to].1);
        f64::from(dx * dx + dy * dy).sqrt().round() as i64
    };
    let last = tour[tour.len() - 1];
    if tour.len() == TINY.len() {
        return (length + leg(last, 0), tour.clone());
    }
    let mut best = (i64::MAX, Vec::new());
    for city in 1..TINY.len() {
        if !tour.contains(&city) {
            tour.push(city);
            best = best.min(exhaustive(tour, length + leg(last, city)));
            tour.pop();
        }
    }
    best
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
fn reads_the_documented_subset() {
    let data = triangle();
    assert_eq!(data.name(), "tri");
    assert_eq!(data.distance(0, 1), 3);
    assert_eq!(data.distance(0, 2), 4);
    assert_eq!(data.distance(2, 1), 5);
    let loose = TRIANGLE
        .replace("1 0 0\n2 3 0\n", "\n2  3.0 0\n 1 0 0e0\n")
        .replace("NAME : tri", "COMMENT : a : b\nCOMMENT\nNAME: tri")
        .replace("EOF\n", "");
    let data = Instance::parse(loose.as_bytes()).unwrap();
    assert_eq!(data.coordinates(), triangle().coordinates());
}

#[test]
fn rejects_unsupported_features() {
    for (from, to) in [
        ("EUC_2D", "GEO"),
        ("TYPE : TSP", "TYPE : ATSP"),
        ("EOF", "FIXED_EDGES_SECTION\n1 2\n-1\nEOF"),
        (
            "DIMENSION : 3",
            "DIMENSION : 3\nEDGE_WEIGHT_FORMAT : FULL_MATRIX",
        ),
        ("NODE_COORD_SECTION", "EDGE_WEIGHT_SECTION"),
        ("EOF", "EOF\nTOUR_SECTION"),
    ] {
        let text = TRIANGLE.replace(from, to);
        let error = Instance::parse(text.as_bytes()).unwrap_err();
        let in_header = !from.contains("EOF");
        assert_eq!(
            matches!(error, InstanceError::Unsupported(_)),
            in_header,
            "{error}"
        );
        assert_eq!(
            matches!(error, InstanceError::Malformed(_)),
            !in_header,
            "{error}"
        );
    }
}

#[test]
fn rejects_malformed_and_invalid_data_for_the_right_reason() {
    for (from, to, reason) in [
        (TRIANGLE, "", "NODE_COORD_SECTION is missing"),
        ("NAME : tri\n", "", "NAME is missing"),
        ("NAME : tri", "NAME : ", "NAME needs exactly one value"),
        (
            "NAME : tri",
            "NAME : a\nNAME : b",
            "NAME needs exactly one value",
        ),
        (
            "DIMENSION : 3",
            "DIMENSION : 4",
            "3 coordinates, DIMENSION is 4",
        ),
        ("DIMENSION : 3", "DIMENSION : 2", "DIMENSION must be"),
        ("DIMENSION : 3", "DIMENSION : 2001", "DIMENSION must be"),
        ("DIMENSION : 3", "DIMENSION : -3", "DIMENSION must be"),
        ("DIMENSION : 3", "DIMENSION : three", "DIMENSION must be"),
        ("2 3 0", "2 3", "line 7: expected 'id x y'"),
        ("2 3 0", "2 3 0 0", "line 7: expected 'id x y'"),
        ("2 3 0", "2 3 y", "line 7: expected 'id x y'"),
        ("2 3 0", "-2 3 0", "line 7: expected 'id x y'"),
        ("2 3 0", "2 NaN 0", "city 2: coordinate"),
        ("2 3 0", "2 3 inf", "city 2: coordinate"),
        ("2 3 0", "2 3 1000001", "city 2: coordinate"),
        ("2 3 0", "0 3 0", "city id 0 is not"),
        ("2 3 0", "4 3 0", "city id 4 is not"),
        ("2 3 0", "1 3 0", "duplicate city id 1"),
        ("EOF\n", "EOF\n4 1 1\n", "content after EOF"),
    ] {
        let text = TRIANGLE.replace(from, to);
        let error = Instance::parse(text.as_bytes()).unwrap_err().to_string();
        assert!(error.contains(reason), "{to}: {error}");
    }
    assert!(matches!(
        Instance::parse(b"NAME : \xff"),
        Err(InstanceError::Invalid(_))
    ));
}

#[test]
fn accepts_boundary_sizes_and_coordinates() {
    let far = TRIANGLE.replace("2 3 0", "2 1000000 -1000000");
    let data = Instance::parse(far.as_bytes()).unwrap();
    assert_eq!(data.distance(0, 1), 1_414_214);
    let nodes: String = (1..=2_000).map(|id| format!("{id} {id} 0\n")).collect();
    let text = TRIANGLE
        .replace("DIMENSION : 3", "DIMENSION : 2000")
        .replace("1 0 0\n2 3 0\n3 0 4\n", &nodes);
    let data = Instance::parse(text.as_bytes()).unwrap();
    assert_eq!(data.distance(1_999, 0), 1_999);
}

#[test]
fn stops_reading_after_the_limit() {
    let mut source = std::io::repeat(b' ').take(1_000);
    assert!(read_bounded(&mut source, 10).is_err());
    assert_eq!(source.limit(), 989);
    assert_eq!(read_bounded(&b"0123456789"[..], 10).unwrap(), b"0123456789");
}

#[test]
fn decodes_ties_and_boundary_keys_deterministically() {
    let problem = PackageProblem::new(triangle());
    let last = 1.0_f64.next_down();
    for (keys, expected) in [
        ([0.5, 0.5, 0.5], [0, 1, 2]),
        ([0.0, 0.0, 0.0], [0, 1, 2]),
        ([last, 0.0, last], [1, 0, 2]),
        ([0.9, 0.5, 0.1], [2, 1, 0]),
    ] {
        problem.with_decision(&keys, |tour| assert_eq!(tour, expected));
    }
}

#[test]
fn random_and_boundary_keys_always_decode_to_verified_claims() {
    let problem = fixture("grid36.tsp");
    let reference = Tsp::new(problem.instance().coordinates());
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
        assert_eq!(cost, claim.length as f64);
        assert_eq!(problem.evaluate(&keys), cost);
        assert_eq!(reference.evaluate(&keys), cost);
    }
}

#[test]
fn verifies_and_rejects_claims() {
    let data = triangle();
    let claim = |tour: &[u64], length| Claim {
        tour: tour.to_vec(),
        length,
    };
    assert_eq!(objective::length(&data, &[0, 1, 2]), 12);
    assert_eq!(verify(&data, &claim(&[1, 2, 3], 12)), Ok(()));
    assert_eq!(verify(&data, &claim(&[3, 2, 1], 12)), Ok(()));
    for (tour, length, error) in [
        (&[1, 2, 4][..], 12, VerifyError::UnknownCity(4)),
        (&[0, 1, 2], 12, VerifyError::UnknownCity(0)),
        (&[1, 2, u64::MAX], 12, VerifyError::UnknownCity(u64::MAX)),
        (&[1, 2, 1], 6, VerifyError::RepeatedCity(1)),
        (&[1, 2, 3, 1], 12, VerifyError::RepeatedCity(1)),
        (
            &[1, 2],
            6,
            VerifyError::MissingCities {
                visited: 2,
                cities: 3,
            },
        ),
        (
            &[1, 2, 3],
            11,
            VerifyError::Mismatch {
                claimed: 11,
                actual: 12,
            },
        ),
    ] {
        assert_eq!(verify(&data, &claim(tour, length)), Err(error));
    }
}

#[test]
fn reports_no_result_without_a_witness() {
    let problem = PackageProblem::new(triangle());
    let mut outcome = bounded(&problem, 1, 0);
    outcome.witness = None;
    let document = report::solution(problem.instance(), &Settings::default(), &outcome, 0.0);
    assert_eq!(document["status"], "no_result");
    for field in ["feasible", "tour", "length"] {
        assert!(document[field].is_null(), "{field}");
    }
    let bytes = document.to_string();
    assert!(report::saved_claim(problem.instance(), bytes.as_bytes()).is_err());
}

#[test]
fn never_fabricates_a_witness() {
    let problem = PackageProblem::new(triangle());
    for cost in [f64::INFINITY, f64::NAN] {
        assert!(witness(&problem, &[], cost).unwrap().is_none());
    }
    assert!(witness(&problem, &[0.1, 0.2, 0.3], 11.0).is_err());
}

#[test]
fn tiny_fixture_respects_the_exhaustive_optimum() {
    let (optimum, order) = exhaustive(&mut vec![0], 0);
    assert_eq!(optimum, 198);
    let problem = fixture("tiny.tsp");
    let mut keys = vec![0.0; order.len()];
    for (place, &city) in order.iter().enumerate() {
        keys[city] = place as f64 / 8.0;
    }
    assert_eq!(problem.evaluate(&keys), optimum as f64);
    let claim = bounded(&problem, 1, 1).witness.unwrap();
    assert!(claim.length >= optimum as u64);
}

#[test]
fn solves_both_sizes_within_the_evaluation_budget() {
    for (name, optimum) in [("tiny.tsp", 198), ("grid36.tsp", 360)] {
        let problem = fixture(name);
        let outcome = bounded(&problem, 2, 3);
        assert_eq!(outcome.result.workers, 2);
        for report in &outcome.result.reports {
            assert_eq!(report.evaluations, 2_000);
            assert_eq!(report.stop.label(), "max_evaluations");
        }
        let claim = outcome.witness.unwrap();
        assert_eq!(verify(problem.instance(), &claim), Ok(()));
        assert!(claim.length >= optimum);
    }
}

#[test]
fn repeats_single_worker_runs() {
    let problem = fixture("grid36.tsp");
    let first = bounded(&problem, 1, 11);
    let second = bounded(&problem, 1, 11);
    assert_eq!(first.result.best_keys, second.result.best_keys);
    assert_eq!(first.witness, second.witness);
    let other = bounded(&problem, 1, 12);
    assert_ne!(first.result.best_keys, other.result.best_keys);
}

#[test]
fn stops_at_the_time_limit_and_rejects_bad_settings() {
    let problem = fixture("grid36.tsp");
    let settings = Settings {
        time_limit: 0.2,
        ..Settings::default()
    };
    let outcome = solve(&problem, &settings).unwrap();
    assert!(outcome.solve_seconds < 5.0);
    for report in &outcome.result.reports {
        assert_eq!(report.stop.label(), "time_limit");
    }
    let bad = Settings {
        time_limit: f64::NAN,
        ..settings
    };
    assert!(solve(&problem, &bad).is_err());
}
