//! Correctness of the multiobjective spike on tiny enumerable fixtures.
//!
//! Objective:
//! - Check dominance filtering, duplicates, unsupported points, constraints, finite costs,
//!   budgets and determinism against an exact oracle.
//!
//! Technical approach:
//! - A three-item fixture with one unsupported point and a seeded twelve-item instance.
//!
//! Flow (pseudocode):
//! 1. Enumerate the exact front.
//! 2. Compare every component with it.
//!
//! Important criteria:
//! - Quality on tiny fixtures shows correctness only, never performance.
//!
//! Inputs/Outputs:
//! - Input: inline fixtures.
//! - Output: test results.

use rko_core::problem::Problem;
use rko_core::rng::Rng;
use rko_multiobjective::archive::Archive;
use rko_multiobjective::decomposition::Plan;
use rko_multiobjective::decomposition::decompose;
use rko_multiobjective::evaluator::Evaluator;
use rko_multiobjective::instance::Instance;
use rko_multiobjective::instance::InstanceError;
use rko_multiobjective::instance::Item;
use rko_multiobjective::instance::Objectives;
use rko_multiobjective::metrics::indicators;
use rko_multiobjective::nsga2::crowding;
use rko_multiobjective::nsga2::evolve;
use rko_multiobjective::nsga2::ranks;
use rko_multiobjective::oracle::exact_front;
use rko_multiobjective::oracle::supported;
use rko_multiobjective::scalarize::Rule;
use rko_multiobjective::scalarize::Scalarization;
use rko_multiobjective::scalarize::Scalarized;
use rko_multiobjective::verify::VerifyError;
use rko_multiobjective::verify::verify;

/// One item fits; `(2, 1)` is nondominated and below the line from `(0, 4)` to `(4, 0)`.
const UNSUPPORTED: &str = "3 2\n1\n1 4 0\n1 2 1\n1 0 4\n3\n4 0\n2 1\n0 4\n";

/// Plan of the tiny runs.
const PLAN: Plan = Plan {
    budget: 600,
    seed: 7,
    capacity: 64,
};

/// A seeded random instance small enough to enumerate.
fn random_instance(seed: u64) -> Instance {
    let mut rng = Rng::new(seed);
    let items: Vec<Item> = (0..12)
        .map(|_| Item {
            weight: 1 + rng.below(30) as u64,
            profit: [rng.below(40) as u64, rng.below(40) as u64],
        })
        .collect();
    let capacity = items.iter().map(|item| item.weight).sum::<u64>() / 2;
    Instance {
        capacity,
        items,
        reference: Vec::new(),
    }
}

/// Every subset of the fixture reachable through the decoder.
fn decoded_front(instance: &Instance, samples: usize) -> Vec<Objectives> {
    let evaluator = Evaluator::new(instance, 1 << 12);
    let mut rng = Rng::new(3);
    for _ in 0..samples {
        let keys: Vec<f64> = (0..instance.items.len()).map(|_| rng.f64()).collect();
        evaluator.evaluate(&keys);
    }
    evaluator.finish().archive.front()
}

/// The fixture parses, and its oracle front has exactly one unsupported point.
#[test]
fn oracle_separates_unsupported_points() {
    let instance = Instance::parse(UNSUPPORTED).unwrap();
    let front = exact_front(&instance).unwrap();
    assert_eq!(front, vec![[0, 4], [2, 1], [4, 0]]);
    assert_eq!(supported(&front), vec![[0, 4], [4, 0]]);
}

/// No positive weighted sum prefers the unsupported point; a Tchebycheff weight does.
#[test]
fn only_tchebycheff_selects_the_unsupported_point() {
    let instance = Instance::parse(UNSUPPORTED).unwrap();
    let front = exact_front(&instance).unwrap();
    let best = |scalarization: Scalarization| {
        *front
            .iter()
            .min_by(|&&a, &&b| scalarization.cost(a).total_cmp(&scalarization.cost(b)))
            .unwrap()
    };
    for index in 0..1001 {
        let weighted = Scalarization::spread(&instance, Rule::WeightedSum, index, 1001);
        assert_ne!(best(weighted), [2, 1]);
    }
    let middle = Scalarization::spread(&instance, Rule::Tchebycheff, 1, 3);
    assert_eq!(best(middle), [2, 1]);
}

/// Scalar runs recover the whole tiny front with Tchebycheff and only the hull otherwise.
#[test]
fn incumbent_archives_show_the_limitation() {
    let instance = Instance::parse(UNSUPPORTED).unwrap();
    let sum = decompose(&instance, Rule::WeightedSum, 3, PLAN).unwrap();
    let tchebycheff = decompose(&instance, Rule::Tchebycheff, 3, PLAN).unwrap();
    assert_eq!(sum.incumbents.front(), vec![[0, 4], [4, 0]]);
    assert_eq!(tchebycheff.incumbents.front(), vec![[0, 4], [2, 1], [4, 0]]);
    assert_eq!(sum.evaluated.front(), vec![[0, 4], [2, 1], [4, 0]]);
}

/// Every arm spends exactly its budget, witnesses included, and repeats bit for bit.
#[test]
fn budgets_are_total_and_runs_repeat() {
    let instance = random_instance(11);
    let first = decompose(&instance, Rule::Tchebycheff, 7, PLAN).unwrap();
    let second = decompose(&instance, Rule::Tchebycheff, 7, PLAN).unwrap();
    assert_eq!(first.evaluations, PLAN.budget);
    assert_eq!(first.evaluated.entries(), second.evaluated.entries());
    assert!(first.incumbents.entries().len() <= 7);
    let observed = evolve(&instance, PLAN).unwrap();
    assert_eq!(observed.evaluations, PLAN.budget);
    assert_eq!(
        observed.archive.entries(),
        evolve(&instance, PLAN).unwrap().archive.entries()
    );
    let tiny = Plan { budget: 5, ..PLAN };
    assert!(decompose(&instance, Rule::WeightedSum, 3, tiny).is_err());
}

/// The decoder never exceeds the oracle and reaches all of it on small instances.
#[test]
fn decoder_covers_the_exact_front() {
    for seed in 0..5 {
        let instance = random_instance(seed);
        assert_eq!(
            decoded_front(&instance, 20_000),
            exact_front(&instance).unwrap()
        );
    }
}

/// The archive drops dominated and repeated vectors and keeps the first witness.
#[test]
fn archive_filters_dominance_and_duplicates() {
    let mut archive = Archive::new(10);
    assert!(archive.offer([2, 2], || vec![1]));
    assert!(!archive.offer([2, 2], || vec![2]));
    assert!(!archive.offer([2, 1], Vec::new));
    assert!(!archive.offer([1, 2], Vec::new));
    assert!(archive.offer([0, 5], Vec::new));
    assert!(archive.offer([5, 0], Vec::new));
    assert_eq!(archive.front(), vec![[0, 5], [2, 2], [5, 0]]);
    assert_eq!(archive.entries()[1].items, vec![1]);
    assert!(archive.offer([5, 5], Vec::new));
    assert_eq!(archive.front(), vec![[5, 5]]);
}

/// Truncation keeps the extremes, drops the most crowded point and is counted.
#[test]
fn archive_is_bounded() {
    let mut archive = Archive::new(3);
    for point in [[0, 10], [5, 5], [6, 4], [10, 0]] {
        archive.offer(point, Vec::new);
    }
    assert_eq!(archive.entries().len(), 3);
    assert_eq!(archive.truncated(), 1);
    assert_eq!(archive.front().first(), Some(&[0, 10]));
    assert_eq!(archive.front().last(), Some(&[10, 0]));
}

/// The verifier rejects each kind of invalid witness.
#[test]
fn verifier_rejects_invalid_witnesses() {
    let instance = Instance::parse(UNSUPPORTED).unwrap();
    assert_eq!(verify(&instance, &[1], [2, 1]), Ok(()));
    assert_eq!(
        verify(&instance, &[9], [0, 0]),
        Err(VerifyError::UnknownItem)
    );
    assert_eq!(
        verify(&instance, &[1, 1], [4, 2]),
        Err(VerifyError::RepeatedItem)
    );
    assert_eq!(
        verify(&instance, &[0, 1], [6, 1]),
        Err(VerifyError::OverCapacity)
    );
    assert_eq!(
        verify(&instance, &[1], [2, 2]),
        Err(VerifyError::WrongObjectives)
    );
}

/// Costs stay finite for degenerate data and any key vector.
#[test]
fn costs_are_finite() {
    let instance = Instance::parse("2 2\n0\n0 0 0\n5 0 0\n").unwrap();
    let evaluator = Evaluator::new(&instance, 4);
    for rule in [Rule::WeightedSum, Rule::Tchebycheff] {
        let problem = Scalarized {
            evaluator: &evaluator,
            scalarization: Scalarization::spread(&instance, rule, 0, 1),
        };
        assert!(problem.evaluate(&[0.0, 0.999]).is_finite());
    }
}

/// Malformed, truncated, unsupported and trailing input is rejected.
#[test]
fn reader_rejects_bad_input() {
    assert_eq!(Instance::parse(""), Err(InstanceError::Truncated));
    assert!(matches!(
        Instance::parse("x 2"),
        Err(InstanceError::Malformed(_))
    ));
    assert!(Instance::parse("1 3\n1\n1 1 1 1\n").is_err());
    assert!(Instance::parse("1 2\n1\n1 1 1\n0\n9\n").is_err());
    assert!(Instance::parse("999999999 2\n1\n").is_err());
}

/// Ranking and crowding follow the NSGA-II definitions on a hand-made set.
#[test]
fn ranking_and_crowding_match_hand_values() {
    let points = [[0, 4], [2, 2], [4, 0], [1, 1], [2, 2], [0, 0]];
    let ranks = ranks(&points);
    assert_eq!(ranks, vec![0, 0, 0, 1, 0, 2]);
    let distance = crowding(&points, &ranks);
    assert!(distance[0].is_infinite() && distance[2].is_infinite());
    assert!(distance[1].is_finite() && distance[1] > 0.0);
}

/// Indicators are perfect for the reference itself and flag points beyond it.
#[test]
fn indicators_match_hand_values() {
    let reference = [[0, 10], [5, 5], [10, 0]];
    let same = indicators(&reference, &reference).unwrap();
    assert_eq!((same.hv_ratio, same.igd_plus, same.found), (1.0, 0.0, 3));
    let part = indicators(&reference, &[[0, 10], [10, 0]]).unwrap();
    assert!((part.hv_ratio - 0.21 / 0.46).abs() < 1e-12);
    assert!((part.igd_plus - 0.5 / 3.0).abs() < 1e-12);
    let beyond = indicators(&reference, &[[6, 6]]).unwrap();
    assert_eq!((beyond.found, beyond.beyond), (0, 1));
    assert_eq!(indicators(&[], &[]), None);
}
