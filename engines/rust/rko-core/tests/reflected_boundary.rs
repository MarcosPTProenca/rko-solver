//! Tests for the opt-in reflected boundary operator of continuous random keys.
//!
//! Objective:
//! - Pin the exact reflection of finite values into `[0, 1)`, including multi-crossing and the
//!   strict upper bound, the non-finite rejection policy, the legacy `reject` contract, the
//!   public configuration rules and the budget, reproducibility and legacy default of a PSO run.
//!
//! Technical approach:
//! - Check hand-computed witnesses for `reflect_unit` and `Boundary`, then drive seeded `Rng`
//!   streams for property checks over extreme, integer and near-boundary inputs.
//! - Run one PSO portfolio with an evaluation cap and a fixed seed, re-evaluate the returned
//!   keys with the problem objective, and compare the default run with a pinned legacy baseline.
//!
//! Flow (pseudocode):
//! 1. Check witnesses: interior, negative, multi-crossing, exact integers and upper bound.
//! 2. Check properties: range, idempotence on `[0, 1)` and periodicity over seeded samples.
//! 3. Check the policies: non-finite inputs are rejected and `reject` keeps the legacy test.
//! 4. Check configuration: `reflect` requires a PSO search; the default is `reject`.
//! 5. Check a PSO run: cap respected, keys bounded, witness cost re-evaluated, seeded
//!    reproducibility, legacy default pinned and a visible effect of `reflect`.
//!
//! Important criteria:
//! - Witnesses are computed by hand, never produced by the implementation under test.
//! - Unsupported configurations are rejected explicitly; nothing falls back silently.
//! - Tests check contracts, budgets and reproducibility only; they make no quality or speed claim.
//!
//! Inputs/Outputs:
//! - Input: fixed scalars, seeded random streams, a Knapsack fixture and PSO specifications.
//! - Output: assertions on reflected values, policy results, configuration errors and reports.

use rko_core::boundary::{Boundary, reflect_unit};
use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;

const BELOW_ONE: f64 = 1.0 - f64::EPSILON / 2.0;
const SAMPLES: usize = 10_000;

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..30).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..30).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

fn spec(algorithm: Algorithm) -> Spec {
    Spec {
        algorithm,
        offline: vec![20.0, 1.5, 1.5, 0.7],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn pso_config(seed: u64, boundary: Boundary) -> Config {
    Config {
        time_limit: 60.0,
        seed,
        threads: Some(1),
        max_evaluations: Some(400),
        boundary,
        ..Config::default()
    }
}

#[test]
fn reflects_interior_negative_and_multi_crossing_values() {
    assert_eq!(reflect_unit(0.25), Some(0.25));
    assert_eq!(reflect_unit(-0.3), Some(0.3));
    assert_eq!(reflect_unit(1.3), Some(0.7));
    assert_eq!(reflect_unit(3.25), Some(0.75));
    assert_eq!(reflect_unit(-2.5), Some(0.5));
}

#[test]
fn exact_integers_map_to_zero_or_the_strict_upper_bound() {
    for integer in -50_i64..=50 {
        let expected = if integer % 2 == 0 { 0.0 } else { BELOW_ONE };
        assert_eq!(
            reflect_unit(integer as f64),
            Some(expected),
            "integer {integer}"
        );
    }
}

#[test]
fn near_zero_and_near_one_stay_inside_the_interval() {
    assert_eq!(reflect_unit(BELOW_ONE), Some(BELOW_ONE));
    assert_eq!(reflect_unit(-f64::EPSILON / 2.0), Some(f64::EPSILON / 2.0));
    assert_eq!(reflect_unit(1.0 + f64::EPSILON), Some(1.0 - f64::EPSILON));
}

#[test]
fn extreme_finite_values_stay_in_range() {
    let extremes = [
        f64::MAX,
        -f64::MAX,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        5e-324,
        -5e-324,
        9_007_199_254_740_992.0,
        -9_007_199_254_740_991.0,
        1e300,
        -1e300,
    ];
    for value in extremes {
        let reflected = reflect_unit(value).expect("finite input");
        assert!((0.0..1.0).contains(&reflected), "{value} gave {reflected}");
    }
}

#[test]
fn seeded_samples_are_bounded_idempotent_and_periodic() {
    let mut rng = Rng::new(7);
    for _ in 0..SAMPLES {
        let value = rng.uniform(-1.0e6, 1.0e6);
        let reflected = reflect_unit(value).expect("finite input");
        assert!((0.0..1.0).contains(&reflected), "{value} gave {reflected}");
        assert_eq!(reflect_unit(reflected), Some(reflected));
        let shifted = reflect_unit(value + 2.0).expect("finite input");
        assert!(
            (shifted - reflected).abs() < 1.0e-6,
            "{value}: {reflected} vs {shifted}"
        );
    }
}

#[test]
fn non_finite_inputs_are_rejected_by_every_policy() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(reflect_unit(value), None);
        assert_eq!(Boundary::Reflect.apply(value), None);
        assert_eq!(Boundary::Reject.apply(value), None);
    }
}

#[test]
fn reject_keeps_the_legacy_half_open_test() {
    assert_eq!(Boundary::Reject.apply(0.0), Some(0.0));
    assert_eq!(Boundary::Reject.apply(BELOW_ONE), Some(BELOW_ONE));
    assert_eq!(Boundary::Reject.apply(1.0), None);
    assert_eq!(Boundary::Reject.apply(-1e-12), None);
    assert_eq!(Boundary::Reflect.apply(1.0), Some(BELOW_ONE));
}

#[test]
fn policy_names_parse_and_unknown_names_are_rejected() {
    assert_eq!("reject".parse::<Boundary>(), Ok(Boundary::Reject));
    assert_eq!("reflect".parse::<Boundary>(), Ok(Boundary::Reflect));
    assert!("clamp".parse::<Boundary>().is_err());
    assert!("".parse::<Boundary>().is_err());
    assert_eq!(Boundary::default(), Boundary::Reject);
    assert_eq!(Config::default().boundary, Boundary::Reject);
}

#[test]
fn reflect_without_a_pso_search_is_refused() {
    let problem = knapsack();
    let config = pso_config(1, Boundary::Reflect);
    let ils = spec(Algorithm::Ils);
    let error = run_portfolio(&problem, std::slice::from_ref(&ils), &config)
        .expect_err("reflect needs PSO");
    assert!(matches!(error, EngineError::Invalid(_)), "{error:?}");
}

#[test]
fn reflect_with_a_pso_search_is_accepted() {
    let problem = knapsack();
    let config = pso_config(1, Boundary::Reflect);
    let pso = spec(Algorithm::Pso);
    run_portfolio(&problem, std::slice::from_ref(&pso), &config).expect("PSO accepts reflect");
}

#[test]
fn pso_run_respects_cap_bounds_and_witness_cost() {
    let problem = knapsack();
    let pso = spec(Algorithm::Pso);
    let result = run_portfolio(
        &problem,
        std::slice::from_ref(&pso),
        &pso_config(13, Boundary::Reflect),
    )
    .expect("runs");
    let report = &result.reports[0];
    assert_eq!(report.evaluations, 400);
    assert!(result.best_keys.iter().all(|key| (0.0..1.0).contains(key)));
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
}

#[test]
fn pso_reflect_run_is_reproducible_for_a_fixed_seed() {
    let problem = knapsack();
    let pso = spec(Algorithm::Pso);
    let config = pso_config(13, Boundary::Reflect);
    let first = run_portfolio(&problem, std::slice::from_ref(&pso), &config).expect("runs");
    let second = run_portfolio(&problem, std::slice::from_ref(&pso), &config).expect("runs");
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.reports[0].evaluations, second.reports[0].evaluations);
}

#[test]
fn default_reject_run_matches_the_pinned_legacy_baseline() {
    let problem = knapsack();
    let pso = spec(Algorithm::Pso);
    let config = pso_config(13, Boundary::Reject);
    let result = run_portfolio(&problem, std::slice::from_ref(&pso), &config).expect("runs");
    assert_eq!(result.reports[0].evaluations, 400);
    assert_eq!(result.best_cost, -1201.0);
    assert_eq!(result.best_keys, LEGACY_KEYS_SEED_13);
}

#[test]
fn reflect_changes_the_trajectory_relative_to_reject() {
    let problem = knapsack();
    let pso = spec(Algorithm::Pso);
    let reject = run_portfolio(
        &problem,
        std::slice::from_ref(&pso),
        &pso_config(13, Boundary::Reject),
    )
    .expect("runs");
    let reflect = run_portfolio(
        &problem,
        std::slice::from_ref(&pso),
        &pso_config(13, Boundary::Reflect),
    )
    .expect("runs");
    assert_ne!(reject.best_keys, reflect.best_keys);
}

const LEGACY_KEYS_SEED_13: [f64; 30] = [
    0.8894755827738875,
    0.5566840553585176,
    0.9170293414842913,
    0.12690353902545132,
    0.6645359251264198,
    0.2597155629147297,
    0.47668922616607423,
    0.08558297006344148,
    0.6607632183420228,
    0.6133534284708675,
    0.31633390215780643,
    0.015452553602459732,
    0.9740316797595617,
    0.06636463999385037,
    0.9432321912274519,
    0.29407776445683376,
    0.9519378380141328,
    0.7089688967716844,
    0.14848899841344498,
    0.9479704806101992,
    0.4507930064263522,
    0.9596937032756099,
    0.6365788811721956,
    0.0033869608321836844,
    0.7018223128056897,
    0.9035730882257873,
    0.5779834552509258,
    0.5888185598721103,
    0.3598687614326106,
    0.6729963647732462,
];
