//! Integration tests for the opt-in RKO 3.0 generation policy of the genetic algorithm.
//!
//! Objective:
//! - Verify that the default `GaGeneration::Legacy` keeps the seeded fixed-work trajectories
//!   recorded before the policy existed, and that `V3` evolves without crossover, spends the exact
//!   evaluation budget, is deterministic and requires a GA search.
//!
//! Technical approach:
//! - Run `run_portfolio` with one worker on a fixed Knapsack instance and compare the best cost
//!   and a hash of the best keys with recorded values.
//!
//! Flow (pseudocode):
//! 1. Replay offline and improvement-scheduled adaptive cases against the recorded results.
//! 2. Run `V3` without crossover twice and compare results, budget and witness.
//! 3. Validate the portfolio rule and the policy names.
//! 4. Stop a run without evaluations at its deadline.
//!
//! Important criteria:
//! - Contract tests only; no quality or speed claim.
//!
//! Inputs/Outputs:
//! - Input: fixed Knapsack instance and GA specs.
//! - Output: assertions over costs, keys, evaluation counts and errors.

use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::local_search::{CandidateIntensification, Intensification};
use rko_core::mh::ga::GaGeneration;
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};
use rko_core::search::Stop;
use std::sync::mpsc::channel;
use std::thread::spawn;
use std::time::Duration;

/// Builds the fixed forty-item Knapsack instance.
fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|i| 10 + (i * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|i| 5 + (i * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 450)
}

/// Builds a GA spec, offline or with a small adaptive grid.
fn spec(size: f64, crossover: f64, mutation: f64, adaptive: bool) -> Spec {
    let states = if adaptive {
        let axes = [vec![9.0, 21.0], vec![0.6, 0.9], vec![0.02, 0.1]];
        QLearning::grid_states(&axes, |_| true)
    } else {
        Vec::new()
    };
    Spec {
        algorithm: Algorithm::Ga,
        offline: vec![size, crossover, mutation],
        states,
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

/// Builds a one-worker fixed-work configuration.
fn config(policy: GaGeneration, ga: Intensification, adaptive: bool) -> Config {
    Config {
        time_limit: 120.0,
        seed: 17,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(3000),
        improvement_schedule: adaptive,
        ga_generation: policy,
        candidate_intensification: CandidateIntensification {
            ga,
            ..CandidateIntensification::default()
        },
        ..Config::default()
    }
}

/// Folds the bit patterns of the keys into one value.
fn fingerprint(keys: &[f64]) -> u64 {
    keys.iter().fold(0_u64, |hash, key| {
        hash.wrapping_mul(1_099_511_628_211) ^ key.to_bits()
    })
}

#[test]
fn legacy_default_keeps_the_recorded_seeded_trajectories() {
    let nelder_mead = Intensification::NelderMead;
    let rvnd = Intensification::Rvnd;
    let recorded = [
        (nelder_mead, 20.0, false, -1360.0, 0xd68e_96ce_00e2_2720),
        (nelder_mead, 21.0, false, -1380.0, 0x1970_c113_2a3f_43bc),
        (nelder_mead, 20.0, true, -1407.0, 0x3eab_bb19_0050_4c6d),
        (rvnd, 20.0, false, -1373.0, 0xd714_c00a_b3e3_9cbf),
        (rvnd, 21.0, false, -1374.0, 0x1312_acb6_6ab8_7211),
        (rvnd, 20.0, true, -1382.0, 0x26b1_5461_b499_7a0d),
    ];
    assert_eq!(Config::default().ga_generation, GaGeneration::Legacy);
    for (ga, size, adaptive, cost, keys) in recorded {
        let result = run_portfolio(
            &knapsack(),
            &[spec(size, 0.6, 0.05, adaptive)],
            &config(GaGeneration::Legacy, ga, adaptive),
        )
        .unwrap();
        assert_eq!(result.best_cost, cost, "{ga:?} {size} {adaptive}");
        assert_eq!(
            fingerprint(&result.best_keys),
            keys,
            "{ga:?} {size} {adaptive}"
        );
    }
}

#[test]
fn v3_without_crossover_is_deterministic_budgeted_and_witnessed() {
    let problem = knapsack();
    for ga in [Intensification::NelderMead, Intensification::Rvnd] {
        for (size, adaptive) in [(20.0, false), (21.0, false), (20.0, true)] {
            let spec = [spec(size, 0.0, 0.05, adaptive)];
            let config = config(GaGeneration::V3, ga, adaptive);
            let first = run_portfolio(&problem, &spec, &config).unwrap();
            let second = run_portfolio(&problem, &spec, &config).unwrap();
            assert_eq!(first.best_keys, second.best_keys);
            assert_eq!(first.reports[0].evaluations, 3000);
            assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
        }
    }
}

#[test]
fn v3_requires_a_ga_search_and_policy_names_parse() {
    let mut other = spec(20.0, 0.8, 0.02, false);
    other.algorithm = Algorithm::MultiStart;
    other.offline = Vec::new();
    let error = run_portfolio(
        &knapsack(),
        &[other],
        &config(GaGeneration::V3, Intensification::NelderMead, false),
    )
    .unwrap_err();
    assert!(
        matches!(error, EngineError::Invalid(message) if message.contains("requires a GA search"))
    );
    assert_eq!("legacy".parse(), Ok(GaGeneration::Legacy));
    assert_eq!("v3".parse(), Ok(GaGeneration::V3));
    assert!("v2".parse::<GaGeneration>().is_err());
}

#[test]
fn v3_without_crossover_or_mutation_stops_at_the_deadline() {
    let (sender, receiver) = channel();
    spawn(move || {
        let config = Config {
            time_limit: 0.3,
            max_evaluations: None,
            ..config(GaGeneration::V3, Intensification::Rvnd, false)
        };
        let spec = [spec(10.0, 0.0, 0.0, false)];
        sender
            .send(run_portfolio(&knapsack(), &spec, &config).unwrap())
            .unwrap();
    });
    let result = receiver
        .recv_timeout(Duration::from_secs(20))
        .expect("GA never checked its deadline");
    assert_eq!(result.reports[0].stop, Stop::TimeLimit);
    assert_eq!(result.reports[0].evaluations, 10);
}
