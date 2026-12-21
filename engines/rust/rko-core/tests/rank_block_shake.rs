//! Tests for the opt-in sorted-rank block reversal of the shaking operator.
//!
//! Objective:
//! - Pin the exact reversal of a block of sorted ranks, its tie and boundary rules, its key
//!   invariants for dimensions 0, 1 and 2, its public configuration contract and the budget
//!   and reproducibility of a native search that uses it.
//!
//! Technical approach:
//! - Call `reverse_sorted_block` with explicit starts for hand-computed witnesses, and drive
//!   the seeded `Shaker` for property checks.
//! - Run one ILS portfolio with an evaluation cap and a fixed seed, then re-evaluate the
//!   returned keys with the problem objective.
//!
//! Flow (pseudocode):
//! 1. Check hand-computed permutations, including ties resolved by gene index.
//! 2. Check dimensions 0, 1 and 2 keep keys in `[0, 1)` and preserve the key multiset.
//! 3. Check seeded blocks preserve the multiset, reverse the block and change bounded genes.
//! 4. Check the classic move set matches `shake` exactly and block shaking is reproducible.
//! 5. Check configuration validation rejects block sizes outside `2..=dimension`.
//! 6. Check an ILS run with block shaking respects its evaluation cap and reproduces.
//!
//! Important criteria:
//! - Witnesses are computed by hand, never produced by the implementation under test.
//! - Validation rejects unsupported block sizes explicitly; it never falls back silently.
//!
//! Inputs/Outputs:
//! - Input: fixed key vectors, seeded random streams and small Knapsack fixtures.
//! - Output: assertions on keys, move-set names, configuration errors and search reports.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::{Algorithm, Spec};
use rko_core::operators::{ShakeMoves, Shaker, reverse_sorted_block, shake};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::Stop;

fn sorted(keys: &[f64]) -> Vec<f64> {
    let mut values = keys.to_vec();
    values.sort_by(f64::total_cmp);
    values
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..30).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..30).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

fn ils_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.1, 0.3],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

#[test]
fn reverses_the_middle_block_of_sorted_ranks() {
    let mut keys = [0.5, 0.1, 0.9, 0.3, 0.7];
    reverse_sorted_block(&mut keys, &mut Vec::new(), 1, 3);
    assert_eq!(keys, [0.5, 0.1, 0.9, 0.7, 0.3]);
}

#[test]
fn dimension_two_reverses_the_whole_vector() {
    let mut keys = [0.8, 0.2];
    reverse_sorted_block(&mut keys, &mut Vec::new(), 0, 2);
    assert_eq!(keys, [0.2, 0.8]);
}

#[test]
fn dimensions_zero_and_one_and_invalid_blocks_leave_keys_unchanged() {
    let mut order = Vec::new();
    let mut empty: [f64; 0] = [];
    reverse_sorted_block(&mut empty, &mut order, 0, 2);
    assert!(empty.is_empty());
    let mut single = [0.4];
    reverse_sorted_block(&mut single, &mut order, 0, 2);
    assert_eq!(single, [0.4]);
    let mut keys = [0.1, 0.2, 0.3];
    reverse_sorted_block(&mut keys, &mut order, 2, 2);
    assert_eq!(keys, [0.1, 0.2, 0.3]);
    reverse_sorted_block(&mut keys, &mut order, 0, 1);
    assert_eq!(keys, [0.1, 0.2, 0.3]);
}

#[test]
fn ties_resolve_by_gene_index_deterministically() {
    let mut keys = [0.4, 0.4, 0.4, 0.1];
    reverse_sorted_block(&mut keys, &mut Vec::new(), 0, 2);
    assert_eq!(keys, [0.1, 0.4, 0.4, 0.4]);
    let mut tied = [0.4, 0.4, 0.4, 0.1];
    reverse_sorted_block(&mut tied, &mut Vec::new(), 1, 3);
    assert_eq!(tied, [0.4, 0.4, 0.4, 0.1]);
}

#[test]
fn seeded_blocks_preserve_multiset_range_and_reverse_the_block() {
    let mut rng = Rng::new(31);
    let mut order = Vec::new();
    for _ in 0..500 {
        let n = 2 + rng.below(60);
        let original: Vec<f64> = (0..n).map(|_| rng.f64()).collect();
        let changed_keys = 2 + rng.below(n - 1);
        let start = rng.below(n - changed_keys + 1);
        let mut keys = original.clone();
        reverse_sorted_block(&mut keys, &mut order, start, changed_keys);
        assert_eq!(sorted(&keys), sorted(&original));
        assert!(keys.iter().all(|key| (0.0..1.0).contains(key)));
        let mut ranked = (0..n).collect::<Vec<usize>>();
        ranked.sort_by(|&a, &b| original[a].total_cmp(&original[b]).then(a.cmp(&b)));
        for offset in 0..changed_keys {
            assert_eq!(
                keys[ranked[start + offset]],
                original[ranked[start + changed_keys - 1 - offset]]
            );
        }
        let changed = keys
            .iter()
            .zip(&original)
            .filter(|(new, old)| new != old)
            .count();
        assert!(changed <= changed_keys);
    }
}

#[test]
fn block_shaker_keeps_dimensions_zero_one_and_two_valid() {
    let mut shaker = Shaker::new(ShakeMoves::RankBlockReversal { changed_keys: 2 });
    let mut rng = Rng::new(3);
    let mut empty: Vec<f64> = Vec::new();
    shaker.shake(&mut empty, 0.1, 0.9, &mut rng);
    assert!(empty.is_empty());
    for seed in 0..200 {
        let mut single = vec![0.25];
        Shaker::new(ShakeMoves::RankBlockReversal { changed_keys: 2 }).shake(
            &mut single,
            0.1,
            0.9,
            &mut Rng::new(seed),
        );
        assert!((0.0..1.0).contains(&single[0]));
        let mut pair = vec![0.3, 0.6];
        shaker.shake(&mut pair, 0.1, 0.9, &mut rng);
        assert!(pair.iter().all(|key| (0.0..1.0).contains(key)));
    }
}

#[test]
fn classic_shaker_reproduces_the_original_operator() {
    for seed in 0..50 {
        let mut expected: Vec<f64> = (0..40).map(|index| f64::from(index) / 40.0).collect();
        let mut actual = expected.clone();
        shake(&mut expected, 0.05, 0.4, &mut Rng::new(seed));
        Shaker::new(ShakeMoves::Classic).shake(&mut actual, 0.05, 0.4, &mut Rng::new(seed));
        assert_eq!(actual, expected);
    }
}

#[test]
fn block_shaking_is_reproducible_for_a_fixed_seed() {
    let start: Vec<f64> = (0..25).map(|index| f64::from(index) / 25.0).collect();
    let run = |seed: u64| {
        let mut keys = start.clone();
        Shaker::new(ShakeMoves::RankBlockReversal { changed_keys: 4 }).shake(
            &mut keys,
            0.1,
            0.5,
            &mut Rng::new(seed),
        );
        keys
    };
    assert_eq!(run(7), run(7));
    assert_ne!(run(7), run(8));
}

#[test]
fn move_set_names_parse_and_reject_unknown_forms() {
    assert_eq!("classic".parse::<ShakeMoves>(), Ok(ShakeMoves::Classic));
    assert_eq!(
        "rank_block:4".parse::<ShakeMoves>(),
        Ok(ShakeMoves::RankBlockReversal { changed_keys: 4 })
    );
    for rejected in [
        "rank",
        "rank_block:",
        "rank_block:-1",
        "rank_block:x",
        "Classic",
    ] {
        assert!(rejected.parse::<ShakeMoves>().is_err(), "{rejected}");
    }
}

#[test]
fn configuration_rejects_block_sizes_outside_two_to_dimension() {
    let with = |changed_keys: usize| Config {
        shake_moves: ShakeMoves::RankBlockReversal { changed_keys },
        ..Config::default()
    };
    assert!(matches!(
        with(1).validate_for(2),
        Err(EngineError::Invalid(_))
    ));
    assert!(matches!(
        with(3).validate_for(2),
        Err(EngineError::Invalid(_))
    ));
    assert!(matches!(
        with(2).validate_for(1),
        Err(EngineError::Invalid(_))
    ));
    assert!(with(2).validate_for(2).is_ok());
    assert!(with(30).validate_for(30).is_ok());
    assert!(Config::default().validate_for(0).is_ok());
    assert_eq!(Config::default().shake_moves, ShakeMoves::Classic);
}

#[test]
fn ils_with_block_shaking_respects_its_budget_and_reproduces() {
    let problem = knapsack();
    let config = Config {
        time_limit: 30.0,
        seed: 9,
        threads: Some(1),
        max_evaluations: Some(400),
        shake_moves: ShakeMoves::RankBlockReversal { changed_keys: 4 },
        ..Config::default()
    };
    let first = run_portfolio(&problem, &[ils_spec()], &config).unwrap();
    let second = run_portfolio(&problem, &[ils_spec()], &config).unwrap();
    assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
    assert_eq!(first.reports[0].evaluations, 400);
    assert_eq!(first.best_cost, problem.evaluate(&first.best_keys));
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, second.reports[0].evaluations);
}
