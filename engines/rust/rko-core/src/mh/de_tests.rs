//! Unit tests for the DE mutation, reflection, selection and crossover contracts.
//!
//! Objective:
//! - Check the DE oracles: reflected bounds, both mutation formulas, donor uniqueness,
//!   forced binomial coordinate, zero-spread Metropolis disabling and full crossover.
//!
//! Technical approach:
//! - Build small populations of random keys and call the pure helpers of `de` directly.
//!
//! Flow (pseudocode):
//! 1. Check `reflect_key` on in-range, out-of-range and boundary keys.
//! 2. Check `mutant_gene` against hand-computed formulas.
//! 3. Check donors, crossover and Metropolis acceptance over seeded draws.
//!
//! Important criteria:
//! - Tests are seeded and deterministic; they make no quality claim.
//!
//! Inputs/Outputs:
//! - Input: seeded random streams and small hand-built populations.
//! - Output: assertions over keys, costs and trial vectors.

use super::*;
use crate::operators::random_keys;

fn params(scale: f64, crossover: f64) -> Parameters {
    Parameters {
        p: 4,
        cr: crossover,
        f: scale,
    }
}

#[test]
fn reflection_maps_every_key_into_the_unit_interval() {
    assert_eq!(reflect_key(0.25), 0.25);
    assert!((reflect_key(1.02) - 0.98).abs() < 1e-12);
    assert!((reflect_key(-0.3) - 0.3).abs() < 1e-12);
    assert!((reflect_key(2.5) - 0.5).abs() < 1e-12);
    assert_eq!(reflect_key(1.0), JUST_BELOW_ONE);
    for step in -400..400 {
        let key = reflect_key(f64::from(step) * 0.0137);
        assert!((0.0..1.0).contains(&key), "{key}");
    }
}

#[test]
fn rand_one_and_current_to_best_follow_their_formulas() {
    let donors = [0.2, 0.7, 0.4];
    let scale = 0.5;
    let rand_one = mutant_gene(true, 0.9, 0.1, donors, scale);
    assert!((rand_one - (0.2 + 0.5 * (0.7 - 0.4))).abs() < 1e-12);
    let current_to_best = mutant_gene(false, 0.9, 0.1, donors, scale);
    let expected = 0.9 + 0.5 * (0.1 - 0.2) + 0.5 * (0.7 - 0.4);
    assert!((current_to_best - expected).abs() < 1e-12);
}

#[test]
fn donors_are_pairwise_distinct_and_exclude_the_target() {
    let mut rng = Rng::new(3);
    for target in 0..4 {
        for _ in 0..500 {
            let [r1, r2, r3] = distinct_donors(target, 4, &mut rng);
            let indices = [target, r1, r2, r3];
            for left in 0..4 {
                for right in left + 1..4 {
                    assert_ne!(indices[left], indices[right]);
                }
            }
        }
    }
}

#[test]
fn zero_spread_and_finished_budget_disable_metropolis() {
    let mut rng = Rng::new(5);
    assert_eq!(spread(&[2.0, 2.0, 2.0, 2.0]), 0.0);
    assert!(!accepts(3.0, 2.0, 0.0, &mut rng));
    assert!(accepts(2.0, 2.0, 0.0, &mut rng));
    assert!(accepts(1.0, 2.0, 0.0, &mut rng));
    let hot = (0..2000)
        .filter(|_| accepts(3.0, 2.0, 1.0, &mut rng))
        .count();
    assert!(hot > 500 && hot < 1200, "{hot}");
}

#[test]
fn spread_is_the_population_standard_deviation() {
    assert!((spread(&[1.0, 3.0]) - 1.0).abs() < 1e-12);
}

#[test]
fn binomial_crossover_keeps_one_forced_gene_when_cr_is_zero() {
    let mut population = Population::new(5, 4);
    let mut rng = Rng::new(11);
    random_keys(&mut population.keys, &mut rng);
    let best = vec![0.5; 5];
    for _ in 0..200 {
        let mut trial = vec![0.0; 5];
        build_trial(
            &population,
            &best,
            0,
            params(0.8, 0.0),
            &mut rng,
            &mut trial,
        );
        let target = population.slot(0);
        let changed = trial.iter().zip(target).filter(|(a, b)| a != b).count();
        assert!(changed <= 1, "changed {changed}");
        assert!(trial.iter().all(|key| (0.0..1.0).contains(key)));
    }
}

#[test]
fn full_crossover_takes_every_gene_from_the_mutant() {
    let mut population = Population::new(3, 4);
    let mut rng = Rng::new(12);
    random_keys(&mut population.keys, &mut rng);
    let best = vec![0.5; 3];
    let mut trial = vec![0.0; 3];
    for _ in 0..200 {
        build_trial(
            &population,
            &best,
            1,
            params(0.0, 1.0),
            &mut rng,
            &mut trial,
        );
        for (j, gene) in trial.iter().enumerate() {
            assert!((0..4).any(|slot| population.slot(slot)[j] == *gene));
        }
    }
}
