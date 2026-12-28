//! Unit tests of the genetic algorithm generation policy.
//!
//! Objective:
//! - Verify variation, offspring bookkeeping, shrinking and elitism on generation contents.
//!
//! Technical approach:
//! - Drive `GaGeneration::vary`, `Individuals` and `cheapest_slot` directly with seeded `Rng`s.
//!
//! Flow (pseudocode):
//! 1. Build a small population with recognisable keys.
//! 2. Apply one operation and compare slots, keys and costs.
//!
//! Important criteria:
//! - Probabilities 0 and 1 make variation decisions independent of the random draws.
//!
//! Inputs/Outputs:
//! - Input: hand-written populations.
//! - Output: assertions.

use super::{Breeder, GaGeneration, Individuals, cheapest_slot, run};
use crate::local_search::Intensification;
use crate::mh::brkga_cs_community::tests::make_context;
use crate::mh::{Algorithm, Spec};
use crate::nm_exchange::{NmExchangeGate, NmExchangeOptions};
use crate::operators::random_keys;
use crate::pool::Pool;
use crate::problem::Problem;
use crate::qlearning::ActionSpace;
use crate::rng::Rng;
use crate::search::Search;
use crate::search::Stop;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;
use std::thread::spawn;
use std::time::Duration;
use std::time::Instant;

/// Builds `size` two-gene individuals whose genes all differ and whose cost is the slot.
fn numbered(size: usize) -> Individuals {
    Individuals {
        keys: (0..2 * size)
            .map(|gene| gene as f64 / (2 * size) as f64)
            .collect(),
        costs: (0..size).map(|slot| slot as f64).collect(),
        ..Individuals::default()
    }
}

/// Varies `size` numbered parents and returns the children with the modified slots.
fn varied(policy: GaGeneration, size: usize, rates: (f64, f64)) -> (Individuals, Vec<usize>) {
    let parents = numbered(size);
    let mut children = numbered(size);
    children.modified = vec![usize::MAX];
    policy.vary(&parents, &mut children, rates, &mut Rng::new(5));
    let modified = children.modified.clone();
    (children, modified)
}

#[test]
fn v3_mutates_every_offspring_without_crossover_in_odd_and_even_populations() {
    for size in [4, 5] {
        let (children, modified) = varied(GaGeneration::V3, size, (0.0, 1.0));
        assert_eq!(modified, (0..size).collect::<Vec<_>>());
        for (child, parent) in children.keys.iter().zip(&numbered(size).keys) {
            assert_ne!(child, parent);
        }
    }
}

#[test]
fn zero_rates_leave_offspring_unmodified() {
    for policy in [GaGeneration::Legacy, GaGeneration::V3] {
        for size in [4, 5] {
            let (children, modified) = varied(policy, size, (0.0, 0.0));
            assert!(modified.is_empty());
            assert_eq!(children.keys, numbered(size).keys);
        }
    }
}

#[test]
fn legacy_ignores_mutation_without_crossover() {
    let (children, modified) = varied(GaGeneration::Legacy, 5, (0.0, 1.0));
    assert!(modified.is_empty());
    assert_eq!(children.keys, numbered(5).keys);
}

#[test]
fn crossover_marks_pairs_and_leaves_the_unpaired_slot_to_mutation() {
    for policy in [GaGeneration::Legacy, GaGeneration::V3] {
        let (children, modified) = varied(policy, 5, (1.0, 0.0));
        assert_eq!(modified, [0, 1, 2, 3]);
        assert_eq!(children.keys[8..], numbered(5).keys[8..]);
    }
}

#[test]
fn keep_elite_replaces_only_a_strictly_worse_slot() {
    let previous = numbered(3);
    let mut offspring = Individuals {
        keys: vec![0.9; 6],
        costs: vec![4.0, 7.0, 7.0],
        ..Individuals::default()
    };
    offspring.keep_elite(&previous);
    assert_eq!(offspring.costs, [4.0, 0.0, 7.0]);
    assert_eq!(offspring.keys[2..4], previous.keys[0..2]);
    let mut better = Individuals {
        keys: vec![0.9; 6],
        costs: vec![-3.0, -2.0, 0.0],
        ..Individuals::default()
    };
    better.keep_elite(&previous);
    assert_eq!(better.costs, [-3.0, -2.0, 0.0]);
    assert_eq!(better.keys, vec![0.9; 6]);
}

#[test]
fn keep_cheapest_keeps_keys_aligned_with_costs() {
    let mut population = numbered(4);
    population.costs = vec![3.0, 1.0, 2.0, 0.0];
    population.keep_cheapest(3);
    let original = numbered(4).keys;
    assert_eq!(population.costs, [0.0, 1.0, 2.0]);
    assert_eq!(
        population.keys,
        [&original[6..8], &original[2..4], &original[4..6]].concat()
    );
}

#[test]
fn cheapest_slot_considers_only_candidates_and_prefers_the_first() {
    let costs = [9.0, 4.0, 1.0, 0.5, 7.0, 0.5];
    assert_eq!(cheapest_slot([0, 1], &costs), Some(1));
    assert_eq!(cheapest_slot([1, 3, 5], &costs), Some(3));
    assert_eq!(cheapest_slot([], &costs), None);
}

/// Records every evaluated vector; the cost is the sum of its keys.
struct Recorder {
    seen: Mutex<Vec<Vec<f64>>>,
}

impl Problem for Recorder {
    fn dimension(&self) -> usize {
        6
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.seen.lock().unwrap().push(keys.to_vec());
        keys.iter().sum()
    }
}

/// Outcome of breeding one generation from a scored random population.
struct Bred {
    before: Individuals,
    after: Individuals,
    evaluated: Vec<Vec<f64>>,
}

/// Breeds one generation with the Nelder-Mead exchange gate on, which skips refinement.
fn bred(policy: GaGeneration, size: usize, rates: (f64, f64), seed: u64) -> Bred {
    let problem = Recorder {
        seen: Mutex::new(Vec::new()),
    };
    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut search = Search::new(
        &problem,
        &cancel,
        started,
        started + Duration::from_secs(60),
        0,
    );
    let pool = Pool::new(4);
    let mut rng = Rng::new(seed);
    let mut before = Individuals {
        keys: vec![0.0; 6 * size],
        costs: vec![0.0; size],
        ..Individuals::default()
    };
    random_keys(&mut before.keys, &mut rng);
    search.eval_rows(&before.keys, &mut before.costs).unwrap();
    let mut context = make_context(&mut search, &pool, &mut rng);
    context.ga_generation = policy;
    context.nm_exchange = NmExchangeGate::new(
        0,
        NmExchangeOptions {
            enabled: true,
            ..NmExchangeOptions::default()
        },
    );
    let mut after = Individuals {
        keys: before.keys.clone(),
        costs: before.costs.clone(),
        ..Individuals::default()
    };
    Breeder::new(6)
        .breed(&mut after, rates, &mut context)
        .unwrap();
    let evaluated = problem.seen.lock().unwrap().split_off(size);
    assert_eq!(
        context.search.evaluations(),
        (size + evaluated.len()) as u64
    );
    Bred {
        before,
        after,
        evaluated,
    }
}

#[test]
fn v3_scores_each_mutated_offspring_exactly_once() {
    for size in [6, 7] {
        assert_eq!(
            bred(GaGeneration::V3, size, (0.0, 1.0), 3).evaluated.len(),
            size
        );
    }
}

#[test]
fn unmodified_offspring_keep_their_scores_without_evaluation() {
    for size in [6, 7] {
        let generation = bred(GaGeneration::V3, size, (0.0, 0.0), 3);
        assert!(generation.evaluated.is_empty());
        for (keys, cost) in generation.after.keys.chunks(6).zip(&generation.after.costs) {
            assert_eq!(keys.iter().sum::<f64>(), *cost);
        }
    }
}

#[test]
fn v3_generation_contains_the_previous_elite_and_legacy_does_not() {
    for (policy, size, kept) in [
        (GaGeneration::V3, 6, true),
        (GaGeneration::V3, 7, true),
        (GaGeneration::Legacy, 6, false),
    ] {
        let generation = bred(policy, size, (1.0, 1.0), 3);
        let elite = cheapest_slot(0..size, &generation.before.costs).unwrap();
        let elite_keys = &generation.before.keys[elite * 6..(elite + 1) * 6];
        assert!(
            generation
                .evaluated
                .iter()
                .any(|keys| keys.iter().sum::<f64>() > generation.before.costs[elite])
        );
        assert!(!generation.evaluated.iter().any(|keys| keys == elite_keys));
        assert_eq!(
            generation
                .after
                .keys
                .chunks(6)
                .any(|keys| keys == elite_keys),
            kept
        );
    }
}

/// Cancels the search on evaluation number `limit`.
struct CancelAt {
    cancel: AtomicBool,
    calls: AtomicUsize,
    limit: usize,
}

/// Scores keys against a borrowed `CancelAt` control.
struct Cancelling<'a>(&'a CancelAt);

impl Problem for Cancelling<'_> {
    fn dimension(&self) -> usize {
        6
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        if self.0.calls.fetch_add(1, Ordering::Relaxed) + 1 == self.0.limit {
            self.0.cancel.store(true, Ordering::Relaxed);
        }
        keys.iter().sum()
    }
}

#[test]
fn v3_without_crossover_or_mutation_observes_cancellation() {
    let (sender, receiver) = channel();
    spawn(move || {
        let control = CancelAt {
            cancel: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            limit: 6,
        };
        let problem = Cancelling(&control);
        let started = Instant::now();
        let mut search = Search::new(
            &problem,
            &control.cancel,
            started,
            started + Duration::from_secs(3600),
            0,
        );
        let pool = Pool::new(4);
        let mut rng = Rng::new(5);
        let mut context = make_context(&mut search, &pool, &mut rng);
        context.ga_generation = GaGeneration::V3;
        context.candidate_intensification.ga = Intensification::Rvnd;
        let spec = Spec {
            algorithm: Algorithm::Ga,
            offline: vec![6.0, 0.0, 0.0],
            states: Vec::new(),
            adaptive: false,
            action_space: ActionSpace::Unrestricted,
        };
        let stop = run(&spec, &mut context).unwrap_err();
        sender.send((stop, context.search.evaluations())).unwrap();
    });
    let (stop, evaluations) = receiver
        .recv_timeout(Duration::from_secs(20))
        .expect("GA never observed cancellation");
    assert_eq!(stop, Stop::Cancelled);
    assert_eq!(evaluations, 6);
}
