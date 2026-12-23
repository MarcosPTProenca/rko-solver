//! Unit tests for `local_search` sweeps and RVND.
//!
//! Objective:
//! - Verify consistency, incremental/batch parity, neighborhood ordering and deadline handling.
//!
//! Technical approach:
//! - Run small deterministic Knapsack and flat-objective fixtures against `LocalSearch`.
//!
//! Flow (pseudocode):
//! 1. Test swap, mirror and Farey sweeps across strategies 1 and 2.
//! 2. Verify incremental and batched sweeps match scalar trajectories.
//! 3. Check RVND ordering, local optimality and deadline interruption.
//!
//! Important criteria:
//! - Deterministic seeded runs with bounded work.
//!
//! Inputs/Outputs:
//! - Input: synthetic `Knapsack` and recorder problems.
//! - Output: pass/fail test assertions.

use super::*;
use crate::operators::random_keys;
use crate::problem::{Knapsack, Problem};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn problem() -> Knapsack {
    let profits: Vec<i64> = (0..30).map(|index| 5 + (index * 17) % 23).collect();
    let weights: Vec<i64> = (0..30).map(|index| 3 + (index * 11) % 19).collect();
    Knapsack::new(&profits, &weights, 120)
}

fn run_sweep(
    strategy: u8,
    sweep: impl Fn(
        &mut LocalSearch,
        &mut [f64],
        f64,
        u8,
        &mut Search<'_>,
        &mut Rng,
    ) -> Result<f64, Stop>,
) {
    let problem = problem();
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
    let mut rng = Rng::new(3);
    let mut local = LocalSearch::new();
    for _ in 0..5 {
        let mut keys = vec![0.0; 30];
        random_keys(&mut keys, &mut rng);
        let before = problem.evaluate(&keys);
        let after = sweep(
            &mut local,
            &mut keys,
            before,
            strategy,
            &mut search,
            &mut rng,
        )
        .unwrap();
        assert!(after <= before);
        assert_eq!(
            after,
            problem.evaluate(&keys),
            "returned cost must match keys"
        );
        assert!(keys.iter().all(|key| (0.0..1.0).contains(key)));
    }
}

#[test]
fn sweeps_return_consistent_costs_for_both_strategies() {
    for strategy in [1, 2] {
        run_sweep(strategy, |local, keys, cost, strategy, search, rng| {
            local.swap(keys, cost, strategy, search, rng)
        });
        run_sweep(strategy, |local, keys, cost, strategy, search, rng| {
            local.mirror(keys, cost, strategy, search, rng)
        });
        run_sweep(strategy, |local, keys, cost, strategy, search, rng| {
            local.farey(keys, cost, strategy, search, rng)
        });
    }
}

#[test]
fn incremental_and_plain_evaluation_follow_identical_trajectories() {
    use crate::problem::test_support::DeltaKnapsack;
    let slow = problem();
    let fast = DeltaKnapsack(slow.clone());
    let cancel = AtomicBool::new(false);
    for strategy in [1, 2] {
        let mut outcomes = Vec::new();
        for incremental in [true, false] {
            let target: &dyn Problem = if incremental { &fast } else { &slow };
            let now = Instant::now();
            let mut search = Search::new(target, &cancel, now, now + Duration::from_secs(30), 0);
            let pool = Pool::new(5);
            let mut rng = Rng::new(21);
            let mut local = LocalSearch::new();
            let mut keys = vec![0.0; 30];
            random_keys(&mut keys, &mut rng);
            let start = search.eval(&keys).unwrap();
            let cost = local
                .rvnd(&mut keys, start, strategy, &mut search, &pool, &mut rng)
                .unwrap();
            assert_eq!(search.is_incremental(), incremental);
            outcomes.push((keys, cost, search.evaluations()));
        }
        assert_eq!(outcomes[0], outcomes[1], "strategy {strategy}");
    }
}

#[test]
fn batched_sweeps_reproduce_the_scalar_trajectory() {
    use crate::problem::test_support::BatchKnapsack;
    use std::sync::atomic::Ordering;
    let scalar = problem();
    let cancel = AtomicBool::new(false);
    for strategy in [1, 2] {
        for size in [2, 7, 64] {
            for kind in 0..3 {
                let batched = BatchKnapsack::new(scalar.clone(), size);
                let mut outcomes = Vec::new();
                for use_batch in [false, true] {
                    let target: &dyn Problem = if use_batch { &batched } else { &scalar };
                    let now = Instant::now();
                    let mut search =
                        Search::new(target, &cancel, now, now + Duration::from_secs(30), 0);
                    let mut rng = Rng::new(99 + kind);
                    let mut local = LocalSearch::new();
                    let mut keys = vec![0.0; 30];
                    random_keys(&mut keys, &mut rng);
                    let start = search.eval(&keys).unwrap();
                    let cost = match kind {
                        0 => local.swap(&mut keys, start, strategy, &mut search, &mut rng),
                        1 => local.mirror(&mut keys, start, strategy, &mut search, &mut rng),
                        _ => local.farey(&mut keys, start, strategy, &mut search, &mut rng),
                    }
                    .unwrap();
                    outcomes.push((keys, cost, search.evaluations()));
                }
                assert_eq!(
                    (&outcomes[0].0, outcomes[0].1),
                    (&outcomes[1].0, outcomes[1].1),
                    "kind {kind} strategy {strategy} block {size}"
                );
                assert!(outcomes[1].2 >= outcomes[0].2);
                if strategy == 2 {
                    assert_eq!(outcomes[1].2, outcomes[0].2, "fixed base wastes nothing");
                }
                assert!(batched.calls.load(Ordering::Relaxed) > 0);
                assert!(
                    batched.rows.load(Ordering::Relaxed) > batched.calls.load(Ordering::Relaxed)
                );
            }
        }
    }
}

#[test]
fn descent_tries_cheap_neighborhoods_first_and_swap_last() {
    use std::sync::Mutex;
    struct Recorder {
        seen: Mutex<Vec<Vec<f64>>>,
    }
    impl Problem for Recorder {
        fn dimension(&self) -> usize {
            6
        }
        fn evaluate(&self, keys: &[f64]) -> f64 {
            self.seen.lock().unwrap().push(keys.to_vec());
            1.0
        }
    }
    let problem = Recorder {
        seen: Mutex::new(Vec::new()),
    };
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0);
    let pool = Pool::new(3);
    let mut rng = Rng::new(5);
    let mut local = LocalSearch::new();
    let start = [0.2, 0.9, 0.4, 0.6, 0.1, 0.8];
    let mut keys = start.to_vec();
    let cost = local
        .rvnd(&mut keys, 1.0, 1, &mut search, &pool, &mut rng)
        .unwrap();
    assert_eq!(cost, 1.0, "a flat objective never improves");
    let seen = problem.seen.lock().unwrap();
    let differs = |row: &Vec<f64>| row.iter().zip(&start).filter(|(a, b)| a != b).count();
    for row in &seen[..6] {
        assert_eq!(differs(row), 1, "mirror sweep first");
        let changed = row.iter().zip(&start).find(|(a, b)| a != b).unwrap();
        assert!((changed.0 - (1.0 - changed.1)).abs() < 1e-12);
    }
    assert!(
        seen[6..6 + 6 * 18].iter().all(|row| differs(row) == 1),
        "Farey sweep second"
    );
    let swap_rows = &seen[seen.len() - 15..];
    assert!(
        swap_rows.iter().all(|row| differs(row) == 2),
        "swap sweep last"
    );
}

#[test]
fn rvnd_reaches_local_optimum_for_all_neighborhoods() {
    let problem = problem();
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0);
    let pool = Pool::new(5);
    let mut rng = Rng::new(8);
    let mut local = LocalSearch::new();
    let mut keys = vec![0.0; 30];
    random_keys(&mut keys, &mut rng);
    let before = problem.evaluate(&keys);
    let after = local
        .rvnd(&mut keys, before, 1, &mut search, &pool, &mut rng)
        .unwrap();
    assert!(after < before);
    assert_eq!(after, problem.evaluate(&keys));
    let mut mirrored_keys = keys.clone();
    let again = local
        .mirror(&mut mirrored_keys, after, 2, &mut search, &mut rng)
        .unwrap();
    assert_eq!(again, after, "RVND result must be mirror-optimal");
}

#[test]
fn deadline_interrupts_a_long_sweep() {
    let problem = Knapsack::new(&vec![5; 3000], &vec![3; 3000], 600);
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_millis(5), 0);
    let mut rng = Rng::new(1);
    let mut keys = vec![0.2; 3000];
    let first = search.eval(&keys).unwrap();
    let mut local = LocalSearch::new();
    let outcome = local.swap(&mut keys, first, 2, &mut search, &mut rng);
    assert_eq!(outcome, Err(Stop::TimeLimit));
}
