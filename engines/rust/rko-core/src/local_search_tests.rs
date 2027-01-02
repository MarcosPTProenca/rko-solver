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

/// Scores a random vector drawn from `seed`, improves it with `improve` and returns the keys,
/// their cost and the evaluations used.
fn improved_start(
    target: &dyn Problem,
    seed: u64,
    improve: impl FnOnce(
        &mut LocalSearch,
        &mut [f64],
        f64,
        &mut Search<'_>,
        &mut Rng,
    ) -> Result<f64, Stop>,
) -> (Vec<f64>, f64, u64) {
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(target, &cancel, now, now + Duration::from_secs(30), 0);
    let mut rng = Rng::new(seed);
    let mut keys = vec![0.0; 30];
    random_keys(&mut keys, &mut rng);
    let start = search.eval(&keys).unwrap();
    let mut local = LocalSearch::new();
    let cost = improve(&mut local, &mut keys, start, &mut search, &mut rng).unwrap();
    (keys, cost, search.evaluations())
}

#[test]
fn incremental_and_plain_evaluation_follow_identical_trajectories() {
    use crate::problem::test_support::DeltaKnapsack;
    let slow = problem();
    let fast = DeltaKnapsack(slow.clone());
    for strategy in [1, 2] {
        let descend = |target: &dyn Problem, incremental: bool| {
            improved_start(target, 21, |local, keys, start, search, rng| {
                let cost = local.rvnd(keys, start, strategy, search, &Pool::new(5), rng);
                assert_eq!(search.is_incremental(), incremental);
                cost
            })
        };
        assert_eq!(
            descend(&fast, true),
            descend(&slow, false),
            "strategy {strategy}"
        );
    }
}

/// Checks that one sweep scored in blocks of `size` ends where the scalar sweep ends.
fn check_batched_sweep(kind: u64, strategy: u8, size: usize) {
    use crate::problem::test_support::BatchKnapsack;
    use std::sync::atomic::Ordering;
    let batched = BatchKnapsack::new(problem(), size);
    let sweep = |target: &dyn Problem| {
        improved_start(
            target,
            99 + kind,
            |local, keys, start, search, rng| match kind {
                0 => local.swap(keys, start, strategy, search, rng),
                1 => local.mirror(keys, start, strategy, search, rng),
                _ => local.farey(keys, start, strategy, search, rng),
            },
        )
    };
    let (keys, cost, evaluations) = sweep(&problem());
    let (batched_keys, batched_cost, batched_evaluations) = sweep(&batched);
    assert_eq!(
        (batched_keys, batched_cost),
        (keys, cost),
        "kind {kind} strategy {strategy} block {size}"
    );
    assert!(batched_evaluations >= evaluations);
    assert!(
        strategy == 1 || batched_evaluations == evaluations,
        "fixed base wastes nothing"
    );
    let calls = batched.calls.load(Ordering::Relaxed);
    assert!(calls > 0);
    assert!(batched.rows.load(Ordering::Relaxed) > calls);
}

#[test]
fn batched_sweeps_reproduce_the_scalar_trajectory() {
    for strategy in [1, 2] {
        for size in [2, 7, 64] {
            for kind in 0..3 {
                check_batched_sweep(kind, strategy, size);
            }
        }
    }
}

#[test]
fn descent_tries_cheap_neighborhoods_first_and_swap_last() {
    use crate::problem::test_support::Recorder;
    let problem = Recorder::new(|_| 1.0);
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
