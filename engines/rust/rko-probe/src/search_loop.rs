//! Count allocation requests and blocking waits of whole search workers.
//!
//! Objective:
//! - Extend the evaluation probe to the full search loop, and show at four workers whether
//!   native IR evaluation ever makes a worker wait.
//!
//! Approach:
//! - `Tracked` wraps a problem and measures inside `Problem::with_thread_context`, which the
//!   engine calls once around all searches of a worker, so each worker counts only itself.
//! - Run one search per algorithm on one worker, which is repeatable, at a budget and at twice
//!   that budget; the difference removes the setup cost of the search.
//! - Read `voluntary_ctxt_switches` of the thread around a region: a thread that sleeps on a
//!   contended lock adds at least one. A control on a held mutex must show it.
//!
//! Flow:
//! 1. Require the control to block.
//! 2. Print the marginal requests per evaluation of every algorithm.
//! 3. Print waits of four workers, for warmed evaluation alone and for a cooperative portfolio.
//!
//! Criteria:
//! - Initial pool seeding runs on the calling thread and is not counted.
//! - Waits are observations of one host, never a timing or contention claim; uncontended lock
//!   acquisitions are invisible to this probe.
//!
//! Inputs/Outputs:
//! - Input: a compiled problem.
//! - Output: text rows with evaluation, request, byte and wait counts.

use crate::measure;
use rko_core::engine::{Config, run_portfolio};
use rko_core::mh::Algorithm;
use rko_core::presets::spec;
use rko_core::problem::{Incremental, Problem};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Barrier, Mutex};
use std::thread;
use std::time::Duration;

/// Evaluation budget of the shorter run of each pair.
pub const BUDGET: u64 = 2_000;

/// Every implemented algorithm, including the opt-in ones absent from `Algorithm::all`.
pub fn algorithms() -> Vec<Algorithm> {
    let mut list = Algorithm::all().to_vec();
    list.extend([
        Algorithm::Eils,
        Algorithm::Ts,
        Algorithm::Eda,
        Algorithm::Acor,
        Algorithm::Ails2,
        Algorithm::Alns,
    ]);
    list
}

/// Totals over the workers of one run.
#[derive(Default)]
struct Tally {
    requests: AtomicU64,
    bytes: AtomicU64,
    waits: AtomicU64,
}

/// A problem that measures each engine worker running it.
struct Tracked<'a> {
    problem: &'a dyn Problem,
    tally: Tally,
}

impl Problem for Tracked<'_> {
    fn dimension(&self) -> usize {
        self.problem.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.problem.evaluate(keys)
    }

    fn evaluate_batch(&self, keys: &[f64], out: &mut [f64]) {
        self.problem.evaluate_batch(keys, out);
    }

    fn batch_size(&self) -> usize {
        self.problem.batch_size()
    }

    fn check_stride(&self) -> u32 {
        self.problem.check_stride()
    }

    fn incremental<'a>(&'a self, keys: &[f64]) -> Option<Box<dyn Incremental + 'a>> {
        self.problem.incremental(keys)
    }

    fn with_thread_context(&self, body: &mut dyn FnMut()) {
        self.problem.with_thread_context(&mut || {
            let before = voluntary_switches();
            let ((), (requests, bytes)) = measure(&mut *body);
            let waits = voluntary_switches() - before;
            self.tally
                .requests
                .fetch_add(requests as u64, Ordering::Relaxed);
            self.tally.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
            self.tally.waits.fetch_add(waits, Ordering::Relaxed);
        });
    }
}

/// Voluntary context switches of the calling thread so far, from Linux `/proc`.
///
/// Reads as zero where `/proc` is absent, so allocation counts work everywhere and the
/// control in `report` rejects the wait rows.
fn voluntary_switches() -> u64 {
    std::fs::read_to_string("/proc/thread-self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("voluntary_ctxt_switches:"))
                .and_then(|value| value.trim().parse().ok())
        })
        .unwrap_or(0)
}

/// Completed evaluations and worker totals of one portfolio run.
pub struct Sample {
    /// Evaluations completed by all searches.
    pub evaluations: u64,
    /// Allocation requests made by all workers.
    pub requests: u64,
    /// Bytes requested by all workers.
    pub bytes: u64,
    /// Voluntary context switches of all workers.
    pub waits: u64,
}

/// Run one search per algorithm, each on its own worker, for `budget` evaluations each.
pub fn search(problem: &dyn Problem, list: &[Algorithm], budget: u64) -> Sample {
    let tracked = Tracked {
        problem,
        tally: Tally::default(),
    };
    let specs: Vec<_> = list.iter().map(|&name| spec(name, false)).collect();
    let config = Config {
        time_limit: 3_600.0,
        max_evaluations: Some(budget),
        threads: Some(specs.len()),
        seed: 7,
        ..Config::default()
    };
    let result = run_portfolio(&tracked, &specs, &config).expect("probe run succeeds");
    Sample {
        evaluations: result.reports.iter().map(|each| each.evaluations).sum(),
        requests: tracked.tally.requests.into_inner(),
        bytes: tracked.tally.bytes.into_inner(),
        waits: tracked.tally.waits.into_inner(),
    }
}

/// Waits of a thread that takes a mutex while another thread holds it.
fn blocked_control() -> u64 {
    let lock = Mutex::new(());
    let barrier = Barrier::new(2);
    thread::scope(|scope| {
        let guard = lock.lock().expect("control lock");
        let waiter = scope.spawn(|| {
            let before = voluntary_switches();
            barrier.wait();
            drop(lock.lock().expect("control lock"));
            voluntary_switches() - before
        });
        barrier.wait();
        thread::sleep(Duration::from_millis(20));
        drop(guard);
        waiter.join().expect("control thread")
    })
}

/// Total waits of `workers` threads evaluating one shared problem after warming up.
fn evaluation_waits(problem: &dyn Problem, keys: &[f64], workers: usize) -> u64 {
    let barrier = Barrier::new(workers);
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    black_box(problem.evaluate(black_box(keys)));
                    barrier.wait();
                    let before = voluntary_switches();
                    for _ in 0..50_000 {
                        black_box(problem.evaluate(black_box(keys)));
                    }
                    voluntary_switches() - before
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("probe thread"))
            .sum()
    })
}

/// Print the marginal allocation of every search and the waits at four workers.
pub fn report(problem: &dyn Problem, name: &str) {
    let control = blocked_control();
    println!("wait_control,waits={control}");
    assert!(control >= 1, "the wait rows need Linux /proc");
    for algorithm in algorithms() {
        let short = search(problem, &[algorithm], BUDGET);
        let long = search(problem, &[algorithm], 2 * BUDGET);
        let evaluations = long.evaluations - short.evaluations;
        let requests = long.requests.saturating_sub(short.requests);
        println!(
            "search_loop,{name},algorithm={},evals={},requests={},bytes={},marginal_evals={evaluations},marginal_requests={requests},marginal_bytes={}",
            algorithm.name(),
            long.evaluations,
            long.requests,
            long.bytes,
            long.bytes.saturating_sub(short.bytes),
        );
    }
    let keys = vec![0.5; problem.dimension()];
    println!(
        "evaluation_waits,{name},workers=4,evals_per_worker=50000,waits={}",
        evaluation_waits(problem, &keys, 4)
    );
    let portfolio = [
        Algorithm::Sa,
        Algorithm::Ils,
        Algorithm::Brkga,
        Algorithm::Pso,
    ];
    let run = search(problem, &portfolio, 25 * BUDGET);
    println!(
        "search_waits,{name},workers=4,evals={},requests={},waits={}",
        run.evaluations, run.requests, run.waits
    );
}

#[cfg(test)]
mod tests {
    //! Regression checks for the repeatable, one-worker allocation counts.

    use super::*;
    use crate::{CompiledMathModel, sample_facility_plan, tour_decoder};

    /// Searches known to allocate as the budget grows; every other one must not.
    const GROWING: [Algorithm; 3] = [Algorithm::BrkgaCs, Algorithm::Grasp, Algorithm::Acor];

    /// Require no growth outside `GROWING`, and under one request per ten evaluations inside.
    fn check(problem: &dyn Problem) {
        for algorithm in algorithms() {
            let short = search(problem, &[algorithm], BUDGET);
            let long = search(problem, &[algorithm], 2 * BUDGET);
            assert_eq!(long.evaluations - short.evaluations, BUDGET);
            let growth = long.requests.saturating_sub(short.requests);
            let limit = if GROWING.contains(&algorithm) {
                BUDGET / 10
            } else {
                0
            };
            assert!(
                growth <= limit,
                "{}: {growth} more requests over {BUDGET} evaluations, limit {limit}",
                algorithm.name()
            );
        }
    }

    /// Bound the growth of every search on the compiled math model.
    #[test]
    fn math_model_search_loop_allocations_stay_bounded() {
        check(&CompiledMathModel::new(sample_facility_plan()).unwrap());
    }

    /// Bound the growth of every search on the compiled decoder program.
    #[test]
    fn decoder_program_search_loop_allocations_stay_bounded() {
        check(&tour_decoder());
    }
}
