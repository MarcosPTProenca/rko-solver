//! Graph construction study for the Q-learning action policies.
//!
//! Objective:
//! - Measure build time, approximate memory, number of state-action pairs, isolated states and
//!   components of the unrestricted and the adjacent action policies on full and holed grids.
//!
//! Technical approach:
//! - For each grid shape, enumerate the Cartesian grid, optionally keep a seeded fraction of the
//!   states (infeasible holes), build each policy `repetitions` times and report the median build
//!   time and the structural statistics of `QLearning::stats`.
//! - Both policies use the same seed; Q-initialisation cost is included in the build time.
//!
//! Flow (pseudocode):
//! 1. For every (dimensions, values per axis, keep fraction) shape, build the feasible states.
//! 2. Time `QLearning::new` (unrestricted) and `QLearning::new_adjacent` (adjacent).
//! 3. Print one CSV row per policy with the statistics and the median build seconds.
//!
//! Important criteria:
//! - The adjacent row must report `max_actions <= 2 * dimensions + 1` for every shape.
//! - Timings are single-thread wall clock on the host that runs the study; they are not comparable
//!   across hosts and must be reported with the host load.
//!
//! Inputs/Outputs:
//! - Input: none; the shapes are fixed in `main`.
//! - Output: CSV rows on standard output.

use rko_core::qlearning::{GraphStats, QLearning};
use rko_core::rng::Rng;
use std::time::Instant;

const REPETITIONS: usize = 5;

fn axes(dimensions: usize, values: usize) -> Vec<Vec<f64>> {
    (0..dimensions)
        .map(|_| (0..values).map(|value| value as f64).collect())
        .collect()
}

fn holed(states: Vec<Vec<f64>>, keep: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Rng::new(seed);
    states.into_iter().filter(|_| rng.f64() < keep).collect()
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn time_build(build: impl Fn() -> QLearning) -> (f64, GraphStats) {
    let mut seconds = Vec::with_capacity(REPETITIONS);
    let mut last = None;
    for _ in 0..REPETITIONS {
        let started = Instant::now();
        let controller = build();
        seconds.push(started.elapsed().as_secs_f64());
        last = Some(controller.stats());
    }
    (median(seconds), last.expect("at least one repetition"))
}

fn emit(
    policy: &str,
    dimensions: usize,
    values: usize,
    keep: f64,
    seconds: f64,
    stats: GraphStats,
) {
    println!(
        "{policy},{dimensions},{values},{keep},{},{},{},{},{},{},{seconds:.6}",
        stats.states,
        stats.actions,
        stats.max_actions,
        stats.isolated,
        stats.components,
        stats.bytes,
    );
}

fn main() {
    println!(
        "policy,dimensions,values_per_axis,keep_fraction,states,actions,max_actions,isolated,components,bytes,build_seconds_median"
    );
    let shapes = [
        (2, 20, 1.0),
        (3, 12, 1.0),
        (4, 8, 1.0),
        (4, 8, 0.7),
        (5, 6, 0.7),
        (6, 4, 0.8),
    ];
    for (dimensions, values, keep) in shapes {
        let grid = axes(dimensions, values);
        let states = holed(QLearning::grid_states(&grid, |_| true), keep, 17);
        let legacy_states = states.clone();
        let (seconds, stats) = time_build(|| {
            QLearning::new(legacy_states.clone(), 10.0, &mut Rng::new(3)).expect("legacy build")
        });
        emit("unrestricted", dimensions, values, keep, seconds, stats);
        let (seconds, stats) = time_build(|| {
            QLearning::new_adjacent(&grid, states.clone(), 10.0, &mut Rng::new(3))
                .expect("adjacent build")
        });
        assert!(stats.max_actions <= 2 * dimensions + 1);
        emit("adjacent", dimensions, values, keep, seconds, stats);
    }
}
