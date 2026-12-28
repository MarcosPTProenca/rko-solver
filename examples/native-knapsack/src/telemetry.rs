//! Problem-independent parts of the `solve` document.
//!
//! Objective:
//! - Report what the engine did, with which settings and with which core.
//!
//! Technical approach:
//! - Each function builds one JSON value from the settings or the engine result.
//!
//! Flow (pseudocode):
//! 1. Read the core identity recorded by `build.rs`.
//! 2. Convert reports, counts, settings and seconds to JSON.
//!
//! Important criteria:
//! - Counts and stop reasons come from the engine and are never estimated.
//!
//! Inputs/Outputs:
//! - Input: `Settings`, `Solution` and the instance read time.
//! - Output: JSON values used by `report`.

use crate::solve::Settings;
use crate::solve::Solution;
use serde_json::Value;
use serde_json::json;

/// Identity of the linked search core.
#[must_use]
pub fn core_identity() -> Value {
    json!({
        "name": "rko-core",
        "version": env!("RKO_CORE_VERSION"),
        "git_revision": env!("RKO_CORE_REVISION"),
        "dirty": env!("RKO_CORE_DIRTY").parse::<bool>().ok(),
    })
}

/// Every telemetry field of a `solve` document.
#[must_use]
pub fn run(settings: &Settings, solution: &Solution, read_seconds: f64) -> Value {
    json!({
        "searches": searches(solution),
        "evaluations": evaluations(solution),
        "seed": settings.seed,
        "configuration": configuration(settings, solution),
        "core": core_identity(),
        "timings": timings(solution, read_seconds),
    })
}

/// Per-search telemetry in portfolio order.
fn searches(solution: &Solution) -> Value {
    solution
        .result
        .reports
        .iter()
        .map(|report| {
            json!({
                "algorithm": report.algorithm,
                "seed": report.seed,
                "evaluations": report.evaluations,
                "stop_reason": report.stop.label(),
                "elapsed_seconds": report.elapsed,
            })
        })
        .collect()
}

/// Completed evaluation counts.
fn evaluations(solution: &Solution) -> Value {
    let result = &solution.result;
    let initialization = result.initialization.map_or(0, |work| work.evaluations);
    let per_search: Vec<u64> = result.reports.iter().map(|r| r.evaluations).collect();
    json!({
        "total": initialization + per_search.iter().sum::<u64>(),
        "initialization": initialization,
        "per_search": per_search,
    })
}

/// Effective run configuration.
fn configuration(settings: &Settings, solution: &Solution) -> Value {
    let searches: Vec<Value> = solution
        .specs
        .iter()
        .map(|spec| {
            json!({
                "algorithm": spec.algorithm.name(),
                "parameters": spec.offline,
                "adaptive": spec.adaptive,
            })
        })
        .collect();
    json!({
        "time_limit_seconds": settings.time_limit,
        "max_evaluations_per_search": settings.max_evaluations,
        "requested_threads": settings.threads,
        "workers": solution.result.workers,
        "adaptation": settings.adaptation.label(),
        "pool_size": settings.pool_size,
        "portfolio": searches,
    })
}

/// Seconds spent reading, solving and verifying.
fn timings(solution: &Solution, read_seconds: f64) -> Value {
    json!({
        "read_seconds": read_seconds,
        "solve_seconds": solution.solve_seconds,
        "verify_seconds": solution.verify_seconds,
    })
}
