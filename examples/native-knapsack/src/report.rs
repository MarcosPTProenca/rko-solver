//! Versioned JSON documents of the command-line interface.
//!
//! Objective:
//! - Give scripts and agents a stable, self-describing result, and read it back for replay.
//!
//! Technical approach:
//! - Documents are built with `serde_json`; `schema_version` changes on incompatible edits.
//!
//! Flow (pseudocode):
//! 1. Describe the witness, or nulls when there is none.
//! 2. Add telemetry, configuration, core identity and timings.
//! 3. For replay, check version and status and extract the claim.
//!
//! Important criteria:
//! - A missing witness is `status: "no_result"` with null solution fields.
//! - The objective value is the maximized profit, not the engine cost.
//!
//! Inputs/Outputs:
//! - Input: instance, settings, solution and read time; or a saved solve document.
//! - Output: a JSON value; or a `Claim` with its capacity.

use crate::instance::Instance;
use crate::solve::Settings;
use crate::solve::Solution;
use crate::solve::portfolio;
use crate::verify::Claim;
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;

/// Version of every document this binary writes and accepts.
pub const SCHEMA_VERSION: u64 = 1;

/// Fields of a saved solve document needed for replay; other fields are ignored.
#[derive(Deserialize)]
struct Saved {
    /// Document version.
    schema_version: u64,
    /// `ok` or `no_result`.
    status: String,
    /// Claimed feasibility.
    feasible: Option<bool>,
    /// Selected ids.
    selected: Option<Vec<String>>,
    /// Claimed profit.
    profit: Option<u64>,
    /// Claimed weight.
    weight: Option<u64>,
    /// Capacity the witness was produced for.
    capacity: u64,
    /// Claimed objective.
    objective: Option<SavedObjective>,
}

impl Saved {
    /// Whether the claimed feasibility and objective agree with the claimed profit.
    fn is_consistent(&self) -> bool {
        self.feasible == Some(true)
            && self.objective.as_ref().is_some_and(|objective| {
                objective.direction == "maximize" && objective.value == self.profit
            })
    }
}

/// Objective of a saved solve document.
#[derive(Deserialize)]
struct SavedObjective {
    /// Optimization direction.
    direction: String,
    /// Claimed value, equal to the claimed profit.
    value: Option<u64>,
}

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

/// Document of a successful `validate`.
#[must_use]
pub fn validation(instance: &Instance) -> Value {
    json!({
        "schema_version": SCHEMA_VERSION,
        "status": "valid",
        "items": instance.items().len(),
        "capacity": instance.capacity(),
        "core": core_identity(),
    })
}

/// Document of a successful `verify`.
#[must_use]
pub fn verification(instance: &Instance, claim: &Claim) -> Value {
    json!({
        "schema_version": SCHEMA_VERSION,
        "status": "verified",
        "feasible": true,
        "selected_count": claim.selected.len(),
        "profit": claim.profit,
        "weight": claim.weight,
        "capacity": instance.capacity(),
    })
}

/// Document of a `solve`.
#[must_use]
pub fn solution(
    instance: &Instance,
    settings: &Settings,
    solution: &Solution,
    read_seconds: f64,
) -> Value {
    let witness = solution.witness.as_ref();
    let profit = witness.map(|claim| claim.profit);
    json!({
        "schema_version": SCHEMA_VERSION,
        "status": if witness.is_some() { "ok" } else { "no_result" },
        "feasible": witness.map(|_| true),
        "selected": witness.map(|claim| &claim.selected),
        "profit": profit,
        "weight": witness.map(|claim| claim.weight),
        "capacity": instance.capacity(),
        "objective": { "direction": "maximize", "value": profit },
        "searches": searches(solution),
        "evaluations": evaluations(solution),
        "seed": settings.seed,
        "configuration": configuration(settings, solution.result.workers),
        "core": core_identity(),
        "timings": {
            "read_seconds": read_seconds,
            "solve_seconds": solution.solve_seconds,
            "verify_seconds": solution.verify_seconds,
        },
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
fn configuration(settings: &Settings, workers: usize) -> Value {
    let searches: Vec<Value> = portfolio()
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
        "workers": workers,
        "portfolio": searches,
    })
}

/// Extracts the claim and capacity of a saved solve document.
///
/// # Errors
///
/// Returns a message for malformed documents, other versions, documents without a witness or
/// a feasibility or objective that contradicts the claimed profit.
pub fn saved_claim(bytes: &[u8]) -> Result<(Claim, u64), String> {
    let saved: Saved =
        serde_json::from_slice(bytes).map_err(|error| format!("malformed solution: {error}"))?;
    if saved.schema_version != SCHEMA_VERSION {
        return Err(format!("solution schema_version must be {SCHEMA_VERSION}"));
    }
    let consistent = saved.is_consistent();
    match (
        saved.status.as_str(),
        saved.selected,
        saved.profit,
        saved.weight,
    ) {
        ("ok", Some(_), Some(_), Some(_)) if !consistent => {
            Err("solution feasibility or objective contradicts its profit".to_owned())
        }
        ("ok", Some(selected), Some(profit), Some(weight)) => Ok((
            Claim {
                selected,
                profit,
                weight,
            },
            saved.capacity,
        )),
        _ => Err("solution has no witness to verify".to_owned()),
    }
}
