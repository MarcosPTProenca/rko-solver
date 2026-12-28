//! Versioned JSON documents of the command-line interface.
//!
//! Objective:
//! - Give scripts and agents a stable, self-describing result, and read it back for replay.
//!
//! Technical approach:
//! - Documents are built with `serde_json`; `schema_version` changes on incompatible edits.
//!
//! Flow (pseudocode):
//! 1. Describe the witness, or nulls when there is none, and add the telemetry.
//! 2. For replay, check every field that is not part of the claim and extract the claim.
//!
//! Important criteria:
//! - A missing witness is `status: "no_result"` with null solution fields.
//! - The objective value is the maximized profit, not the engine cost.
//! - Between them, `saved_claim` and `verify` check every solution field of a saved document.
//!
//! Inputs/Outputs:
//! - Input: instance, settings, solution and read time; or a saved solve document.
//! - Output: a JSON value; or a `Claim`.

use crate::input::Object;
use crate::instance::Instance;
use crate::solve::Settings;
use crate::solve::Solution;
use crate::telemetry;
use crate::verify::Claim;
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;

/// Version of every document this binary writes and accepts.
pub const SCHEMA_VERSION: u64 = 1;

/// Fields of a saved solve document needed for replay; telemetry fields are ignored.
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
    objective: Option<Object<SavedObjective>>,
}

impl Saved {
    /// Whether the claimed feasibility and objective agree with the claimed profit.
    fn is_consistent(&self) -> bool {
        self.feasible == Some(true)
            && self.objective.as_ref().is_some_and(|Object(objective)| {
                objective.direction == "maximize" && objective.value == self.profit
            })
    }
}

/// Objective of a saved solve document.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedObjective {
    /// Optimization direction.
    direction: String,
    /// Claimed value, equal to the claimed profit.
    value: Option<u64>,
}

/// Document of a successful `validate`.
#[must_use]
pub fn validation(instance: &Instance) -> Value {
    json!({
        "schema_version": SCHEMA_VERSION,
        "status": "valid",
        "items": instance.items().len(),
        "capacity": instance.capacity(),
        "core": telemetry::core_identity(),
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
        "searches": telemetry::searches(solution),
        "evaluations": telemetry::evaluations(solution),
        "seed": settings.seed,
        "configuration": telemetry::configuration(settings, solution),
        "core": telemetry::core_identity(),
        "timings": telemetry::timings(solution, read_seconds),
    })
}

/// Extracts the claim of a saved solve document written for `instance`.
///
/// # Errors
///
/// Returns a message for malformed documents, other versions, documents without a witness,
/// another capacity, or a feasibility or objective that contradicts the claimed profit.
pub fn saved_claim(instance: &Instance, bytes: &[u8]) -> Result<Claim, String> {
    let Object(saved): Object<Saved> =
        serde_json::from_slice(bytes).map_err(|error| format!("malformed solution: {error}"))?;
    if saved.schema_version != SCHEMA_VERSION {
        return Err(format!("solution schema_version must be {SCHEMA_VERSION}"));
    }
    let consistent = saved.is_consistent();
    let ("ok", Some(selected), Some(profit), Some(weight)) = (
        saved.status.as_str(),
        saved.selected,
        saved.profit,
        saved.weight,
    ) else {
        return Err("solution has no witness to verify".to_owned());
    };
    if !consistent {
        return Err("solution feasibility or objective contradicts its profit".to_owned());
    }
    if saved.capacity != instance.capacity() {
        return Err("solution capacity differs from the instance".to_owned());
    }
    Ok(Claim {
        selected,
        profit,
        weight,
    })
}
