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
    /// Name of the instance the witness was produced for.
    name: String,
    /// City count of that instance.
    cities: usize,
    /// City ids in visiting order.
    tour: Option<Vec<u64>>,
    /// Claimed tour length.
    length: Option<u64>,
    /// Claimed objective.
    objective: Option<Object<SavedObjective>>,
}

impl Saved {
    /// Whether the claimed feasibility and objective agree with the claimed length.
    fn is_consistent(&self) -> bool {
        self.feasible == Some(true)
            && self.objective.as_ref().is_some_and(|Object(objective)| {
                objective.direction == "minimize" && objective.value == self.length
            })
    }
}

/// Objective of a saved solve document.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedObjective {
    /// Optimization direction.
    direction: String,
    /// Claimed value, equal to the claimed length.
    value: Option<u64>,
}

/// Document of a successful `validate`.
#[must_use]
pub fn validation(instance: &Instance) -> Value {
    json!({
        "schema_version": SCHEMA_VERSION,
        "status": "valid",
        "name": instance.name(),
        "cities": instance.coordinates().len(),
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
        "name": instance.name(),
        "cities": instance.coordinates().len(),
        "length": claim.length,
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
    let length = witness.map(|claim| claim.length);
    json!({
        "schema_version": SCHEMA_VERSION,
        "status": if witness.is_some() { "ok" } else { "no_result" },
        "feasible": witness.map(|_| true),
        "name": instance.name(),
        "cities": instance.coordinates().len(),
        "tour": witness.map(|claim| &claim.tour),
        "length": length,
        "objective": { "direction": "minimize", "value": length },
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
/// another instance, or a feasibility or objective that contradicts the claimed length.
pub fn saved_claim(instance: &Instance, bytes: &[u8]) -> Result<Claim, String> {
    let Object(saved): Object<Saved> =
        serde_json::from_slice(bytes).map_err(|error| format!("malformed solution: {error}"))?;
    if saved.schema_version != SCHEMA_VERSION {
        return Err(format!("solution schema_version must be {SCHEMA_VERSION}"));
    }
    let consistent = saved.is_consistent();
    let ("ok", Some(tour), Some(length)) = (saved.status.as_str(), saved.tour, saved.length) else {
        return Err("solution has no witness to verify".to_owned());
    };
    if !consistent {
        return Err("solution feasibility or objective contradicts its length".to_owned());
    }
    if (saved.name.as_str(), saved.cities) != (instance.name(), instance.coordinates().len()) {
        return Err("solution name or city count differs from the instance".to_owned());
    }
    Ok(Claim { tour, length })
}
