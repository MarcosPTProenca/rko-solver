//! Versioned JSON documents of the command-line interface.
//!
//! Objective:
//! - Give scripts and agents a stable, self-describing result, and read it back for replay.
//!
//! Technical approach:
//! - Each document merges the fields of `Instance::summary` and of the serialized `Claim`
//!   with fields that every problem shares. `SCHEMA_VERSION` changes on incompatible edits.
//!
//! Flow (pseudocode):
//! 1. Describe the witness, or nulls when there is none, and add the telemetry.
//! 2. For replay, compare the shared and instance fields and extract the claim.
//!
//! Important criteria:
//! - A missing witness is `status: "no_result"` with null claim fields.
//! - The objective value has the original direction; it is not the engine cost.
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
use serde::de::DeserializeOwned;
use serde_json::Map;
use serde_json::Value;
use serde_json::json;

/// Version of every document this binary writes and accepts.
pub const SCHEMA_VERSION: u64 = 1;

/// Problem-independent claims of a saved solve document.
#[derive(Deserialize)]
struct Saved {
    /// Document version.
    schema_version: u64,
    /// `ok` or `no_result`.
    status: String,
    /// Claimed feasibility.
    feasible: Option<bool>,
    /// Claimed objective.
    objective: Value,
}

impl Saved {
    /// Checks that this version of the document can carry a claim and has one.
    fn check_witness(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            Err(format!("solution schema_version must be {SCHEMA_VERSION}"))
        } else if self.status != "ok" {
            Err("solution has no witness to verify".to_owned())
        } else {
            Ok(())
        }
    }
}

/// Merges JSON objects into one document.
fn merge<const N: usize>(parts: [Value; N]) -> Value {
    let fields = parts.into_iter().flat_map(|part| match part {
        Value::Object(fields) => fields,
        _ => Map::new(),
    });
    fields.collect()
}

/// Fields of a claim, all null when there is none.
fn claim_fields(claim: Option<&Claim>) -> Value {
    match claim {
        Some(claim) => json!(claim),
        None => {
            let mut fields = json!(Claim::default());
            fields
                .as_object_mut()
                .into_iter()
                .flat_map(Map::values_mut)
                .for_each(|value| *value = Value::Null);
            fields
        }
    }
}

/// Objective entry of a claim, with a null value when there is none.
fn objective(claim: Option<&Claim>) -> Value {
    json!({ "direction": Claim::DIRECTION, "value": claim.map(Claim::value) })
}

/// Document of a successful `validate`.
#[must_use]
pub fn validation(instance: &Instance) -> Value {
    let shared = json!({
        "schema_version": SCHEMA_VERSION,
        "status": "valid",
        "core": telemetry::core_identity(),
    });
    merge([shared, instance.summary()])
}

/// Document of a successful `verify`.
#[must_use]
pub fn verification(instance: &Instance, claim: &Claim) -> Value {
    let shared = json!({
        "schema_version": SCHEMA_VERSION,
        "status": "verified",
        "feasible": true,
        "objective": objective(Some(claim)),
    });
    merge([shared, instance.summary(), claim_fields(Some(claim))])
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
    let shared = json!({
        "schema_version": SCHEMA_VERSION,
        "status": if witness.is_some() { "ok" } else { "no_result" },
        "feasible": witness.map(|_| true),
        "objective": objective(witness),
    });
    merge([
        shared,
        instance.summary(),
        claim_fields(witness),
        telemetry::run(settings, solution, read_seconds),
    ])
}

/// Parses the fields of `T` from a JSON object, ignoring the others.
fn parse<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    serde_json::from_slice(bytes)
        .map(|Object(value)| value)
        .map_err(|error| format!("malformed solution: {error}"))
}

/// Checks the instance facts of a saved document.
fn check_summary(instance: &Instance, fields: &Map<String, Value>) -> Result<(), String> {
    let summary = instance.summary();
    let expected = summary.as_object().into_iter().flatten();
    for (name, value) in expected {
        if fields.get(name) != Some(value) {
            return Err(format!("solution {name} differs from the instance"));
        }
    }
    Ok(())
}

/// Extracts the claim of a saved solve document written for `instance`.
///
/// # Errors
///
/// Returns a message for malformed documents, other versions, documents without a witness,
/// another instance, or a feasibility or objective that contradicts the claim.
pub fn saved_claim(instance: &Instance, bytes: &[u8]) -> Result<Claim, String> {
    let saved: Saved = parse(bytes)?;
    saved.check_witness()?;
    let claim: Claim = parse(bytes)?;
    let claimed = (saved.feasible, saved.objective);
    if claimed != (Some(true), objective(Some(&claim))) {
        return Err("solution feasibility or objective contradicts its claim".to_owned());
    }
    check_summary(instance, &parse(bytes)?)?;
    Ok(claim)
}
