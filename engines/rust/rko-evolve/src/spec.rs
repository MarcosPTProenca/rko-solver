//! Evaluation protocol of a campaign, frozen before any feedback.
//!
//! Objective:
//! - Fix the seed, panel, score, margin and limits so that no result can change them.
//!
//! Technical approach:
//! - A strict JSON configuration is resolved into one self-contained `Spec`, which embeds the
//!   exact instance files, their references and the identity of the linked core.
//!
//! Flow (pseudocode):
//! 1. Parse the configuration, whose paths are relative to its own directory.
//! 2. Check every limit against its ceiling and every panel coordinate for duplicates.
//! 3. Load each instance, compute its optimum and its constructive control.
//!
//! Important criteria:
//! - Ceilings are those of the existing Self-Evolve policy: 10 proposals, 30 CPU minutes and
//!   90 elapsed minutes. A configuration can only lower them.
//! - The image is a full content id, never a tag.
//!
//! Inputs/Outputs:
//! - Input: the path of a configuration file.
//! - Output: `Spec` and the screened seed `Source`.

use crate::reference;
use crate::source::MAX_BYTES;
use crate::source::Source;
use crate::source::is_sha256;
use crate::source::sha256;
use problem_package::input::Object;
use problem_package::input::read_file;
use problem_package::instance::Instance;
use problem_package::telemetry;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;
use std::path::PathBuf;

/// Version of every document of this program.
pub const SCHEMA_VERSION: u64 = 1;
/// Largest accepted configuration or specification.
pub const MAX_SPEC_BYTES: u64 = 4 * 1024 * 1024;
/// Largest accepted development instance, because requests embed the panel.
const MAX_INSTANCE_BYTES: u64 = 64 * 1024;
/// Largest accepted number of instances and of solver seeds.
const MAX_AXIS: usize = 8;
/// Largest accepted custom decoder contract text.
const MAX_CONTRACT_BYTES: usize = 2000;
/// Largest accepted family identifier length.
const MAX_FAMILY_BYTES: usize = 64;

/// Optimization direction of a problem's original verified objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// Lower verified objective values are better.
    Minimize,
    /// Higher verified objective values are better.
    Maximize,
}

impl Direction {
    /// Canonical lowercase label matching `report::Claim::DIRECTION`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimize => "minimize",
            Self::Maximize => "maximize",
        }
    }
}

/// Default optimization direction for legacy Knapsack specifications.
fn default_direction() -> Direction {
    Direction::Maximize
}

/// Ceilings of one campaign.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Limits {
    /// Attempts, whatever their outcome.
    pub proposals: u32,
    /// Charged seconds of isolated work, on one processor.
    pub cpu_seconds: u64,
    /// Wall seconds since calibration started, including review time.
    pub elapsed_seconds: u64,
    /// Seconds of one compilation.
    pub compile_seconds: u64,
    /// Search seconds of one panel cell; reaching them fails the cell.
    pub cell_seconds: u64,
    /// Consecutive attempts without progress that end the campaign.
    pub patience: Option<u32>,
}

impl Default for Limits {
    /// The ceilings of the existing policy.
    fn default() -> Self {
        Self {
            proposals: 10,
            cpu_seconds: 1800,
            elapsed_seconds: 5400,
            compile_seconds: 300,
            cell_seconds: 20,
            patience: None,
        }
    }
}

impl Limits {
    /// Checks every value against its ceiling.
    fn check(&self) -> Result<(), String> {
        let patience = self.patience.unwrap_or(1);
        for (name, value, ceiling) in [
            ("proposals", u64::from(self.proposals), 10),
            ("cpu_seconds", self.cpu_seconds, 1800),
            ("elapsed_seconds", self.elapsed_seconds, 5400),
            ("compile_seconds", self.compile_seconds, 600),
            ("cell_seconds", self.cell_seconds, 60),
            ("patience", u64::from(patience), 10),
        ] {
            if !(1..=ceiling).contains(&value) {
                return Err(format!("{name} must be from 1 to {ceiling}"));
            }
        }
        Ok(())
    }
}

/// Configuration file written by the owner.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Configuration {
    /// Problem family; defaults to `"knapsack"`.
    #[serde(default)]
    family: Option<String>,
    /// Objective direction; defaults to `"maximize"` for `"knapsack"`, required otherwise.
    #[serde(default)]
    objective_direction: Option<Direction>,
    /// Optional positive per-instance reference objectives for normalized external scoring.
    #[serde(default)]
    references: Option<Vec<f64>>,
    /// Optional decoder contract text handed to proposers in request documents.
    #[serde(default)]
    decoder_contract: Option<String>,
    /// Content id of the runtime image.
    image: String,
    /// Existing decoder to improve.
    seed_decoder: PathBuf,
    /// Development instances.
    instances: Vec<PathBuf>,
    /// Seeds of the solver, used on every instance.
    solver_seeds: Vec<u64>,
    /// Evaluations after which each search stops.
    max_evaluations: u64,
    /// Loss reduction that an advance has to exceed.
    #[serde(default)]
    min_improvement: f64,
    /// Ceilings.
    #[serde(default)]
    limits: Limits,
}

/// One instance of the panel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PanelInstance {
    /// File name, for reports only.
    pub name: String,
    /// Hash of the exact file.
    pub sha256: String,
    /// Exact file content.
    pub content: String,
    /// Optimal profit, when the built-in Knapsack reference applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimum: Option<u64>,
    /// Loss of the constructive control, when the built-in Knapsack reference applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_loss: Option<f64>,
    /// Optional positive reference objective for normalized external scoring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
}

/// Frozen protocol.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Version of this document.
    pub schema_version: u64,
    /// Problem family.
    pub family: String,
    /// Optimization direction of the verified objective.
    #[serde(default = "default_direction")]
    pub direction: Direction,
    /// Optional custom decoder contract handed to proposers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder_contract: Option<String>,
    /// Content id of the runtime image.
    pub image: String,
    /// Identity of the search core linked into this controller.
    pub core: Value,
    /// Hash of the seed decoder.
    pub seed_sha256: String,
    /// Instances in evaluation order.
    pub panel: Vec<PanelInstance>,
    /// Seeds of the solver.
    pub solver_seeds: Vec<u64>,
    /// Evaluations after which each search stops.
    pub max_evaluations: u64,
    /// Loss reduction that an advance has to exceed.
    pub min_improvement: f64,
    /// Ceilings.
    pub limits: Limits,
}

impl Spec {
    /// Whether this campaign uses the built-in Knapsack verifier and exact DP reference.
    #[must_use]
    pub fn is_knapsack(&self) -> bool {
        self.family == "knapsack"
    }

    /// Whether zero loss is a proven unreachable-below optimum for every panel instance.
    #[must_use]
    pub fn has_exact_optimum(&self) -> bool {
        self.is_knapsack()
    }

    /// Decoder interface contract handed to proposers in request documents.
    #[must_use]
    pub fn interface_contract(&self) -> &str {
        if let Some(contract) = &self.decoder_contract {
            return contract.as_str();
        }
        if self.is_knapsack() {
            "Keep `pub struct Scratch` with `Default` and the exact signature of `pub fn decode`. \
             `selected` is all false on entry and must describe a selection whose weight fits the \
             capacity."
        } else {
            "Keep `pub struct Scratch` with `Default` and the exact signature of `pub fn decode` \
             in `src/decoder.rs`. Output must be a feasible decision representation verified by \
             the package's independent `verify` command."
        }
    }

    /// Human-readable description of the scoring rule handed to proposers.
    #[must_use]
    pub fn score_description(&self) -> &'static str {
        if self.is_knapsack() {
            return "Mean over instances of the mean over seeds of (optimum - profit) / optimum. \
                Lower is better. Every witness is verified independently.";
        }
        let has_reference = self.panel.iter().any(|entry| entry.reference.is_some());
        match (self.direction, has_reference) {
            (Direction::Minimize, true) => {
                "Mean over instances of the mean over seeds of (verified_objective - reference) / \
                 reference. Lower is better. Every witness is verified independently."
            }
            (Direction::Maximize, true) => {
                "Mean over instances of the mean over seeds of (reference - verified_objective) / \
                 reference. Lower is better. Every witness is verified independently."
            }
            (Direction::Minimize, false) => {
                "Mean over instances of the mean over seeds of the verified objective (minimize). \
                 Lower is better. Every witness is verified independently."
            }
            (Direction::Maximize, false) => {
                "Mean over instances of the mean over seeds of the negated verified objective \
                 (maximize). Lower is better. Every witness is verified independently."
            }
        }
    }

    /// Constructive control entries for built-in Knapsack instances.
    #[must_use]
    pub fn controls(&self) -> Vec<Value> {
        self.panel
            .iter()
            .filter_map(|entry| {
                entry.control_loss.map(|control_loss| {
                    serde_json::json!({ "instance": entry.name, "greedy_loss": control_loss })
                })
            })
            .collect()
    }

    /// Number of panel cells.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.panel.len() * self.solver_seeds.len()
    }

    /// Commit of the sources linked into this controller, which the image must share.
    ///
    /// # Errors
    ///
    /// Returns a message when this controller was built from other sources than the campaign.
    pub fn revision(&self) -> Result<&str, String> {
        if self.core != telemetry::core_identity() {
            return Err(
                "this controller was built from other sources than the campaign".to_owned(),
            );
        }
        Ok(self.core["git_revision"].as_str().unwrap_or_default())
    }
}

/// Reads a UTF-8 file of bounded size.
fn read_text(path: &Path, limit: u64) -> Result<String, String> {
    let bytes = read_file(path, limit)
        .map_err(|error| format!("cannot read '{}': {error}", path.display()))?;
    String::from_utf8(bytes).map_err(|_| format!("'{}' is not UTF-8", path.display()))
}

/// Loads one built-in Knapsack development instance with its exact reference and control.
fn knapsack_instance(path: &Path) -> Result<PanelInstance, String> {
    let content = read_text(path, MAX_INSTANCE_BYTES)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let entry = || -> Result<PanelInstance, String> {
        let instance = Instance::parse(content.as_bytes()).map_err(|error| error.to_string())?;
        let optimum = reference::optimum(&instance)?;
        let control_loss = reference::loss(optimum, reference::greedy(&instance))?;
        Ok(PanelInstance {
            name: name.clone().into_owned(),
            sha256: sha256(content.as_bytes()),
            optimum: Some(optimum),
            control_loss: Some(control_loss),
            reference: None,
            content: content.clone(),
        })
    };
    entry().map_err(|error| format!("instance '{name}': {error}"))
}

/// Loads one external-package development instance without assuming a problem schema.
fn external_instance(path: &Path, reference: Option<f64>) -> Result<PanelInstance, String> {
    let content = read_text(path, MAX_INSTANCE_BYTES)?;
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    if content.trim().is_empty() {
        return Err(format!("instance '{name}': file is empty"));
    }
    Ok(PanelInstance {
        name,
        sha256: sha256(content.as_bytes()),
        content,
        optimum: None,
        control_loss: None,
        reference,
    })
}

/// Checks that an axis of the panel is not empty, not too long and has no duplicates.
fn check_axis<T: std::hash::Hash + Eq>(name: &str, values: &[T]) -> Result<(), String> {
    let distinct: HashSet<&T> = values.iter().collect();
    if !(1..=MAX_AXIS).contains(&values.len()) || distinct.len() != values.len() {
        return Err(format!("{name} must have 1 to {MAX_AXIS} distinct entries"));
    }
    Ok(())
}

/// Resolves and validates the family slug and optimization direction.
fn resolve_problem(configuration: &Configuration) -> Result<(String, Direction), String> {
    let family = configuration
        .family
        .clone()
        .unwrap_or_else(|| "knapsack".to_owned());
    let valid_slug = (1..=MAX_FAMILY_BYTES).contains(&family.len())
        && family
            .bytes()
            .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'));
    if !valid_slug {
        return Err(
            "family must be 1 to 64 lowercase ASCII letters, digits, '-' or '_'".to_owned(),
        );
    }
    if family == "knapsack" {
        if configuration.objective_direction == Some(Direction::Minimize) {
            return Err("knapsack objective_direction must be 'maximize'".to_owned());
        }
        return Ok((family, Direction::Maximize));
    }
    let direction = configuration.objective_direction.ok_or_else(|| {
        "objective_direction ('minimize' or 'maximize') is required for external packages"
            .to_owned()
    })?;
    Ok((family, direction))
}

/// Validates optional per-instance positive reference objectives.
fn check_references(configuration: &Configuration, family: &str) -> Result<(), String> {
    let Some(references) = &configuration.references else {
        return Ok(());
    };
    if family == "knapsack" {
        return Err("knapsack computes exact references automatically".to_owned());
    }
    if references.len() != configuration.instances.len() {
        return Err("references must have the same length as instances".to_owned());
    }
    if references
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err("each reference must be finite and positive".to_owned());
    }
    Ok(())
}

/// Validates an optional custom decoder contract string.
fn check_contract(contract: Option<&str>) -> Result<(), String> {
    let Some(contract) = contract else {
        return Ok(());
    };
    let printable = |byte: u8| matches!(byte, b' '..=b'~' | b'\n' | b'\t');
    let valid = !contract.trim().is_empty()
        && contract.len() <= MAX_CONTRACT_BYTES
        && contract.bytes().all(printable);
    if !valid {
        return Err(format!(
            "decoder_contract must be 1 to {MAX_CONTRACT_BYTES} printable ASCII bytes"
        ));
    }
    Ok(())
}

/// Validates optional per-instance references and the optional decoder contract.
fn check_external_options(configuration: &Configuration, family: &str) -> Result<(), String> {
    check_references(configuration, family)?;
    check_contract(configuration.decoder_contract.as_deref())
}

/// Checks `min_improvement` for normalized `[0, 1)` or raw `[0, inf)` scoring.
fn check_margin(margin: f64, normalized: bool) -> Result<(), String> {
    if normalized && !(0.0..1.0).contains(&margin) {
        return Err("min_improvement must be at least 0 and below 1".to_owned());
    }
    if !normalized && (!margin.is_finite() || margin < 0.0) {
        return Err("min_improvement must be finite and at least 0".to_owned());
    }
    Ok(())
}

/// Checks the image id, evaluation budget, and improvement margin bounds.
fn check_runtime_bounds(configuration: &Configuration, family: &str) -> Result<(), String> {
    if !is_sha256(&configuration.image) {
        return Err("image must be the 64-digit content id of a local image".to_owned());
    }
    if !(1..=1_000_000).contains(&configuration.max_evaluations) {
        return Err("max_evaluations must be from 1 to 1000000".to_owned());
    }
    let normalized = family == "knapsack" || configuration.references.is_some();
    check_margin(configuration.min_improvement, normalized)
}

/// Checks the values that do not depend on other files.
fn check(configuration: &Configuration) -> Result<(String, Direction), String> {
    configuration.limits.check()?;
    check_axis("solver_seeds", &configuration.solver_seeds)?;
    let (family, direction) = resolve_problem(configuration)?;
    check_external_options(configuration, &family)?;
    check_runtime_bounds(configuration, &family)?;
    Ok((family, direction))
}

/// Reads and checks a configuration file.
fn configuration(path: &Path) -> Result<(Configuration, String, Direction), String> {
    let text = read_text(path, MAX_SPEC_BYTES)?;
    let Object(configuration): Object<Configuration> =
        serde_json::from_str(&text).map_err(|error| format!("malformed configuration: {error}"))?;
    let (family, direction) = check(&configuration)?;
    Ok((configuration, family, direction))
}

/// Loads the panel, which must not repeat an instance.
fn panel(
    base: &Path,
    family: &str,
    files: &[PathBuf],
    references: Option<&[f64]>,
) -> Result<Vec<PanelInstance>, String> {
    let panel = if family == "knapsack" {
        files
            .iter()
            .map(|file| knapsack_instance(&base.join(file)))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        files
            .iter()
            .enumerate()
            .map(|(index, file)| {
                let reference = references.map(|values| values[index]);
                external_instance(&base.join(file), reference)
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    let hashes: Vec<&str> = panel.iter().map(|entry| entry.sha256.as_str()).collect();
    check_axis("instances", &hashes)?;
    Ok(panel)
}

/// Resolves a configuration file into a frozen protocol and its seed decoder.
///
/// # Errors
///
/// Returns the first invalid value, instance or seed source.
pub fn freeze(path: &Path) -> Result<(Spec, Source), String> {
    let (configuration, family, direction) = configuration(path)?;
    let base = path.parent().unwrap_or(Path::new(""));
    let seed = read_text(&base.join(&configuration.seed_decoder), MAX_BYTES as u64)?;
    let seed = Source::parse(seed.as_bytes()).map_err(|error| format!("seed decoder: {error}"))?;
    let panel = panel(
        base,
        &family,
        &configuration.instances,
        configuration.references.as_deref(),
    )?;
    let spec = Spec {
        schema_version: SCHEMA_VERSION,
        family,
        direction,
        decoder_contract: configuration.decoder_contract,
        image: configuration.image,
        core: telemetry::core_identity(),
        seed_sha256: seed.sha256().to_owned(),
        panel,
        solver_seeds: configuration.solver_seeds,
        max_evaluations: configuration.max_evaluations,
        min_improvement: configuration.min_improvement,
        limits: configuration.limits,
    };
    Ok((spec, seed))
}
