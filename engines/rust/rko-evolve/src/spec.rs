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
    /// Optimal profit.
    pub optimum: u64,
    /// Loss of the constructive control.
    pub control_loss: f64,
}

/// Frozen protocol.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Version of this document.
    pub schema_version: u64,
    /// Problem family.
    pub family: String,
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

/// Loads one development instance with its reference and control.
fn panel_instance(path: &Path) -> Result<PanelInstance, String> {
    let content = read_text(path, MAX_INSTANCE_BYTES)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let entry = || -> Result<PanelInstance, String> {
        let instance = Instance::parse(content.as_bytes()).map_err(|error| error.to_string())?;
        let optimum = reference::optimum(&instance)?;
        Ok(PanelInstance {
            name: name.clone().into_owned(),
            sha256: sha256(content.as_bytes()),
            optimum,
            control_loss: reference::loss(optimum, reference::greedy(&instance))?,
            content: content.clone(),
        })
    };
    entry().map_err(|error| format!("instance '{name}': {error}"))
}

/// Checks that an axis of the panel is not empty, not too long and has no duplicates.
fn check_axis<T: std::hash::Hash + Eq>(name: &str, values: &[T]) -> Result<(), String> {
    let distinct: HashSet<&T> = values.iter().collect();
    if !(1..=MAX_AXIS).contains(&values.len()) || distinct.len() != values.len() {
        return Err(format!("{name} must have 1 to {MAX_AXIS} distinct entries"));
    }
    Ok(())
}

/// Checks the values that do not depend on other files.
fn check(configuration: &Configuration) -> Result<(), String> {
    configuration.limits.check()?;
    check_axis("solver_seeds", &configuration.solver_seeds)?;
    if !is_sha256(&configuration.image) {
        return Err("image must be the 64-digit content id of a local image".to_owned());
    }
    if !(1..=1_000_000).contains(&configuration.max_evaluations) {
        return Err("max_evaluations must be from 1 to 1000000".to_owned());
    }
    if !(0.0..1.0).contains(&configuration.min_improvement) {
        return Err("min_improvement must be at least 0 and below 1".to_owned());
    }
    Ok(())
}

/// Reads and checks a configuration file.
fn configuration(path: &Path) -> Result<Configuration, String> {
    let text = read_text(path, MAX_SPEC_BYTES)?;
    let Object(configuration): Object<Configuration> =
        serde_json::from_str(&text).map_err(|error| format!("malformed configuration: {error}"))?;
    check(&configuration)?;
    Ok(configuration)
}

/// Loads the panel, which must not repeat an instance.
fn panel(base: &Path, files: &[PathBuf]) -> Result<Vec<PanelInstance>, String> {
    let entries = files.iter().map(|file| panel_instance(&base.join(file)));
    let panel = entries.collect::<Result<Vec<_>, _>>()?;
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
    let configuration = configuration(path)?;
    let base = path.parent().unwrap_or(Path::new(""));
    let seed = read_text(&base.join(&configuration.seed_decoder), MAX_BYTES as u64)?;
    let seed = Source::parse(seed.as_bytes()).map_err(|error| format!("seed decoder: {error}"))?;
    let spec = Spec {
        schema_version: SCHEMA_VERSION,
        family: "knapsack".to_owned(),
        image: configuration.image,
        core: telemetry::core_identity(),
        seed_sha256: seed.sha256().to_owned(),
        panel: panel(base, &configuration.instances)?,
        solver_seeds: configuration.solver_seeds,
        max_evaluations: configuration.max_evaluations,
        min_improvement: configuration.min_improvement,
        limits: configuration.limits,
    };
    Ok((spec, seed))
}
