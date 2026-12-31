//! Freeze of the arms of a sealed study, before any sealed instance exists.
//!
//! Objective:
//! - Fix every decoder, the code identity, the images and the design, and remember every
//!   instance that was already exposed.
//!
//! Technical approach:
//! - The arms come from two finished campaigns per family, the evolution and the random-edit
//!   one, which must share one specification and the same number of attempts.
//! - Decoders are copied by hash into the study; `study.json` is written once, last.
//!
//! Flow (pseudocode):
//! 1. Open the four campaigns and check their identity, budget and provenance.
//! 2. Collect the arms and the exposed instance hashes.
//! 3. Write the decoders and the manifest.
//!
//! Important criteria:
//! - The owner confirms on the command line that every frozen decoder was read.
//! - A first proposal that the screen refused is frozen but never compiled.
//! - A study directory is frozen once and its manifest is addressed by its hash.
//!
//! Inputs/Outputs:
//! - Input: a study configuration naming the campaigns and further exposed files.
//! - Output: `study.json` and `decoders/`.

use crate::campaign::Campaign;
use crate::campaign::lock;
use crate::campaign::store;
use crate::edit::HARNESS;
use crate::journal::Event;
use crate::journal::Phase;
use crate::journal::Provenance;
use crate::source::MAX_BYTES;
use crate::source::Source;
use crate::source::sha256;
use crate::spec::MAX_SPEC_BYTES;
use crate::spec::SCHEMA_VERSION;
use crate::study::design::Arm;
use crate::study::design::Design;
use crate::study::design::Family;
use problem_package::input::Object;
use problem_package::input::read_file;
use problem_package::telemetry;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::fs::File;
use std::path::Path;
use std::path::PathBuf;

/// Name of the manifest file.
const MANIFEST_FILE: &str = "study.json";

/// Campaign directories of one family.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sources {
    /// Evolution campaign.
    evolved: PathBuf,
    /// Random-edit campaign.
    random: PathBuf,
}

/// Configuration file of a freeze; paths are relative to its directory.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Configuration {
    /// Knapsack campaigns.
    knapsack: Sources,
    /// TSP campaigns.
    tsp: Sources,
    /// Further instance files that any proposer, person or test has seen.
    #[serde(default)]
    exposed: Vec<PathBuf>,
}

/// One frozen decoder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    /// Arm.
    pub arm: Arm,
    /// Hash of the decoder.
    pub sha256: String,
    /// Whether the source screen refused it, so that it is never compiled.
    pub screened_out: bool,
}

/// What a campaign contributed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Origin {
    /// Hash of the campaign specification.
    pub spec_sha256: String,
    /// Attempts that the campaign used.
    pub attempts: u32,
    /// Declared origin of every proposal that passed the screen.
    pub proposals: Vec<Provenance>,
}

/// Frozen arms of one family.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenFamily {
    /// Family.
    pub family: Family,
    /// Content id of the runtime image.
    pub image: String,
    /// One decoder per arm.
    pub arms: Vec<Artifact>,
    /// Evolution campaign.
    pub evolved: Origin,
    /// Random-edit campaign.
    pub random: Origin,
}

/// Frozen study.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Version of this document.
    pub schema_version: u64,
    /// Protocol values.
    pub design: Design,
    /// Identity of the search core linked into the controller.
    pub core: Value,
    /// Hashes of every instance that was already exposed.
    pub exposed_sha256: BTreeSet<String>,
    /// Both families.
    pub families: Vec<FrozenFamily>,
}

/// Opened and locked study.
#[derive(Debug)]
pub struct Study {
    /// Study directory.
    directory: PathBuf,
    /// Frozen record.
    manifest: Manifest,
    /// Hash of the manifest file.
    digest: String,
    /// Held for the lifetime of the value.
    _lock: File,
}

/// Decoder files by hash.
type Decoders = Vec<(String, Vec<u8>)>;

/// Decoder bytes of every arm of one family.
struct Frozen {
    /// Manifest entry.
    family: FrozenFamily,
    /// Decoder files.
    decoders: Decoders,
}

/// Declared origins of the screened proposals.
fn proposals(campaign: &Campaign) -> Vec<Provenance> {
    let records = campaign.state().records.iter();
    records
        .filter_map(|record| match &record.event {
            Event::Submitted { provenance, .. } => Some(provenance.clone()),
            _ => None,
        })
        .collect()
}

/// Hash of the source of the first attempt.
fn first_proposal(campaign: &Campaign) -> Result<String, String> {
    let records = campaign.state().records.iter();
    let mut after = records
        .skip_while(|record| !matches!(record.event, Event::Requested { .. }))
        .skip(1);
    match after.next().map(|record| &record.event) {
        Some(Event::Submitted { source_sha256, .. }) => Ok(source_sha256.clone()),
        Some(Event::Decided {
            source_sha256: Some(source_sha256),
            ..
        }) => Ok(source_sha256.clone()),
        _ => Err("the first attempt of the evolution campaign has no source".to_owned()),
    }
}

/// Reads one retained decoder of a campaign directory and checks its hash.
fn decoder(directory: &Path, hash: &str) -> Result<Vec<u8>, String> {
    let path = directory.join("decoders").join(format!("{hash}.rs"));
    let bytes = read_file(&path, MAX_BYTES as u64)
        .map_err(|error| format!("cannot read decoder {hash}: {error}"))?;
    if sha256(&bytes) == hash {
        Ok(bytes)
    } else {
        Err(format!("decoder {hash} was changed after it was stored"))
    }
}

/// Opens a finished campaign of one family.
fn finished(directory: &Path, family: Family, design: &Design) -> Result<Campaign, String> {
    let campaign = Campaign::open(directory)?;
    let (spec, state) = (campaign.spec(), campaign.state());
    let refusal = if spec.family != family.label() {
        Some(format!("its family is not {}", family.label()))
    } else if spec.limits.proposals != design.proposals {
        Some(format!("it does not allow {} proposals", design.proposals))
    } else if state.phase != Phase::Ready || state.attempts == 0 {
        Some("it has no closed attempt or one is still open".to_owned())
    } else {
        spec.revision().err()
    };
    match refusal {
        Some(reason) => Err(format!("{}: {reason}", directory.display())),
        None => Ok(campaign),
    }
}

/// Requires the declared model on every proposal and the control mark on every random one.
fn check_provenance(evolved: &Origin, random: &Origin, design: &Design) -> Result<(), String> {
    if let Some(other) = evolved.proposals.iter().find(|p| p.model != design.model) {
        return Err(format!(
            "an evolution proposal declares model '{}', the protocol requires '{}'",
            other.model, design.model
        ));
    }
    if random.proposals.iter().any(|p| p.harness != HARNESS) {
        return Err("a random-edit campaign holds a proposal of another origin".to_owned());
    }
    Ok(())
}

/// What a campaign contributes to the manifest.
fn origin(campaign: &Campaign) -> Result<Origin, String> {
    let spec = serde_json::to_vec(campaign.spec()).map_err(|error| error.to_string())?;
    Ok(Origin {
        spec_sha256: sha256(&spec),
        attempts: campaign.state().attempts,
        proposals: proposals(campaign),
    })
}

/// Arms of one family with their decoder bytes.
fn arms(
    directories: &[PathBuf; 2],
    campaigns: &[Campaign; 2],
) -> Result<Vec<(Artifact, Vec<u8>)>, String> {
    let [evolved, random] = campaigns;
    let seed = evolved.spec().seed_sha256.clone();
    let hashes = [
        (Arm::Seed, 0, seed),
        (Arm::Evolved, 0, evolved.state().incumbent()?.sha256.clone()),
        (Arm::Random, 1, random.state().incumbent()?.sha256.clone()),
        (Arm::First, 0, first_proposal(evolved)?),
    ];
    hashes
        .into_iter()
        .map(|(arm, campaign, hash)| {
            let bytes = decoder(&directories[campaign], &hash)?;
            let artifact = Artifact {
                arm,
                screened_out: Source::parse(&bytes).is_err(),
                sha256: hash,
            };
            Ok((artifact, bytes))
        })
        .collect()
}

/// Requires two campaigns that differ only in the origin of their proposals.
fn check_pair(
    family: Family,
    campaigns: &[Campaign; 2],
    design: &Design,
) -> Result<[Origin; 2], String> {
    let [evolved, random] = campaigns;
    if evolved.spec() != random.spec() {
        return Err(format!(
            "the {} campaigns do not share one specification",
            family.label()
        ));
    }
    if evolved.state().attempts != random.state().attempts {
        return Err(format!(
            "the {} campaigns used different numbers of proposals",
            family.label()
        ));
    }
    let origins = [origin(evolved)?, origin(random)?];
    check_provenance(&origins[0], &origins[1], design)?;
    Ok(origins)
}

/// Freezes one family and adds its panel to the exposed hashes.
fn freeze_family(
    base: &Path,
    family: Family,
    sources: &Sources,
    design: &Design,
    exposed: &mut BTreeSet<String>,
) -> Result<Frozen, String> {
    let directories = [base.join(&sources.evolved), base.join(&sources.random)];
    let campaigns = [
        finished(&directories[0], family, design)?,
        finished(&directories[1], family, design)?,
    ];
    let origins = check_pair(family, &campaigns, design)?;
    let [evolved, _] = &campaigns;
    exposed.extend(
        evolved
            .spec()
            .panel
            .iter()
            .map(|entry| entry.sha256.clone()),
    );
    let (artifacts, bytes): (Vec<Artifact>, Vec<Vec<u8>>) =
        arms(&directories, &campaigns)?.into_iter().unzip();
    let decoders = artifacts.iter().map(|a| a.sha256.clone()).zip(bytes);
    let [evolved_origin, random_origin] = origins;
    Ok(Frozen {
        decoders: decoders.collect(),
        family: FrozenFamily {
            family,
            image: evolved.spec().image.clone(),
            arms: artifacts,
            evolved: evolved_origin,
            random: random_origin,
        },
    })
}

/// Reads a configuration file.
fn configuration(path: &Path) -> Result<Configuration, String> {
    let bytes = read_file(path, MAX_SPEC_BYTES)
        .map_err(|error| format!("cannot read the configuration: {error}"))?;
    let Object(configuration): Object<Configuration> = serde_json::from_slice(&bytes)
        .map_err(|error| format!("malformed configuration: {error}"))?;
    Ok(configuration)
}

/// Builds the manifest and the decoder files that it names.
fn assemble(path: &Path, design: Design) -> Result<(Manifest, Decoders), String> {
    let configuration = configuration(path)?;
    let base = path.parent().unwrap_or(Path::new(""));
    let mut exposed = BTreeSet::new();
    for file in &configuration.exposed {
        let bytes = read_file(&base.join(file), MAX_SPEC_BYTES)
            .map_err(|error| format!("cannot read '{}': {error}", file.display()))?;
        exposed.insert(sha256(&bytes));
    }
    let mut families = Vec::new();
    let mut decoders = Vec::new();
    for family in Family::ALL {
        let sources = match family {
            Family::Knapsack => &configuration.knapsack,
            Family::Tsp => &configuration.tsp,
        };
        let frozen = freeze_family(base, family, sources, &design, &mut exposed)?;
        families.push(frozen.family);
        decoders.extend(frozen.decoders);
    }
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        design,
        core: telemetry::core_identity(),
        exposed_sha256: exposed,
        families,
    };
    Ok((manifest, decoders))
}

impl Study {
    /// Freezes the arms of the campaigns named by `configuration` into a new directory.
    ///
    /// # Errors
    ///
    /// Returns a message for an unfinished or inconsistent campaign or an existing directory.
    pub fn freeze(directory: &Path, configuration: &Path, design: Design) -> Result<Self, String> {
        let (manifest, decoders) = assemble(configuration, design)?;
        let text = serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?;
        fs::create_dir(directory)
            .and_then(|()| fs::create_dir(directory.join("decoders")))
            .map_err(|error| format!("cannot create '{}': {error}", directory.display()))?;
        for (hash, bytes) in decoders {
            store(
                &directory.join("decoders").join(format!("{hash}.rs")),
                &bytes,
            )?;
        }
        store(&directory.join(MANIFEST_FILE), &text)?;
        Self::open(directory)
    }

    /// Opens a frozen study built by this controller.
    ///
    /// # Errors
    ///
    /// Returns a message for a damaged manifest, another controller or a concurrent one.
    pub fn open(directory: &Path) -> Result<Self, String> {
        let text = read_file(&directory.join(MANIFEST_FILE), MAX_SPEC_BYTES)
            .map_err(|error| format!("cannot open the study: {error}"))?;
        let manifest: Manifest = serde_json::from_slice(&text)
            .map_err(|error| format!("malformed manifest: {error}"))?;
        if manifest.core != telemetry::core_identity() {
            return Err("this controller was built from other sources than the study".to_owned());
        }
        Ok(Self {
            directory: directory.to_owned(),
            manifest,
            digest: sha256(&text),
            _lock: lock(directory)?,
        })
    }

    /// Frozen record.
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Hash of the manifest file, which the owner approves before collection.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Path inside the study directory.
    #[must_use]
    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.join(name)
    }

    /// Text of a frozen decoder.
    ///
    /// # Errors
    ///
    /// Returns a message when the file is missing, changed or refused by the screen.
    pub fn source(&self, hash: &str) -> Result<Source, String> {
        Source::parse(&decoder(&self.directory, hash)?)
    }
}
