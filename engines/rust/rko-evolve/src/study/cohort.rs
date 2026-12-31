//! Seeded generator of the sealed cohorts and their fixed references.
//!
//! Objective:
//! - Turn the secret seed of the owner into instances that were never exposed, each with the
//!   reference that every arm is measured against, before any arm runs.
//!
//! Technical approach:
//! - Every instance has its own stream of the seed, its family, size and index.
//! - Knapsack references are dynamic programming optima; TSP references are the fixed
//!   multistart tour of `tour`.
//! - A new hash is compared with every exposed hash of the manifest.
//!
//! Flow (pseudocode):
//! 1. Require a frozen study without a cohort.
//! 2. Generate, check and write each instance with its reference.
//! 3. Write `cohort.json` once, last.
//!
//! Important criteria:
//! - The seed is never stored, printed or returned.
//! - A study gets one cohort.
//!
//! Inputs/Outputs:
//! - Input: a study directory and the seed.
//! - Output: `cohort/` files and `cohort.json`.

use crate::campaign::store;
use crate::reference;
use crate::source::sha256;
use crate::stream::Stream;
use crate::study::design::Design;
use crate::study::design::Family;
use crate::study::manifest::Study;
use crate::tour;
use problem_package::instance::Instance;
use serde::Deserialize;
use serde::Serialize;
use serde_json::json;
use std::collections::HashSet;
use std::fs;

/// File that lists the cohort.
pub(crate) const COHORT_FILE: &str = "cohort.json";

/// One sealed instance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sealed {
    /// Family.
    pub family: Family,
    /// Items or cities.
    pub size: usize,
    /// File name in `cohort/`.
    pub name: String,
    /// Hash of the exact file.
    pub sha256: String,
    /// Optimal profit, or the fixed reference tour length.
    pub reference: u64,
}

/// Coordinates of one city.
type City = (u32, u32);

/// Writes a Knapsack instance of `size` items.
fn knapsack(design: &Design, size: usize, stream: &mut Stream) -> Result<(String, u64), String> {
    let mut total = 0;
    let items: Vec<_> = (1..=size)
        .map(|id| {
            let weight = 1 + stream.below(design.knapsack_max_value);
            let profit = 1 + stream.below(design.knapsack_max_value);
            total += weight;
            json!({ "id": id.to_string(), "weight": weight, "profit": profit })
        })
        .collect();
    let document = json!({ "format_version": 1, "capacity": total / 2, "items": items });
    let content = format!("{document}\n");
    let instance = Instance::parse(content.as_bytes()).map_err(|error| error.to_string())?;
    let optimum = reference::optimum(&instance)?;
    Ok((content, optimum))
}

/// Writes a TSP instance of `size` cities.
fn tsp(
    design: &Design,
    name: &str,
    size: usize,
    stream: &mut Stream,
) -> Result<(String, u64), String> {
    let bound = u64::from(design.tsp_max_coordinate) + 1;
    let cities: Vec<City> = (0..size)
        .map(|_| (stream.below(bound) as u32, stream.below(bound) as u32))
        .collect();
    let lines: String = cities
        .iter()
        .enumerate()
        .map(|(index, (x, y))| format!("{} {x} {y}\n", index + 1))
        .collect();
    let content = format!(
        "NAME : {name}\nTYPE : TSP\nDIMENSION : {size}\nEDGE_WEIGHT_TYPE : EUC_2D\n\
         NODE_COORD_SECTION\n{lines}EOF\n"
    );
    let length = tour::reference_length(&cities)?;
    Ok((content, length))
}

/// Generates one instance and its reference.
fn instance(
    design: &Design,
    family: Family,
    position: (usize, usize),
    seed: u64,
) -> Result<(Sealed, String), String> {
    let (size, index) = position;
    let words = [seed, family as u64, size as u64, index as u64];
    let mut stream = Stream::new(&design.generator, &words);
    let (name, (content, reference)) = match family {
        Family::Knapsack => {
            let name = format!("knapsack-{size}-{index:02}.json");
            (name, knapsack(design, size, &mut stream)?)
        }
        Family::Tsp => {
            let stem = format!("tsp-{size}-{index:02}");
            let generated = tsp(design, &stem, size, &mut stream)?;
            (format!("{stem}.tsp"), generated)
        }
    };
    let sealed = Sealed {
        family,
        size,
        name,
        sha256: sha256(content.as_bytes()),
        reference,
    };
    Ok((sealed, content))
}

/// Family, size and index of every instance of the design.
fn positions(design: &Design) -> Vec<(Family, usize, usize)> {
    let mut positions = Vec::new();
    for family in Family::ALL {
        for &size in design.sizes(family) {
            positions.extend((0..design.instances_per_size).map(|index| (family, size, index)));
        }
    }
    positions
}

/// Writes every instance of a study, none of which may be exposed or repeated.
fn write_instances(study: &Study, seed: u64) -> Result<Vec<Sealed>, String> {
    let manifest = study.manifest();
    let mut seen: HashSet<String> = manifest.exposed_sha256.iter().cloned().collect();
    let mut cohort = Vec::new();
    for (family, size, index) in positions(&manifest.design) {
        let (sealed, content) = instance(&manifest.design, family, (size, index), seed)?;
        if !seen.insert(sealed.sha256.clone()) {
            return Err(format!("instance {} was already exposed", sealed.name));
        }
        store(&study.path("cohort").join(&sealed.name), content.as_bytes())?;
        cohort.push(sealed);
    }
    Ok(cohort)
}

/// Generates the cohort of a frozen study from the seed of the owner.
///
/// # Errors
///
/// Returns a message when the study already has a cohort, an instance was exposed or repeats,
/// or a file cannot be written.
pub fn generate(study: &Study, seed: u64) -> Result<Vec<Sealed>, String> {
    let listing = study.path(COHORT_FILE);
    if listing.exists() {
        return Err("the study already has its cohort".to_owned());
    }
    fs::create_dir_all(study.path("cohort"))
        .map_err(|error| format!("cannot create the cohort directory: {error}"))?;
    let cohort = write_instances(study, seed)?;
    let text = serde_json::to_vec_pretty(&cohort).map_err(|error| error.to_string())?;
    store(&listing, &text)?;
    Ok(cohort)
}
