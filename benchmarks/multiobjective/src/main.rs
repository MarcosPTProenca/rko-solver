//! Smoke comparison runner of the multiobjective research spike.
//!
//! Objective:
//! - Run the preregistered smoke matrix of `protocol.md` and print one CSV row per front.
//!
//! Technical approach:
//! - Every arm of an instance and seed gets the same decoder-call budget.
//!
//! Flow (pseudocode):
//! 1. Read each instance file given on the command line.
//! 2. Run both decompositions and NSGA-II for every seed.
//! 3. Score each archive against the published front.
//!
//! Important criteria:
//! - No wall time is measured; only fixed work is compared.
//! - A run that does not use its budget exactly fails the program.
//!
//! Inputs/Outputs:
//! - Input: instance paths as arguments.
//! - Output: CSV on standard output.

use rko_multiobjective::archive::Archive;
use rko_multiobjective::decomposition::Plan;
use rko_multiobjective::decomposition::decompose;
use rko_multiobjective::instance::Instance;
use rko_multiobjective::metrics::indicators;
use rko_multiobjective::nsga2::evolve;
use rko_multiobjective::scalarize::Rule;
use std::error::Error;
use std::path::Path;

/// Decoder calls of every arm.
const BUDGET: u64 = 100_000;
/// Scalar runs of every decomposition arm.
const RUNS: usize = 20;
/// Paired seeds of the smoke comparison.
const SEEDS: [u64; 3] = [1, 2, 3];
/// Capacity of every archive.
const CAPACITY: usize = 100_000;

/// Identity of one output row.
struct Cell<'a> {
    /// Instance file name.
    instance: &'a str,
    /// Published front.
    reference: &'a Instance,
    /// Seed of the arm.
    seed: u64,
}

impl Cell<'_> {
    /// Prints the row of one archive.
    fn row(&self, arm: &str, archive: &Archive, evaluations: u64) -> Result<(), Box<dyn Error>> {
        if evaluations != BUDGET {
            return Err(format!("{arm} used {evaluations} of {BUDGET} evaluations").into());
        }
        let score = indicators(&self.reference.reference, &archive.front())
            .ok_or("the instance has no reference front")?;
        println!(
            "{},{},{arm},{BUDGET},{evaluations},{},{},{},{},{:.6},{:.6},{}",
            self.instance,
            self.seed,
            archive.entries().len(),
            self.reference.reference.len(),
            score.found,
            score.beyond,
            score.hv_ratio,
            score.igd_plus,
            archive.truncated(),
        );
        Ok(())
    }

    /// Runs the three arms of this instance and seed.
    fn compare(&self) -> Result<(), Box<dyn Error>> {
        let plan = Plan {
            budget: BUDGET,
            seed: self.seed,
            capacity: CAPACITY,
        };
        for (name, rule) in [
            ("weighted_sum", Rule::WeightedSum),
            ("tchebycheff", Rule::Tchebycheff),
        ] {
            let outcome = decompose(self.reference, rule, RUNS, plan)?;
            let used = outcome.evaluations;
            self.row(&format!("{name}/incumbents"), &outcome.incumbents, used)?;
            self.row(&format!("{name}/evaluated"), &outcome.evaluated, used)?;
        }
        let observed = evolve(self.reference, plan)?;
        self.row("nsga2/evaluated", &observed.archive, observed.evaluations)
    }
}

/// Runs the smoke matrix over the instance files named as arguments.
fn main() -> Result<(), Box<dyn Error>> {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        return Err("usage: rko-multiobjective INSTANCE...".into());
    }
    println!(
        "instance,seed,arm,budget,evaluations,points,reference_points,found,beyond_reference,\
         hv_ratio,igd_plus,truncated"
    );
    for path in paths {
        let instance = Instance::parse(&std::fs::read_to_string(&path)?)?;
        let name = Path::new(&path)
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("instance path has no file name")?;
        for seed in SEEDS {
            Cell {
                instance: name,
                reference: &instance,
                seed,
            }
            .compare()?;
        }
    }
    Ok(())
}
