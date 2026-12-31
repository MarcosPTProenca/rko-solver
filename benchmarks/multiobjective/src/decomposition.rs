//! Repeated independent scalar runs of the unchanged core under one evaluation budget.
//!
//! Objective:
//! - Approximate a front with one fixed scalarization per run.
//!
//! Technical approach:
//! - Each run is a single-threaded BRKGA portfolio with its own elite pool, so no cost-ranked
//!   state is shared across scalarizations.
//! - One decoder call per run is reserved to rebuild and verify its incumbent.
//!
//! Flow (pseudocode):
//! 1. Split the total budget minus one witness per run across the runs.
//! 2. Search, decode the incumbent again, verify it and offer it to the incumbent archive.
//! 3. Verify every entry of the observation archive.
//!
//! Important criteria:
//! - The total number of decoder calls equals the budget exactly.
//! - The incumbent archive holds at most one point per run by construction.
//!
//! Inputs/Outputs:
//! - Input: instance, rule, number of runs, budget and seed.
//! - Output: both archives and the measured decoder calls.

use crate::archive::Archive;
use crate::evaluator::Evaluator;
use crate::instance::Instance;
use crate::scalarize::Rule;
use crate::scalarize::Scalarization;
use crate::scalarize::Scalarized;
use crate::verify::verify;
use rko_core::config::MAX_TIME_LIMIT;
use rko_core::engine::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::Algorithm;
use rko_core::rng::derive_seed;
use std::error::Error;

/// Budget and reproducibility settings of one arm.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    /// Total decoder calls of the arm.
    pub budget: u64,
    /// Base seed of the arm.
    pub seed: u64,
    /// Capacity of every archive.
    pub capacity: usize,
}

/// Result of one decomposition arm.
#[derive(Debug)]
pub struct Outcome {
    /// Nondominated vectors among the verified run incumbents.
    pub incumbents: Archive,
    /// Nondominated vectors among everything the decoder produced.
    pub evaluated: Archive,
    /// Decoder calls actually made.
    pub evaluations: u64,
}

/// Verifies every entry of an archive against the instance.
///
/// # Errors
///
/// Returns the first verification failure.
pub fn verify_archive(instance: &Instance, archive: &Archive) -> Result<(), Box<dyn Error>> {
    for entry in archive.entries() {
        verify(instance, &entry.items, entry.objectives)?;
    }
    Ok(())
}

/// Runs `runs` scalar searches of `rule` that together make `plan.budget` decoder calls.
///
/// # Errors
///
/// Fails for a budget below two calls per run, an engine error or a rejected witness.
pub fn decompose(
    instance: &Instance,
    rule: Rule,
    runs: usize,
    plan: Plan,
) -> Result<Outcome, Box<dyn Error>> {
    let count = runs as u64;
    if runs == 0 || plan.budget / count < 2 {
        return Err("the budget needs at least two evaluations per run".into());
    }
    let search_budget = plan.budget - count;
    let evaluator = Evaluator::new(instance, plan.capacity);
    let mut incumbents = Archive::new(plan.capacity);
    let specs = [rko_core::presets::spec(Algorithm::Brkga, false)];
    for index in 0..runs {
        let extra = u64::from((index as u64) < search_budget % count);
        let problem = Scalarized {
            evaluator: &evaluator,
            scalarization: Scalarization::spread(instance, rule, index, runs),
        };
        let config = Config {
            seed: derive_seed(plan.seed, index as u64),
            time_limit: MAX_TIME_LIMIT,
            max_evaluations: Some(search_budget / count + extra),
            threads: Some(1),
            ..Config::default()
        };
        let result = run_portfolio(&problem, &specs, &config)?;
        let (items, objectives) = evaluator.witness(&result.best_keys);
        if problem.scalarization.cost(objectives) != result.best_cost {
            return Err("the incumbent did not reproduce its cost".into());
        }
        verify(instance, &items, objectives)?;
        incumbents.offer(objectives, || items);
    }
    let observed = evaluator.finish();
    verify_archive(instance, &observed.archive)?;
    Ok(Outcome {
        incumbents,
        evaluated: observed.archive,
        evaluations: observed.evaluations,
    })
}
