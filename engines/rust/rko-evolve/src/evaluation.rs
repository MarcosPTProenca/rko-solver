//! Independent evaluation of one decoder on the frozen panel.
//!
//! Objective:
//! - Turn untrusted worker output into a score that the worker cannot choose.
//!
//! Technical approach:
//! - Every cell runs in its own container. Its document is parsed strictly, its witness is
//!   checked by the verifier linked into this process and its profit is compared with the
//!   exact reference.
//!
//! Flow (pseudocode):
//! 1. Compile the source once.
//! 2. For each instance and solver seed, solve, verify and normalize the profit.
//! 3. Average over seeds, then over instances with equal weight.
//!
//! Important criteria:
//! - The first failed, partial or unverifiable cell ends the evaluation without a score.
//! - The evaluation counts are claims of the worker. They must equal the budget, which finds
//!   unfinished work but cannot prove how a dishonest worker found its solution.
//!
//! Inputs/Outputs:
//! - Input: `Spec`, `Source` and a `Runner`.
//! - Output: `Evaluation` with every cell completed so far.

use crate::podman::GRACE_SECONDS;
use crate::podman::VERIFY_SECONDS;
use crate::podman::printable;
use crate::reference;
use crate::runner::Job;
use crate::runner::RunError;
use crate::runner::Runner;
use crate::source::Source;
use crate::source::sha256;
use crate::spec::Direction;
use crate::spec::Limits;
use crate::spec::PanelInstance;
use crate::spec::Spec;
use problem_package::input::Object;
use problem_package::instance::Instance;
use problem_package::report;
use problem_package::solve::portfolio;
use problem_package::verify::verify;
use serde::Deserialize;
use serde::Serialize;
use std::time::Instant;

/// Outcome of an evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// Every cell was verified; the mean loss.
    Scored(f64),
    /// The candidate failed.
    Failed(String),
    /// The runtime failed.
    Uncertain(String),
}

/// One verified panel cell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    /// Name of the instance.
    pub instance: String,
    /// Seed of the solver.
    pub seed: u64,
    /// Verified objective value in the problem's original direction.
    pub objective: f64,
    /// Verified profit, present for built-in Knapsack campaigns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profit: Option<u64>,
    /// Normalized or directed loss (lower is always better).
    pub loss: f64,
    /// Wall seconds of the container, measured here.
    pub seconds: f64,
}

/// Evaluation of one decoder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    /// Outcome.
    pub outcome: Outcome,
    /// Hash of the executable, when one was built.
    pub binary_sha256: Option<String>,
    /// Wall seconds of the compilation, measured here.
    pub compile_seconds: f64,
    /// Wall seconds of all isolated work, including a failed cell. With one processor per
    /// container this is an upper bound of the processor time, so it is what gets charged.
    pub total_seconds: f64,
    /// Verified cells in panel order.
    pub cells: Vec<Cell>,
}

/// Seconds that one evaluation may take at most.
#[must_use]
pub fn reservation(spec: &Spec) -> f64 {
    let cell = spec.limits.cell_seconds + GRACE_SECONDS;
    let verify = if spec.is_knapsack() {
        0
    } else {
        VERIFY_SECONDS + GRACE_SECONDS
    };
    let compilation = spec.limits.compile_seconds + GRACE_SECONDS;
    (compilation + (cell + verify) * spec.cells() as u64) as f64
}

/// Requires that the limits hold at least the evaluation of the seed.
///
/// # Errors
///
/// Names the reservation and the smaller limit, because such a protocol could never
/// calibrate and cannot be changed once it is frozen.
pub fn check_capacity(spec: &Spec) -> Result<(), String> {
    let (reserved, cells) = (reservation(spec) as u64, spec.cells());
    let Limits {
        cpu_seconds,
        elapsed_seconds,
        ..
    } = spec.limits;
    let limit = cpu_seconds.min(elapsed_seconds);
    if reserved <= limit {
        return Ok(());
    }
    Err(format!(
        "one evaluation of {cells} cells reserves {reserved} s and the limits allow {limit} s; \
         use fewer instances or solver seeds, or lower cell_seconds or compile_seconds"
    ))
}

/// Work that a worker claims to have done.
#[derive(Deserialize)]
struct Claimed {
    /// Seed of the run.
    seed: u64,
    /// Searches in portfolio order.
    searches: Vec<ClaimedSearch>,
}

/// One claimed search.
#[derive(Deserialize)]
struct ClaimedSearch {
    /// Completed evaluations.
    evaluations: u64,
    /// Reason the search stopped.
    stop_reason: String,
}

/// Verified objective summary returned by an external package's immutable `verify` command.
#[derive(Deserialize)]
struct VerifiedDocument {
    /// Version of the `rko new` JSON contract.
    schema_version: u64,
    /// Must be `"verified"`.
    status: String,
    /// Must be `true`.
    feasible: bool,
    /// Verified objective direction and value.
    objective: VerifiedObjective,
}

/// Verified objective entry inside a `verify` document.
#[derive(Deserialize)]
struct VerifiedObjective {
    /// `"minimize"` or `"maximize"`.
    direction: String,
    /// Verified numeric objective value.
    value: f64,
}

/// Checks that the claimed work is the whole job and not another one.
fn check_work(document: &[u8], job: &Job, exact_portfolio: bool) -> Result<(), String> {
    let Object(claimed): Object<Claimed> =
        serde_json::from_slice(document).map_err(|error| format!("malformed result: {error}"))?;
    let work: Vec<(u64, &str)> = claimed
        .searches
        .iter()
        .map(|search| (search.evaluations, search.stop_reason.as_str()))
        .collect();
    let budget_ok = if exact_portfolio {
        work == vec![(job.max_evaluations, "max_evaluations"); portfolio().len()]
    } else {
        !work.is_empty()
            && work
                .iter()
                .all(|&(evals, reason)| evals == job.max_evaluations && reason == "max_evaluations")
    };
    if claimed.seed != job.seed {
        Err("result belongs to another seed".to_owned())
    } else if !budget_ok {
        Err("result is partial: a search did not use its evaluation budget".to_owned())
    } else {
        Ok(())
    }
}

/// Checks the document of one Knapsack cell and returns the verified profit.
///
/// # Errors
///
/// Returns a bounded, printable message for malformed output, another or unfinished job, or a
/// false claim. It may quote the document.
pub fn verified_profit(document: &[u8], job: &Job) -> Result<u64, String> {
    check_document(document, job).map_err(|error| printable(error.as_bytes()))
}

/// Checks a Knapsack document, quoting its text without a bound in the message of a failure.
fn check_document(document: &[u8], job: &Job) -> Result<u64, String> {
    let instance = Instance::parse(job.instance).map_err(|error| error.to_string())?;
    let claim = report::saved_claim(&instance, document)?;
    verify(&instance, &claim).map_err(|error| error.to_string())?;
    check_work(document, job, true)?;
    Ok(claim.profit)
}

/// Checks an external package's trusted verification output and claimed work.
///
/// # Errors
///
/// Returns a bounded, printable message when verification output is malformed, unverified,
/// disagrees with `direction`, or the solve document reports another or unfinished job.
pub fn verified_external(
    verification_document: &[u8],
    solve_document: &[u8],
    job: &Job,
    direction: Direction,
) -> Result<f64, String> {
    check_external_document(verification_document, solve_document, job, direction)
        .map_err(|error| printable(error.as_bytes()))
}

/// Checks the objective direction and finiteness of a parsed verification document.
fn check_verified_objective(
    verified: &VerifiedDocument,
    direction: Direction,
) -> Result<f64, String> {
    if verified.objective.direction != direction.as_str() {
        return Err(format!(
            "verified objective direction '{}' differs from campaign direction '{}'",
            verified.objective.direction,
            direction.as_str()
        ));
    }
    if !verified.objective.value.is_finite() {
        return Err("verified objective value is not finite".to_owned());
    }
    Ok(verified.objective.value)
}

/// Unbounded check of an external verification document and solve work summary.
fn check_external_document(
    verification_document: &[u8],
    solve_document: &[u8],
    job: &Job,
    direction: Direction,
) -> Result<f64, String> {
    let Object(verified): Object<VerifiedDocument> = serde_json::from_slice(verification_document)
        .map_err(|error| format!("malformed verification: {error}"))?;
    if verified.schema_version != report::SCHEMA_VERSION {
        return Err(format!(
            "verification schema_version must be {}",
            report::SCHEMA_VERSION
        ));
    }
    if verified.status != "verified" || !verified.feasible {
        return Err("solution was not verified as feasible".to_owned());
    }
    let value = check_verified_objective(&verified, direction)?;
    check_work(solve_document, job, false)?;
    Ok(value)
}

/// Verifies and scores one Knapsack cell against its exact DP optimum.
fn score_knapsack(
    entry: &PanelInstance,
    document: &[u8],
    job: &Job,
) -> Result<(f64, Option<u64>, f64), RunError> {
    let profit = verified_profit(document, job).map_err(RunError::Candidate)?;
    let optimum = entry
        .optimum
        .ok_or_else(|| RunError::Infrastructure("missing Knapsack reference".to_owned()))?;
    let loss = reference::loss(optimum, profit).map_err(RunError::Infrastructure)?;
    Ok((profit as f64, Some(profit), loss))
}

/// Verifies and scores one external package cell via the image's immutable verifier binary.
fn score_external(
    spec: &Spec,
    entry: &PanelInstance,
    document: &[u8],
    job: &Job,
    runner: &mut dyn Runner,
) -> Result<(f64, Option<u64>, f64), RunError> {
    let verification = runner.verify(&spec.image, job.instance, document)?;
    let objective = verified_external(&verification, document, job, spec.direction)
        .map_err(RunError::Candidate)?;
    let loss = reference::external_loss(spec.direction, entry.reference, objective)
        .map_err(RunError::Infrastructure)?;
    Ok((objective, None, loss))
}

/// Runs and verifies one cell.
fn cell(
    spec: &Spec,
    entry: &PanelInstance,
    seed: u64,
    binary: &[u8],
    runner: &mut dyn Runner,
) -> Result<Cell, RunError> {
    let job = Job {
        instance: entry.content.as_bytes(),
        seed,
        max_evaluations: spec.max_evaluations,
        seconds: spec.limits.cell_seconds,
    };
    let started = Instant::now();
    let document = runner.solve(&spec.image, binary, &job)?;
    let (objective, profit, loss) = if spec.is_knapsack() {
        score_knapsack(entry, &document, &job)?
    } else {
        score_external(spec, entry, &document, &job, runner)?
    };
    Ok(Cell {
        instance: entry.name.clone(),
        seed,
        objective,
        profit,
        loss,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// Mean over instances of the mean over seeds.
fn mean_loss(spec: &Spec, cells: &[Cell]) -> f64 {
    let seeds = spec.solver_seeds.len();
    let per_instance = cells.chunks(seeds).map(|cells| {
        let total: f64 = cells.iter().map(|cell| cell.loss).sum();
        total / seeds as f64
    });
    per_instance.sum::<f64>() / spec.panel.len() as f64
}

/// Fills `evaluation` with the executable and every cell.
fn measure(
    spec: &Spec,
    source: &Source,
    runner: &mut dyn Runner,
    evaluation: &mut Evaluation,
) -> Result<f64, RunError> {
    let started = Instant::now();
    let built = runner.compile(&spec.image, source.text(), spec.limits.compile_seconds);
    evaluation.compile_seconds = started.elapsed().as_secs_f64();
    let binary = built?;
    evaluation.binary_sha256 = Some(sha256(&binary));
    for entry in &spec.panel {
        for &seed in &spec.solver_seeds {
            let cell = cell(spec, entry, seed, &binary, runner)?;
            evaluation.cells.push(cell);
        }
    }
    Ok(mean_loss(spec, &evaluation.cells))
}

/// Evaluates one decoder on the whole panel.
pub fn evaluate(spec: &Spec, source: &Source, runner: &mut dyn Runner) -> Evaluation {
    let mut evaluation = Evaluation {
        outcome: Outcome::Failed(String::new()),
        binary_sha256: None,
        compile_seconds: 0.0,
        total_seconds: 0.0,
        cells: Vec::new(),
    };
    let started = Instant::now();
    evaluation.outcome = match measure(spec, source, runner, &mut evaluation) {
        Ok(loss) => Outcome::Scored(loss),
        Err(RunError::Candidate(reason)) => Outcome::Failed(reason),
        Err(RunError::Infrastructure(reason)) => Outcome::Uncertain(reason),
    };
    evaluation.total_seconds = started.elapsed().as_secs_f64();
    evaluation
}
