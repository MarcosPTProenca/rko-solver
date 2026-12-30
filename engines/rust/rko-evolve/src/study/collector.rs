//! One-time, resumable execution of every cell of a study.
//!
//! Objective:
//! - Measure every arm on every sealed instance and solver seed exactly once, under one
//!   resource allowance, and keep every outcome.
//!
//! Technical approach:
//! - A block is one instance and solver seed with all arms. Block order and the arm order
//!   inside a block are a permutation drawn from the manifest hash, so arms are interleaved.
//! - Each decoder is compiled once per process and runs through the campaign `Runner`; every
//!   witness is verified as in a campaign.
//!
//! Flow (pseudocode):
//! 1. Check the approved manifest hash, the frozen files and both runtimes.
//! 2. Give up an unfinished cell only when the owner confirms that nothing runs.
//! 3. For each remaining cell: reserve, solve, verify, record loss and host load.
//!
//! Important criteria:
//! - A candidate failure, an infeasible result and a given-up cell have loss one.
//! - A runtime failure or a contradicted reference stops the collection with the cell open.
//! - Work starts only when a compilation and the worst case of the cell fit the budget.
//!
//! Inputs/Outputs:
//! - Input: a `Study` with its cohort, the approved hash and a `Runner`.
//! - Output: ledger records and the progress.

use crate::evaluation::verified_external;
use crate::evaluation::verified_profit;
use crate::podman::GRACE_SECONDS;
use crate::podman::VERIFY_SECONDS;
use crate::podman::printable;
use crate::runner::Job;
use crate::runner::RunError;
use crate::runner::Runner;
use crate::source::sha256;
use crate::spec::Direction;
use crate::spec::MAX_SPEC_BYTES;
use crate::stream::Stream;
use crate::study::cohort::COHORT_FILE;
use crate::study::cohort::Sealed;
use crate::study::design::Arm;
use crate::study::design::Family;
use crate::study::ledger::CellKey;
use crate::study::ledger::Ledger;
use crate::study::ledger::Measurement;
use crate::study::ledger::Record;
use crate::study::manifest::Artifact;
use crate::study::manifest::FrozenFamily;
use crate::study::manifest::Study;
use problem_package::input::read_file;
use problem_package::solve::portfolio;
use serde::Serialize;
use std::collections::HashMap;
use std::time::Instant;

/// File of the ledger.
const LEDGER_FILE: &str = "ledger.jsonl";

/// State of a collection.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Progress {
    /// Finished cells.
    pub finished: usize,
    /// Cells of the study.
    pub total: usize,
    /// Charged seconds.
    pub charged_seconds: f64,
    /// Allowed seconds.
    pub budget_seconds: u64,
    /// Whether a started cell has no end.
    pub unfinished_cell: bool,
    /// Whether the budget cannot hold the next cell.
    pub budget_exhausted: bool,
}

/// Settings of one call of the collector.
#[derive(Clone, Copy, Debug)]
pub struct Collection<'a> {
    /// Manifest hash that the owner approves.
    pub approved: &'a str,
    /// Cells to run at most.
    pub max_cells: usize,
    /// Owner confirmation that no container of an unfinished cell runs.
    pub confirmed_stopped: bool,
}

/// Executable of one arm, or why there is none.
type Built = Result<Vec<u8>, String>;

/// Frozen files of a study, read and checked.
#[derive(Debug)]
pub struct Panel {
    /// Sealed instances.
    pub cohort: Vec<Sealed>,
    /// Hash of the cohort listing.
    pub cohort_sha256: String,
    /// Cells in execution order, with the index of their instance.
    pub schedule: Vec<(usize, CellKey)>,
}

/// Cells in execution order.
fn schedule(study: &Study, cohort: &[Sealed]) -> Vec<(usize, CellKey)> {
    let word = u64::from_str_radix(&study.digest()[..16], 16).unwrap_or_default();
    let mut stream = Stream::new("rko-order-v1", &[word]);
    let design = &study.manifest().design;
    let mut blocks: Vec<(usize, u64)> = (0..cohort.len())
        .flat_map(|index| design.solver_seeds.iter().map(move |&seed| (index, seed)))
        .collect();
    stream.shuffle(&mut blocks);
    let mut cells = Vec::with_capacity(blocks.len() * Arm::ALL.len());
    for (index, solver_seed) in blocks {
        let mut arms = Arm::ALL;
        stream.shuffle(&mut arms);
        let sealed = &cohort[index];
        cells.extend(arms.map(|arm| {
            let key = CellKey {
                family: sealed.family,
                instance: sealed.name.clone(),
                size: sealed.size,
                solver_seed,
                arm,
            };
            (index, key)
        }));
    }
    cells
}

impl Panel {
    /// Reads the cohort of a study and derives its schedule.
    ///
    /// # Errors
    ///
    /// Returns a message without a cohort or for a malformed listing.
    pub fn load(study: &Study) -> Result<Self, String> {
        let text = read_file(&study.path(COHORT_FILE), MAX_SPEC_BYTES)
            .map_err(|error| format!("the study has no cohort: {error}"))?;
        let cohort: Vec<Sealed> =
            serde_json::from_slice(&text).map_err(|error| format!("malformed cohort: {error}"))?;
        Ok(Self {
            schedule: schedule(study, &cohort),
            cohort_sha256: sha256(&text),
            cohort,
        })
    }
}

/// Reads the ledger of a study and checks that it belongs to its frozen files.
///
/// # Errors
///
/// Returns a message for a damaged ledger or one of other files.
pub fn ledger(study: &Study, panel: &Panel) -> Result<Ledger, String> {
    let ledger = Ledger::open(study.path(LEDGER_FILE))?;
    let expected = (study.digest().to_owned(), panel.cohort_sha256.clone());
    let foreign = ledger
        .opened
        .as_ref()
        .is_some_and(|files| *files != expected);
    let mut cells = ledger.measurements.iter().zip(&panel.schedule);
    if foreign || cells.any(|(measurement, (_, key))| measurement.cell != *key) {
        return Err("the ledger belongs to other study files".to_owned());
    }
    Ok(ledger)
}

/// Describes a collection.
#[must_use]
pub fn progress(study: &Study, panel: &Panel, ledger: &Ledger) -> Progress {
    let design = &study.manifest().design;
    let finished = ledger.measurements.len();
    let next = panel.schedule.get(finished);
    let compilation = (design.compile_seconds + GRACE_SECONDS) as f64;
    let budget_exhausted = next.is_some_and(|(_, key)| {
        let worst = compilation + reservation(study, key.family);
        ledger.charged() + worst > design.budget_seconds as f64
    });
    Progress {
        finished,
        total: panel.schedule.len(),
        charged_seconds: ledger.charged(),
        budget_seconds: design.budget_seconds,
        unfinished_cell: ledger.open.is_some(),
        budget_exhausted,
    }
}

/// Worst-case seconds of one cell.
fn reservation(study: &Study, family: Family) -> f64 {
    let solve = study.manifest().design.cell_seconds + GRACE_SECONDS;
    let verify = match family {
        Family::Knapsack => 0,
        Family::Tsp => VERIFY_SECONDS + GRACE_SECONDS,
    };
    (solve + verify) as f64
}

/// Study loss of a verified objective against its reference; a negative gap counts as zero.
///
/// # Errors
///
/// Returns a message when a profit exceeds the exact optimum, so the reference is wrong.
pub fn study_loss(family: Family, reference: u64, objective: f64) -> Result<f64, String> {
    let reference = reference as f64;
    let gap = match family {
        Family::Knapsack if objective > reference => {
            return Err("verified profit exceeds the exact reference".to_owned());
        }
        Family::Knapsack => (reference - objective) / reference,
        Family::Tsp => ((objective - reference) / reference).max(0.0),
    };
    Ok(0.5 * gap / (1.0 + gap))
}

/// Busy and total processor ticks of the host.
fn ticks() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let values: Vec<u64> = text
        .lines()
        .next()?
        .split_whitespace()
        .skip(1)
        .take(8)
        .filter_map(|value| value.parse().ok())
        .collect();
    let total: u64 = values.iter().sum();
    let idle = values.get(3)? + values.get(4)?;
    Some((total - idle, total))
}

/// Busy fraction between two readings.
fn busy(before: Option<(u64, u64)>, after: Option<(u64, u64)>) -> Option<f64> {
    let ((busy, total), (later_busy, later_total)) = (before?, after?);
    let elapsed = later_total.checked_sub(total).filter(|ticks| *ticks > 0)?;
    Some(later_busy.saturating_sub(busy) as f64 / elapsed as f64)
}

/// One-minute load average.
fn load_average() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/loadavg").ok()?;
    text.split_whitespace().next()?.parse().ok()
}

/// Collector of one study.
struct Collector<'a> {
    /// Frozen study.
    study: &'a Study,
    /// Frozen files.
    panel: Panel,
    /// Durable record.
    ledger: Ledger,
    /// Isolated runtime.
    runner: &'a mut dyn Runner,
    /// Executables built by this process.
    built: HashMap<(Family, Arm), Built>,
}

/// Text of a candidate failure; a runtime failure ends the collection.
fn candidate<T>(result: Result<T, RunError>) -> Result<Result<T, String>, String> {
    match result {
        Ok(value) => Ok(Ok(value)),
        Err(RunError::Candidate(reason)) => Ok(Err(reason)),
        Err(RunError::Infrastructure(reason)) => Err(format!("the runtime failed: {reason}")),
    }
}

impl<'a> Collector<'a> {
    /// Reads the frozen files and the ledger of a study.
    fn new(
        study: &'a Study,
        confirmed_stopped: bool,
        runner: &'a mut dyn Runner,
    ) -> Result<Self, String> {
        let panel = Panel::load(study)?;
        let ledger = ledger(study, &panel)?;
        if ledger.open.is_some() && !confirmed_stopped {
            return Err(
                "a cell has an unknown end; check that no container runs and confirm it".to_owned(),
            );
        }
        let unbuildable = ledger.unbuildable.iter();
        let built = unbuildable
            .map(|(family, arm, reason)| ((*family, *arm), Err(reason.clone())))
            .collect();
        Ok(Self {
            study,
            panel,
            ledger,
            runner,
            built,
        })
    }

    /// Records the frozen files of a new ledger, or gives up its unfinished cell.
    fn resume(&mut self) -> Result<(), String> {
        if self.ledger.opened.is_none() {
            self.ledger.append(Record::Opened {
                manifest_sha256: self.study.digest().to_owned(),
                cohort_sha256: self.panel.cohort_sha256.clone(),
            })?;
        }
        match self.ledger.open {
            Some(reserved) => self.give_up(reserved),
            None => Ok(()),
        }
    }

    /// Frozen family entry.
    fn family(&self, family: Family) -> Result<&FrozenFamily, String> {
        let families = &self.study.manifest().families;
        families
            .iter()
            .find(|entry| entry.family == family)
            .ok_or_else(|| "the manifest misses a family".to_owned())
    }

    /// Requires both images to qualify and to hold the sources of this controller.
    fn qualify(&mut self) -> Result<(), String> {
        let manifest = self.study.manifest();
        let revision = manifest.core["git_revision"].as_str().unwrap_or_default();
        for family in &manifest.families {
            let runtime = self.runner.qualify(&family.image)?;
            if runtime.revision != revision {
                return Err(format!(
                    "the {} image holds sources of {}, the study was frozen at {revision}",
                    family.family.label(),
                    runtime.revision
                ));
            }
        }
        Ok(())
    }

    /// Compiles one arm, recording the charge.
    fn compile(&mut self, family: Family, arm: Arm) -> Result<Built, String> {
        let entry = self.family(family)?;
        let artifact: Artifact = entry
            .arms
            .iter()
            .find(|artifact| artifact.arm == arm)
            .cloned()
            .ok_or_else(|| "the manifest misses an arm".to_owned())?;
        let image = entry.image.clone();
        let seconds = self.study.manifest().design.compile_seconds;
        let started = Instant::now();
        let built = if artifact.screened_out {
            Err("the source screen refused this decoder".to_owned())
        } else {
            let source = self.study.source(&artifact.sha256)?;
            candidate(self.runner.compile(&image, source.text(), seconds))?
        };
        self.ledger.append(Record::Compiled {
            family,
            arm,
            seconds: started.elapsed().as_secs_f64(),
            failure: built.as_ref().err().cloned(),
        })?;
        Ok(built)
    }

    /// Exact bytes of a sealed instance.
    fn content(&self, index: usize) -> Result<Vec<u8>, String> {
        let sealed = &self.panel.cohort[index];
        let path = self.study.path("cohort").join(&sealed.name);
        let content = read_file(&path, MAX_SPEC_BYTES)
            .map_err(|error| format!("cannot read '{}': {error}", sealed.name))?;
        if sha256(&content) == sealed.sha256 {
            Ok(content)
        } else {
            Err(format!("sealed instance {} was changed", sealed.name))
        }
    }

    /// Runs a built arm on one instance and verifies it; the result is the objective value.
    fn solve(
        &mut self,
        index: usize,
        key: &CellKey,
        binary: &[u8],
    ) -> Result<Result<f64, String>, String> {
        let content = self.content(index)?;
        let design = &self.study.manifest().design;
        let job = Job {
            instance: &content,
            seed: key.solver_seed,
            max_evaluations: design.evaluations_per_unit * key.size as u64
                / portfolio().len() as u64,
            seconds: design.cell_seconds,
        };
        let image = self.family(key.family)?.image.clone();
        let document = match candidate(self.runner.solve(&image, binary, &job))? {
            Ok(document) => document,
            Err(reason) => return Ok(Err(reason)),
        };
        self.verified(key.family, &image, &document, &job)
    }

    /// Verifies a solve document and returns its objective value.
    fn verified(
        &mut self,
        family: Family,
        image: &str,
        document: &[u8],
        job: &Job,
    ) -> Result<Result<f64, String>, String> {
        if family == Family::Knapsack {
            return Ok(verified_profit(document, job).map(|profit| profit as f64));
        }
        let verification = self.runner.verify(image, job.instance, document);
        Ok(candidate(verification)?.and_then(|verification| {
            verified_external(&verification, document, job, Direction::Minimize)
        }))
    }

    /// Measures one cell.
    fn measure(&mut self, index: usize, key: CellKey) -> Result<Measurement, String> {
        let arm = (key.family, key.arm);
        if !self.built.contains_key(&arm) {
            let built = self.compile(key.family, key.arm)?;
            self.built.insert(arm, built);
        }
        let position = self.ledger.measurements.len();
        self.ledger.append(Record::Started {
            index: position,
            reserved: reservation(self.study, key.family),
        })?;
        let built = self.built[&arm].clone();
        let (started, before) = (Instant::now(), ticks());
        let outcome = match &built {
            Ok(binary) => self.solve(index, &key, binary)?,
            Err(reason) => Err(reason.clone()),
        };
        let objective = outcome.as_ref().ok().copied();
        let reference = self.panel.cohort[index].reference;
        let loss = objective.map_or(Ok(1.0), |value| study_loss(key.family, reference, value))?;
        let budget = self.study.manifest().design.evaluations_per_unit * key.size as u64;
        Ok(Measurement {
            evaluations: objective.map(|_| budget),
            cell: key,
            loss,
            objective,
            failure: outcome.err().map(|reason| printable(reason.as_bytes())),
            interrupted: false,
            seconds: started.elapsed().as_secs_f64(),
            binary_sha256: built.ok().map(|binary| sha256(&binary)),
            load_average: load_average(),
            cpu_busy: busy(before, ticks()),
        })
    }

    /// Records the unfinished cell as lost.
    fn give_up(&mut self, reserved: f64) -> Result<(), String> {
        let index = self.ledger.measurements.len();
        let (_, key) = &self.panel.schedule[index];
        let measurement = Measurement {
            cell: key.clone(),
            loss: 1.0,
            objective: None,
            evaluations: None,
            failure: Some("the controller lost this cell".to_owned()),
            interrupted: true,
            seconds: reserved,
            binary_sha256: None,
            load_average: None,
            cpu_busy: None,
        };
        self.ledger.append(Record::Finished { index, measurement })
    }

    /// Runs cells until the panel, the allowance of this call or the budget ends.
    fn run(&mut self, max_cells: usize) -> Result<(), String> {
        for _ in 0..max_cells {
            let state = progress(self.study, &self.panel, &self.ledger);
            if state.finished == state.total || state.budget_exhausted {
                break;
            }
            let (index, key) = self.panel.schedule[state.finished].clone();
            let measurement = self.measure(index, key)?;
            self.ledger.append(Record::Finished {
                index: state.finished,
                measurement,
            })?;
        }
        Ok(())
    }
}

/// Collects cells of an approved study.
///
/// # Errors
///
/// Returns a message for an unapproved hash, changed files, an unqualified runtime, an
/// unconfirmed unfinished cell or a failure of the runtime.
pub fn collect(
    study: &Study,
    settings: Collection,
    runner: &mut dyn Runner,
) -> Result<Progress, String> {
    if settings.approved != study.digest() {
        return Err("the approved hash is not the manifest of this study".to_owned());
    }
    let mut collector = Collector::new(study, settings.confirmed_stopped, runner)?;
    collector.qualify()?;
    collector.resume()?;
    collector.run(settings.max_cells)?;
    Ok(progress(study, &collector.panel, &collector.ledger))
}
