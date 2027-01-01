//! Append-only journal of a campaign and the state derived from it.
//!
//! Objective:
//! - Make every charge and decision durable before the next step can depend on it.
//!
//! Technical approach:
//! - One JSON record per line, synchronized to disk. The state is never stored: it is the
//!   result of applying the records in order, and each record is legal in one phase only.
//!
//! Flow (pseudocode):
//! 1. Read the records and apply them.
//! 2. To advance, apply the new record to the state and append it.
//!
//! Important criteria:
//! - An evaluation is recorded twice, before with its reservation and after with its result.
//!   A crash in between leaves the reservation charged and the campaign blocked.
//! - An advance is one record, so it happens once or not at all.
//! - A torn or illegal record is an error; the journal is never repaired silently.
//!
//! Inputs/Outputs:
//! - Input: the journal file and new `Event`s.
//! - Output: `State`.

use crate::evaluation::Evaluation;
use crate::evaluation::Outcome;
use crate::runner::Runtime;
use problem_package::input::read_file;
use serde::Deserialize;
use serde::Serialize;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

/// Largest accepted journal.
const MAX_BYTES: u64 = 16 * 1024 * 1024;

/// Largest accepted text of one provenance field.
const MAX_TEXT: usize = 1000;

/// Origin of a proposal as declared by whoever submitted it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// Why the change may help.
    pub hypothesis: String,
    /// Inference provider, `unknown` when not declared.
    #[serde(default = "undeclared")]
    pub provider: String,
    /// Coding harness and version, `unknown` when not declared.
    pub harness: String,
    /// Model, `unknown` when not declared.
    pub model: String,
    /// Sampling temperature as reported, `unknown` when not declared.
    #[serde(default = "undeclared")]
    pub temperature: String,
    /// Provider calls and token usage, `unknown` when not declared.
    pub usage: String,
}

/// Value of a provenance fact that a record does not declare.
fn undeclared() -> String {
    "unknown".to_owned()
}

impl Provenance {
    /// Requires every text, within its bound.
    ///
    /// # Errors
    ///
    /// Returns a message for an empty or oversized text.
    pub fn check(&self) -> Result<(), String> {
        let fields = [
            &self.hypothesis,
            &self.provider,
            &self.harness,
            &self.model,
            &self.temperature,
            &self.usage,
        ];
        let valid = |text: &&String| !text.trim().is_empty() && text.len() <= MAX_TEXT;
        if fields.iter().all(valid) {
            Ok(())
        } else {
            Err(format!(
                "each provenance text needs 1 to {MAX_TEXT} bytes; use 'unknown' for a missing fact"
            ))
        }
    }
}

/// Verdict on an attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// The candidate became the incumbent.
    Advanced,
    /// The incumbent stays.
    Rejected,
    /// The owner gave up an evaluation whose end is unknown.
    Abandoned,
    /// The runtime failed, which ends the campaign.
    Halted,
}

/// Owner's one-time permission to run candidates of a campaign without reading them, with what
/// the campaign inherits from the campaigns linked before it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grant {
    /// Hash of the batch authorization file.
    pub batch_sha256: String,
    /// Specification hash of the previous campaign of the batch.
    pub previous_sha256: Option<String>,
    /// Sources already submitted to earlier campaigns of the batch.
    pub seen: Vec<String>,
    /// Consecutive attempts without an advance before this campaign.
    pub stale: u32,
}

/// Something that happened to a campaign.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    /// The protocol was frozen.
    Created {
        /// Hash of the specification file.
        spec_sha256: String,
    },
    /// The owner authorized a bounded batch that includes this campaign.
    Authorized(Grant),
    /// The seed is about to be measured.
    CalibrationStarted {
        /// Seconds charged until the result is known.
        reserved: f64,
        /// Qualified runtime.
        runtime: Runtime,
    },
    /// The seed was measured.
    Calibrated {
        /// Hash of the seed.
        source_sha256: String,
        /// Measurement.
        evaluation: Evaluation,
    },
    /// An attempt was reserved.
    Requested {
        /// Hash of the request document.
        request_sha256: String,
        /// Incumbent given to the proposer.
        parent_sha256: String,
    },
    /// A source passed the screen and waits for review.
    Submitted {
        /// Hash of the source.
        source_sha256: String,
        /// Declared origin.
        provenance: Provenance,
    },
    /// The exact source is about to run, approved by the owner or covered by a batch.
    EvaluationStarted {
        /// Whether the source runs under a batch authorization instead of an owner review.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        unreviewed: bool,
        /// Hash of the source that runs.
        source_sha256: String,
        /// Seconds charged until the result is known.
        reserved: f64,
        /// Qualified runtime.
        runtime: Runtime,
    },
    /// The attempt ended.
    Decided {
        /// Verdict.
        decision: Decision,
        /// Reason, which may quote untrusted diagnostics.
        reason: String,
        /// Hash of the source, when one was retained.
        source_sha256: Option<String>,
        /// Measurement, when the source ran.
        evaluation: Option<Evaluation>,
    },
    /// The owner ended the campaign.
    Stopped,
}

/// Journal line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// Seconds since the Unix epoch.
    pub at: u64,
    /// What happened.
    #[serde(flatten)]
    pub event: Event,
}

/// Position of a campaign in its cycle.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Phase {
    /// No record yet.
    #[default]
    Empty,
    /// Waiting for calibration.
    Created,
    /// The seed is running, or was when the controller died.
    Calibrating(f64),
    /// Waiting for a request.
    Ready,
    /// Waiting for the source of a request.
    Requested(String),
    /// Waiting for the review of a source.
    Submitted(String),
    /// A source is running, or was when the controller died.
    Evaluating(String, f64),
}

/// Retained decoder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Incumbent {
    /// Hash of the source.
    pub sha256: String,
    /// Mean loss.
    pub loss: f64,
}

/// State derived from the records. A state that refused a record must be discarded.
#[derive(Clone, Debug, Default)]
pub struct State {
    /// Applied records.
    pub records: Vec<Record>,
    /// Current phase.
    pub phase: Phase,
    /// Time of the calibration start.
    pub started: Option<u64>,
    /// Attempts reserved so far.
    pub attempts: u32,
    /// Seconds charged, including open reservations.
    pub charged: f64,
    /// Seed and every candidate that advanced; the last one is the incumbent.
    pub lineage: Vec<Incumbent>,
    /// Sources already seen.
    pub seen: Vec<String>,
    /// Consecutive attempts without an advance.
    pub stale: u32,
    /// Reason the campaign ended for good.
    pub ended: Option<String>,
    /// Batch authorization that covers the campaign.
    pub grant: Option<Grant>,
}

/// Error of a record that is illegal in the current phase.
fn illegal() -> String {
    "the journal has a record that is not legal in its phase".to_owned()
}

impl State {
    /// Applies one record.
    ///
    /// # Errors
    ///
    /// Returns a message when the record is not legal in the current phase.
    pub fn apply(&mut self, record: Record) -> Result<(), String> {
        match &record.event {
            Event::CalibrationStarted { .. } | Event::EvaluationStarted { .. } => {
                self.began(&record)
            }
            Event::Calibrated {
                source_sha256,
                evaluation,
            } => self.calibrated(source_sha256, evaluation),
            Event::Submitted { source_sha256, .. } => self.submitted(source_sha256),
            Event::Decided { .. } => self.decided(&record.event),
            Event::Created { .. }
            | Event::Authorized(_)
            | Event::Requested { .. }
            | Event::Stopped => self.marked(&record.event),
        }?;
        self.records.push(record);
        Ok(())
    }

    /// Applies an event that neither runs nor judges a source.
    fn marked(&mut self, event: &Event) -> Result<(), String> {
        match event {
            Event::Created { .. } => self.enter(Phase::Empty, Phase::Created),
            Event::Authorized(grant) if self.grant.is_none() => {
                self.seen.extend(grant.seen.iter().cloned());
                self.stale = grant.stale;
                self.grant = Some(grant.clone());
                self.enter(Phase::Created, Phase::Created)
            }
            Event::Requested { request_sha256, .. } => {
                self.attempts += 1;
                self.enter(Phase::Ready, Phase::Requested(request_sha256.clone()))
            }
            Event::Stopped => {
                self.ended = Some("stopped by the owner".to_owned());
                Ok(())
            }
            _ => Err(illegal()),
        }
    }

    /// Charges the reservation of isolated work that is about to start.
    fn began(&mut self, record: &Record) -> Result<(), String> {
        match &record.event {
            Event::CalibrationStarted { reserved, .. } => {
                self.started = Some(record.at);
                self.charged += reserved;
                self.enter(Phase::Created, Phase::Calibrating(*reserved))
            }
            Event::EvaluationStarted {
                source_sha256,
                reserved,
                ..
            } => {
                let next = Phase::Evaluating(source_sha256.clone(), *reserved);
                self.charged += reserved;
                self.enter(Phase::Submitted(source_sha256.clone()), next)
            }
            _ => Err(illegal()),
        }
    }

    /// Moves from one exact phase to another.
    fn enter(&mut self, from: Phase, to: Phase) -> Result<(), String> {
        if self.phase != from {
            return Err(illegal());
        }
        self.phase = to;
        Ok(())
    }

    /// Accepts the source of the open request.
    fn submitted(&mut self, sha256: &str) -> Result<(), String> {
        if !matches!(self.phase, Phase::Requested(_)) {
            return Err(illegal());
        }
        self.seen.push(sha256.to_owned());
        self.phase = Phase::Submitted(sha256.to_owned());
        Ok(())
    }

    /// Makes the measured seed the incumbent, or ends the campaign.
    fn calibrated(&mut self, sha256: &str, evaluation: &Evaluation) -> Result<(), String> {
        let Phase::Calibrating(reserved) = self.phase else {
            return Err(illegal());
        };
        self.charged += evaluation.total_seconds - reserved;
        self.seen.push(sha256.to_owned());
        self.phase = Phase::Ready;
        match &evaluation.outcome {
            Outcome::Scored(loss) => self.lineage.push(Incumbent {
                sha256: sha256.to_owned(),
                loss: *loss,
            }),
            Outcome::Failed(reason) | Outcome::Uncertain(reason) => {
                self.ended = Some(format!("the seed could not be measured: {reason}"));
            }
        }
        Ok(())
    }

    /// Closes an attempt.
    fn decided(&mut self, event: &Event) -> Result<(), String> {
        let Event::Decided {
            decision,
            reason,
            evaluation,
            ..
        } = event
        else {
            return Err(illegal());
        };
        self.settle(*decision, evaluation.as_ref())?;
        self.stale = match decision {
            Decision::Advanced => 0,
            _ => self.stale + 1,
        };
        if *decision == Decision::Halted {
            self.ended = Some(format!("the runtime failed: {reason}"));
        }
        self.phase = Phase::Ready;
        Ok(())
    }

    /// Checks a verdict against the phase and replaces the reservation by the measurement.
    fn settle(
        &mut self,
        decision: Decision,
        evaluation: Option<&Evaluation>,
    ) -> Result<(), String> {
        match (self.phase.clone(), decision, evaluation) {
            (Phase::Requested(_) | Phase::Submitted(_), Decision::Rejected, None)
            | (Phase::Evaluating(..), Decision::Abandoned, None) => Ok(()),
            (Phase::Evaluating(sha256, reserved), _, Some(evaluation)) => {
                self.charged += evaluation.total_seconds - reserved;
                self.promote(sha256, decision, evaluation)
            }
            _ => Err(illegal()),
        }
    }

    /// Extends the lineage when the verdict is an advance.
    fn promote(
        &mut self,
        sha256: String,
        decision: Decision,
        evaluation: &Evaluation,
    ) -> Result<(), String> {
        if decision != Decision::Advanced {
            return Ok(());
        }
        let Outcome::Scored(loss) = evaluation.outcome else {
            return Err(illegal());
        };
        self.lineage.push(Incumbent { sha256, loss });
        Ok(())
    }

    /// The retained decoder.
    ///
    /// # Errors
    ///
    /// Returns a message before a successful calibration.
    pub fn incumbent(&self) -> Result<&Incumbent, String> {
        self.lineage
            .last()
            .ok_or_else(|| "the campaign has no measured seed; run calibrate".to_owned())
    }
}

/// Current time in seconds since the Unix epoch.
#[must_use]
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Journal file with its derived state.
#[derive(Debug)]
pub struct Journal {
    /// Path of the file.
    path: PathBuf,
    /// State after the last record.
    state: State,
}

impl Journal {
    /// Starts an empty journal at a path that must not exist.
    ///
    /// # Errors
    ///
    /// Returns a message when the file cannot be created.
    pub fn create(path: PathBuf) -> Result<Self, String> {
        std::fs::File::create_new(&path)
            .map_err(|error| format!("cannot create the journal: {error}"))?;
        Ok(Self {
            path,
            state: State::default(),
        })
    }

    /// Reads and applies every record.
    ///
    /// # Errors
    ///
    /// Returns a message for an unreadable, torn, malformed or illegal record.
    pub fn open(path: PathBuf) -> Result<Self, String> {
        let bytes = read_file(&path, MAX_BYTES)
            .map_err(|error| format!("cannot read the journal: {error}"))?;
        if bytes.last() != Some(&b'\n') {
            return Err("the journal ends with a torn record".to_owned());
        }
        let mut state = State::default();
        for line in bytes[..bytes.len() - 1].split(|byte| *byte == b'\n') {
            let record: Record = serde_json::from_slice(line)
                .map_err(|error| format!("the journal has a malformed record: {error}"))?;
            state.apply(record)?;
        }
        Ok(Self { path, state })
    }

    /// State after the last record.
    #[must_use]
    pub fn state(&self) -> &State {
        &self.state
    }

    /// Applies an event and makes it durable.
    ///
    /// # Errors
    ///
    /// Returns a message when the event is illegal or cannot be written. After a failed write
    /// the caller must not continue with this journal.
    pub fn append(&mut self, event: Event) -> Result<(), String> {
        let record = Record { at: now(), event };
        let mut line = serde_json::to_vec(&record).map_err(|error| error.to_string())?;
        line.push(b'\n');
        let mut state = self.state.clone();
        state.apply(record)?;
        let write = || {
            let mut file = OpenOptions::new().append(true).open(&self.path)?;
            file.write_all(&line)?;
            file.sync_all()
        };
        write().map_err(|error| format!("cannot write the journal: {error}"))?;
        self.state = state;
        Ok(())
    }
}
