//! Append-only record of the collection of a study.
//!
//! Objective:
//! - Make every compilation and cell durable, so that a study resumes and never measures a
//!   cell twice.
//!
//! Technical approach:
//! - One JSON record per line, synchronized to disk. A cell is recorded when it starts, with
//!   its reserved seconds, and when it ends, with its measurement.
//!
//! Flow (pseudocode):
//! 1. Read the records and check that the cells are consecutive.
//! 2. Append a record before and after each cell.
//!
//! Important criteria:
//! - A torn, malformed or out-of-order record is an error; nothing is repaired.
//! - A started cell without an end stays charged and blocks collection until the owner
//!   confirms that nothing runs.
//! - A failed compilation is final: a resumed collection does not try it again.
//!
//! Inputs/Outputs:
//! - Input: `ledger.jsonl` and new records.
//! - Output: measurements, charged seconds and the open cell.

use crate::study::design::Arm;
use crate::study::design::Family;
use problem_package::input::read_file;
use serde::Deserialize;
use serde::Serialize;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

/// Largest accepted ledger.
const MAX_BYTES: u64 = 64 * 1024 * 1024;

/// One cell of the panel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellKey {
    /// Family.
    pub family: Family,
    /// Instance file name.
    pub instance: String,
    /// Items or cities.
    pub size: usize,
    /// Seed of the solver.
    pub solver_seed: u64,
    /// Arm.
    pub arm: Arm,
}

/// Result of one cell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
    /// Cell.
    pub cell: CellKey,
    /// Study loss; one for a failure.
    pub loss: f64,
    /// Verified objective value.
    pub objective: Option<f64>,
    /// Evaluations of all searches of a verified run.
    pub evaluations: Option<u64>,
    /// Reason of a failure.
    pub failure: Option<String>,
    /// Whether the controller lost the cell and the owner gave it up.
    pub interrupted: bool,
    /// Charged seconds.
    pub seconds: f64,
    /// Hash of the executable.
    pub binary_sha256: Option<String>,
    /// One-minute load average after the cell.
    pub load_average: Option<f64>,
    /// Fraction of busy processor time of the host during the cell.
    pub cpu_busy: Option<f64>,
}

/// Something that happened to a collection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Record {
    /// Collection started on these frozen files.
    Opened {
        /// Hash of the manifest.
        manifest_sha256: String,
        /// Hash of the cohort listing.
        cohort_sha256: String,
    },
    /// An arm was compiled, or could not be.
    Compiled {
        /// Family.
        family: Family,
        /// Arm.
        arm: Arm,
        /// Charged seconds.
        seconds: f64,
        /// Reason no executable exists.
        failure: Option<String>,
    },
    /// A cell is about to run.
    Started {
        /// Position in the schedule.
        index: usize,
        /// Seconds charged until the result is known.
        reserved: f64,
    },
    /// A cell ended.
    Finished {
        /// Position in the schedule.
        index: usize,
        /// Result.
        measurement: Measurement,
    },
}

/// Ledger file with the facts derived from it.
#[derive(Debug)]
pub struct Ledger {
    /// Path of the file.
    path: PathBuf,
    /// Hashes of the manifest and cohort, once collection started.
    pub opened: Option<(String, String)>,
    /// Arms that could not be compiled, with the reason.
    pub unbuildable: Vec<(Family, Arm, String)>,
    /// Finished cells in schedule order.
    pub measurements: Vec<Measurement>,
    /// Reserved seconds of the started and unfinished cell.
    pub open: Option<f64>,
    /// Charged seconds of compilations and finished cells.
    spent: f64,
}

impl Ledger {
    /// Reads a ledger, which may not exist yet.
    ///
    /// # Errors
    ///
    /// Returns a message for an unreadable or damaged file.
    pub fn open(path: PathBuf) -> Result<Self, String> {
        let mut ledger = Self {
            path,
            opened: None,
            unbuildable: Vec::new(),
            measurements: Vec::new(),
            open: None,
            spent: 0.0,
        };
        if !ledger.path.exists() {
            return Ok(ledger);
        }
        let bytes = read_file(&ledger.path, MAX_BYTES)
            .map_err(|error| format!("cannot read the ledger: {error}"))?;
        let Some(lines) = bytes.strip_suffix(b"\n") else {
            return Err("the ledger ends with a torn record".to_owned());
        };
        for line in lines.split(|byte| *byte == b'\n') {
            let record = serde_json::from_slice(line)
                .map_err(|error| format!("the ledger has a malformed record: {error}"))?;
            ledger.apply(record)?;
        }
        Ok(ledger)
    }

    /// Charged seconds, including an open reservation.
    #[must_use]
    pub fn charged(&self) -> f64 {
        self.spent + self.open.unwrap_or_default()
    }

    /// Applies one record in order.
    fn apply(&mut self, record: Record) -> Result<(), String> {
        let legal = match record {
            Record::Opened {
                manifest_sha256,
                cohort_sha256,
            } => self.begin((manifest_sha256, cohort_sha256)),
            Record::Compiled {
                family,
                arm,
                seconds,
                failure,
            } => self.compiled((family, arm), seconds, failure),
            Record::Started { index, reserved } => self.started(index, reserved),
            Record::Finished { index, measurement } => self.finished(index, measurement),
        };
        if legal {
            Ok(())
        } else {
            Err("the ledger has a record that is out of order".to_owned())
        }
    }

    /// Records the frozen files once.
    fn begin(&mut self, files: (String, String)) -> bool {
        let first = self.opened.is_none();
        self.opened.get_or_insert(files);
        first
    }

    /// Charges a compilation and remembers its failure.
    fn compiled(&mut self, arm: (Family, Arm), seconds: f64, failure: Option<String>) -> bool {
        self.spent += seconds;
        self.unbuildable
            .extend(failure.map(|reason| (arm.0, arm.1, reason)));
        self.opened.is_some()
    }

    /// Reserves the next cell.
    fn started(&mut self, index: usize, reserved: f64) -> bool {
        let legal = index == self.measurements.len() && self.open.is_none();
        self.open = Some(reserved);
        legal
    }

    /// Closes the reserved cell.
    fn finished(&mut self, index: usize, measurement: Measurement) -> bool {
        let legal = index == self.measurements.len() && self.open.take().is_some();
        self.spent += measurement.seconds;
        self.measurements.push(measurement);
        legal
    }

    /// Applies a record and makes it durable. After an error the value must be discarded.
    ///
    /// # Errors
    ///
    /// Returns a message when the record is out of order or cannot be written.
    pub fn append(&mut self, record: Record) -> Result<(), String> {
        let mut line = serde_json::to_vec(&record).map_err(|error| error.to_string())?;
        line.push(b'\n');
        self.apply(record)?;
        let write = || {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)?;
            file.write_all(&line)?;
            file.sync_all()
        };
        write().map_err(|error| format!("cannot write the ledger: {error}"))
    }
}
