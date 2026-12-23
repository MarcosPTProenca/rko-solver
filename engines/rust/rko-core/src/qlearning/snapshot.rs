//! Versioned, data-only Q-table snapshots for explicit warm-start experiments.
//!
//! Objective:
//! - Export the learned Q-values of one adaptive search and import them into a later adaptive
//!   search of the same algorithm over the same parameter grid, without pickle or shared state.
//!
//! Technical approach:
//! - The snapshot is a line-oriented UTF-8 document with schema line `RKO-QTABLE 1`, followed by
//!   the algorithm name, the parameter and state counts, the provenance (problem dimension, seed,
//!   completed evaluations, search index), one `axis` line per parameter listing its distinct
//!   sorted values, and one `state` line per feasible state holding its parameters and its
//!   `destination:q` action pairs in graph order.
//! - Floats are written in Rust's shortest round-trip form, so `decode(encode(s)) == s`.
//! - Decoding is strict: the line order, the counts, finite values, in-range action destinations
//!   without duplicates, and axis lines equal to the grid derived from the states are checked
//!   before a snapshot exists.
//! - Applying a snapshot overwrites Q-values only. The destination lists must equal the action
//!   graph built from the spec, so an incompatible grid or action set is rejected before any run,
//!   never partially loaded.
//! - Adapted from the Q-table save and load of the owner-supplied MIT-licensed RKO 3.0 C++
//!   archive (`Program/src/lib/ql/QLearning.h`, Copyright (c) 2025 RKO solver); the versioned
//!   schema, strict validation and in-memory transport are deliberate deviations (see NOTICE).
//!
//! Flow (pseudocode):
//! 1. Encode: write the schema line, algorithm, counts, provenance, derived axes, then states.
//! 2. Decode: read the fixed line sequence, parse each field, reject non-finite or out-of-range
//!    values, then compare the declared axes with the axes derived from the states.
//! 3. Check or load against a `QLearning` graph: algorithm, parameters and destination lists must
//!    match exactly; then copy the Q-values and recompute each state's greedy action.
//!
//! Important criteria:
//! - Only the algorithm names of `Algorithm::parse` and finite floats are accepted.
//! - Import is opt-in and needs an adaptive search of the snapshot's algorithm; the default run
//!   never reads or writes a snapshot.
//! - Decoding allocates per parsed line only; the state count is never trusted for preallocation.
//!
//! Inputs/Outputs:
//! - Input: a `QLearning` controller, a `Spec`, or the text of a snapshot document.
//! - Output: snapshot text, a validated `QTableSnapshot`, or a message describing the mismatch.

use self::parse::{
    LineReader, check_axes, derive_axes, read_axes, read_header, read_provenance, read_states,
};
use crate::mh::{Algorithm, Spec};
use crate::qlearning::QLearning;
use crate::rng::Rng;

mod parse;

/// First line of every snapshot; the trailing integer is the schema version.
pub const SCHEMA_LINE: &str = "RKO-QTABLE 1";

/// Provenance of the adaptive search that produced a snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Provenance {
    /// Number of random keys of the problem the search optimized.
    pub dimension: usize,
    /// Seed of the search's random stream.
    pub seed: u64,
    /// Completed evaluations of the search when the snapshot was taken.
    pub evaluations: u64,
    /// Position of the search in the submitted specs.
    pub index: usize,
}

/// One feasible state with its parameters and its outgoing `(destination, q)` pairs.
#[derive(Clone, Debug, PartialEq)]
pub struct SnapshotState {
    /// Parameter values of the state in axis order.
    pub parameters: Vec<f64>,
    /// Destination state index and Q-value of each action, in graph order.
    pub actions: Vec<(usize, f64)>,
}

/// Data-only Q-table of one algorithm with its provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct QTableSnapshot {
    /// Algorithm whose controller produced the table.
    pub algorithm: Algorithm,
    /// Provenance of the producing search.
    pub provenance: Provenance,
    /// Feasible states in graph order.
    pub states: Vec<SnapshotState>,
}

impl QTableSnapshot {
    /// Replaces the provenance of this snapshot.
    ///
    /// # Arguments
    ///
    /// * `provenance` - Provenance of the search that produced the table.
    ///
    /// # Returns
    ///
    /// The snapshot with its provenance replaced.
    #[must_use]
    pub fn with_provenance(mut self, provenance: Provenance) -> Self {
        self.provenance = provenance;
        self
    }

    /// Serializes the snapshot into the versioned text schema.
    ///
    /// # Returns
    ///
    /// The snapshot document, terminated by a newline.
    #[must_use]
    pub fn encode(&self) -> String {
        let parameters = self
            .states
            .first()
            .map_or(0, |state| state.parameters.len());
        let provenance = self.provenance;
        let mut lines = vec![
            SCHEMA_LINE.to_owned(),
            format!("algorithm {}", self.algorithm.name()),
            format!("parameters {parameters}"),
            format!("states {}", self.states.len()),
            format!("dimension {}", provenance.dimension),
            format!("seed {}", provenance.seed),
            format!("evaluations {}", provenance.evaluations),
            format!("index {}", provenance.index),
        ];
        for (axis, values) in derive_axes(&self.states, parameters).iter().enumerate() {
            let joined: Vec<String> = values.iter().map(f64::to_string).collect();
            lines.push(format!("axis {axis} {}", joined.join(" ")));
        }
        for (index, state) in self.states.iter().enumerate() {
            let parameter_text: Vec<String> = state.parameters.iter().map(f64::to_string).collect();
            let action_text: Vec<String> = state
                .actions
                .iter()
                .map(|(destination, q)| format!("{destination}:{q}"))
                .collect();
            lines.push(format!(
                "state {index} {} | {}",
                parameter_text.join(" "),
                action_text.join(" ")
            ));
        }
        lines.push(String::new());
        lines.join("\n")
    }

    /// Parses and validates a snapshot document.
    ///
    /// # Arguments
    ///
    /// * `text` - Document produced by `encode`, possibly from a file.
    ///
    /// # Returns
    ///
    /// The validated snapshot.
    ///
    /// # Errors
    ///
    /// Returns a message for an unknown schema version, a missing or out-of-order line, an
    /// unknown algorithm, a non-finite value, an action destination outside the states, a
    /// duplicated destination, a count that disagrees with the lines, or axes that do not match
    /// the states.
    pub fn decode(text: &str) -> Result<Self, String> {
        let mut reader = LineReader::new(text);
        let (algorithm, parameters, state_count) = read_header(&mut reader)?;
        let provenance = read_provenance(&mut reader)?;
        let declared_axes = read_axes(&mut reader, parameters)?;
        let states = read_states(&mut reader, parameters, state_count)?;
        reader.expect_end()?;
        check_axes(&states, parameters, &declared_axes)?;
        Ok(Self {
            algorithm,
            provenance,
            states,
        })
    }

    /// Checks that this snapshot can warm-start the given spec.
    ///
    /// # Arguments
    ///
    /// * `spec` - Search specification that would receive the snapshot.
    ///
    /// # Returns
    ///
    /// `Ok(())` when the spec is not adaptive for this algorithm, or when its graph accepts the
    /// snapshot.
    ///
    /// # Errors
    ///
    /// Returns a message when the grid, the parameters or the action destinations differ, or when
    /// the spec itself cannot build its graph.
    pub fn check_spec(&self, spec: &Spec) -> Result<(), String> {
        if spec.algorithm != self.algorithm || !spec.adaptive {
            return Ok(());
        }
        let mut controller = QLearning::from_spec(spec, 1.0, &mut Rng::new(0))?;
        controller.load(self)
    }
}

impl QLearning {
    /// Captures the current Q-values and action graph as a snapshot without provenance.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - Algorithm owning this controller.
    ///
    /// # Returns
    ///
    /// The snapshot, with default provenance until the caller stamps it.
    #[must_use]
    pub fn snapshot(&self, algorithm: Algorithm) -> QTableSnapshot {
        QTableSnapshot {
            algorithm,
            provenance: Provenance::default(),
            states: self
                .states
                .iter()
                .map(|state| SnapshotState {
                    parameters: state.parameters.clone(),
                    actions: state
                        .actions
                        .iter()
                        .copied()
                        .zip(state.q.iter().copied())
                        .collect(),
                })
                .collect(),
        }
    }

    /// Copies the Q-values of a snapshot into this controller, after checking that the graph is
    /// the one the snapshot describes.
    ///
    /// # Arguments
    ///
    /// * `snapshot` - Validated snapshot of the same algorithm.
    ///
    /// # Errors
    ///
    /// Returns a message when the state count, a state's parameters or a state's destination list
    /// differ; nothing is changed in that case.
    pub fn load(&mut self, snapshot: &QTableSnapshot) -> Result<(), String> {
        if snapshot.states.len() != self.len() {
            return Err(format!(
                "Q-table has {} states, the search has {}",
                snapshot.states.len(),
                self.len()
            ));
        }
        for (index, (state, record)) in self.states.iter().zip(&snapshot.states).enumerate() {
            if state.parameters != record.parameters {
                return Err(format!("Q-table state {index} has different parameters"));
            }
            let destinations = state.actions.iter().copied();
            if !destinations.eq(record.actions.iter().map(|(destination, _)| *destination)) {
                return Err(format!("Q-table state {index} has a different action set"));
            }
        }
        for (state, record) in self.states.iter_mut().zip(&snapshot.states) {
            state.q = record.actions.iter().map(|(_, q)| *q).collect();
            let (max_action, max_q) = state.q.iter().copied().enumerate().fold(
                (0, state.q.first().copied().unwrap_or(0.0)),
                |best, (action, q)| {
                    if q > best.1 { (action, q) } else { best }
                },
            );
            state.max_action = max_action;
            state.max_q = max_q;
        }
        Ok(())
    }
}
