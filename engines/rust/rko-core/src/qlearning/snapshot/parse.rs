//! Strict line parser of the Q-table snapshot schema.
//!
//! Objective:
//! - Read a snapshot document line by line in its fixed order and reject every deviation before
//!   a `QTableSnapshot` is built.
//!
//! Technical approach:
//! - `LineReader` yields the next line and checks its leading keyword; typed helpers parse counts,
//!   finite floats, axis lines, state lines and their action pairs.
//! - The header (schema, algorithm, counts), provenance, axes and states are read by one function
//!   each, so every function stays within the structure limits of the quality gate.
//! - Axis lines are compared with the values derived from the states, so a hand-edited grid that
//!   disagrees with its states is rejected.
//!
//! Flow (pseudocode):
//! 1. Read the schema line, algorithm, parameter and state counts.
//! 2. Read the four provenance lines and one axis line per parameter.
//! 3. Read each state line; reject non-finite values, bad destinations and duplicates.
//! 4. Require no further content and compare the declared axes with the derived ones.
//!
//! Important criteria:
//! - No declared count is used to preallocate, so a forged count cannot abort the process or
//!   exhaust memory.
//! - Every error names the rule it violates.
//!
//! Inputs/Outputs:
//! - Input: the text of a snapshot document.
//! - Output: the header fields, provenance, axes and states, or a message describing the first
//!   violated rule.

use super::{Provenance, SCHEMA_LINE, SnapshotState};
use crate::mh::Algorithm;
use std::str::Lines;

/// Sequential reader over the lines of a snapshot document.
pub(super) struct LineReader<'a> {
    lines: Lines<'a>,
    number: usize,
}

impl<'a> LineReader<'a> {
    /// Starts reading at the first line of `text`.
    ///
    /// # Arguments
    ///
    /// * `text` - Snapshot document.
    ///
    /// # Returns
    ///
    /// A reader positioned before the first line.
    pub(super) fn new(text: &'a str) -> Self {
        Self {
            lines: text.lines(),
            number: 0,
        }
    }

    /// Reads the next line and returns its content after `key` and one space.
    ///
    /// # Arguments
    ///
    /// * `key` - Expected leading word of the line.
    ///
    /// # Returns
    ///
    /// The remainder of the line after `key `.
    ///
    /// # Errors
    ///
    /// Returns a message when the document ends or the line does not start with `key `.
    pub(super) fn field(&mut self, key: &str) -> Result<&'a str, String> {
        let line = self
            .lines
            .next()
            .ok_or_else(|| format!("Q-table snapshot ends before its '{key}' line"))?;
        self.number += 1;
        line.strip_prefix(key)
            .and_then(|rest| rest.strip_prefix(' '))
            .ok_or_else(|| {
                format!(
                    "Q-table snapshot line {} must start with '{key}'",
                    self.number
                )
            })
    }

    /// Reads the next `key value` line and parses its value into `T`.
    ///
    /// # Arguments
    ///
    /// * `key` - Expected leading word of the line.
    ///
    /// # Returns
    ///
    /// The parsed value.
    ///
    /// # Errors
    ///
    /// Returns a message when the line is missing, has the wrong key or holds an invalid value.
    pub(super) fn value<T: std::str::FromStr>(&mut self, key: &str) -> Result<T, String> {
        let text = self.field(key)?;
        parse_value(text, key)
    }

    /// Reads the next line and requires it to equal `expected` exactly.
    ///
    /// # Arguments
    ///
    /// * `expected` - Full expected content of the line.
    ///
    /// # Errors
    ///
    /// Returns a message for a missing or different line, including an unsupported schema.
    pub(super) fn expect(&mut self, expected: &str) -> Result<(), String> {
        let line = self
            .lines
            .next()
            .ok_or_else(|| "Q-table snapshot is empty".to_owned())?;
        self.number += 1;
        if line == expected {
            Ok(())
        } else {
            Err(format!(
                "Q-table snapshot must start with '{expected}', found '{line}'"
            ))
        }
    }

    /// Requires that no non-blank line follows the last expected line.
    ///
    /// # Errors
    ///
    /// Returns a message when a non-blank line remains in the document.
    pub(super) fn expect_end(&mut self) -> Result<(), String> {
        match self.lines.find(|line| !line.trim().is_empty()) {
            Some(_) => Err("Q-table snapshot has content after its last state".to_owned()),
            None => Ok(()),
        }
    }
}

/// Resolves the algorithm named on the `algorithm` line of a snapshot.
///
/// # Arguments
///
/// * `name` - Algorithm name as written by `Algorithm::name`.
///
/// # Returns
///
/// The matching algorithm.
///
/// # Errors
///
/// Returns a message when the name is not a known algorithm.
fn parse_algorithm(name: &str) -> Result<Algorithm, String> {
    Algorithm::parse(name).ok_or_else(|| "Q-table snapshot names an unknown algorithm".to_owned())
}

/// Reads the four provenance lines in their fixed order.
///
/// # Arguments
///
/// * `reader` - Reader positioned at the `dimension` line.
///
/// # Returns
///
/// The provenance of the producing search.
///
/// # Errors
///
/// Returns a message when a line is missing, out of order or holds an invalid number.
pub(super) fn read_provenance(reader: &mut LineReader<'_>) -> Result<Provenance, String> {
    Ok(Provenance {
        dimension: reader.value("dimension")?,
        seed: reader.value("seed")?,
        evaluations: reader.value("evaluations")?,
        index: reader.value("index")?,
    })
}

/// Reads the `state` lines, each of which must hold the expected index and parameter count.
///
/// # Arguments
///
/// * `reader` - Reader positioned at the first `state` line.
/// * `parameters` - Number of parameter values each state must hold.
/// * `state_count` - Number of state lines to read.
///
/// # Returns
///
/// The states in document order.
///
/// # Errors
///
/// Returns a message for a missing line or any invalid state.
pub(super) fn read_states(
    reader: &mut LineReader<'_>,
    parameters: usize,
    state_count: usize,
) -> Result<Vec<SnapshotState>, String> {
    let mut states = Vec::new();
    for index in 0..state_count {
        states.push(parse_state(
            reader.field("state")?,
            index,
            parameters,
            state_count,
        )?);
    }
    Ok(states)
}

/// Parses a non-negative integer count or index.
///
/// # Arguments
///
/// * `text` - Token to parse.
/// * `label` - Field name used in the error message.
///
/// # Returns
///
/// The parsed value.
///
/// # Errors
///
/// Returns a message when `text` is not an unsigned integer.
fn parse_count(text: &str, label: &str) -> Result<usize, String> {
    parse_value(text, label)
}

/// Parses one value of any type that implements `FromStr`.
///
/// # Arguments
///
/// * `text` - Token to parse.
/// * `label` - Field name used in the error message.
///
/// # Returns
///
/// The parsed value.
///
/// # Errors
///
/// Returns a message when `text` does not parse as `T`.
fn parse_value<T: std::str::FromStr>(text: &str, label: &str) -> Result<T, String> {
    text.trim()
        .parse::<T>()
        .map_err(|_| format!("Q-table snapshot has an invalid {label}: '{text}'"))
}

/// Parses a finite floating-point token.
///
/// # Arguments
///
/// * `text` - Token to parse.
///
/// # Returns
///
/// The parsed finite value.
///
/// # Errors
///
/// Returns a message when the token is not a number or is not finite.
fn parse_finite(text: &str) -> Result<f64, String> {
    let value: f64 = parse_value(text, "number")?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!(
            "Q-table snapshot contains a non-finite value: '{text}'"
        ))
    }
}

/// Parses an `axis <index> <values...>` remainder and checks its index.
///
/// # Arguments
///
/// * `rest` - Line content after `axis `.
/// * `expected` - Axis index the line must declare.
///
/// # Returns
///
/// The declared sorted distinct values of the axis.
///
/// # Errors
///
/// Returns a message when the index differs or a value is not finite.
fn parse_axis(rest: &str, expected: usize) -> Result<Vec<f64>, String> {
    let mut tokens = rest.split_whitespace();
    let index = tokens.next().unwrap_or_default();
    if parse_count(index, "axis index")? != expected {
        return Err(format!(
            "Q-table snapshot axis lines must be in order; expected axis {expected}"
        ));
    }
    tokens.map(parse_finite).collect()
}

/// Parses a `state <index> <parameters...> | <destination:q...>` remainder.
///
/// # Arguments
///
/// * `rest` - Line content after `state `.
/// * `expected` - State index the line must declare.
/// * `parameters` - Number of parameter values each state must hold.
/// * `state_count` - Number of states; destinations must be below it.
///
/// # Returns
///
/// The parsed state with its actions.
///
/// # Errors
///
/// Returns a message for a wrong index or parameter count, a non-finite value, a malformed or
/// out-of-range action, or a duplicated action destination.
fn parse_state(
    rest: &str,
    expected: usize,
    parameters: usize,
    state_count: usize,
) -> Result<SnapshotState, String> {
    let (head, tail) = rest
        .split_once('|')
        .ok_or_else(|| "Q-table snapshot state lines must contain '|'".to_owned())?;
    let mut head_tokens = head.split_whitespace();
    let index = head_tokens.next().unwrap_or_default();
    if parse_count(index, "state index")? != expected {
        return Err(format!(
            "Q-table snapshot state lines must be in order; expected state {expected}"
        ));
    }
    let values: Vec<f64> = head_tokens.map(parse_finite).collect::<Result<_, _>>()?;
    if values.len() != parameters {
        return Err(format!(
            "Q-table snapshot state {expected} holds {} parameters, expected {parameters}",
            values.len()
        ));
    }
    let actions = parse_actions(tail, expected, state_count)?;
    Ok(SnapshotState {
        parameters: values,
        actions,
    })
}

/// Parses the `destination:q` pairs of one state.
///
/// # Arguments
///
/// * `tail` - Text after the `|` separator of a state line.
/// * `state` - Index of the owning state, used in messages.
/// * `state_count` - Number of states; destinations must be below it.
///
/// # Returns
///
/// The actions in document order.
///
/// # Errors
///
/// Returns a message for a malformed pair, a destination outside the states, a non-finite
/// Q-value or a destination listed twice.
fn parse_actions(
    tail: &str,
    state: usize,
    state_count: usize,
) -> Result<Vec<(usize, f64)>, String> {
    let mut actions = Vec::new();
    for token in tail.split_whitespace() {
        let (destination, q) = token.split_once(':').ok_or_else(|| {
            format!("Q-table snapshot state {state} has a malformed action '{token}'")
        })?;
        let destination: usize = parse_count(destination, "action destination")?;
        if destination >= state_count {
            return Err(format!(
                "Q-table snapshot state {state} links to state {destination}, outside {state_count} states"
            ));
        }
        actions.push((destination, parse_finite(q)?));
    }
    let mut destinations: Vec<usize> = actions
        .iter()
        .map(|(destination, _)| *destination)
        .collect();
    destinations.sort_unstable();
    if destinations.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(format!(
            "Q-table snapshot state {state} lists a destination twice"
        ));
    }
    Ok(actions)
}

/// Derives the sorted distinct values of every parameter axis of the states.
///
/// # Arguments
///
/// * `states` - States whose parameter vectors define the grid.
/// * `parameters` - Number of axes.
///
/// # Returns
///
/// One sorted, de-duplicated value list per axis.
pub(super) fn derive_axes(states: &[SnapshotState], parameters: usize) -> Vec<Vec<f64>> {
    (0..parameters)
        .map(|axis| {
            let mut values: Vec<f64> = states
                .iter()
                .filter_map(|state| state.parameters.get(axis).copied())
                .collect();
            values.sort_by(f64::total_cmp);
            values.dedup();
            values
        })
        .collect()
}

/// Reads the schema, algorithm and count lines.
///
/// # Arguments
///
/// * `reader` - Reader positioned at the schema line.
///
/// # Returns
///
/// The algorithm, the number of parameters and the number of states.
///
/// # Errors
///
/// Returns a message for a wrong schema, an unknown algorithm, a count that is not an unsigned
/// integer, or a document with zero states or zero parameters.
pub(super) fn read_header(
    reader: &mut LineReader<'_>,
) -> Result<(Algorithm, usize, usize), String> {
    reader.expect(SCHEMA_LINE)?;
    let algorithm = parse_algorithm(reader.field("algorithm")?)?;
    let parameters: usize = reader.value("parameters")?;
    let state_count: usize = reader.value("states")?;
    require_populated(parameters, state_count)?;
    Ok((algorithm, parameters, state_count))
}

/// Requires a document to declare at least one parameter and at least one state.
///
/// # Arguments
///
/// * `parameters` - Declared number of parameters per state.
/// * `state_count` - Declared number of states.
///
/// # Errors
///
/// Returns a message when either count is zero.
fn require_populated(parameters: usize, state_count: usize) -> Result<(), String> {
    if state_count == 0 || parameters == 0 {
        return Err("Q-table snapshot must contain at least one state with parameters".to_owned());
    }
    Ok(())
}

/// Reads one declared `axis` line per parameter.
///
/// # Arguments
///
/// * `reader` - Reader positioned at the first `axis` line.
/// * `parameters` - Number of axis lines to read.
///
/// # Returns
///
/// The declared sorted values of each axis.
///
/// # Errors
///
/// Returns a message for a missing line, an out-of-order axis index or a non-finite value.
pub(super) fn read_axes(
    reader: &mut LineReader<'_>,
    parameters: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let mut declared = Vec::new();
    for axis in 0..parameters {
        declared.push(parse_axis(reader.field("axis")?, axis)?);
    }
    Ok(declared)
}

/// Requires the declared axes to equal the values derived from the states.
///
/// # Arguments
///
/// * `states` - States read from the document.
/// * `parameters` - Number of axes.
/// * `declared` - Axis values declared by the document.
///
/// # Errors
///
/// Returns a message when the declared axes differ from the states' grid.
pub(super) fn check_axes(
    states: &[SnapshotState],
    parameters: usize,
    declared: &[Vec<f64>],
) -> Result<(), String> {
    if derive_axes(states, parameters) == declared {
        Ok(())
    } else {
        Err("Q-table snapshot axis lines do not match the states' grid".to_owned())
    }
}
