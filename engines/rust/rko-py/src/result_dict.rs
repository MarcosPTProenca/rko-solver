//! Conversion of engine results into Python containers.
//!
//! Objective:
//! - Build the dictionaries returned by the native `run` from a `PortfolioResult`, so that
//!   the binding entry point does not carry the per-report serialization.
//!
//! Technical approach:
//! - `initialization_to_dict` maps the seeding summary to a dictionary of scalars.
//! - `result_to_dict` maps the incumbent and each search report into nested dictionaries,
//!   with histories flattened to `(elapsed, evaluations, cost)` tuples.
//!
//! Flow (pseudocode):
//! 1. Create the top-level dictionary with keys, cost, elapsed time and worker count.
//! 2. Add the initialization summary when the engine produced one.
//! 3. For each report, build its dictionary and append it to the `reports` list.
//!
//! Important criteria:
//! - Every value is copied into Python objects; no engine memory is borrowed.
//! - Any failed item insertion aborts the conversion with the `PyErr` from PyO3.
//!
//! Inputs/Outputs:
//! - Input: a Python token and a reference to the engine result or initialization summary.
//! - Output: a bound Python dictionary.

use crate::report_dict::pool_credit_to_dict;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rko_core::engine::{PortfolioResult, SearchReport};

pub(crate) fn initialization_to_dict<'py>(
    py: Python<'py>,
    init: &rko_core::engine::Initialization,
) -> PyResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    entry.set_item("seed", init.seed)?;
    entry.set_item("evaluations", init.evaluations)?;
    entry.set_item("elapsed", init.elapsed)?;
    entry.set_item("pool_len", init.pool_len)?;
    entry.set_item("collisions", init.collisions)?;
    entry.set_item("collision_evaluations", init.collision_evaluations)?;
    Ok(entry)
}

pub(crate) fn result_to_dict<'py>(
    py: Python<'py>,
    result: &PortfolioResult,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    result_summary(&output, result)?;
    result_initialization(&output, py, result)?;
    let reports = PyList::empty(py);
    for report in &result.reports {
        reports.append(report_to_dict(py, report)?)?;
    }
    output.set_item("reports", reports)?;
    if let Some(credit) = &result.pool_credit {
        output.set_item("pool_credit", pool_credit_to_dict(py, credit)?)?;
    }
    Ok(output)
}

/// Adds the seeding summary to the result dictionary when the engine produced one.
///
/// # Arguments
///
/// * `output` - Top-level result dictionary updated in place.
/// * `py` - Python token used to build the nested dictionary.
/// * `result` - Engine result whose optional initialization summary is copied.
///
/// # Returns
///
/// `Ok(())` after the entry is added, or immediately when no summary exists.
///
/// # Errors
///
/// Returns the PyO3 error raised when an item cannot be inserted.
fn result_initialization(
    output: &Bound<'_, PyDict>,
    py: Python<'_>,
    result: &PortfolioResult,
) -> PyResult<()> {
    if let Some(init) = &result.initialization {
        output.set_item("initialization", initialization_to_dict(py, init)?)?;
    }
    Ok(())
}

fn result_summary(output: &Bound<'_, PyDict>, result: &PortfolioResult) -> PyResult<()> {
    output.set_item("keys", result.best_keys.clone())?;
    output.set_item("cost", result.best_cost)?;
    output.set_item("elapsed", result.elapsed)?;
    output.set_item("workers", result.workers)?;
    Ok(())
}

fn report_to_dict<'py>(py: Python<'py>, report: &SearchReport) -> PyResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    report_identity(&entry, report)?;
    report_budget(&entry, report)?;
    report_outcome(&entry, report)?;
    report_qtable(&entry, report)?;
    Ok(entry)
}

fn report_identity(entry: &Bound<'_, PyDict>, report: &SearchReport) -> PyResult<()> {
    entry.set_item("algorithm", report.algorithm)?;
    entry.set_item("seed", report.seed)?;
    entry.set_item("evaluations", report.evaluations)?;
    entry.set_item("delta_evaluations", report.delta_evaluations)?;
    Ok(())
}

fn report_budget(entry: &Bound<'_, PyDict>, report: &SearchReport) -> PyResult<()> {
    entry.set_item("elapsed", report.elapsed)?;
    entry.set_item("budget", report.budget)?;
    entry.set_item("stop", report.stop.label())?;
    Ok(())
}

fn report_outcome(entry: &Bound<'_, PyDict>, report: &SearchReport) -> PyResult<()> {
    entry.set_item("best_cost", report.best_cost)?;
    entry.set_item("best_keys", report.best_keys.clone())?;
    let history: Vec<(f64, u64, f64)> = report
        .history
        .iter()
        .map(|point| (point.elapsed, point.evaluations, point.cost))
        .collect();
    entry.set_item("history", history)?;
    entry.set_item("history_observations", report.history_observations)?;
    Ok(())
}

/// Adds the exported Q-table snapshot text to a report dictionary when export was requested.
///
/// # Arguments
///
/// * `entry` - Dictionary receiving the `qtable` key.
/// * `report` - Finished search report whose snapshot is copied when present.
///
/// # Returns
///
/// `Ok(())` after the key is added, or immediately when the report holds no snapshot.
///
/// # Errors
///
/// Returns the PyO3 error raised when the item cannot be inserted.
fn report_qtable(entry: &Bound<'_, PyDict>, report: &SearchReport) -> PyResult<()> {
    if let Some(snapshot) = &report.qtable {
        entry.set_item("qtable", snapshot.encode())?;
    }
    Ok(())
}
