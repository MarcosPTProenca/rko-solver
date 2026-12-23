//! Python dictionaries for per-search reports and the opt-in pool credit.
//!
//! Objective:
//! - Convert the native search reports and the optional elite-pool credit snapshot into
//!   plain Python dictionaries and lists consumed by the orchestration layer.
//!
//! Technical approach:
//! - Each report becomes a `PyDict` with fixed keys; the credit report becomes a dictionary
//!   whose per-worker rows and trajectory are built by small helpers, keeping each function
//!   within the project complexity limits.
//! - Trajectory events are returned as tuples `(worker, evaluations, elapsed, prior, new)` for
//!   a compact, ordered representation.
//!
//! Flow (pseudocode):
//! 1. For each search report, build one dictionary with algorithm, seed, counters and history.
//! 2. For a credit snapshot, add incumbent endpoints, the drop counter, worker rows and events.
//! 3. Return Python objects owned by the supplied interpreter token.
//!
//! Important criteria:
//! - Key names are part of the native result contract; the values are copied, not borrowed.
//! - The trajectory keeps the order in which the pool recorded the improvements.
//!
//! Inputs/Outputs:
//! - Input: interpreter token and native `SearchReport` or `CreditReport` values.
//! - Output: Python dictionaries and lists.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rko_core::pool_credit::{BestEvent, CreditReport, WorkerCredit};

/// Converts a pool-credit snapshot into a Python dictionary.
///
/// # Arguments
///
/// * `py` - Interpreter token that owns the returned objects.
/// * `credit` - Ledger snapshot of a finished run.
///
/// # Returns
///
/// A dictionary with `initial_best`, `final_best`, `trajectory_dropped`, per-worker `workers`
/// rows and the bounded `trajectory` as `(worker, evaluations, elapsed, prior_best, new_best)`.
///
/// # Errors
///
/// Returns a PyO3 error when a Python object cannot be created.
pub(crate) fn pool_credit_to_dict<'py>(
    py: Python<'py>,
    credit: &CreditReport,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("initial_best", credit.initial_best)?;
    output.set_item("final_best", credit.final_best)?;
    output.set_item("trajectory_dropped", credit.trajectory_dropped)?;
    output.set_item("workers", credit_workers_to_list(py, &credit.workers)?)?;
    output.set_item("trajectory", trajectory_tuples(&credit.trajectory))?;
    Ok(output)
}

/// Converts the per-worker credit rows into a Python list of dictionaries.
///
/// # Arguments
///
/// * `py` - Interpreter token that owns the returned objects.
/// * `rows` - Worker rows in submission order.
///
/// # Returns
///
/// A Python list with one dictionary per worker.
///
/// # Errors
///
/// Returns a PyO3 error when a Python object cannot be created.
fn credit_workers_to_list<'py>(
    py: Python<'py>,
    rows: &[WorkerCredit],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for row in rows {
        let entry = PyDict::new(py);
        entry.set_item("worker", row.worker)?;
        entry.set_item("algorithm", row.algorithm)?;
        entry.set_item("admitted", row.admitted)?;
        entry.set_item("best_updates", row.best_updates)?;
        entry.set_item("gain", row.gain)?;
        entry.set_item("share", row.share)?;
        list.append(entry)?;
    }
    Ok(list)
}

/// Converts the bounded improvement trajectory into ordered tuples.
///
/// # Arguments
///
/// * `events` - Strict incumbent improvements in the order the pool recorded them.
///
/// # Returns
///
/// One `(worker, evaluations, elapsed, prior_best, new_best)` tuple per event.
fn trajectory_tuples(events: &[BestEvent]) -> Vec<(usize, u64, f64, f64, f64)> {
    events
        .iter()
        .map(|event| {
            (
                event.worker,
                event.evaluations,
                event.elapsed,
                event.prior_best,
                event.new_best,
            )
        })
        .collect()
}
