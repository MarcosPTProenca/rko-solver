//! Public search stop reasons and telemetry records.
//!
//! Objective:
//! - Define the stop reason enum and scalar trace/history structs returned by `Search`.
//!
//! Technical approach:
//! - Plain `Copy` data types re-exported by `crate::search` so callers import them from one module.
//!
//! Flow (pseudocode):
//! 1. `Search` emits `Stop` on budget exhaustion, cancellation or non-finite cost.
//! 2. Incumbent samples are stored as `HistoryPoint`; SA schedules as `AnnealingTrace`.
//!
//! Important criteria:
//! - All types are small, allocation-free `Copy` values.
//!
//! Inputs/Outputs:
//! - Input: elapsed seconds, evaluation counts, costs and SA temperature facts.
//! - Output: machine-readable labels and telemetry structs.

/// Reason a search stopped before completing naturally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The wall-clock budget elapsed.
    TimeLimit,
    /// The configured number of evaluations was reached.
    MaxEvaluations,
    /// A peer failed or the caller requested cancellation.
    Cancelled,
    /// The objective returned a non-finite value.
    InvalidCost,
}

impl Stop {
    /// Stable machine-readable label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::TimeLimit => "time_limit",
            Self::MaxEvaluations => "max_evaluations",
            Self::Cancelled => "cancelled",
            Self::InvalidCost => "invalid_cost",
        }
    }
}

/// One retained incumbent observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoryPoint {
    /// Seconds since the search started.
    pub elapsed: f64,
    /// Completed evaluations at the observation.
    pub evaluations: u64,
    /// Best cost at the observation.
    pub cost: f64,
}

/// Temperature schedule facts observed by one simulated-annealing search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnnealingTrace {
    /// Initial temperature used by the first level, after calibration or the fixed fallback.
    pub t0: f64,
    /// Temperature at which the run stops cooling.
    pub cutoff: f64,
    /// Temperature levels entered, across restarts.
    pub levels: u64,
    /// Whether the start temperature came from the sampled estimator.
    pub calibrated: bool,
    /// Largest and median sampled uphill cost difference behind the estimator, when sampled.
    pub calibration: Option<(f64, f64)>,
}
