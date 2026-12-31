//! Opt-in whole-portfolio restart cycles with a carried global incumbent.
//!
//! Objective:
//! - Split the portfolio time limit into restart-fraction cycles, each with a fresh elite pool,
//!   fresh search state and independent seed streams, while the invocation deadline, the
//!   per-search completed-evaluation budget, the verified best and the per-search attribution
//!   carry across cycles.
//!
//! Technical approach:
//! - `cycle_ends` derives the cumulative cycle end offsets from `time_limit` and `restart_fraction`;
//!   the last cycle is cut at `time_limit`. A fraction of one yields a single cycle.
//! - `cycle_seed` keeps cycle zero on the configured seed, so a single cycle reproduces the legacy
//!   streams; later cycles derive their base seed from a reserved stream index.
//! - `RestartLedger` merges each finished cycle into per-search reports (sums for counters and
//!   elapsed time, minimum for the incumbent, offset history points) and keeps the best incumbent.
//!
//! Flow (pseudocode):
//! 1. Compute the cycle end offsets from the time limit and the restart fraction.
//! 2. For each cycle: stop if every search has used its evaluation budget; build a cycle config
//!    with its own seed; fill a fresh pool; run every search until the cycle end.
//! 3. Merge the cycle reports and the cycle incumbent into the ledger.
//! 4. Return the ledger contents as the portfolio result.
//!
//! Important criteria:
//! - Cycle ends are absolute instants on the run origin and never pass the time limit.
//! - Each search's completed evaluations across cycles never exceed `max_evaluations`.
//! - The carried incumbent never worsens across cycles.
//!
//! Inputs/Outputs:
//! - Input: `time_limit` and `restart_fraction` seconds and fractions, a `Config`, per-cycle reports.
//! - Output: cycle ends, cycle configs with derived seeds and the merged `PortfolioResult` parts.

use crate::config::Config;
use crate::engine::EngineError;
use crate::engine::restart_archive::ArchiveStats;
use crate::pool_credit::CreditReport;
use crate::report::{Initialization, PortfolioResult, SearchReport};
use crate::rng::derive_seed;
use crate::search::HistoryPoint;

/// Largest accepted number of restart cycles for one run.
pub const MAX_RESTART_CYCLES: usize = 1000;

/// Stream index reserved for deriving the base seed of restart cycles after the first.
const CYCLE_STREAM: u64 = 1 << 40;

/// Tolerance that keeps an exact reciprocal from rounding up to one extra cycle.
const CYCLE_TOLERANCE: f64 = 1e-9;

/// Counts the restart cycles that a fraction of the time limit produces.
///
/// # Arguments
///
/// * `fraction` - Restart fraction, expected in `(0, 1]`.
///
/// # Returns
///
/// `ceil(1 / fraction)` with a tolerance for exact reciprocals, and at least one.
#[must_use]
pub fn cycle_count(fraction: f64) -> usize {
    ((1.0 / fraction) - CYCLE_TOLERANCE).ceil().max(1.0) as usize
}

/// Derives the cumulative end offsets of every restart cycle.
///
/// # Arguments
///
/// * `time_limit` - Total search seconds of the run.
/// * `fraction` - Restart fraction of `time_limit` per cycle, expected in `(0, 1]`.
///
/// # Returns
///
/// One offset in seconds per cycle, increasing, with the last offset equal to `time_limit`.
#[must_use]
pub fn cycle_ends(time_limit: f64, fraction: f64) -> Vec<f64> {
    let count = cycle_count(fraction);
    let length = fraction * time_limit;
    (1..=count)
        .map(|cycle| {
            if cycle == count {
                time_limit
            } else {
                (cycle as f64 * length).min(time_limit)
            }
        })
        .collect()
}

/// Returns the base seed of one restart cycle.
///
/// # Arguments
///
/// * `base` - Seed of the run from `Config::seed`.
/// * `cycle` - Zero-based cycle index.
///
/// # Returns
///
/// `base` for cycle zero, and a derived independent stream seed for every later cycle.
#[must_use]
pub fn cycle_seed(base: u64, cycle: usize) -> u64 {
    if cycle == 0 {
        base
    } else {
        derive_seed(base, CYCLE_STREAM + cycle as u64)
    }
}

/// Builds the configuration of one cycle with its own seed and pool initialization window.
///
/// # Arguments
///
/// * `config` - Run configuration shared by every cycle.
/// * `cycle` - Zero-based cycle index.
/// * `window` - Seconds the pool initialization of this cycle may use before its searches.
///
/// # Returns
///
/// A copy of `config` with the cycle seed and the initialization window as its time limit.
#[must_use]
pub fn cycle_config(config: &Config, cycle: usize, window: f64) -> Config {
    Config {
        seed: cycle_seed(config.seed, cycle),
        time_limit: window,
        ..config.clone()
    }
}

/// Carries the merged reports, the global incumbent and the cycle count across restart cycles.
///
/// Responsibilities:
/// - Hold one merged `SearchReport` per submitted search, in submission order.
/// - Keep the lowest-cost incumbent observed in any cycle.
/// - Report how many completed evaluations each search has used across cycles.
///
/// Attributes:
///     reports (Vec<SearchReport>): Merged per-search reports; empty before the first cycle.
///     best_cost (f64): Lowest cost observed in any cycle; infinite before the first cycle.
///     best_keys (Vec<f64>): Key vector of `best_cost`.
///     initialization (Option<Initialization>): Pool initialization work summed over cycles.
///     cycles (usize): Number of cycles absorbed so far.
pub struct RestartLedger {
    reports: Vec<SearchReport>,
    best_cost: f64,
    best_keys: Vec<f64>,
    initialization: Option<Initialization>,
    cycles: usize,
}

impl RestartLedger {
    /// Creates an empty ledger before the first cycle.
    ///
    /// # Returns
    ///
    /// A ledger with no reports, an infinite incumbent and zero cycles.
    #[must_use]
    pub fn new() -> Self {
        Self {
            reports: Vec::new(),
            best_cost: f64::INFINITY,
            best_keys: Vec::new(),
            initialization: None,
            cycles: 0,
        }
    }

    /// Completed evaluations of one search across the cycles absorbed so far.
    ///
    /// # Arguments
    ///
    /// * `index` - Position of the search in the submitted specs.
    ///
    /// # Returns
    ///
    /// The merged evaluation count, or zero before the first cycle.
    #[must_use]
    pub fn evaluations(&self, index: usize) -> u64 {
        self.reports
            .get(index)
            .map_or(0, |report| report.evaluations)
    }

    /// Reports whether every search has exhausted the per-search evaluation limit.
    ///
    /// # Arguments
    ///
    /// * `limit` - Per-search completed-evaluation limit, or `None` for no limit.
    ///
    /// # Returns
    ///
    /// `true` only when a limit exists, at least one cycle was absorbed and every search has
    /// reached it; `false` otherwise, so the first cycle always runs.
    #[must_use]
    pub fn exhausted(&self, limit: Option<u64>) -> bool {
        limit.is_some_and(|limit| {
            !self.reports.is_empty()
                && self
                    .reports
                    .iter()
                    .all(|report| report.evaluations >= limit)
        })
    }

    /// Absorbs the reports and incumbent of one finished cycle.
    ///
    /// # Arguments
    ///
    /// * `cycle_reports` - Per-search reports of the cycle, in submission order.
    /// * `incumbent` - Lowest cost of the cycle with its keys, from its searches and its pool.
    /// * `initialization` - Pool initialization work of the cycle, when prefill ran.
    /// * `history_limit` - Per-search history cap applied to the merged history.
    pub fn absorb(
        &mut self,
        cycle_reports: Vec<SearchReport>,
        incumbent: (f64, Vec<f64>),
        initialization: Option<Initialization>,
        history_limit: usize,
    ) {
        self.cycles += 1;
        self.initialization = merge_initialization(self.initialization.take(), initialization);
        if self.reports.is_empty() {
            self.reports = cycle_reports;
        } else {
            let previous = std::mem::take(&mut self.reports);
            self.reports = previous
                .into_iter()
                .zip(cycle_reports)
                .map(|(earlier, later)| merge_report(earlier, later, history_limit))
                .collect();
        }
        if incumbent.0 < self.best_cost {
            self.best_cost = incumbent.0;
            self.best_keys = incumbent.1;
        }
    }

    /// Converts the ledger into the portfolio result.
    ///
    /// # Arguments
    ///
    /// * `elapsed` - Wall-clock seconds of the whole run.
    /// * `workers` - Worker threads used by every cycle.
    /// * `pool_credit` - Pool credit report of the last cycle, when recorded.
    /// * `restart_archive` - Bounded restart archive counters, when enabled.
    ///
    /// # Returns
    ///
    /// The `PortfolioResult` with the carried incumbent and merged reports.
    #[must_use]
    pub fn into_result(
        self,
        elapsed: f64,
        workers: usize,
        pool_credit: Option<CreditReport>,
        restart_archive: Option<ArchiveStats>,
    ) -> PortfolioResult {
        PortfolioResult {
            best_keys: self.best_keys,
            best_cost: self.best_cost,
            reports: self.reports,
            elapsed,
            workers,
            initialization: self.initialization,
            pool_credit,
            cycles: self.cycles,
            restart_archive,
        }
    }
}

impl Default for RestartLedger {
    /// Creates an empty ledger, equivalent to `RestartLedger::new`.
    fn default() -> Self {
        Self::new()
    }
}

/// Sums the pool initialization work of two cycles.
///
/// # Arguments
///
/// * `previous` - Initialization of the earlier cycles, when any ran prefill.
/// * `cycle` - Initialization of the newest cycle, when it ran prefill.
///
/// # Returns
///
/// The summed work with the earlier seed and the newest pool occupancy, or the one present side.
fn merge_initialization(
    previous: Option<Initialization>,
    cycle: Option<Initialization>,
) -> Option<Initialization> {
    match (previous, cycle) {
        (Some(earlier), Some(later)) => Some(Initialization {
            seed: earlier.seed,
            evaluations: earlier.evaluations + later.evaluations,
            elapsed: earlier.elapsed + later.elapsed,
            pool_len: later.pool_len,
            collisions: earlier.collisions + later.collisions,
            collision_evaluations: earlier.collision_evaluations + later.collision_evaluations,
        }),
        (earlier, later) => earlier.or(later),
    }
}

/// Merges the report of one search from a later cycle into its earlier merged report.
///
/// # Arguments
///
/// * `earlier` - Merged report of all previous cycles of this search.
/// * `later` - Report of this search in the newest cycle.
/// * `history_limit` - Cap on the merged history samples; zero keeps none.
///
/// # Returns
///
/// A report with summed counters and elapsed time, the lower-cost incumbent, the newest stop
/// reason, and history samples whose evaluation and elapsed counts continue from `earlier`.
fn merge_report(earlier: SearchReport, later: SearchReport, history_limit: usize) -> SearchReport {
    let offset_evaluations = earlier.evaluations;
    let offset_elapsed = earlier.elapsed;
    let mut running = earlier.best_cost;
    let mut history = earlier.history.clone();
    for point in &later.history {
        if point.cost < running {
            running = point.cost;
            history.push(HistoryPoint {
                elapsed: offset_elapsed + point.elapsed,
                evaluations: offset_evaluations + point.evaluations,
                cost: point.cost,
            });
        }
    }
    let history = thin_history(history, history_limit);
    let (best_cost, best_keys) = if later.best_cost < earlier.best_cost {
        (later.best_cost, later.best_keys.clone())
    } else {
        (earlier.best_cost, earlier.best_keys.clone())
    };
    SearchReport {
        index: earlier.index,
        algorithm: earlier.algorithm,
        seed: earlier.seed,
        evaluations: earlier.evaluations + later.evaluations,
        delta_evaluations: earlier.delta_evaluations + later.delta_evaluations,
        elapsed: earlier.elapsed + later.elapsed,
        budget: earlier.budget + later.budget,
        stop: later.stop,
        best_cost,
        best_keys,
        history,
        history_observations: earlier.history_observations + later.history_observations,
        annealing: later.annealing,
        qtable: later.qtable,
    }
}

/// Reduces merged history samples to at most `limit`, keeping the first and the last sample.
///
/// # Arguments
///
/// * `points` - Monotone history samples in chronological order.
/// * `limit` - Maximum number of samples to keep; zero keeps none.
///
/// # Returns
///
/// The samples unchanged when they fit, otherwise evenly spaced samples including both ends.
fn thin_history(points: Vec<HistoryPoint>, limit: usize) -> Vec<HistoryPoint> {
    if points.len() <= limit {
        return points;
    }
    if limit == 0 {
        return Vec::new();
    }
    if limit == 1 {
        return points.last().copied().into_iter().collect();
    }
    let last = points.len() - 1;
    (0..limit)
        .map(|slot| points[slot * last / (limit - 1)])
        .collect()
}

/// Checks the restart fraction domain, its cycle count and its incompatible settings.
///
/// # Arguments
///
/// * `config` - Configuration whose restart fraction and incompatible settings are checked.
///
/// # Errors
///
/// Returns `EngineError::Invalid` when the fraction is not finite and in `(0, 1]`, when it
/// yields more than `MAX_RESTART_CYCLES` cycles, or when restart cycles (more than one)
/// are combined with Q-table export or pool credit, whose state is per pool and per run.
pub(crate) fn validate_restart(config: &Config) -> Result<(), EngineError> {
    let fraction = config.restart_fraction;
    if !(fraction.is_finite() && fraction > 0.0 && fraction <= 1.0) {
        return Err(EngineError::Invalid(
            "restart_fraction must be finite and in (0, 1]".to_owned(),
        ));
    }
    let cycles = cycle_count(fraction);
    let rules = [
        (
            cycles > MAX_RESTART_CYCLES,
            "restart_fraction must yield at most 1000 restart cycles",
        ),
        (
            cycles > 1 && config.qtable_export,
            "restart cycles cannot be combined with Q-table export",
        ),
        (
            cycles > 1 && config.pool_credit,
            "restart cycles cannot be combined with pool credit",
        ),
    ];
    match rules
        .into_iter()
        .find_map(|(violated, message)| violated.then_some(message))
    {
        Some(message) => Err(EngineError::Invalid(message.to_owned())),
        None => config.restart_archive.validate(cycles),
    }
}

#[cfg(test)]
mod tests;
