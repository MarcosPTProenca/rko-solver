//! Result records of a portfolio run.
//!
//! Objective:
//! - Define the typed outcome of the pool initialization, of each search and of the whole
//!   portfolio, so the scheduler and the bindings share one shape.
//!
//! Technical approach:
//! - `SearchReport::from_search` copies the counters, incumbent, history and annealing trace of a
//!   finished `Search`, and takes its Q-table snapshot with provenance when export was requested.
//! - Plain data structs with public fields; no behaviour beyond construction.
//!
//! Flow (pseudocode):
//! 1. The pool initialization records its evaluations and collision counts.
//! 2. Each worker builds one `SearchReport` per finished search.
//! 3. The scheduler collects the reports into one `PortfolioResult`.
//!
//! Important criteria:
//! - Reports are ordered by submission index once the portfolio has joined.
//! - A snapshot is present only for an adaptive search with export enabled.
//!
//! Inputs/Outputs:
//! - Input: finished `Search` values and their identities.
//! - Output: `SearchReport`, `PortfolioResult` and `Initialization` values.

use crate::engine::restart_archive::ArchiveStats;
use crate::pool_credit::CreditReport;
use crate::qlearning::Provenance;
use crate::qlearning::QTableSnapshot;
use crate::search::{AnnealingTrace, HistoryPoint, Search, Stop};

/// Work done filling the shared pool before the searches.
#[derive(Clone, Copy, Debug)]
pub struct Initialization {
    /// Seed of the initialization stream.
    pub seed: u64,
    /// Completed finite evaluations.
    pub evaluations: u64,
    /// Seconds spent.
    pub elapsed: f64,
    /// Pool occupancy afterwards.
    pub pool_len: usize,
    /// Equal-cost prefill pairs and their re-evaluations under `V3Perturb` (zero under `Keep`).
    pub collisions: usize,
    /// Re-evaluations spent resolving prefill collisions; part of `evaluations`.
    pub collision_evaluations: u64,
}

/// Outcome of one search.
#[derive(Clone, Debug)]
pub struct SearchReport {
    /// Position in the submitted specs.
    pub index: usize,
    /// Algorithm label.
    pub algorithm: &'static str,
    /// Seed used by this search.
    pub seed: u64,
    /// Completed finite evaluations.
    pub evaluations: u64,
    /// Evaluations scored as exact incremental deltas.
    pub delta_evaluations: u64,
    /// Seconds spent in this search.
    pub elapsed: f64,
    /// Seconds this search was allotted.
    pub budget: f64,
    /// Why the search stopped.
    pub stop: Stop,
    /// Best cost found by this search.
    pub best_cost: f64,
    /// Best keys found by this search.
    pub best_keys: Vec<f64>,
    /// Retained incumbent history.
    pub history: Vec<HistoryPoint>,
    /// Incumbent observations offered to the history.
    pub history_observations: u64,
    /// Simulated-annealing schedule facts, when this search is annealing.
    pub annealing: Option<AnnealingTrace>,
    /// Final Q-table of an adaptive search, when export was requested.
    pub qtable: Option<QTableSnapshot>,
}

/// Aggregated portfolio outcome.
#[derive(Clone, Debug)]
pub struct PortfolioResult {
    /// Best keys across searches.
    pub best_keys: Vec<f64>,
    /// Best cost across searches.
    pub best_cost: f64,
    /// Per-search reports in submission order.
    pub reports: Vec<SearchReport>,
    /// Wall-clock seconds for the whole run.
    pub elapsed: f64,
    /// Worker threads used.
    pub workers: usize,
    /// Pool prefill report, when requested.
    pub initialization: Option<Initialization>,
    /// Per-worker pool improvement credit, when `Config::pool_credit` is enabled.
    pub pool_credit: Option<CreditReport>,
    /// Restart cycles executed; one for the legacy single cycle.
    pub cycles: usize,
    /// Bounded restart archive counters, when `Config::restart_archive.enabled` is true.
    pub restart_archive: Option<ArchiveStats>,
}

impl SearchReport {
    /// Builds the report of one finished search, taking its exported Q-table if any.
    ///
    /// # Arguments
    ///
    /// * `search` - Finished search; its history is closed with the final incumbent and its
    ///   counters and incumbent are copied.
    /// * `index` - Position of the search in the submitted specs.
    /// * `seed` - Seed the search's random stream was derived from.
    /// * `algorithm` - Canonical algorithm label of the search.
    /// * `stop` - Reason the search ended.
    ///
    /// # Returns
    ///
    /// The report, carrying the Q-table snapshot with provenance when one was published.
    #[must_use]
    pub fn from_search(
        search: &mut Search<'_>,
        index: usize,
        seed: u64,
        algorithm: &'static str,
        stop: Stop,
    ) -> Self {
        search.finish_history();
        let qtable = search.qtable().take(Provenance {
            dimension: search.dimension(),
            seed,
            evaluations: search.evaluations(),
            index,
        });
        Self {
            index,
            algorithm,
            seed,
            evaluations: search.evaluations(),
            delta_evaluations: search.delta_evaluations(),
            elapsed: search.elapsed(),
            budget: search.budget(),
            stop,
            best_cost: search.best_cost(),
            best_keys: search.best_keys().to_vec(),
            history: search.history().to_vec(),
            history_observations: search.history_observations(),
            annealing: search.annealing(),
            qtable,
        }
    }
}
