//! Bounded per-worker elite-pool improvement credit.
//!
//! Objective:
//! - Record, for every worker of a portfolio, how many of its chromosomes entered the
//!   elite pool, how often it strictly improved the run's incumbent and by how much, and
//!   keep a bounded chronological trajectory of those improvements.
//!
//! Technical approach:
//! - `PoolCreditLedger` keeps one fixed row per submitted worker and a trajectory capped at
//!   `MAX_TRAJECTORY` events; later improvements only increment a dropped counter.
//! - `Pool` calls `record` for every admitted insertion while it still holds its write lock,
//!   so ledger updates follow pool order. Rejected candidates are never recorded.
//! - The incumbent starts at the best cost of the initial pool. Without an initial pool, the
//!   first admitted publication only establishes the baseline and receives no gain.
//! - Gain is `previous incumbent - new cost` for strict improvements only, so the gains sum
//!   to `initial - final` up to floating-point rounding. Negative and zero objectives are
//!   handled by the same difference.
//! - Credit is bookkeeping of publications; it makes no causal claim about any worker.
//!
//! Flow (pseudocode):
//! 1. Create one zeroed row per worker and an optional initial incumbent.
//! 2. On each admitted publication by worker w with verified cost c, increment admitted[w].
//! 3. If no incumbent exists, set initial = incumbent = c and stop.
//! 4. If c < incumbent, add incumbent - c to gain[w], count one best update for w, then append
//!    a trajectory event (or count it as dropped) and set incumbent = c.
//! 5. `report` divides each gain by `initial - final` when that total exceeds 1e-12.
//!
//! Important criteria:
//! - Costs must be finite and verified by the caller; `Pool` rejects non-finite costs first.
//! - Memory is O(workers + MAX_TRAJECTORY) whatever the run length.
//! - Publications from an unknown worker index are ignored, so rows never grow.
//!
//! Inputs/Outputs:
//! - Input: worker labels, optional initial incumbent, worker index, verified cost and a
//!   `PublicationStamp` (producing search evaluations and elapsed seconds).
//! - Output: `CreditReport` with per-worker rows, shares, incumbent endpoints and trajectory.

/// Maximum number of retained trajectory events per run.
pub const MAX_TRAJECTORY: usize = 4096;

/// Search-local clock and evaluation count taken when a candidate is published.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PublicationStamp {
    /// Completed evaluations of the publishing search.
    pub evaluations: u64,
    /// Seconds since the portfolio run started, read from the publishing search.
    pub elapsed: f64,
}

/// Credit accumulated by one worker.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerCredit {
    /// Position of the worker in the submitted specs.
    pub worker: usize,
    /// Algorithm label of the worker; duplicate labels keep distinct rows.
    pub algorithm: &'static str,
    /// Candidates of this worker admitted into the pool.
    pub admitted: u64,
    /// Strict improvements of the run incumbent produced by this worker.
    pub best_updates: u64,
    /// Sum of incumbent decreases produced by this worker.
    pub gain: f64,
    /// `gain` divided by the run's total improvement; zero when there was none.
    pub share: f64,
}

/// One strict improvement of the run incumbent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BestEvent {
    /// Position of the worker that published the improvement.
    pub worker: usize,
    /// Evaluations of that worker's search when it published.
    pub evaluations: u64,
    /// Seconds since the portfolio run started when the worker published.
    pub elapsed: f64,
    /// Incumbent cost before the improvement.
    pub prior_best: f64,
    /// Incumbent cost after the improvement.
    pub new_best: f64,
}

/// Immutable snapshot of a ledger at the end of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditReport {
    /// Incumbent established by the initial pool, or by the first admitted publication.
    pub initial_best: Option<f64>,
    /// Incumbent after the last admitted publication.
    pub final_best: Option<f64>,
    /// One row per submitted worker, in submission order.
    pub workers: Vec<WorkerCredit>,
    /// Chronological strict improvements, truncated at `MAX_TRAJECTORY`.
    pub trajectory: Vec<BestEvent>,
    /// Strict improvements omitted from `trajectory` because of the cap.
    pub trajectory_dropped: u64,
}

/// Fixed-size ledger of pool publications and incumbent improvements.
#[derive(Clone, Debug)]
pub struct PoolCreditLedger {
    rows: Vec<WorkerCredit>,
    initial_best: Option<f64>,
    incumbent: Option<f64>,
    trajectory: Vec<BestEvent>,
    trajectory_dropped: u64,
}

impl PoolCreditLedger {
    /// Creates a ledger with one zeroed row per worker.
    ///
    /// # Arguments
    ///
    /// * `algorithms` - Algorithm label of each worker, in submission order.
    /// * `initial_best` - Incumbent of the initial pool, or `None` when the pool starts empty.
    ///
    /// # Returns
    ///
    /// A ledger with no recorded publications.
    #[must_use]
    pub fn new(algorithms: &[&'static str], initial_best: Option<f64>) -> Self {
        let rows = algorithms
            .iter()
            .enumerate()
            .map(|(worker, &algorithm)| WorkerCredit {
                worker,
                algorithm,
                admitted: 0,
                best_updates: 0,
                gain: 0.0,
                share: 0.0,
            })
            .collect();
        Self {
            rows,
            initial_best,
            incumbent: initial_best,
            trajectory: Vec::new(),
            trajectory_dropped: 0,
        }
    }

    /// Records one admitted pool publication and updates the incumbent when it improves.
    ///
    /// # Arguments
    ///
    /// * `worker` - Position of the publishing worker; out-of-range indices are ignored.
    /// * `cost` - Verified finite objective of the admitted candidate.
    /// * `stamp` - Evaluations and elapsed seconds of the publishing search.
    pub fn record(&mut self, worker: usize, cost: f64, stamp: PublicationStamp) {
        let Some(row) = self.rows.get_mut(worker) else {
            return;
        };
        row.admitted += 1;
        let Some(previous) = self.incumbent else {
            self.incumbent = Some(cost);
            self.initial_best = Some(cost);
            return;
        };
        if cost < previous {
            row.best_updates += 1;
            row.gain += previous - cost;
            self.incumbent = Some(cost);
            if self.trajectory.len() < MAX_TRAJECTORY {
                self.trajectory.push(BestEvent {
                    worker,
                    evaluations: stamp.evaluations,
                    elapsed: stamp.elapsed,
                    prior_best: previous,
                    new_best: cost,
                });
            } else {
                self.trajectory_dropped += 1;
            }
        }
    }

    /// Builds the report with shares computed from the final run totals.
    ///
    /// # Returns
    ///
    /// A `CreditReport` copy of the current ledger state.
    #[must_use]
    pub fn report(&self) -> CreditReport {
        let total = match (self.initial_best, self.incumbent) {
            (Some(initial), Some(finale)) => initial - finale,
            _ => 0.0,
        };
        let workers = self
            .rows
            .iter()
            .map(|row| WorkerCredit {
                share: if total > 1e-12 { row.gain / total } else { 0.0 },
                ..row.clone()
            })
            .collect();
        CreditReport {
            initial_best: self.initial_best,
            final_best: self.incumbent,
            workers,
            trajectory: self.trajectory.clone(),
            trajectory_dropped: self.trajectory_dropped,
        }
    }
}
