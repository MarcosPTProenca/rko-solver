//! Cooperative portfolio scheduler.
//!
//! Objective:
//! - Run several metaheuristics concurrently against one problem and one elite pool,
//!   and report each search's outcome and the global incumbent.
//!
//! Technical approach:
//! - `std::thread::scope` workers; searches are assigned round-robin. A worker with
//!   several searches gives each an equal share of its remaining time.
//! - With `restart_fraction` below one the time limit is split into cycles (`engine::restart`):
//!   each cycle fills a fresh pool with its own seed, runs every search to the cycle end and
//!   merges into a ledger that keeps the global incumbent and the per-search evaluation budget.
//! - Each search owns a `Search`, an `Rng` derived from `(seed, index)` and a
//!   `Context`; only the lock-light `Pool` and a cancel flag are shared.
//! - A failing search cancels its peers; panics are converted into errors.
//!
//! Flow (pseudocode):
//! 1. Derive the cycle ends from the time limit and the restart fraction.
//! 2. For each cycle, stop if every search has used its evaluation budget; otherwise fill a
//!    fresh pool, derive per-search seeds and distribute searches over workers.
//! 3. Each worker runs its searches until `Stop`, recording counters and history.
//! 4. Join, pick the cycle incumbent across searches and the pool, and merge into the ledger.
//!
//! Important criteria:
//! - Every search ends no later than the common deadline (plus one evaluation).
//! - Cycle ends are absolute instants on the run origin; the evaluation budget applies to each
//!   search across all its cycles.
//! - Results are deterministic only for a fixed seed on a single worker; concurrent
//!   pool exchange makes multi-worker trajectories timing dependent.
//!
//! Inputs/Outputs:
//! - Input: a `Problem`, algorithm `Spec`s and a `Config`.
//! - Output: `PortfolioResult` with best keys/cost and per-search reports.

pub use crate::config::Config;
use crate::engine::restart::{RestartLedger, cycle_config, cycle_ends};
use crate::engine::restart_archive::RecordMeta;
pub use crate::engine::restart_archive::{
    ArchiveRetention, ArchiveRetrieval, ArchiveStats, RestartArchive, RestartArchiveOptions,
};
use crate::mh::{Context, Spec};
use crate::pool::Pool;
use crate::problem::Problem;
use crate::rng::{Rng, derive_seed};
use crate::search::{Search, Stop};
use crate::seeding::Seeding;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub use crate::report::{Initialization, PortfolioResult, SearchReport};

pub(crate) mod restart;
pub mod restart_archive;

const ARCHIVE_STREAM: u64 = 1 << 41;

/// Failure of a portfolio run.
#[derive(Debug)]
pub enum EngineError {
    /// A search produced a non-finite objective.
    InvalidCost {
        /// Algorithm that observed it.
        algorithm: &'static str,
    },
    /// A worker thread panicked.
    Panic,
    /// The configuration was rejected.
    Invalid(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidCost { .. } => write!(f, "Objective callbacks must return finite costs."),
            Self::Panic => write!(f, "a search worker panicked"),
            Self::Invalid(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// Builds a per-search metaheuristic `Context` from the portfolio configuration.
fn build_context<'a, 'b>(
    search: &'a mut Search<'b>,
    pool: &'a Pool,
    rng: &'a mut Rng,
    source: usize,
    config: &Config,
) -> Context<'a, 'b> {
    Context {
        search,
        pool,
        rng,
        source,
        strategy: config.ls_strategy,
        progress_schedule: config.progress_schedule,
        binary_epoch_reward: config.binary_epoch_reward,
        improvement_schedule: config.improvement_schedule,
        pso_ring_topology: config.pso_ring_topology,
        pso_motion: config.pso_motion,
        pso_stagnation_restart: config.pso_stagnation_restart,
        sa_t0_auto: config.sa_t0_auto,
        shaker: crate::operators::Shaker::new(config.shake_moves),
        boundary: config.boundary,
        ils_acceptance: config.ils_acceptance,
        vns_options: config.vns_options,
        grasp_construction: config.grasp_construction,
        relative_temperature: config.relative_temperature,
        brkga_cs_community: config.brkga_cs_community,
        brkga_options: config.brkga_options,
        de_options: config.de_options,
        ipr_options: config.ipr_options,
        ga_generation: config.ga_generation,
        candidate_intensification: config.candidate_intensification,
        nm_exchange: crate::nm_exchange::NmExchangeGate::new(source, config.nm_exchange),
        sa_cycle: config.sa_cycle,
    }
}

/// Runs the portfolio to completion, offering `config.initial_keys` to the pool first.
///
/// With `restart_fraction` below one the time limit is split into restart cycles; each cycle
/// fills a fresh pool and runs every search until the cycle end, and the merged result keeps
/// the global incumbent and the per-search evaluation budget across cycles.
///
/// # Errors
///
/// `Invalid` for a malformed configuration or key row; `InvalidCost` for a non-finite cost.
pub fn run_portfolio(
    problem: &dyn Problem,
    specs: &[Spec],
    config: &Config,
) -> Result<PortfolioResult, EngineError> {
    validate_run(problem, specs, config)?;
    let workers = config.threads.unwrap_or(specs.len()).clamp(1, specs.len());
    let overall_started = Instant::now();
    let cancel = AtomicBool::new(false);
    let failure: std::sync::Mutex<Option<&'static str>> = std::sync::Mutex::new(None);
    let mut ledger = RestartLedger::new();
    let mut origin: Option<Instant> = None;
    let mut pool_credit = None;
    let mut archive = config
        .restart_archive
        .enabled
        .then(|| RestartArchive::new(problem.dimension(), config.restart_archive));
    for (cycle, &end) in cycle_ends(config.time_limit, config.restart_fraction)
        .iter()
        .enumerate()
    {
        if ledger.exhausted(config.max_evaluations) {
            break;
        }
        let window = remaining_window(origin, end, config.time_limit);
        let cycle_config = cycle_config(config, cycle, window);
        let mut pool = Pool::with_policy(cycle_config.pool_size, cycle_config.pool_replacement);
        let seeds = draw_archive_seeds(archive.as_mut(), config.seed, cycle);
        let initialization = Seeding::start_with_archive_seeds(
            problem,
            &cycle_config,
            specs.len(),
            &pool,
            &cancel,
            &seeds,
        )?;
        enable_credit(&mut pool, &cycle_config, specs);
        let started = *origin.get_or_insert_with(Instant::now);
        let budgets = remaining_budgets(config.max_evaluations, &ledger, specs.len());
        let run = CycleRun {
            problem,
            specs,
            config: &cycle_config,
            pool: &pool,
            cancel: &cancel,
            failure: &failure,
            workers,
            origin: started,
            cycle_end: started + Duration::from_secs_f64(end),
            budgets,
        };
        let reports = run_cycle(&run)?;
        let cycle_incumbent = incumbent(&reports, &pool);
        absorb_cycle_archive(archive.as_mut(), &pool, &reports, cycle);
        pool_credit = pool.credit_report();
        ledger.absorb(
            reports,
            cycle_incumbent,
            initialization,
            config.history_limit,
        );
    }
    Ok(ledger.into_result(
        overall_started.elapsed().as_secs_f64(),
        workers,
        pool_credit,
        archive.as_ref().map(RestartArchive::stats),
    ))
}

/// Rejects an empty portfolio and any setting that the problem or the algorithms do not admit.
fn validate_run(problem: &dyn Problem, specs: &[Spec], config: &Config) -> Result<(), EngineError> {
    if specs.is_empty() {
        return Err(EngineError::Invalid(
            "at least one algorithm is required".to_owned(),
        ));
    }
    config.validate_for(problem.dimension())?;
    config.validate_portfolio(specs)
}

/// Seconds from now to the cycle end at `end` seconds after `origin`; the whole `time_limit`
/// before the first cycle has started.
fn remaining_window(origin: Option<Instant>, end: f64, time_limit: f64) -> f64 {
    origin.map_or(time_limit, |origin| {
        (origin + Duration::from_secs_f64(end))
            .saturating_duration_since(Instant::now())
            .as_secs_f64()
    })
}

/// Starts the improvement credit ledger of the pool when the configuration records it.
fn enable_credit(pool: &mut Pool, config: &Config, specs: &[Spec]) {
    if config.pool_credit {
        let labels: Vec<&'static str> = specs.iter().map(|spec| spec.algorithm.name()).collect();
        pool.enable_credit(&labels);
    }
}

/// Evaluations that each search may still use after the cycles in `ledger`.
fn remaining_budgets(
    limit: Option<u64>,
    ledger: &RestartLedger,
    searches: usize,
) -> Vec<Option<u64>> {
    (0..searches)
        .map(|index| limit.map(|limit| limit.saturating_sub(ledger.evaluations(index))))
        .collect()
}

/// Draws archival restart seeds on a dedicated RNG stream for cycles after the first.
fn draw_archive_seeds(
    archive: Option<&mut RestartArchive>,
    base_seed: u64,
    cycle: usize,
) -> Vec<Vec<f64>> {
    match archive {
        Some(arch) if cycle > 0 => {
            let mut rng = Rng::new(derive_seed(base_seed, ARCHIVE_STREAM + cycle as u64));
            arch.select_restart_seeds(&mut rng)
        }
        _ => Vec::new(),
    }
}

/// Admits evaluated pool entries and per-search incumbents into the archive after workers join.
fn absorb_cycle_archive(
    archive: Option<&mut RestartArchive>,
    pool: &Pool,
    reports: &[SearchReport],
    cycle: usize,
) {
    let Some(archive) = archive else {
        return;
    };
    for entry in pool.top(pool.capacity()) {
        let meta = RecordMeta {
            source: entry.source,
            cycle,
            evaluation: 0,
            feasible: true,
        };
        archive.admit(&entry.keys, entry.cost, meta);
    }
    for report in reports {
        if !report.best_keys.is_empty() && report.best_cost.is_finite() {
            let meta = RecordMeta {
                source: report.index,
                cycle,
                evaluation: report.evaluations,
                feasible: true,
            };
            archive.admit(&report.best_keys, report.best_cost, meta);
        }
    }
}

/// Inputs shared by the worker threads of one restart cycle.
struct CycleRun<'a> {
    /// Decoder and objective of the run.
    problem: &'a dyn Problem,
    /// Algorithm specifications, indexed by submission position.
    specs: &'a [Spec],
    /// Configuration of this cycle, with its seed.
    config: &'a Config,
    /// Elite pool created for this cycle.
    pool: &'a Pool,
    /// Cancel flag shared by all cycles.
    cancel: &'a AtomicBool,
    /// First failing algorithm, shared by all cycles.
    failure: &'a std::sync::Mutex<Option<&'static str>>,
    /// Worker threads of the cycle.
    workers: usize,
    /// Run origin used to stamp history samples.
    origin: Instant,
    /// Absolute instant at which every search of this cycle must stop.
    cycle_end: Instant,
    /// Completed evaluations each search may still perform; `None` when unlimited.
    budgets: Vec<Option<u64>>,
}

/// Runs every search of one restart cycle on the worker threads and collects their reports.
///
/// # Arguments
///
/// * `run` - Inputs of the cycle, including the remaining per-search evaluation budgets.
///
/// # Returns
///
/// The per-search reports of the cycle in submission order.
///
/// # Errors
///
/// Returns `EngineError::Panic` when a worker panicked and `EngineError::InvalidCost` when a
/// search produced a non-finite cost; both cancel the remaining searches of the cycle.
fn run_cycle(run: &CycleRun<'_>) -> Result<Vec<SearchReport>, EngineError> {
    let outcome = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..run.workers)
            .map(|worker| {
                let assigned: Vec<usize> = (worker..run.specs.len()).step_by(run.workers).collect();
                scope.spawn(move || {
                    let mut reports = Vec::with_capacity(assigned.len());
                    run.problem.with_thread_context(&mut || {
                        for (position, &index) in assigned.iter().enumerate() {
                            let remaining_searches = (assigned.len() - position) as u32;
                            let now = Instant::now();
                            let share =
                                run.cycle_end.saturating_duration_since(now) / remaining_searches;
                            reports.push(run_search(run, index, now, share));
                        }
                    });
                    reports
                })
            })
            .collect();
        let mut collected = Vec::new();
        let mut panicked = false;
        for handle in handles {
            match handle.join() {
                Ok(reports) => collected.extend(reports),
                Err(_) => {
                    panicked = true;
                    run.cancel.store(true, Ordering::Relaxed);
                }
            }
        }
        (collected, panicked)
    });

    let (mut reports, panicked) = outcome;
    if panicked {
        return Err(EngineError::Panic);
    }
    if let Some(algorithm) = *run.failure.lock().expect("failure lock poisoned") {
        return Err(EngineError::InvalidCost { algorithm });
    }
    reports.sort_by_key(|report| report.index);
    Ok(reports)
}

/// Runs one search of a restart cycle within its time share and returns its report.
///
/// # Arguments
///
/// * `run` - Inputs of the cycle, including the remaining evaluation budget of each search.
/// * `index` - Position of the search in the submitted specs.
/// * `now` - Instant at which the search starts.
/// * `share` - Seconds this search may use before the cycle end.
///
/// # Returns
///
/// The report of the search; a search whose budget is already spent is not run and reports
/// `Stop::MaxEvaluations`. An invalid cost records the algorithm and cancels the cycle.
fn run_search(run: &CycleRun<'_>, index: usize, now: Instant, share: Duration) -> SearchReport {
    let seed = derive_seed(run.config.seed, index as u64);
    let mut rng = Rng::new(seed);
    let mut search = Search::from_config(run.problem, run.cancel, now, now + share, run.config)
        .with_origin(run.origin);
    if let Some(budget) = run.budgets[index] {
        search = search.with_max_evaluations(budget.max(1));
    }
    let spec = &run.specs[index];
    let stop = if run.budgets[index] == Some(0) {
        Stop::MaxEvaluations
    } else {
        let mut context = build_context(&mut search, run.pool, &mut rng, index, run.config);
        spec.run(&mut context).err().unwrap_or(Stop::TimeLimit)
    };
    if stop == Stop::InvalidCost {
        run.failure
            .lock()
            .expect("failure lock poisoned")
            .get_or_insert(spec.algorithm.name());
        run.cancel.store(true, Ordering::Relaxed);
    }
    SearchReport::from_search(&mut search, index, seed, spec.algorithm.name(), stop)
}

/// Picks the lowest-cost incumbent among the search reports and the shared pool.
///
/// # Arguments
///
/// * `reports` - Per-search reports of the finished run.
/// * `pool` - Shared elite pool after the run.
///
/// # Returns
///
/// `(best_cost, best_keys)`; the cost is infinite when no finite cost was observed.
fn incumbent(reports: &[SearchReport], pool: &Pool) -> (f64, Vec<f64>) {
    let mut best_cost = f64::INFINITY;
    let mut best_keys = Vec::new();
    for report in reports {
        if report.best_cost < best_cost {
            best_cost = report.best_cost;
            best_keys.clone_from(&report.best_keys);
        }
    }
    match pool.best() {
        Some(entry) if entry.cost < best_cost => (entry.cost, entry.keys),
        _ => (best_cost, best_keys),
    }
}

#[cfg(test)]
mod tests;
