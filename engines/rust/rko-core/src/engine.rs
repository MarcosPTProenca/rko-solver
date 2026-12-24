//! Cooperative portfolio scheduler.
//!
//! Objective:
//! - Run several metaheuristics concurrently against one problem and one elite pool,
//!   and report each search's outcome and the global incumbent.
//!
//! Technical approach:
//! - `std::thread::scope` workers; searches are assigned round-robin. A worker with
//!   several searches gives each an equal share of its remaining time.
//! - Each search owns a `Search`, an `Rng` derived from `(seed, index)` and a
//!   `Context`; only the lock-light `Pool` and a cancel flag are shared.
//! - A failing search cancels its peers; panics are converted into errors.
//!
//! Flow (pseudocode):
//! 1. Derive per-search seeds and distribute searches over workers.
//! 2. Each worker runs its searches until `Stop`, recording counters and history.
//! 3. Join, pick the best incumbent across searches and the pool.
//!
//! Important criteria:
//! - Every search ends no later than the common deadline (plus one evaluation).
//! - Results are deterministic only for a fixed seed on a single worker; concurrent
//!   pool exchange makes multi-worker trajectories timing dependent.
//!
//! Inputs/Outputs:
//! - Input: a `Problem`, algorithm `Spec`s and a `Config`.
//! - Output: `PortfolioResult` with best keys/cost and per-search reports.

pub use crate::config::Config;
use crate::mh::{Context, Spec};
use crate::pool::Pool;
use crate::problem::Problem;
use crate::rng::{Rng, derive_seed};
use crate::search::{Search, Stop};
use crate::seeding::Seeding;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub use crate::report::{Initialization, PortfolioResult, SearchReport};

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
        candidate_intensification: config.candidate_intensification,
        nm_exchange: crate::nm_exchange::NmExchangeGate::new(source, config.nm_exchange),
        sa_cycle: config.sa_cycle,
    }
}

/// Runs the portfolio to completion, offering `config.initial_keys` to the pool first.
///
/// # Errors
///
/// `Invalid` for a malformed configuration or key row; `InvalidCost` for a non-finite cost.
pub fn run_portfolio(
    problem: &dyn Problem,
    specs: &[Spec],
    config: &Config,
) -> Result<PortfolioResult, EngineError> {
    if specs.is_empty() {
        return Err(EngineError::Invalid(
            "at least one algorithm is required".to_owned(),
        ));
    }
    config.validate_for(problem.dimension())?;
    config.validate_portfolio(specs)?;
    let workers = config.threads.unwrap_or(specs.len()).clamp(1, specs.len());
    let overall_started = Instant::now();
    let mut pool = Pool::with_policy(config.pool_size, config.pool_replacement);
    let cancel = AtomicBool::new(false);
    let failure: std::sync::Mutex<Option<&'static str>> = std::sync::Mutex::new(None);
    let initialization = Seeding::start(problem, config, specs.len(), &pool, &cancel)?;
    if config.pool_credit {
        let labels: Vec<&'static str> = specs.iter().map(|spec| spec.algorithm.name()).collect();
        pool.enable_credit(&labels);
    }

    let started = Instant::now();
    let deadline = started + Duration::from_secs_f64(config.time_limit);
    let outcome = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                let assigned: Vec<usize> = (worker..specs.len()).step_by(workers).collect();
                let (pool, cancel, failure) = (&pool, &cancel, &failure);
                scope.spawn(move || {
                    let mut reports = Vec::with_capacity(assigned.len());
                    problem.with_thread_context(&mut || {
                        for (position, &index) in assigned.iter().enumerate() {
                            let remaining_searches = (assigned.len() - position) as u32;
                            let now = Instant::now();
                            let share =
                                deadline.saturating_duration_since(now) / remaining_searches;
                            let seed = derive_seed(config.seed, index as u64);
                            let mut rng = Rng::new(seed);
                            let mut search =
                                Search::from_config(problem, cancel, now, now + share, config)
                                    .with_origin(started);
                            let spec = &specs[index];
                            let mut context =
                                build_context(&mut search, pool, &mut rng, index, config);
                            let stop = spec.run(&mut context).err().unwrap_or(Stop::TimeLimit);
                            if stop == Stop::InvalidCost {
                                failure
                                    .lock()
                                    .expect("failure lock poisoned")
                                    .get_or_insert(spec.algorithm.name());
                                cancel.store(true, Ordering::Relaxed);
                            }
                            reports.push(SearchReport::from_search(
                                &mut search,
                                index,
                                seed,
                                spec.algorithm.name(),
                                stop,
                            ));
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
                    cancel.store(true, Ordering::Relaxed);
                }
            }
        }
        (collected, panicked)
    });

    let (mut reports, panicked) = outcome;
    if panicked {
        return Err(EngineError::Panic);
    }
    if let Some(algorithm) = *failure.lock().expect("failure lock poisoned") {
        return Err(EngineError::InvalidCost { algorithm });
    }
    reports.sort_by_key(|report| report.index);
    let (best_cost, best_keys) = incumbent(&reports, &pool);
    Ok(PortfolioResult {
        best_keys,
        best_cost,
        reports,
        elapsed: overall_started.elapsed().as_secs_f64(),
        workers,
        initialization,
        pool_credit: pool.credit_report(),
    })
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
