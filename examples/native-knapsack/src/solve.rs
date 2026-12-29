//! Portfolio run and verified witness reconstruction.
//!
//! Objective:
//! - Solve a problem with the existing engine and return only an independently verified result.
//!
//! Technical approach:
//! - A fixed offline portfolio of BRKGA and ILS runs through `engine::run_portfolio`.
//!
//! Flow (pseudocode):
//! 1. Build the two `Spec`s and the `Config` from the settings.
//! 2. Run the portfolio.
//! 3. If the best cost is feasible, decode the best keys and verify the witness.
//!
//! Important criteria:
//! - `max_evaluations` limits each search separately; there is no prefill.
//! - An infeasible or missing best cost yields no witness, never an invented one.
//! - Fixed seed, one worker and an evaluation limit reached first give a repeatable run.
//!
//! Inputs/Outputs:
//! - Input: a `PackageProblem` and `Settings`.
//! - Output: `Solution` with the engine result and an optional `Claim`.

use crate::objective;
use crate::problem::PackageProblem;
use crate::verify::Claim;
use crate::verify::VerifyError;
use crate::verify::verify;
use rko_core::engine::Config;
use rko_core::engine::EngineError;
use rko_core::engine::PortfolioResult;
use rko_core::engine::run_portfolio;
use rko_core::mh::Algorithm;
use rko_core::mh::Spec;
use std::fmt;
use std::time::Instant;

/// BRKGA offline parameters: population, elite fraction, mutant fraction, elite bias.
pub const BRKGA_PARAMETERS: [f64; 4] = [50.0, 0.15, 0.10, 0.70];
/// ILS offline parameters: minimum and maximum shaking intensity.
pub const ILS_PARAMETERS: [f64; 2] = [0.10, 0.20];
/// Seconds allowed when no time limit is given.
pub const DEFAULT_TIME_LIMIT: f64 = 10.0;

/// Parameter control mode for portfolio searches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Adaptation {
    /// Fixed offline parameters.
    Fixed,
    /// Online Q-learning control over the algorithm's parameter grid.
    Adaptive,
}

impl Adaptation {
    /// Parses `"fixed"` or `"adaptive"` case-insensitively.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for any other value.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.to_ascii_lowercase().as_str() {
            "fixed" => Ok(Self::Fixed),
            "adaptive" => Ok(Self::Adaptive),
            _ => Err(format!(
                "unknown adaptation mode '{value}'; expected 'fixed' or 'adaptive'"
            )),
        }
    }

    /// Canonical lowercase label for JSON reporting.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Adaptive => "adaptive",
        }
    }
}

/// Run settings chosen by the caller.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Base seed of the per-search random streams.
    pub seed: u64,
    /// Search seconds shared by the portfolio.
    pub time_limit: f64,
    /// Completed evaluations after which each search stops.
    pub max_evaluations: Option<u64>,
    /// Worker threads; `None` runs one per search.
    pub threads: Option<usize>,
    /// Opt-in portfolio algorithms; `None` uses the default `[BRKGA, ILS]`.
    pub algorithms: Option<Vec<Algorithm>>,
    /// Parameter control mode (`Fixed` by default).
    pub adaptation: Adaptation,
    /// Optional elite pool capacity override (`None` uses `Config::default().pool_size`).
    pub pool_size: Option<usize>,
}

impl Default for Settings {
    /// Seed zero, `DEFAULT_TIME_LIMIT`, no evaluation limit, one thread per search.
    fn default() -> Self {
        Self {
            seed: 0,
            time_limit: DEFAULT_TIME_LIMIT,
            max_evaluations: None,
            threads: None,
            algorithms: None,
            adaptation: Adaptation::Fixed,
            pool_size: None,
        }
    }
}

/// Outcome of one solve.
#[derive(Debug)]
pub struct Solution {
    /// Engine telemetry and best keys.
    pub result: PortfolioResult,
    /// Effective specs submitted to the engine.
    pub specs: Vec<Spec>,
    /// Verified witness, when a feasible one was found.
    pub witness: Option<Claim>,
    /// Seconds spent in `engine::run_portfolio`.
    pub solve_seconds: f64,
    /// Seconds spent reconstructing and verifying the witness.
    pub verify_seconds: f64,
}

/// Reason a solve produced no trustworthy result.
#[derive(Debug)]
pub enum SolveError {
    /// The engine rejected the settings or a worker failed.
    Engine(EngineError),
    /// The witness failed independent verification.
    Verification(VerifyError),
    /// Decoding the best keys again gave a different cost.
    Nondeterministic,
}

impl fmt::Display for SolveError {
    /// Writes a one-line diagnostic.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(error) => write!(formatter, "{error}"),
            Self::Verification(error) => write!(formatter, "{error}"),
            Self::Nondeterministic => {
                write!(formatter, "decoder is not deterministic for the best keys")
            }
        }
    }
}

impl std::error::Error for SolveError {}

/// The fixed portfolio, in submission order.
#[must_use]
pub fn portfolio() -> [Spec; 2] {
    [
        (Algorithm::Brkga, BRKGA_PARAMETERS.to_vec()),
        (Algorithm::Ils, ILS_PARAMETERS.to_vec()),
    ]
    .map(|(algorithm, offline)| Spec {
        algorithm,
        offline,
        states: Vec::new(),
        adaptive: false,
        action_space: Default::default(),
    })
}

/// Builds the validated portfolio specs for `settings` using `rko_core::presets::spec`.
///
/// Preserves the exact default `[BRKGA, ILS]` offline portfolio when no override is requested.
///
/// # Errors
///
/// Returns an engine error when an algorithm rejects the requested adaptation mode or parameters.
pub fn portfolio_for(settings: &Settings) -> Result<Vec<Spec>, EngineError> {
    if settings.algorithms.is_none() && settings.adaptation == Adaptation::Fixed {
        return Ok(portfolio().to_vec());
    }
    let selected = settings
        .algorithms
        .as_deref()
        .unwrap_or(&[Algorithm::Brkga, Algorithm::Ils]);
    let adaptive = settings.adaptation == Adaptation::Adaptive;
    let mut specs = Vec::with_capacity(selected.len());
    for &algorithm in selected {
        let spec = rko_core::presets::spec(algorithm, adaptive);
        spec.validate().map_err(EngineError::Invalid)?;
        specs.push(spec);
    }
    Ok(specs)
}

/// Runs the portfolio and verifies the best solution.
///
/// # Errors
///
/// Returns `SolveError` for rejected settings, engine failures or an unverifiable witness.
pub fn solve(problem: &PackageProblem, settings: &Settings) -> Result<Solution, SolveError> {
    let specs = portfolio_for(settings).map_err(SolveError::Engine)?;
    let mut config = Config {
        seed: settings.seed,
        time_limit: settings.time_limit,
        max_evaluations: settings.max_evaluations,
        threads: settings.threads,
        ..Config::default()
    };
    if let Some(pool_size) = settings.pool_size {
        config.pool_size = pool_size;
    }
    let started = Instant::now();
    let result = run_portfolio(problem, &specs, &config).map_err(SolveError::Engine)?;
    let solve_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let witness = witness(problem, &result.best_keys, result.best_cost)?;
    Ok(Solution {
        result,
        specs,
        witness,
        solve_seconds,
        verify_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Reconstructs and verifies the witness of the best keys.
///
/// Returns `None` when `best_cost` is not the cost of a feasible solution.
///
/// # Errors
///
/// Returns `SolveError` when decoding is not repeatable or verification fails.
pub fn witness(
    problem: &PackageProblem,
    keys: &[f64],
    best_cost: f64,
) -> Result<Option<Claim>, SolveError> {
    if !objective::is_feasible(best_cost) {
        return Ok(None);
    }
    let (claim, cost) = problem.claim(keys);
    if cost != best_cost {
        return Err(SolveError::Nondeterministic);
    }
    verify(problem.instance(), &claim).map_err(SolveError::Verification)?;
    Ok(Some(claim))
}
