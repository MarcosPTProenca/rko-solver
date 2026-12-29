//! Per-method local-search intensification policies and effort caps.
//!
//! Objective:
//! - Define the opt-in intensification strategies (`NelderMead`, `Rvnd`, `Both`) and the
//!   evaluation-fraction cap (`ls_fraction`) shared across GA, BRKGA, PSO and SA.
//!
//! Technical approach:
//! - `CandidateIntensification` groups per-method policies and the optional `ls_fraction` into
//!   one value object so callers and configuration validation stay cohesive.
//! - Default values preserve legacy Nelder-Mead intensification with no extra evaluation cap.
//!
//! Flow (pseudocode):
//! 1. Parse an intensification policy from its lowercase string name.
//! 2. Validate `ls_fraction` against `(0, 1]` and `max_evaluations`, and validate non-default
//!    method policies against the active portfolio.
//! 3. Compute the per-worker local-search evaluation cap from `max_evaluations * ls_fraction`.
//!
//! Important criteria:
//! - Invalid fractions (`<= 0`, `> 1`, non-finite) and `ls_fraction` without `max_evaluations`
//!   are rejected before search starts.
//!
//! Inputs/Outputs:
//! - Input: policy names, active method presence flags and optional evaluation limits.
//! - Output: validated `CandidateIntensification` values and optional local-search caps.

/// Per-generation or per-level refinement policy applied to one candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Intensification {
    /// Legacy refinement: Nelder-Mead on the method's chosen candidate.
    #[default]
    NelderMead,
    /// Single RVND pass on the method's chosen candidate.
    Rvnd,
    /// Sequential Nelder-Mead followed by RVND, keeping the best result.
    Both,
}

impl std::str::FromStr for Intensification {
    type Err = String;

    /// Parses `nelder_mead`, `rvnd` or `both`.
    ///
    /// # Arguments
    ///
    /// * `value` - Exact policy name.
    ///
    /// # Returns
    ///
    /// The matching `Intensification` variant.
    ///
    /// # Errors
    ///
    /// Returns a message naming the accepted values when `value` is unknown.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "nelder_mead" => Ok(Self::NelderMead),
            "rvnd" => Ok(Self::Rvnd),
            "both" => Ok(Self::Both),
            other => Err(format!(
                "unknown intensification '{other}'; expected 'nelder_mead', 'rvnd' or 'both'"
            )),
        }
    }
}

/// Opt-in per-method intensification policies and local-search budget share.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CandidateIntensification {
    /// Refinement policy of the genetic algorithm.
    pub ga: Intensification,
    /// Refinement policy of BRKGA.
    pub brkga: Intensification,
    /// Refinement policy of particle swarm optimization.
    pub pso: Intensification,
    /// Refinement policy of simulated annealing.
    pub sa: Intensification,
    /// Optional share of `max_evaluations` allocated to local-search calls, in `(0, 1]`.
    pub ls_fraction: Option<f64>,
}

impl CandidateIntensification {
    /// Validates `ls_fraction` against its `(0, 1]` domain and `max_evaluations`.
    ///
    /// # Arguments
    ///
    /// * `max_evaluations` - Configured per-worker evaluation limit, if any.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic message when `ls_fraction` is outside `(0, 1]`, non-finite, or
    /// configured without `max_evaluations`.
    pub(crate) fn validate_fraction(&self, max_evaluations: Option<u64>) -> Result<(), String> {
        let Some(fraction) = self.ls_fraction else {
            return Ok(());
        };
        if !fraction.is_finite() || fraction <= 0.0 || fraction > 1.0 {
            return Err("ls_fraction must be finite and in (0, 1]".to_owned());
        }
        if max_evaluations.is_none() {
            return Err("ls_fraction requires max_evaluations".to_owned());
        }
        Ok(())
    }

    /// Computes the per-worker local-search evaluation cap when `ls_fraction` is configured.
    ///
    /// # Arguments
    ///
    /// * `max_evaluations` - Configured per-worker evaluation limit, if any.
    ///
    /// # Returns
    ///
    /// `Some(cap)` (at least one evaluation) when both values are set, otherwise `None`.
    #[must_use]
    pub(crate) fn budget_for(&self, max_evaluations: Option<u64>) -> Option<u64> {
        let limit = max_evaluations?;
        let fraction = self.ls_fraction?;
        Some(((limit as f64) * fraction).floor().max(1.0) as u64)
    }

    /// Checks that every non-default method policy matches a search in the portfolio.
    ///
    /// # Arguments
    ///
    /// * `ga` - Whether the portfolio includes a GA search.
    /// * `brkga` - Whether the portfolio includes a BRKGA search.
    /// * `pso` - Whether the portfolio includes a PSO search.
    /// * `sa` - Whether the portfolio includes an SA search.
    ///
    /// # Returns
    ///
    /// The first violated portfolio rule message, or `None` when valid.
    pub(crate) fn presence_rule(
        &self,
        ga: bool,
        brkga: bool,
        pso: bool,
        sa: bool,
    ) -> Option<&'static str> {
        let rules = [
            (
                self.ga != Intensification::NelderMead && !ga,
                "GA intensification requires a GA search",
            ),
            (
                self.brkga != Intensification::NelderMead && !brkga,
                "BRKGA intensification requires a BRKGA search",
            ),
            (
                self.pso != Intensification::NelderMead && !pso,
                "PSO intensification requires a PSO search",
            ),
            (
                self.sa != Intensification::NelderMead && !sa,
                "SA intensification requires an SA search",
            ),
        ];
        rules
            .into_iter()
            .find_map(|(violated, message)| violated.then_some(message))
    }
}

/// Tracks a worker's optional cumulative local-search evaluation allowance.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LocalSearchBudget {
    cap: Option<u64>,
    spent: u64,
}

impl LocalSearchBudget {
    /// Creates a tracker with the optional cumulative evaluation cap.
    #[must_use]
    pub(crate) const fn new(cap: Option<u64>) -> Self {
        Self { cap, spent: 0 }
    }

    /// Configured cumulative evaluation cap, or `None` when unbounded.
    #[inline]
    #[must_use]
    pub(crate) const fn cap(&self) -> Option<u64> {
        self.cap
    }

    /// Evaluations spent inside bounded local-search calls so far.
    #[inline]
    #[must_use]
    pub(crate) const fn spent(&self) -> u64 {
        self.spent
    }

    /// Remaining local-search evaluations, or `None` when unbounded.
    #[inline]
    #[must_use]
    pub(crate) fn remaining(&self) -> Option<u64> {
        self.cap.map(|limit| limit.saturating_sub(self.spent))
    }

    /// Records `evaluations` spent in one bounded local-search call.
    #[inline]
    pub(crate) fn record(&mut self, evaluations: u64) {
        self.spent = self.spent.saturating_add(evaluations);
    }

    /// Resolves the outcome of a bounded local-search call against the global evaluation limit.
    #[inline]
    pub(crate) fn finish(
        result: Result<f64, crate::search::Stop>,
        fallback: f64,
        under_global_cap: bool,
    ) -> Result<f64, crate::search::Stop> {
        match result {
            Ok(cost) => Ok(cost),
            Err(crate::search::Stop::MaxEvaluations) if under_global_cap => Ok(fallback),
            Err(stop) => Err(stop),
        }
    }
}

impl crate::search::Search<'_> {
    /// Caps cumulative local-search evaluations (`None` = unbounded).
    #[must_use]
    pub fn with_local_search_budget(mut self, budget: Option<u64>) -> Self {
        self.local_search = LocalSearchBudget::new(budget);
        self
    }

    /// Cumulative local-search evaluation cap, or `None` when unbounded.
    #[inline]
    #[must_use]
    pub fn local_search_budget(&self) -> Option<u64> {
        self.local_search.cap()
    }

    /// Evaluations spent inside bounded local-search calls so far.
    #[inline]
    #[must_use]
    pub fn local_search_evaluations(&self) -> u64 {
        self.local_search.spent()
    }

    /// Runs `body` within the remaining local-search cap, restoring the global limit.
    pub(crate) fn run_bounded_local_search<F>(
        &mut self,
        fallback: f64,
        body: F,
    ) -> Result<f64, crate::search::Stop>
    where
        F: FnOnce(&mut Self) -> Result<f64, crate::search::Stop>,
    {
        let Some(remaining) = self.local_search.remaining() else {
            return body(self);
        };
        if remaining == 0 {
            return Ok(fallback);
        }
        let before = self.evaluations;
        let saved_max = self.max_evaluations;
        self.max_evaluations = saved_max.min(before.saturating_add(remaining));
        let result = body(self);
        self.max_evaluations = saved_max;
        self.local_search
            .record(self.evaluations.saturating_sub(before));
        let under_cap =
            self.evaluations < saved_max && !self.cancel.load(std::sync::atomic::Ordering::Relaxed);
        LocalSearchBudget::finish(result, fallback, under_cap)
    }
}
