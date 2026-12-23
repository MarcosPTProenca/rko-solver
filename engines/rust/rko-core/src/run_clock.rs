//! Run-relative clock of a search.
//!
//! Objective:
//! - Let a search report seconds since the portfolio run started, so that publications from
//!   searches executed one after another share one timeline.
//!
//! Technical approach:
//! - The origin defaults to the search start and is replaced by `with_origin`; `run_elapsed`
//!   reads the monotonic clock only when called, so searches that do not record credit never
//!   read it.
//!
//! Flow (pseudocode):
//! 1. The engine sets the run start with `with_origin` when it builds a search.
//! 2. A publication asks `run_elapsed` for the seconds since that origin.
//!
//! Important criteria:
//! - The value is non-decreasing across calls on one thread.
//! - Without `with_origin` the result equals `elapsed`.
//!
//! Inputs/Outputs:
//! - Input: an origin instant supplied to `with_origin`.
//! - Output: seconds since the origin as `f64`.

use crate::search::Search;
use std::time::Instant;

impl Search<'_> {
    /// Sets the instant that `run_elapsed` measures from, normally the start of the portfolio.
    ///
    /// # Arguments
    ///
    /// * `origin` - Monotonic instant of the run start.
    ///
    /// # Returns
    ///
    /// The search with its origin replaced.
    #[must_use]
    pub fn with_origin(mut self, origin: Instant) -> Self {
        self.origin = origin;
        self
    }

    /// Seconds elapsed since the run origin set by `with_origin`.
    ///
    /// Reads the clock only when called; the origin defaults to the search start.
    ///
    /// # Returns
    ///
    /// Non-negative seconds since the origin, saturating at zero.
    #[inline]
    #[must_use]
    pub fn run_elapsed(&self) -> f64 {
        Instant::now()
            .saturating_duration_since(self.origin)
            .as_secs_f64()
    }
}
