//! Read-only chromosome samples of one instance.
//!
//! Objective:
//! - Provide uniform keys and keys that the unchanged `f64` search really evaluated.
//!
//! Technical approach:
//! - `Recorder` wraps a problem and copies every `stride`-th evaluated vector.
//! - It exposes no incremental evaluator, so every candidate passes through `evaluate`.
//!
//! Flow (pseudocode):
//! 1. Draw uniform rows from the core generator.
//! 2. Run the BRKGA preset per seed against the recorder and keep its rows.
//!
//! Important criteria:
//! - One thread and a fixed evaluation budget make a sample reproducible.
//!
//! Inputs/Outputs:
//! - Input: a problem, seeds, budget and stride.
//! - Output: flat row-major key buffers.

use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::Algorithm;
use rko_core::presets::{self, ParameterProfile};
use rko_core::problem::Problem;
use rko_core::rng::Rng;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Problem wrapper that keeps a copy of every `stride`-th evaluated vector.
pub struct Recorder<'a> {
    inner: &'a dyn Problem,
    stride: u64,
    seen: AtomicU64,
    rows: Mutex<Vec<f64>>,
}

impl<'a> Recorder<'a> {
    /// Wraps `inner`, sampling one evaluation in `stride`.
    #[must_use]
    pub fn new(inner: &'a dyn Problem, stride: u64) -> Self {
        Self {
            inner,
            stride: stride.max(1),
            seen: AtomicU64::new(0),
            rows: Mutex::new(Vec::new()),
        }
    }

    /// Evaluations observed so far.
    #[must_use]
    pub fn evaluations(&self) -> u64 {
        self.seen.load(Ordering::Relaxed)
    }

    /// Returns the recorded rows.
    #[must_use]
    pub fn into_rows(self) -> Vec<f64> {
        self.rows
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Problem for Recorder<'_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        if self
            .seen
            .fetch_add(1, Ordering::Relaxed)
            .is_multiple_of(self.stride)
        {
            self.rows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend_from_slice(keys);
        }
        self.inner.evaluate(keys)
    }
}

/// Draws `count` uniform chromosomes of `dimension` keys.
#[must_use]
pub fn uniform(dimension: usize, count: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..dimension * count).map(|_| rng.f64()).collect()
}

/// Records chromosomes of one BRKGA preset run.
///
/// # Errors
///
/// Returns the engine or preset error as text.
pub fn trajectory(
    problem: &dyn Problem,
    seed: u64,
    evaluations: u64,
    stride: u64,
) -> Result<Vec<f64>, String> {
    let recorder = Recorder::new(problem, stride);
    let spec = presets::spec_for_profile(Algorithm::Brkga, false, ParameterProfile::Default)?;
    let config = Config {
        time_limit: 3600.0,
        seed,
        threads: Some(1),
        max_evaluations: Some(evaluations),
        ..Config::default()
    };
    run_portfolio(&recorder, &[spec], &config).map_err(|error| error.to_string())?;
    Ok(recorder.into_rows())
}
