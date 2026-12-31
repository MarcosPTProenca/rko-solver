//! Configuration, record, and statistics types for the bounded restart archive (#271).
//!
//! Objective:
//! - Define the opt-in configuration, retention/retrieval enums, immutable archive record,
//!   and observable accounting counters used by `RestartArchive`.
//!
//! Technical approach:
//! - Plain value types with `FromStr` parsing and `validate` bounds checking; disabled by
//!   default (`enabled = false`) so callers opting out allocate no archive.
//!
//! Flow (pseudocode):
//! 1. Caller populates `RestartArchiveOptions` on `Config`.
//! 2. `validate_restart` checks ranges and multi-cycle compatibility before running searches.
//! 3. `RestartArchive` populates `ArchiveStats` for `PortfolioResult`.
//!
//! Important criteria:
//! - All weights and probabilities are finite and within `[0, 1]`.
//! - Enabling the archive requires `restart_fraction < 1.0`.
//!
//! Inputs/Outputs:
//! - Input: string policy names and numeric configuration bounds.
//! - Output: validated `RestartArchiveOptions`, `ArchiveRecord`, `RecordMeta`, and `ArchiveStats`.

use crate::engine::EngineError;
use crate::mh::ipr::KeyMetric;
use std::str::FromStr;

/// Default maximum number of retained archive entries.
pub const DEFAULT_ARCHIVE_CAPACITY: usize = 64;

/// Default per-run byte ceiling for archive storage and bounded snapshot overhead (8 MiB).
pub const DEFAULT_ARCHIVE_MAX_BYTES: usize = 8 * 1024 * 1024;

/// Default quality weight `w` in `w * quality_rank + (1 - w) * sparsity_rank`.
pub const DEFAULT_QUALITY_WEIGHT: f64 = 0.5;

/// Default seeded probability of falling back to baseline random restart initialization.
pub const DEFAULT_EXPLORATION_PROB: f64 = 0.2;

/// Default nearest-neighbor novelty threshold for diversity-segment admission.
pub const DEFAULT_NOVELTY_THRESHOLD: f64 = 0.05;

/// Default number of recently reused archive entry IDs tracked to avoid immediate repetition.
pub const DEFAULT_RECENT_WINDOW: usize = 8;

/// Default maximum number of top-quantile archive candidates scored at each restart checkpoint.
pub const DEFAULT_MAX_CANDIDATES: usize = 32;

/// Retention policy when the bounded restart archive reaches its effective capacity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArchiveRetention {
    /// Keep only the lowest-cost entries up to capacity.
    TopK,
    /// Protect the best half by cost and manage the remaining half by novelty and quality.
    #[default]
    QualityDiversity,
}

impl FromStr for ArchiveRetention {
    type Err = String;

    /// Parses `top_k` or `quality_diversity`.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "top_k" => Ok(Self::TopK),
            "quality_diversity" => Ok(Self::QualityDiversity),
            other => Err(format!(
                "unknown archive retention '{other}'; expected top_k or quality_diversity"
            )),
        }
    }
}

/// Retrieval policy used to select restart seeds from the bounded archive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArchiveRetrieval {
    /// Rank top-half candidates by `w * quality_rank + (1 - w) * sparsity_rank`.
    #[default]
    QualitySparsity,
    /// Pick the lowest-cost eligible archive entry.
    TopQuality,
    /// Sample uniformly among eligible top-half archive entries.
    Uniform,
}

impl FromStr for ArchiveRetrieval {
    type Err = String;

    /// Parses `quality_sparsity`, `top_quality`, or `uniform`.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "quality_sparsity" => Ok(Self::QualitySparsity),
            "top_quality" => Ok(Self::TopQuality),
            "uniform" => Ok(Self::Uniform),
            other => Err(format!(
                "unknown archive retrieval '{other}'; expected quality_sparsity, top_quality, or uniform"
            )),
        }
    }
}

/// Opt-in configuration for the bounded diversity-guided restart archive (#271).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestartArchiveOptions {
    /// Whether the per-run restart archive is active (`false` allocates nothing).
    pub enabled: bool,
    /// Retention strategy when the archive is full.
    pub retention: ArchiveRetention,
    /// Retrieval strategy at restart cycle boundaries.
    pub retrieval: ArchiveRetrieval,
    /// Read-only key-space metric reused from `#269`.
    pub metric: KeyMetric,
    /// Requested entry cap; actual cap may be smaller under `max_bytes`.
    pub capacity: usize,
    /// Per-run memory ceiling in bytes including metadata and snapshot overhead.
    pub max_bytes: usize,
    /// Weight `w` in `[0, 1]` on normalized quality rank (`1 - w` on sparsity rank).
    pub quality_weight: f64,
    /// Seeded probability `p` in `[0, 1]` of falling back to baseline random initialization.
    pub exploration_prob: f64,
    /// Minimum nearest-neighbor distance for novel diversity-segment admission.
    pub novelty_threshold: f64,
    /// Number of recently reused entry IDs penalized during retrieval.
    pub recent_window: usize,
    /// Maximum top-quantile candidates scored at one restart boundary.
    pub max_candidates: usize,
    /// Number of archive seeds offered at each restart cycle boundary.
    pub seed_count: usize,
}

impl Default for RestartArchiveOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            retention: ArchiveRetention::QualityDiversity,
            retrieval: ArchiveRetrieval::QualitySparsity,
            metric: KeyMetric::NormL2,
            capacity: DEFAULT_ARCHIVE_CAPACITY,
            max_bytes: DEFAULT_ARCHIVE_MAX_BYTES,
            quality_weight: DEFAULT_QUALITY_WEIGHT,
            exploration_prob: DEFAULT_EXPLORATION_PROB,
            novelty_threshold: DEFAULT_NOVELTY_THRESHOLD,
            recent_window: DEFAULT_RECENT_WINDOW,
            max_candidates: DEFAULT_MAX_CANDIDATES,
            seed_count: 1,
        }
    }
}

impl RestartArchiveOptions {
    /// Validates numeric ranges and compatibility with the portfolio restart schedule.
    ///
    /// # Arguments
    ///
    /// * `cycles` - Number of restart cycles configured for the run.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` when weights or probabilities are outside `[0, 1]`,
    /// `novelty_threshold` is negative or non-finite, or the archive is enabled without
    /// multi-cycle restarts (`cycles <= 1`).
    pub fn validate(&self, cycles: usize) -> Result<(), EngineError> {
        let valid_unit = |v: f64| v.is_finite() && (0.0..=1.0).contains(&v);
        let rules = [
            (
                !valid_unit(self.quality_weight),
                "restart_archive.quality_weight must be finite and in [0, 1]",
            ),
            (
                !valid_unit(self.exploration_prob),
                "restart_archive.exploration_prob must be finite and in [0, 1]",
            ),
            (
                !(self.novelty_threshold.is_finite() && self.novelty_threshold >= 0.0),
                "restart_archive.novelty_threshold must be finite and non-negative",
            ),
            (
                self.enabled && cycles <= 1,
                "restart archive requires restart_fraction < 1.0",
            ),
        ];
        match rules
            .into_iter()
            .find_map(|(violated, msg)| violated.then_some(msg))
        {
            Some(msg) => Err(EngineError::Invalid(msg.to_owned())),
            None => Ok(()),
        }
    }
}

/// Immutable evaluated candidate stored inside `RestartArchive`.
#[derive(Clone, Debug, PartialEq)]
pub struct ArchiveRecord {
    /// Monotonically assigned stable entry identifier.
    pub id: u64,
    /// Immutable evaluated random-key vector in `[0, 1)`.
    pub keys: Vec<f64>,
    /// Exact finite objective value observed when evaluated.
    pub cost: f64,
    /// Worker or algorithm index that produced this record.
    pub source: usize,
    /// Restart cycle index in which this record was observed.
    pub cycle: usize,
    /// Logical evaluation count associated with this observation.
    pub evaluation: u64,
    /// Feasibility status already known at admission time.
    pub feasible: bool,
}

/// Metadata accompanying a candidate offered for archive admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordMeta {
    /// Worker or algorithm index that produced the candidate.
    pub source: usize,
    /// Restart cycle index in which the candidate was observed.
    pub cycle: usize,
    /// Logical evaluation count of the observation.
    pub evaluation: u64,
    /// Feasibility status already known without re-decoding.
    pub feasible: bool,
}

/// Observable accounting counters reported by `RestartArchive`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArchiveStats {
    /// Records admitted into the archive.
    pub admitted: u64,
    /// Records rejected for invalid dimension, non-finite values, out-of-range keys, or infeasibility.
    pub rejected_invalid: u64,
    /// Records rejected as exact `(keys, cost)` duplicates.
    pub rejected_duplicate: u64,
    /// Existing records evicted to make room for new admissions.
    pub evictions: u64,
    /// Restart boundaries where at least one archival seed was selected.
    pub restarts_seeded: u64,
    /// Restart boundaries that fell back to baseline because the archive was empty or disabled.
    pub restarts_fallback: u64,
    /// Restart boundaries routed to baseline by the seeded exploration draw.
    pub restarts_exploration: u64,
    /// Final number of retained records.
    pub entries: usize,
    /// Estimated byte footprint of retained records plus snapshot reserve.
    pub bytes_used: usize,
    /// Effective entry cap after applying `max_bytes` and overflow checks.
    pub effective_capacity: usize,
    /// Whether the byte ceiling or overflow reduced effective capacity to zero.
    pub disabled_by_budget: bool,
}
