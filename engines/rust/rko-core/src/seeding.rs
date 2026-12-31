//! Startup of the shared elite pool: random prefill and caller-supplied keys.
//!
//! Objective:
//! - Fill the elite pool with evaluated vectors before any search starts, from the random
//!   prefill and from validated warm-start keys.
//!
//! Technical approach:
//! - `Seeding::validate` checks row dimension and the `[0, 1)` domain without touching the
//!   problem; `Seeding::start` runs the optional prefill and then evaluates every caller row
//!   once through one `Search`, inserting it under the pool's fixed-capacity, distinct-key
//!   admission rules.
//! - The startup `Search` has its own full-length deadline, so seeding never consumes the
//!   time budget of the searches that follow.
//! - `PrefillCollision::V3Perturb` (opt-in, `Keep` by default) sorts the prefill by cost and
//!   perturbs each vector whose cost lies within the tolerance of its lower neighbour, a bounded
//!   number of times, following RKO 3.0 `CreatePoolSolutions`; re-evaluations are counted.
//!
//! Flow (pseudocode):
//! 1. Reject rows with a wrong length or a key outside `[0, 1)`.
//! 2. Optionally evaluate `pool_size` random vectors and report the work as `Initialization`.
//! 3. Evaluate each caller row through `Search::eval` inside the problem's thread context.
//! 4. With `V3Perturb`, collect the vectors, resolve adjacent collisions, then insert them.
//! 5. Insert finite costs into the pool and map a stop into an `EngineError`.
//!
//! Important criteria:
//! - Every row is evaluated exactly once, including duplicates.
//! - A non-finite cost fails the run as `EngineError::InvalidCost` for `initial_keys`.
//!
//! Inputs/Outputs:
//! - Input: a `Problem`, a `Config`, the pool and the shared cancel flag.
//! - Output: the optional `Initialization` report or an `EngineError`.

use crate::engine::{Config, EngineError, Initialization};
use crate::pool::Pool;
use crate::problem::Problem;
use crate::rng::{Rng, derive_seed};
use crate::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Collision handling of the random prefill when two sorted costs are equal.
///
/// `Keep` admits every distinct random vector as-is (the default). `V3Perturb` reproduces the
/// RKO 3.0 `CreatePoolSolutions` rule: adjacent equal costs trigger key perturbation and
/// re-evaluation of the later vector, bounded by a retry count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefillCollision {
    /// Keep every evaluated vector without collision handling (the default).
    #[default]
    Keep,
    /// Perturb colliding vectors and re-evaluate them, at most the configured number of times.
    V3Perturb,
}

impl std::str::FromStr for PrefillCollision {
    type Err = String;

    /// Parses `keep` or `v3`.
    ///
    /// # Arguments
    ///
    /// * `text` - Policy name.
    ///
    /// # Returns
    ///
    /// The matching collision policy.
    ///
    /// # Errors
    ///
    /// Returns the rejected name when it is not a known policy.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "keep" => Ok(Self::Keep),
            "v3" => Ok(Self::V3Perturb),
            other => Err(format!(
                "unknown prefill collision policy {other:?}; use keep or v3"
            )),
        }
    }
}

/// Computes how many archive seeds and random draws a cycle initialization performs.
fn prefill_counts(config: &Config, seed_count: usize) -> (usize, usize) {
    if config.prefill {
        let used = seed_count.min(config.pool_size);
        (used, config.pool_size.saturating_sub(used))
    } else {
        (seed_count, 0)
    }
}

/// Validation and evaluation of caller-supplied warm-start keys.
pub struct Seeding;

impl Seeding {
    /// Checks every row for the problem dimension and finite values in `[0, 1)`.
    ///
    /// # Arguments
    ///
    /// * `keys` - Candidate key rows.
    /// * `dimension` - Number of random keys the problem expects.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` when any row is malformed.
    pub fn validate(keys: &[Vec<f64>], dimension: usize) -> Result<(), EngineError> {
        let malformed = keys.iter().any(|row| {
            row.len() != dimension
                || row
                    .iter()
                    .any(|key| !key.is_finite() || !(0.0..1.0).contains(key))
        });
        if malformed {
            return Err(EngineError::Invalid(
                "'initial_keys' rows must match the problem dimension and contain finite values in [0, 1)."
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Fills the pool from the random prefill and then from the caller-supplied rows.
    ///
    /// # Arguments
    ///
    /// * `problem` - Decoder/objective implementation.
    /// * `config` - Settings providing the prefill flag, seed, pool size, time limit and rows.
    /// * `searches` - Number of searches that will consume the pool.
    /// * `pool` - Shared elite pool receiving the evaluated vectors.
    /// * `cancel` - Shared cancel flag.
    ///
    /// # Returns
    ///
    /// The prefill report, or `None` when no prefill was requested.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::InvalidCost` for a non-finite cost and `EngineError::Invalid` when
    /// the caller-row evaluation stops for another reason.
    pub fn start(
        problem: &dyn Problem,
        config: &Config,
        searches: usize,
        pool: &Pool,
        cancel: &AtomicBool,
    ) -> Result<Option<Initialization>, EngineError> {
        Self::start_with_archive_seeds(problem, config, searches, pool, cancel, &[])
    }

    /// Fills the pool, substituting up to `pool_size` random prefill draws with archival seeds
    /// (or freshly evaluating them when `prefill` is false) so no evaluation is hidden.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::InvalidCost` for a non-finite cost and `EngineError::Invalid` when
    /// caller-row evaluation stops for another reason.
    pub fn start_with_archive_seeds(
        problem: &dyn Problem,
        config: &Config,
        searches: usize,
        pool: &Pool,
        cancel: &AtomicBool,
        archive_seeds: &[Vec<f64>],
    ) -> Result<Option<Initialization>, EngineError> {
        let initialization = if config.prefill || !archive_seeds.is_empty() {
            Some(Self::prefill(
                problem,
                config,
                searches,
                pool,
                cancel,
                archive_seeds,
            )?)
        } else {
            None
        };
        Self::offer(problem, config, searches, pool, cancel)?;
        Ok(initialization)
    }

    /// Evaluates archival seeds and any remaining random prefill slots into the pool.
    fn prefill(
        problem: &dyn Problem,
        config: &Config,
        searches: usize,
        pool: &Pool,
        cancel: &AtomicBool,
        archive_seeds: &[Vec<f64>],
    ) -> Result<Initialization, EngineError> {
        let seed = derive_seed(config.seed, u64::MAX);
        let mut rng = Rng::new(seed);
        let started = Instant::now();
        let deadline = started + Duration::from_secs_f64(config.time_limit);
        let mut search = Search::new(problem, cancel, started, deadline, 0);
        let mut keys = vec![0.0; problem.dimension()];
        let mut rows: Vec<(f64, Vec<f64>)> = Vec::new();
        let mut collisions = 0usize;
        let mut collision_evaluations = 0u64;
        let mut outcome = Ok(());
        let (seed_limit, random_draws) = prefill_counts(config, archive_seeds.len());
        problem.with_thread_context(&mut || {
            outcome = Self::collect_prefill_rows(
                &mut search,
                &mut rng,
                &mut keys,
                &archive_seeds[..seed_limit],
                random_draws,
                &mut rows,
            );
            let (found, stop) =
                Self::settle(&mut search, &mut rng, &mut rows, config, pool, searches);
            collisions = found.0;
            collision_evaluations = found.1;
            if let Some(stop) = stop {
                outcome = Err(stop);
            }
        });
        if outcome == Err(Stop::InvalidCost) {
            return Err(EngineError::InvalidCost {
                algorithm: "initialization",
            });
        }
        Ok(Initialization {
            seed,
            evaluations: search.evaluations(),
            elapsed: search.elapsed(),
            pool_len: pool.len(),
            collisions,
            collision_evaluations,
        })
    }

    /// Evaluates archival seed rows followed by random prefill draws into `rows`.
    fn collect_prefill_rows(
        search: &mut Search<'_>,
        rng: &mut Rng,
        keys: &mut [f64],
        seeds: &[Vec<f64>],
        random_draws: usize,
        rows: &mut Vec<(f64, Vec<f64>)>,
    ) -> Result<(), Stop> {
        for row in seeds {
            rows.push((search.eval(row)?, row.clone()));
        }
        for _ in 0..random_draws {
            crate::operators::random_keys(keys, rng);
            rows.push((search.eval(keys)?, keys.to_vec()));
        }
        Ok(())
    }

    /// Resolves prefill collisions under `V3Perturb`, then inserts every collected row into the pool.
    ///
    /// # Arguments
    ///
    /// * `search` - Search used for the collision re-evaluations.
    /// * `rng` - Initialization stream for the perturbations.
    /// * `rows` - Evaluated prefill vectors, resolved in place under `V3Perturb`.
    /// * `config` - Settings providing the collision policy, tolerance and retry bound.
    /// * `pool` - Shared elite pool receiving the rows.
    /// * `searches` - Source index recorded with each inserted row.
    ///
    /// # Returns
    ///
    /// `((collisions, collision_evaluations), stop)`; every row is inserted even when a stop
    /// interrupts the re-evaluations. Under `Keep` the counts are zero and no row changes.
    fn settle(
        search: &mut Search<'_>,
        rng: &mut Rng,
        rows: &mut [(f64, Vec<f64>)],
        config: &Config,
        pool: &Pool,
        searches: usize,
    ) -> ((usize, u64), Option<Stop>) {
        let (counts, stop) = if config.prefill_collision == PrefillCollision::V3Perturb {
            Self::separate(search, rng, rows, config)
        } else {
            ((0, 0), None)
        };
        for (cost, row) in rows.iter() {
            pool.insert(*cost, row, searches);
        }
        (counts, stop)
    }

    /// Sorts the prefill rows by cost and perturbs each vector whose cost equals its lower neighbour.
    ///
    /// Walks the sorted rows from the worst upward. A vector whose cost lies within the configured
    /// tolerance of the previous row receives `max(1, floor(0.2 * dimension))` random key
    /// replacements and is re-evaluated, up to `prefill_collision_retries` times, stopping early
    /// once it no longer collides. Vectors that remain equal keep their distinct keys.
    ///
    /// # Arguments
    ///
    /// * `search` - Search used for the re-evaluations, so each one counts as an evaluation.
    /// * `rng` - Initialization stream used for the perturbation positions and values.
    /// * `rows` - Evaluated prefill vectors; sorted ascending by cost on return.
    /// * `config` - Settings providing the tolerance and the retry bound.
    ///
    /// # Returns
    ///
    /// `((collisions, collision_evaluations), stop)`, where `collisions` counts adjacent equal
    /// pairs found and `collision_evaluations` counts the re-evaluations, and `stop` is the stop
    /// reason when a re-evaluation fails.
    fn separate(
        search: &mut Search<'_>,
        rng: &mut Rng,
        rows: &mut [(f64, Vec<f64>)],
        config: &Config,
    ) -> ((usize, u64), Option<Stop>) {
        rows.sort_by(|left, right| left.0.total_cmp(&right.0));
        let dimension = rows.first().map_or(0, |row| row.1.len());
        let changes = (dimension / 5).max(1);
        let mut collisions = 0usize;
        let mut evaluations = 0u64;
        for index in (1..rows.len()).rev() {
            if (rows[index].0 - rows[index - 1].0).abs() > config.prefill_cost_tolerance {
                continue;
            }
            collisions += 1;
            for _ in 0..config.prefill_collision_retries {
                for _ in 0..changes {
                    let position = rng.below(dimension);
                    rows[index].1[position] = rng.f64();
                }
                match search.eval(&rows[index].1) {
                    Ok(cost) => {
                        evaluations += 1;
                        rows[index].0 = cost;
                    }
                    Err(stop) => return ((collisions, evaluations), Some(stop)),
                }
                if (rows[index].0 - rows[index - 1].0).abs() > config.prefill_cost_tolerance {
                    break;
                }
            }
        }
        rows.sort_by(|left, right| left.0.total_cmp(&right.0));
        ((collisions, evaluations), None)
    }

    /// Evaluates each caller-supplied row once and offers it to the pool.
    fn offer(
        problem: &dyn Problem,
        config: &Config,
        searches: usize,
        pool: &Pool,
        cancel: &AtomicBool,
    ) -> Result<(), EngineError> {
        if config.initial_keys.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let deadline = started + Duration::from_secs_f64(config.time_limit);
        let mut search = Search::new(problem, cancel, started, deadline, 0);
        let mut outcome = Ok(());
        problem.with_thread_context(&mut || {
            for row in &config.initial_keys {
                match search.eval(row) {
                    Ok(cost) => {
                        pool.insert(cost, row, searches);
                    }
                    Err(stop) => {
                        outcome = Err(stop);
                        break;
                    }
                }
            }
        });
        match outcome {
            Ok(()) => Ok(()),
            Err(Stop::InvalidCost) => Err(EngineError::InvalidCost {
                algorithm: "initial_keys",
            }),
            Err(stop) => Err(EngineError::Invalid(format!(
                "initial_keys evaluation stopped: {}",
                stop.label()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::run_portfolio;
    use crate::mh::{Algorithm, Spec};

    struct Bowl(f64);

    impl Problem for Bowl {
        fn dimension(&self) -> usize {
            4
        }
        fn evaluate(&self, keys: &[f64]) -> f64 {
            if self.0.is_nan() {
                return f64::NAN;
            }
            keys.iter().map(|key| (key - 0.25).powi(2)).sum()
        }
    }

    fn multistart() -> Vec<Spec> {
        vec![Spec {
            algorithm: Algorithm::MultiStart,
            offline: Vec::new(),
            states: Vec::new(),
            adaptive: false,
            action_space: crate::qlearning::ActionSpace::Unrestricted,
        }]
    }

    fn config(rows: Vec<Vec<f64>>) -> Config {
        Config {
            time_limit: 0.05,
            max_evaluations: Some(1),
            progress_schedule: false,
            initial_keys: rows,
            pool_replacement: crate::pool::ReplacementPolicy::Current,
            ..Config::default()
        }
    }

    #[test]
    fn validate_rejects_wrong_length_and_out_of_domain_keys() {
        assert!(Seeding::validate(&[vec![0.1; 4]], 4).is_ok());
        for row in [
            vec![0.1; 3],
            vec![0.1, 0.1, 0.1, 1.0],
            vec![0.1, 0.1, 0.1, -0.5],
            vec![0.1, 0.1, 0.1, f64::NAN],
            vec![0.1, 0.1, 0.1, f64::INFINITY],
        ] {
            assert!(matches!(
                Seeding::validate(&[row], 4),
                Err(EngineError::Invalid(_))
            ));
        }
    }

    #[test]
    fn seeded_optimum_survives_a_minimal_search() {
        let result = run_portfolio(&Bowl(0.0), &multistart(), &config(vec![vec![0.25; 4]]))
            .expect("run succeeds");
        assert_eq!(result.best_cost, 0.0);
        assert_eq!(result.best_keys, vec![0.25; 4]);
    }

    #[test]
    fn duplicate_rows_are_each_evaluated_once() {
        let pool = Pool::new(4);
        let cancel = AtomicBool::new(false);
        let settings = config(vec![vec![0.5; 4], vec![0.5; 4], vec![0.1; 4]]);
        Seeding::start(&Bowl(0.0), &settings, 1, &pool, &cancel).expect("seeding succeeds");
        assert_eq!(pool.len(), 2);
    }

    struct Flat;

    impl Problem for Flat {
        fn dimension(&self) -> usize {
            10
        }
        fn evaluate(&self, _keys: &[f64]) -> f64 {
            1.0
        }
    }

    fn prefill_settings(collision: PrefillCollision, pool_size: usize, retries: usize) -> Config {
        Config {
            time_limit: 5.0,
            pool_size,
            prefill: true,
            prefill_collision: collision,
            prefill_collision_retries: retries,
            progress_schedule: false,
            ..Config::default()
        }
    }

    #[test]
    fn keep_policy_evaluates_each_prefill_vector_once() {
        let pool = Pool::new(6);
        let cancel = AtomicBool::new(false);
        let settings = prefill_settings(PrefillCollision::Keep, 6, 1);
        let report = Seeding::start(&Flat, &settings, 1, &pool, &cancel)
            .expect("seeding succeeds")
            .expect("prefill report");
        assert_eq!(report.evaluations, 6);
        assert_eq!((report.collisions, report.collision_evaluations), (0, 0));
        assert_eq!(pool.len(), 6);
    }

    #[test]
    fn v3_perturbs_constant_cost_collisions_within_the_retry_bound() {
        let pool = Pool::new(6);
        let cancel = AtomicBool::new(false);
        let settings = prefill_settings(PrefillCollision::V3Perturb, 6, 2);
        let report = Seeding::start(&Flat, &settings, 1, &pool, &cancel)
            .expect("seeding succeeds")
            .expect("prefill report");
        assert_eq!(report.collisions, 5);
        assert_eq!(report.collision_evaluations, 5 * 2);
        assert_eq!(report.evaluations, 6 + 5 * 2);
        assert_eq!(pool.len(), 6);
    }

    #[test]
    fn v3_leaves_distinct_costs_untouched() {
        let pool = Pool::new(8);
        let cancel = AtomicBool::new(false);
        let settings = prefill_settings(PrefillCollision::V3Perturb, 8, 1);
        let report = Seeding::start(&Bowl(0.0), &settings, 1, &pool, &cancel)
            .expect("seeding succeeds")
            .expect("prefill report");
        assert_eq!((report.collisions, report.collision_evaluations), (0, 0));
        assert_eq!(report.evaluations, 8);
    }

    #[test]
    fn v3_single_vector_has_no_neighbour_to_collide_with() {
        let pool = Pool::new(1);
        let cancel = AtomicBool::new(false);
        let settings = prefill_settings(PrefillCollision::V3Perturb, 1, 3);
        let report = Seeding::start(&Flat, &settings, 1, &pool, &cancel)
            .expect("seeding succeeds")
            .expect("prefill report");
        assert_eq!((report.collisions, report.evaluations), (0, 1));
    }

    #[test]
    fn v3_requires_prefill_and_valid_bounds() {
        let base = Config {
            prefill_collision: PrefillCollision::V3Perturb,
            ..Config::default()
        };
        assert!(matches!(base.validate(), Err(EngineError::Invalid(_))));
        let with_prefill = Config {
            prefill: true,
            ..base.clone()
        };
        assert!(with_prefill.validate().is_ok());
        let retries = Config {
            prefill_collision_retries: 0,
            ..with_prefill.clone()
        };
        assert!(retries.validate().is_err());
        let tolerance = Config {
            prefill_cost_tolerance: f64::NAN,
            ..with_prefill
        };
        assert!(tolerance.validate().is_err());
    }

    #[test]
    fn v3_prefill_reports_its_work_through_the_public_entry_point() {
        let settings = Config {
            max_evaluations: Some(3),
            ..prefill_settings(PrefillCollision::V3Perturb, 4, 1)
        };
        let result = run_portfolio(&Flat, &multistart(), &settings).expect("run succeeds");
        let initialization = result.initialization.expect("prefill report");
        assert_eq!(initialization.collisions, 3);
        assert_eq!(
            initialization.evaluations,
            4 + initialization.collision_evaluations
        );
        assert_eq!(result.best_cost, 1.0);
    }

    #[test]
    fn parses_collision_policy_names() {
        assert_eq!(
            "keep".parse::<PrefillCollision>(),
            Ok(PrefillCollision::Keep)
        );
        assert_eq!(
            "v3".parse::<PrefillCollision>(),
            Ok(PrefillCollision::V3Perturb)
        );
        assert!("rank".parse::<PrefillCollision>().is_err());
    }

    #[test]
    fn nonfinite_seed_cost_is_rejected() {
        let error =
            run_portfolio(&Bowl(f64::NAN), &multistart(), &config(vec![vec![0.1; 4]])).unwrap_err();
        assert!(matches!(
            error,
            EngineError::InvalidCost {
                algorithm: "initial_keys"
            }
        ));
    }
}
