//! Portfolio execution settings and their validation.
//!
//! Objective:
//! - Hold the settings of one portfolio run and reject values no machine can satisfy before
//!   any thread starts, so a bad value is an error and never a panic or an allocation failure.
//!
//! Technical approach:
//! - `Config` is a plain data record; `Config::validate` applies fixed upper bounds that match
//!   `RunLimits` of the former Python layer: one year of seconds, which also keeps the value convertible
//!   to a `Duration`, a pool of at most one million entries, and a positive evaluation limit.
//!
//! Flow (pseudocode):
//! 1. The caller builds a `Config`.
//! 2. `run_portfolio` calls `validate` before touching the problem.
//!
//! Important criteria:
//! - Bounds are generous and exist to stop absurd or hostile values, not real runs.
//! - Validation never mutates the configuration.
//!
//! Inputs/Outputs:
//! - Input: a `Config`.
//! - Output: `Ok(())` or `EngineError::Invalid` naming the offending setting.

use crate::boundary::Boundary;
use crate::engine::EngineError;
use crate::engine::restart::validate_restart;
use crate::engine::restart_archive::RestartArchiveOptions;
use crate::local_search::{
    CandidateIntensification, MAX_RVND_MAX_SWEEPS, RvndOptions, SwapNeighborhood,
};
use crate::mh::brkga::{BrkgaOptions, BrkgaParentSelection, BrkgaPopulationGrowth};
use crate::mh::brkga_cs_community::CommunityRule;
use crate::mh::de::DeOptions;
use crate::mh::ga::GaGeneration;
use crate::mh::grasp_rcl::GraspConstruction;
use crate::mh::ils::IlsAcceptance;
use crate::mh::ipr::{IprEndpointSelector, IprOptions, IprStrategy};
use crate::mh::pso::{PsoMotionOptions, PsoVelocityInit};
use crate::mh::sa_cycle::SaCycleOptions;
use crate::mh::vns::{MAX_VNS_INIT_STARTS, VnsOptions};
use crate::mh::{Algorithm, Spec};
use crate::nm_exchange::NmExchangeOptions;
use crate::operators::{BlendSettings, NmPairSelector, ShakeMoves};
use crate::qlearning::QTableSnapshot;
use crate::seeding::{PrefillCollision, Seeding};
use std::sync::Arc;

/// Largest accepted time limit in seconds (one year).
pub const MAX_TIME_LIMIT: f64 = 31_536_000.0;

/// Largest accepted elite pool capacity.
pub const MAX_POOL_SIZE: usize = 1_000_000;

/// Largest accepted number of re-evaluations per colliding prefill vector.
pub const MAX_COLLISION_RETRIES: usize = 10;

/// Portfolio execution settings.
#[derive(Clone, Debug)]
pub struct Config {
    /// Search seconds shared by all searches.
    pub time_limit: f64,
    /// Base seed from which per-search streams are derived.
    pub seed: u64,
    /// Elite pool capacity.
    pub pool_size: usize,
    /// Worker threads; `None` runs one thread per search.
    pub threads: Option<usize>,
    /// Per-search incumbent history cap; zero disables it.
    pub history_limit: usize,
    /// Local-search sweep strategy: 1 sequential acceptance, 2 fixed-base best.
    pub ls_strategy: u8,
    /// Fill the pool with `pool_size` random evaluated vectors before searches start.
    pub prefill: bool,
    /// Completed evaluations after which each search stops; `None` leaves only the time
    /// limit. It applies to every search separately and not to the prefill.
    pub max_evaluations: Option<u64>,
    /// Use the progress-driven Q-learning schedule and scale-free reward; false keeps the
    /// legacy whole-second windows and fixed reward scale of 1.
    pub progress_schedule: bool,
    /// Reward each adaptive epoch 1 for a strict improvement of the algorithm-local best at its
    /// start and 0 otherwise; false keeps the magnitude reward. Requires an adaptive search.
    pub binary_epoch_reward: bool,
    /// Drive adaptive epsilon from the best-cost improvement of each epoch instead of the clock;
    /// false keeps the earlier schedule. Requires an adaptive search and excludes `progress_schedule`.
    pub improvement_schedule: bool,
    /// Repository-only offline SA calibration experiment; no command line exposes this.
    pub sa_t0_auto: bool,
    /// Caller-supplied key rows evaluated once and offered to the pool before the searches.
    pub initial_keys: Vec<Vec<f64>>,
    /// Elite replacement policy; `Current` keeps the original eviction of the worst entry.
    pub pool_replacement: crate::pool::ReplacementPolicy,
    /// Collision handling of the prefill; `Keep` is the default. `V3Perturb` requires `prefill`.
    pub prefill_collision: PrefillCollision,
    /// Largest absolute cost difference treated as a collision by `V3Perturb`; zero by default.
    pub prefill_cost_tolerance: f64,
    /// Re-evaluations allowed per colliding prefill vector, from 1 to `MAX_COLLISION_RETRIES`.
    pub prefill_collision_retries: usize,
    /// Evaluations allowed per cooperative (elite-pool) Nelder-Mead call; `None` is the legacy
    /// unbounded call. Each search applies it separately under its global evaluation limit.
    pub nelder_mead_budget: Option<u64>,
    /// Pair policy of the swap sweep; `Exhaustive` is the legacy full enumeration.
    pub swap_neighborhood: SwapNeighborhood,
    /// Include the opt-in RKO 3.0 Lorenz/logistic chaotic neighborhood in RVND.
    pub chaos_local_search: bool,
    /// Opt-in RVND orchestration settings (order, sweep cap and inline Nelder-Mead).
    pub rvnd_options: RvndOptions,
    /// Elementary shaking move set; `Classic` keeps the original four moves.
    pub shake_moves: ShakeMoves,
    /// Blending crossover kernel and mutation rate of Nelder-Mead; the default is the legacy
    /// dense kernel at 2%. Rates outside `[0, 1]` or non-finite are rejected.
    pub blend: BlendSettings,
    /// Boundary policy for PSO position proposals; `Reject` keeps the legacy test, `Reflect`
    /// requires a PSO search in the portfolio.
    pub boundary: Boundary,
    /// Social guidance of PSO: false keeps the global best; true uses the best personal best of
    /// each particle's ring neighbourhood. Requires a PSO search.
    pub pso_ring_topology: bool,
    /// Opt-in RKO 3.0 PSO velocity initialization and reflected-velocity sign policy.
    pub pso_motion: PsoMotionOptions,
    /// Opt-in RKO 3.0 stagnation-triggered partial PSO swarm restart.
    pub pso_stagnation_restart: bool,
    /// Acceptance policy for the ILS trajectory; `Strict` keeps legacy strict-improvement moves.
    pub ils_acceptance: IlsAcceptance,
    /// Opt-in RKO 3.0 VNS initialization count and plateau acceptance settings.
    pub vns_options: VnsOptions,
    /// Community schedule of BRKGA-CS; `Legacy` preserves the existing refinement.
    pub brkga_cs_community: CommunityRule,
    /// Construction policy for GRASP; `Legacy` preserves greedy 10%-sample construction.
    pub grasp_construction: GraspConstruction,
    /// Opt-in RKO 3.0 relative-temperature EMA Metropolis acceptance for SA and GRASP.
    pub relative_temperature: bool,
    /// Q-table warm start shared by every adaptive search of the snapshot's algorithm; `None` is a cold start.
    pub qtable_import: Option<Arc<QTableSnapshot>>,
    /// `true` captures the final Q-table of every adaptive search into its report.
    pub qtable_export: bool,
    /// Opt-in per-worker elite-pool improvement credit; `false` records nothing.
    pub pool_credit: bool,
    /// Opt-in RKO 3.0 BRKGA parent-selection and adaptive population-growth settings.
    pub brkga_options: BrkgaOptions,
    /// Opt-in RKO 3.0 path-relinking strategy of the IPR search; `Legacy` keeps the original.
    pub ipr_options: IprOptions,
    /// Experimental GA generation policy; `Legacy` keeps the seeded trajectory, `V3` requires GA.
    pub ga_generation: GaGeneration,
    /// Opt-in per-method RVND intensification of GA, BRKGA and PSO; `NelderMead` keeps legacy.
    pub candidate_intensification: CandidateIntensification,
    /// Opt-in RKO 3.0 interval-gated Nelder-Mead information exchange settings.
    pub nm_exchange: NmExchangeOptions,
    /// Opt-in vector-guided elite pair selection policy for Nelder-Mead simplex initialization.
    pub nm_pair_selector: NmPairSelector,
    /// Opt-in RKO 3.0 SA cycle Q-learning, improving-level RVND, and cycle restart settings.
    pub sa_cycle: SaCycleOptions,
    /// Fraction of `time_limit` per restart cycle, in `(0, 1]`; `1.0` keeps one legacy cycle.
    pub restart_fraction: f64,
    /// Opt-in bounded diversity-guided restart archive across `#247` cycles (`enabled = false` by default).
    pub restart_archive: RestartArchiveOptions,
    /// Opt-in RKO 3.0 DE Metropolis selection and best-trial refinement; both require a DE search.
    pub de_options: DeOptions,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            time_limit: 1.0,
            seed: 0,
            sa_t0_auto: false,
            pool_size: 10,
            threads: None,
            history_limit: 0,
            ls_strategy: 1,
            prefill: false,
            max_evaluations: None,
            progress_schedule: false,
            binary_epoch_reward: false,
            improvement_schedule: false,
            initial_keys: Vec::new(),
            pool_replacement: crate::pool::ReplacementPolicy::Current,
            prefill_collision: PrefillCollision::Keep,
            prefill_cost_tolerance: 0.0,
            prefill_collision_retries: 1,
            nelder_mead_budget: None,
            swap_neighborhood: SwapNeighborhood::Exhaustive,
            chaos_local_search: false,
            rvnd_options: RvndOptions::default(),
            shake_moves: ShakeMoves::Classic,
            blend: BlendSettings::default(),
            boundary: Boundary::Reject,
            pso_ring_topology: false,
            pso_motion: PsoMotionOptions::default(),
            pso_stagnation_restart: false,
            ils_acceptance: IlsAcceptance::Strict,
            vns_options: VnsOptions::default(),
            grasp_construction: GraspConstruction::Legacy,
            relative_temperature: false,
            brkga_cs_community: CommunityRule::Legacy,
            qtable_import: None,
            qtable_export: false,
            pool_credit: false,
            brkga_options: BrkgaOptions::default(),
            ga_generation: GaGeneration::Legacy,
            candidate_intensification: CandidateIntensification::default(),
            nm_exchange: NmExchangeOptions::default(),
            nm_pair_selector: NmPairSelector::Default,
            sa_cycle: SaCycleOptions::default(),
            restart_fraction: 1.0,
            restart_archive: RestartArchiveOptions::default(),
            ipr_options: IprOptions::default(),
            de_options: DeOptions::default(),
        }
    }
}

/// Reports whether some search of the portfolio invokes Nelder-Mead.
fn runs_nelder_mead(specs: &[Spec]) -> bool {
    specs
        .iter()
        .any(|spec| !matches!(spec.algorithm, Algorithm::Ipr | Algorithm::MultiStart))
}

impl Config {
    /// Checks that the algorithm specifications are compatible with these settings.
    ///
    /// # Arguments
    ///
    /// * `specs` - Algorithm specifications the run will execute.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` for a malformed specification, temperature calibration on
    /// an adaptive SA, or a binary epoch reward without any adaptive search.
    pub(crate) fn validate_portfolio(&self, specs: &[Spec]) -> Result<(), EngineError> {
        for spec in specs {
            self.validate_spec(spec)?;
        }
        match self.portfolio_rule(specs) {
            Some(message) => Err(EngineError::Invalid(message.to_owned())),
            None => Ok(()),
        }
    }

    /// Returns the first PSO-specific portfolio rule violated by these settings.
    fn pso_rule(&self, pso: bool) -> Option<&'static str> {
        let rules = [
            (
                self.boundary == Boundary::Reflect && !pso,
                "boundary reflect requires a PSO search",
            ),
            (
                self.pso_ring_topology && !pso,
                "ring PSO topology requires a PSO search",
            ),
            (
                self.pso_motion.velocity_init == PsoVelocityInit::Symmetric && !pso,
                "symmetric PSO velocity initialization requires a PSO search",
            ),
            (
                self.pso_motion.reflect_velocity && !pso,
                "reflected PSO velocity requires a PSO search",
            ),
            (
                self.pso_motion.reflect_velocity && self.boundary != Boundary::Reflect,
                "pso_reflect_velocity requires boundary = 'reflect'",
            ),
            (
                self.pso_stagnation_restart && !pso,
                "PSO stagnation restart requires a PSO search",
            ),
        ];
        rules
            .into_iter()
            .find_map(|(violated, message)| violated.then_some(message))
    }

    /// Returns the first relative-temperature or SA-cycle portfolio rule violated by these settings.
    fn temperature_rule(&self, specs: &[Spec], sa_or_grasp: bool) -> Option<&'static str> {
        let sa = specs.iter().any(|spec| spec.algorithm == Algorithm::Sa);
        let adaptive_sa = specs
            .iter()
            .any(|spec| spec.algorithm == Algorithm::Sa && spec.adaptive);
        let rules = [
            (
                self.relative_temperature && !sa_or_grasp,
                "relative_temperature requires an SA or GRASP search",
            ),
            (
                self.relative_temperature && self.sa_t0_auto,
                "relative_temperature cannot be combined with sa_t0_auto",
            ),
            (
                self.sa_cycle.cycle_qlearning && !adaptive_sa,
                "sa_cycle_qlearning requires an adaptive SA search",
            ),
            (
                self.sa_cycle.improving_level_rvnd && !sa,
                "sa_improving_level_rvnd requires an SA search",
            ),
            (
                self.sa_cycle.nonimproving_cycle_restart && !sa,
                "sa_nonimproving_cycle_restart requires an SA search",
            ),
        ];
        rules
            .into_iter()
            .find_map(|(violated, message)| violated.then_some(message))
    }

    /// Returns the first BRKGA-specific portfolio rule violated by these settings.
    fn brkga_rule(&self, brkga: bool, adaptive_brkga: bool) -> Option<&'static str> {
        let rules = [
            (
                self.brkga_options.parent_selection == BrkgaParentSelection::Mixed && !brkga,
                "mixed BRKGA parent selection requires a BRKGA search",
            ),
            (
                self.brkga_options.population_growth == BrkgaPopulationGrowth::Offspring
                    && !adaptive_brkga,
                "offspring BRKGA population growth requires an adaptive BRKGA search",
            ),
        ];
        rules
            .into_iter()
            .find_map(|(violated, message)| violated.then_some(message))
    }

    /// Returns the first DE-specific portfolio rule violated by these settings.
    fn de_rule(&self, de: bool) -> Option<&'static str> {
        let rules = [(
            (self.de_options.metropolis || self.de_options.best_refinement) && !de,
            "DE metropolis selection and best-trial refinement require a DE search",
        )];
        rules
            .into_iter()
            .find_map(|(violated, message)| violated.then_some(message))
    }

    /// Returns the first intensification rule violated by these settings.
    fn intensification_rule(
        &self,
        ga: bool,
        brkga: bool,
        pso: bool,
        sa: bool,
    ) -> Option<&'static str> {
        if self.ga_generation == GaGeneration::V3 && !ga {
            return Some("ga_generation v3 requires a GA search");
        }
        self.candidate_intensification
            .presence_rule(ga, brkga, pso, sa)
    }

    /// Returns the first cross-setting rule that the portfolio violates.
    fn portfolio_rule(&self, specs: &[Spec]) -> Option<&'static str> {
        let adaptive = specs.iter().any(|spec| spec.adaptive);
        let ipr = specs.iter().any(|spec| spec.algorithm == Algorithm::Ipr);
        let brkga_cs = specs
            .iter()
            .any(|spec| spec.algorithm == Algorithm::BrkgaCs);
        let rules = [
            (
                self.binary_epoch_reward,
                adaptive,
                "binary epoch reward requires at least one adaptive search",
            ),
            (
                self.improvement_schedule,
                adaptive,
                "improvement schedule requires at least one adaptive search",
            ),
            (
                self.improvement_schedule,
                !self.progress_schedule,
                "improvement schedule cannot be combined with progress_schedule",
            ),
            (
                self.brkga_cs_community == CommunityRule::V3,
                brkga_cs,
                "BRKGA-CS community rule v3 requires a BRKGA_CS search",
            ),
            (
                self.qtable_export,
                adaptive,
                "Q-table export requires at least one adaptive search",
            ),
            (
                self.ipr_options.strategy != IprStrategy::Legacy,
                ipr,
                "non-legacy IPR path strategy requires an IPR search",
            ),
            (
                self.ipr_options.endpoint_selector != IprEndpointSelector::Random,
                ipr,
                "non-random IPR endpoint selector requires an IPR search",
            ),
            (
                self.nm_pair_selector != NmPairSelector::Default,
                runs_nelder_mead(specs),
                "non-default NM pair selector requires a metaheuristic that runs Nelder-Mead",
            ),
            (
                self.qtable_import.is_some(),
                self.imports_into(specs),
                "Q-table import requires an adaptive search of the snapshot's algorithm",
            ),
        ];
        rules
            .into_iter()
            .find_map(|(requested, satisfied, message)| {
                (requested && !satisfied).then_some(message)
            })
            .or_else(|| self.algorithm_rules(specs))
    }

    /// Evaluates algorithm-specific portfolio constraints in canonical order.
    fn algorithm_rules(&self, specs: &[Spec]) -> Option<&'static str> {
        let pso = specs.iter().any(|spec| spec.algorithm == Algorithm::Pso);
        let ga = specs.iter().any(|spec| spec.algorithm == Algorithm::Ga);
        let de = specs.iter().any(|spec| spec.algorithm == Algorithm::De);
        let brkga = specs.iter().any(|spec| spec.algorithm == Algorithm::Brkga);
        let adaptive_brkga = specs
            .iter()
            .any(|spec| spec.algorithm == Algorithm::Brkga && spec.adaptive);
        let sa = specs.iter().any(|spec| spec.algorithm == Algorithm::Sa);
        let sa_or_grasp = sa || specs.iter().any(|spec| spec.algorithm == Algorithm::Grasp);
        self.nm_exchange_rule(specs)
            .or_else(|| self.pso_rule(pso))
            .or_else(|| self.temperature_rule(specs, sa_or_grasp))
            .or_else(|| self.brkga_rule(brkga, adaptive_brkga))
            .or_else(|| self.intensification_rule(ga, brkga, pso, sa))
            .or_else(|| self.de_rule(de))
    }

    /// Returns an error message when NM exchange gating is enabled without a capable algorithm.
    fn nm_exchange_rule(&self, specs: &[Spec]) -> Option<&'static str> {
        (self.nm_exchange.enabled && !runs_nelder_mead(specs))
            .then_some("NM exchange gating requires a metaheuristic with Nelder-Mead exchange")
    }

    /// Reports whether some adaptive search of the imported snapshot's algorithm is present.
    ///
    /// # Arguments
    ///
    /// * `specs` - Algorithm specifications of the portfolio.
    ///
    /// # Returns
    ///
    /// `true` when a search can receive the import, or when no import is configured.
    fn imports_into(&self, specs: &[Spec]) -> bool {
        self.qtable_import.as_ref().is_none_or(|snapshot| {
            specs
                .iter()
                .any(|spec| spec.adaptive && spec.algorithm == snapshot.algorithm)
        })
    }

    /// Checks one algorithm specification against these settings.
    ///
    /// # Arguments
    ///
    /// * `spec` - Algorithm specification to check.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` for a malformed specification or temperature calibration
    /// requested for an adaptive SA.
    fn validate_spec(&self, spec: &Spec) -> Result<(), EngineError> {
        spec.validate().map_err(EngineError::Invalid)?;
        if let Some(snapshot) = &self.qtable_import {
            snapshot.check_spec(spec).map_err(EngineError::Invalid)?;
        }
        if self.sa_t0_auto && spec.algorithm == Algorithm::Sa && spec.adaptive {
            return Err(EngineError::Invalid(
                "temperature calibration requires offline SA".to_owned(),
            ));
        }
        Ok(())
    }

    /// Checks the settings and the caller-supplied key rows against the problem dimension.
    ///
    /// # Arguments
    ///
    /// * `dimension` - Number of random keys the problem expects.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` for any rejected setting or malformed key row.
    pub fn validate_for(&self, dimension: usize) -> Result<(), EngineError> {
        self.validate()?;
        if let ShakeMoves::RankBlockReversal { changed_keys } = self.shake_moves
            && !(2..=dimension).contains(&changed_keys)
        {
            return Err(EngineError::Invalid(format!(
                "shake_moves rank_block requires from 2 to {dimension} changed keys, got {changed_keys}"
            )));
        }
        Seeding::validate(&self.initial_keys, dimension)
    }

    /// Checks every setting against its domain and upper bound.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` when the time limit is not in `(0, MAX_TIME_LIMIT]`, the
    /// local-search strategy is not 1 or 2, the pool size is not in `1..=MAX_POOL_SIZE`, the
    /// evaluation limit is zero or the Nelder-Mead budget is zero.
    pub fn validate(&self) -> Result<(), EngineError> {
        let invalid = |message: &str| Err(EngineError::Invalid(message.to_owned()));
        if !self.time_limit_is_valid() {
            return invalid("time_limit must be positive, finite and at most 31536000 seconds");
        }
        if !(1..=2).contains(&self.ls_strategy) {
            return invalid("ls_strategy must be 1 or 2");
        }
        if !(1..=MAX_POOL_SIZE).contains(&self.pool_size) {
            return invalid("pool_size must be from 1 to 1000000");
        }
        self.validate_budgets()?;
        self.validate_blend()?;
        self.nm_exchange.validate()?;
        self.validate_prefill()
            .and_then(|()| validate_restart(self))
    }

    /// Checks that the time limit is finite, positive and at most the maximum.
    ///
    /// # Returns
    ///
    /// `true` when `time_limit` lies in `(0, MAX_TIME_LIMIT]`.
    fn time_limit_is_valid(&self) -> bool {
        self.time_limit.is_finite() && self.time_limit > 0.0 && self.time_limit <= MAX_TIME_LIMIT
    }

    /// Checks the evaluation limit and the optional Nelder-Mead budget for zero values.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` when `max_evaluations` or `nelder_mead_budget` is zero.
    fn validate_budgets(&self) -> Result<(), EngineError> {
        if self.max_evaluations == Some(0) {
            return Err(EngineError::Invalid(
                "max_evaluations must be positive".to_owned(),
            ));
        }
        if self.nelder_mead_budget == Some(0) {
            return Err(EngineError::Invalid(
                "nelder_mead_budget must be positive".to_owned(),
            ));
        }
        if !(1..=MAX_VNS_INIT_STARTS).contains(&self.vns_options.init_starts) {
            return Err(EngineError::Invalid(
                "vns_init_starts must be from 1 to 100".to_owned(),
            ));
        }
        if let Some(limit) = self.rvnd_options.max_sweeps
            && !(1..=MAX_RVND_MAX_SWEEPS).contains(&limit)
        {
            return Err(EngineError::Invalid(format!(
                "rvnd_max_sweeps must be from 1 to {MAX_RVND_MAX_SWEEPS}"
            )));
        }
        self.candidate_intensification
            .validate_fraction(self.max_evaluations)
            .map_err(EngineError::Invalid)?;
        Ok(())
    }

    /// Checks the blending mutation rate is finite and within `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` naming the rate when it is out of range.
    fn validate_blend(&self) -> Result<(), EngineError> {
        self.blend.validate().map_err(EngineError::Invalid)
    }

    /// Checks the prefill collision settings against each other and their bounds.
    ///
    /// # Errors
    ///
    /// Returns `EngineError::Invalid` when `V3Perturb` runs without `prefill`, the cost
    /// tolerance is not finite and non-negative, or the retry count is outside `1..=10`.
    fn validate_prefill(&self) -> Result<(), EngineError> {
        let invalid = |message: &str| Err(EngineError::Invalid(message.to_owned()));
        if self.prefill_collision == PrefillCollision::V3Perturb && !self.prefill {
            return invalid("prefill_collision v3 requires prefill");
        }
        if !(self.prefill_cost_tolerance.is_finite() && self.prefill_cost_tolerance >= 0.0) {
            return invalid("prefill_cost_tolerance must be finite and non-negative");
        }
        if !(1..=MAX_COLLISION_RETRIES).contains(&self.prefill_collision_retries) {
            return invalid("prefill_collision_retries must be from 1 to 10");
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
