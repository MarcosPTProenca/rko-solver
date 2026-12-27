//! RKO 3.0 community trigger and refinement cap for BRKGA-CS (opt-in).
//!
//! Objective:
//! - Provide the `v3` alternative to the legacy BRKGA-CS community schedule: clustering after
//!   each improvement or after more than ten stagnant generations, with RVND limited to the
//!   first five representatives and the remaining representatives preserved.
//!
//! Technical approach:
//! - Behavior follows `Program/src/mh/BRKGA_CS.h` of RKO C++ 3.0 (MIT License, Chaves and
//!   Resende), read as a reference only: `noImprovBRKGA == 0 || noImprovBRKGA > 10` triggers the
//!   community step, `i < 5` caps RVND, and a community representative is the best-ranked member.
//! - Graph construction and label propagation are the shared routines of `brkga_cs`; under
//!   this rule an edge joins a pair with signed Pearson `r > sigma` and carries weight `r`, as in
//!   `IC()` of the reference. Label propagation runs at most 100 passes, as in the reference.
//! - Pool publication differs from the reference: only the leader of the ranked population after
//!   the step is published, while the reference calls `UpdatePoolSolutions` on each improvement
//!   inside the step. Improvements of other representatives remain in the population only.
//! - Non-representative elites are randomized gene by gene with probability `1 - rhoe` and
//!   re-evaluated; representatives beyond the cap keep their keys and cost.
//!
//! Flow (pseudocode):
//! 1. `observe(improved)`: reset the stagnation counter on improvement, else increment it.
//! 2. If `v3_due()` (stagnation is zero or above ten): build communities over the best `elite`
//!    ranked slots and take the best-ranked member of each as representative.
//! 3. Randomize every non-representative elite and evaluate it through `Search::eval`.
//! 4. Run RVND on the first five representatives in rank order; keep the rest unchanged.
//! 5. `reset()` the counter and let the caller rank the population again.
//!
//! Important criteria:
//! - The legacy rule never fires through `v3_due()` and the v3 rule never fires through
//!   `legacy_due()`, so the default schedule and random stream are untouched.
//! - Every evaluation and local search goes through `Search`, so budgets and cancellation are
//!   honored at the same points as the legacy refinement.
//!
//! Inputs/Outputs:
//! - Input: a `CommunityRule`, per-generation improvement flags, a ranked `Population`, the
//!   elite count, `sigma`, `rhoe`, local-search state and a `Context`.
//! - Output: `CommunityClock` decisions; `refine` returns `Result<(), Stop>` and updates the
//!   population in place.

use super::Context;
use super::community_graph::communities;
use super::population::Population;
use crate::local_search::LocalSearch;
use crate::rng::Rng;
use crate::search::Stop;
use std::str::FromStr;

/// Stagnant generations after which the v3 community step runs, matching
/// `noImprovBRKGA > 10` in RKO 3.0 `Program/src/mh/BRKGA_CS.h`.
pub const STAGNATION_LIMIT: usize = 10;

/// Number of representatives refined by RVND, matching `if (i < 5)` in RKO 3.0 BRKGA_CS.h.
pub const REFINEMENT_CAP: usize = 5;

/// Maximum label propagation passes of the v3 rule, matching `maxIter = 100` in RKO 3.0.
pub const LABEL_PASSES: usize = 100;

/// Community schedule of BRKGA-CS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CommunityRule {
    /// Legacy schedule: every tenth stagnant generation, NM beyond the first representative.
    #[default]
    Legacy,
    /// RKO 3.0 schedule: after each improvement or more than ten stagnant generations, with
    /// RVND limited to the first five representatives.
    V3,
}

impl CommunityRule {
    /// Edge predicate and weight of a chromosome pair under this schedule.
    ///
    /// # Arguments
    ///
    /// * `correlation` - Pearson correlation of the pair.
    /// * `sigma` - Correlation threshold.
    ///
    /// # Returns
    ///
    /// `Some(weight)` when the pair is joined: `|r|` when `|r| >= sigma` under `Legacy`, and the
    /// signed `r` when `r > sigma` under `V3` (as `IC()` in RKO 3.0 `BRKGA_CS.h`); otherwise `None`.
    pub(super) fn edge_weight(self, correlation: f64, sigma: f64) -> Option<f64> {
        match self {
            Self::Legacy => (correlation.abs() >= sigma).then_some(correlation.abs()),
            Self::V3 => (correlation > sigma).then_some(correlation),
        }
    }
}

impl FromStr for CommunityRule {
    type Err = String;

    /// Parses the `[run] brkga_cs_community` policy name.
    ///
    /// # Arguments
    ///
    /// * `value` - Policy name, `legacy` or `v3`.
    ///
    /// # Returns
    ///
    /// The parsed rule.
    ///
    /// # Errors
    ///
    /// Returns a message naming the unknown policy.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "legacy" => Ok(Self::Legacy),
            "v3" => Ok(Self::V3),
            other => Err(format!("unknown BRKGA-CS community rule: {other}")),
        }
    }
}

/// Representatives of the best `elite` ranked chromosomes: the best-ranked member of each
/// community, in rank order.
///
/// # Arguments
///
/// * `population` - Ranked population.
/// * `slots` - Slots of the `elite` best-ranked chromosomes, best first.
/// * `sigma` - Minimum absolute Pearson correlation for an edge.
/// * `rng` - Random stream for label propagation.
///
/// # Returns
///
/// Node indices into `slots` of the representatives, ascending.
fn v3_representatives(
    population: &Population,
    slots: &[usize],
    sigma: f64,
    rng: &mut Rng,
) -> Vec<usize> {
    communities(
        population,
        slots,
        CommunityRule::V3,
        sigma,
        LABEL_PASSES,
        rng,
    )
    .iter()
    .map(|members| members[0])
    .collect()
}

/// Randomizes the elite chromosomes whose rank is not a representative and re-evaluates them.
///
/// # Arguments
///
/// * `population` - Ranked population whose non-representative elite slots are updated in place.
/// * `slots` - Population slots of the elite chromosomes, best first.
/// * `representatives` - Ranks within `slots` of the representatives, which are skipped.
/// * `rhoe` - Probability that each gene is kept from the parent.
/// * `context` - Search context supplying the evaluator and random stream.
///
/// # Returns
///
/// `Ok(())` once every non-representative elite has been re-evaluated.
///
/// # Errors
///
/// Returns the `Stop` raised by the evaluator when the search must end.
fn randomize_non_representatives(
    population: &mut Population,
    slots: &[usize],
    representatives: &[usize],
    rhoe: f64,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    for (rank, &slot) in slots.iter().enumerate() {
        if representatives.contains(&rank) {
            continue;
        }
        for value in population.slot_mut(slot) {
            if context.rng.f64() > rhoe {
                *value = context.rng.f64();
            }
        }
        population.costs[slot] = context.search.eval(population.slot(slot))?;
    }
    Ok(())
}

/// Runs one RKO 3.0 community step on a ranked population: randomizes the non-representative
/// elites, then applies RVND to the first `REFINEMENT_CAP` representatives. Only the caller's
/// leader publication after the step reaches the pool, so intermediate improvements inside the
/// step are not published individually (a documented difference from the reference).
///
/// # Arguments
///
/// * `population` - Ranked population; its elite slots are updated in place.
/// * `elite` - Number of elite slots to cluster.
/// * `sigma` - Minimum absolute Pearson correlation for an edge.
/// * `rhoe` - Probability that a non-representative keeps each gene.
/// * `local` - Local-search state reused across calls.
/// * `context` - Search context supplying the evaluator, pool and random stream.
///
/// # Returns
///
/// `Ok(())` once the step has finished; the caller must rank the population again.
///
/// # Errors
///
/// Returns the `Stop` raised by an evaluation or local search when the budget or cancellation
/// ends the search.
pub(super) fn refine(
    population: &mut Population,
    elite: usize,
    sigma: f64,
    rhoe: f64,
    local: &mut LocalSearch,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let slots: Vec<usize> = population.order[..elite].to_vec();
    let representatives: Vec<usize> = v3_representatives(population, &slots, sigma, context.rng);
    randomize_non_representatives(population, &slots, &representatives, rhoe, context)?;
    let mut refined = vec![0.0; population.n];
    for &rank in representatives.iter().take(REFINEMENT_CAP) {
        let slot = slots[rank];
        refined.copy_from_slice(population.slot(slot));
        let cost = local.rvnd(
            &mut refined,
            population.costs[slot],
            context.strategy,
            context.search,
            context.pool,
            context.rng,
        )?;
        population.slot_mut(slot).copy_from_slice(&refined);
        population.costs[slot] = cost;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::pool::Pool;
    use crate::problem::Problem;
    use crate::search::Search;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    #[test]
    fn default_rule_is_legacy_and_parses_both_names() {
        assert_eq!(CommunityRule::default(), CommunityRule::Legacy);
        assert_eq!("legacy".parse::<CommunityRule>(), Ok(CommunityRule::Legacy));
        assert_eq!("v3".parse::<CommunityRule>(), Ok(CommunityRule::V3));
        assert!("v2".parse::<CommunityRule>().is_err());
    }

    struct Weighted {
        weights: Vec<f64>,
    }

    impl Problem for Weighted {
        fn dimension(&self) -> usize {
            self.weights.len()
        }

        fn evaluate(&self, keys: &[f64]) -> f64 {
            keys.iter()
                .zip(&self.weights)
                .map(|(key, weight)| key * weight)
                .sum()
        }
    }

    pub(crate) fn make_context<'a, 'b>(
        search: &'a mut Search<'b>,
        pool: &'a Pool,
        rng: &'a mut Rng,
    ) -> Context<'a, 'b> {
        Context {
            search,
            pool,
            rng,
            source: 0,
            strategy: 1,
            progress_schedule: false,
            binary_epoch_reward: false,
            improvement_schedule: false,
            pso_ring_topology: false,
            ga_generation: Default::default(),
            candidate_intensification: Default::default(),
            sa_t0_auto: false,
            shaker: crate::operators::Shaker::new(crate::operators::ShakeMoves::Classic),
            boundary: crate::boundary::Boundary::Reject,
            ils_acceptance: crate::mh::ils::IlsAcceptance::Strict,
            vns_options: crate::mh::vns::VnsOptions::default(),
            grasp_construction: crate::mh::grasp_rcl::GraspConstruction::Legacy,
            pso_motion: crate::mh::pso::PsoMotionOptions::default(),
            relative_temperature: false,
            brkga_cs_community: CommunityRule::V3,
            pso_stagnation_restart: false,
            brkga_options: crate::mh::brkga::BrkgaOptions::default(),
            de_options: crate::mh::de::DeOptions::default(),
            ipr_options: crate::mh::ipr::IprOptions::default(),
            nm_exchange: crate::nm_exchange::NmExchangeGate::new(
                0,
                crate::nm_exchange::NmExchangeOptions::default(),
            ),
            sa_cycle: crate::mh::sa_cycle::SaCycleOptions::default(),
        }
    }

    fn synthetic_population(communities: usize, members: usize) -> Population {
        let n = 2 * communities;
        let mut population = Population::new(n, communities * members);
        for community in 0..communities {
            for member in 0..members {
                let row = population.slot_mut(community * members + member);
                row.fill(0.5);
                row[2 * community] = 0.9 + 0.01 * member as f64;
                row[2 * community + 1] = 0.1 + 0.01 * member as f64;
            }
        }
        let costs: Vec<f64> = (0..communities * members).map(|slot| slot as f64).collect();
        population.costs = costs;
        population.rank(communities * members);
        population
    }

    fn expected_representatives(population: &Population, elite: usize, seed: u64) -> Vec<usize> {
        let slots: Vec<usize> = population.order[..elite].to_vec();
        communities(
            population,
            &slots,
            CommunityRule::V3,
            0.6,
            LABEL_PASSES,
            &mut Rng::new(seed),
        )
        .iter()
        .map(|members| slots[members[0]])
        .collect()
    }

    #[test]
    fn synthetic_communities_exceed_the_refinement_cap() {
        let population = synthetic_population(6, 2);
        let representatives = expected_representatives(&population, 12, 5);
        assert_eq!(representatives.len(), 6);
        assert!(representatives.len() > REFINEMENT_CAP);
    }

    #[test]
    fn anti_correlated_pairs_split_under_v3_and_join_under_legacy() {
        let mut population = Population::new(4, 2);
        population
            .slot_mut(0)
            .copy_from_slice(&[0.1, 0.2, 0.3, 0.4]);
        population
            .slot_mut(1)
            .copy_from_slice(&[0.4, 0.3, 0.2, 0.1]);
        let slots = [0, 1];
        assert_eq!(CommunityRule::V3.edge_weight(-1.0, 0.6), None);
        assert_eq!(CommunityRule::Legacy.edge_weight(-1.0, 0.6), Some(1.0));
        let v3 = communities(
            &population,
            &slots,
            CommunityRule::V3,
            0.6,
            LABEL_PASSES,
            &mut Rng::new(2),
        );
        let legacy = communities(
            &population,
            &slots,
            CommunityRule::Legacy,
            0.6,
            LABEL_PASSES,
            &mut Rng::new(2),
        );
        assert_eq!(v3.len(), 2);
        assert_eq!(legacy.len(), 1);
    }

    #[test]
    fn positively_correlated_pairs_join_under_v3() {
        let mut population = Population::new(4, 2);
        population
            .slot_mut(0)
            .copy_from_slice(&[0.1, 0.2, 0.3, 0.4]);
        population
            .slot_mut(1)
            .copy_from_slice(&[0.2, 0.4, 0.6, 0.8]);
        let groups = communities(
            &population,
            &[0, 1],
            CommunityRule::V3,
            0.6,
            LABEL_PASSES,
            &mut Rng::new(2),
        );
        assert_eq!(groups, vec![vec![0, 1]]);
        assert_eq!(CommunityRule::V3.edge_weight(0.6, 0.6), None);
        assert_eq!(CommunityRule::V3.edge_weight(0.9, 0.6), Some(0.9));
    }

    #[test]
    fn constant_chromosomes_form_singleton_communities_and_ordering_is_reproducible() {
        let mut population = synthetic_population(6, 2);
        population.slot_mut(0).fill(0.5);
        let slots: Vec<usize> = (0..12).collect();
        let first = communities(
            &population,
            &slots,
            CommunityRule::V3,
            0.6,
            LABEL_PASSES,
            &mut Rng::new(1),
        );
        let second = communities(
            &population,
            &slots,
            CommunityRule::V3,
            0.6,
            LABEL_PASSES,
            &mut Rng::new(1),
        );
        assert!(first.iter().any(|group| group == &vec![0]));
        assert_eq!(first, second);
        assert_eq!(
            expected_representatives(&population, 12, 1).len(),
            first.len()
        );
    }

    fn run_refine(
        population: &mut Population,
        weights: Vec<f64>,
        rhoe: f64,
        seed: u64,
        budget: Option<u64>,
        cancelled: bool,
    ) -> (Result<(), Stop>, u64) {
        let problem = Weighted { weights };
        let cancel = AtomicBool::new(cancelled);
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0);
        if let Some(limit) = budget {
            search = search.with_max_evaluations(limit);
        }
        let pool = Pool::new(8);
        let mut rng = Rng::new(seed);
        let mut local = LocalSearch::new();
        let result = {
            let mut context = make_context(&mut search, &pool, &mut rng);
            refine(population, 12, 0.6, rhoe, &mut local, &mut context)
        };
        (result, search.evaluations())
    }

    #[test]
    fn refine_limits_rvnd_and_preserves_representatives_beyond_the_cap() {
        let weights: Vec<f64> = (0..12).map(|gene| 1.0 + gene as f64).collect();
        let problem = Weighted {
            weights: weights.clone(),
        };
        let mut population = synthetic_population(6, 2);
        let costs: Vec<f64> = (0..12)
            .map(|slot| problem.evaluate(population.slot(slot)))
            .collect();
        population.costs = costs;
        population.rank(12);
        let representatives = expected_representatives(&population, 12, 5);
        let before_keys = population.keys.clone();
        let before_costs = population.costs.clone();

        let (result, _) = run_refine(&mut population, weights, 1.0, 5, None, false);
        assert!(result.is_ok());

        for &slot in &representatives[REFINEMENT_CAP..] {
            assert_eq!(
                population.slot(slot),
                &before_keys[slot * 12..(slot + 1) * 12]
            );
            assert_eq!(population.costs[slot], before_costs[slot]);
        }
        for &slot in &representatives[..REFINEMENT_CAP] {
            assert!(population.costs[slot] <= before_costs[slot]);
        }
        let non_representatives: Vec<usize> = (0..12)
            .filter(|slot| !representatives.contains(slot))
            .collect();
        for slot in non_representatives {
            assert_eq!(
                population.slot(slot),
                &before_keys[slot * 12..(slot + 1) * 12]
            );
            assert_eq!(
                population.costs[slot],
                problem.evaluate(population.slot(slot))
            );
        }
    }

    #[test]
    fn refine_randomizes_non_representatives_when_keep_probability_is_zero() {
        let mut population = synthetic_population(6, 2);
        let before_keys = population.keys.clone();
        let representatives = expected_representatives(&population, 12, 9);
        let (result, _) = run_refine(&mut population, vec![1.0; 12], 0.0, 9, None, false);
        assert!(result.is_ok());
        let changed = (0..12)
            .filter(|slot| !representatives.contains(slot))
            .all(|slot| population.slot(slot) != &before_keys[slot * 12..(slot + 1) * 12]);
        assert!(changed);
    }

    #[test]
    fn refine_stops_at_the_exact_evaluation_limit() {
        let mut population = synthetic_population(6, 2);
        let (result, evaluations) =
            run_refine(&mut population, vec![1.0; 12], 0.5, 4, Some(3), false);
        assert_eq!(result, Err(Stop::MaxEvaluations));
        assert_eq!(evaluations, 3);
    }

    #[test]
    fn refine_observes_cancellation_before_evaluating() {
        let mut population = synthetic_population(6, 2);
        let (result, evaluations) = run_refine(&mut population, vec![1.0; 12], 0.5, 4, None, true);
        assert_eq!(result, Err(Stop::Cancelled));
        assert_eq!(evaluations, 0);
    }
}
