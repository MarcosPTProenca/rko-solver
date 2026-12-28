//! Contract and system tests for the opt-in Adaptive Tabu Search (TS).
//!
//! Objective:
//! - Verify the random-key move families, tabu memory, aspiration override, all-tabu fallback,
//!   tie breaking, small-dimension handling (`n = 1, 2`), segment weight update arithmetic,
//!   stagnation diversification, parameter validation, registry membership, cancellation, exact
//!   global and nested budgets, and seeded reproducibility against RKO 3.0 `Program/src/mh/TS.h`.
//!
//! Technical approach:
//! - Drive `TabuMemory`, `NeighborhoodSelection`, `MoveWeights` and `apply_move` directly with
//!   scripted trajectories and exact arithmetic checks.
//! - Run `run_portfolio` with `Algorithm::Ts` (both offline and online Q-learning modes) on a
//!   deterministic Knapsack fixture and on small/flat test problems.
//!
//! Flow (pseudocode):
//! 1. Scripted trajectory: worse-move acceptance, tabu expiry, aspiration, all-tabu fallback, ties.
//! 2. Move families and small `n` (`n = 1, 2`), tenure cap and neighborhood sizing.
//! 3. Exact 20-iteration segment weight update arithmetic and minimum weight clamping.
//! 4. Stagnation shaking and tabu memory reset.
//! 5. Parameter validation, registry membership, cancellation, global/nested budgets and seeding.
//!
//! Important criteria:
//! - No speed or optimization-quality claim is made; tests verify correctness and invariants.
//!
//! Inputs/Outputs:
//! - Input: scripted candidates, RNG seeds, parameter vectors, Knapsack and flat problems.
//! - Output: assertions on trajectories, weights, validation outcomes, budgets and incumbents.

use rko_core::engine::{Config, PortfolioResult, run_portfolio};
use rko_core::local_search::RvndOptions;
use rko_core::mh::ts::{
    MIN_WEIGHT, MoveKind, MoveWeights, NUM_MOVES, NeighborProposal, NeighborhoodSelection,
    REACTION, SCORE_APPLIED, SCORE_BEST, SCORE_BETTER, SEGMENT, TabuMemory, apply_move,
    effective_tenure, neighborhood_count, reflect_key, sort_key_order, values_ok,
};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

struct ConstantProblem {
    dimension: usize,
    value: f64,
}

impl Problem for ConstantProblem {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&self, _keys: &[f64]) -> f64 {
        self.value
    }
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..50).map(|index| 12 + (index * 29) % 83).collect();
    let weights: Vec<i64> = (0..50).map(|index| 6 + (index * 47) % 41).collect();
    Knapsack::new(&profits, &weights, 500)
}

fn ts_offline_spec(
    max_no_improvement: f64,
    tabu_tenure: f64,
    neighborhood_size: f64,
    beta_min: f64,
    beta_max: f64,
) -> Spec {
    Spec {
        algorithm: Algorithm::Ts,
        offline: vec![
            max_no_improvement,
            tabu_tenure,
            neighborhood_size,
            beta_min,
            beta_max,
        ],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn ts_online_spec(action_space: ActionSpace) -> Spec {
    let axes = vec![
        vec![500.0, 1000.0],
        vec![10.0, 20.0],
        vec![0.70, 0.80, 0.90],
        vec![0.05],
        vec![0.25],
    ];
    let states = QLearning::grid_states(&axes, |_| true);
    Spec {
        algorithm: Algorithm::Ts,
        offline: vec![1000.0, 20.0, 0.50, 0.05, 0.25],
        states,
        adaptive: true,
        action_space,
    }
}

fn run_ts(
    problem: &dyn Problem,
    spec: Spec,
    seed: u64,
    max_evaluations: u64,
    config_override: impl FnOnce(&mut Config),
) -> PortfolioResult {
    let mut config = Config {
        time_limit: 30.0,
        seed,
        pool_size: 8,
        threads: Some(1),
        history_limit: 64,
        max_evaluations: Some(max_evaluations),
        ..Config::default()
    };
    config_override(&mut config);
    run_portfolio(problem, &[spec], &config).expect("TS portfolio run should succeed")
}

/// Scripted trajectory verifies worse-move acceptance, tabu expiry, aspiration override,
/// all-tabu fallback and deterministic tie-breaking.
#[test]
fn scripted_trajectory_covers_tabu_aspiration_fallback_and_ties() {
    let mut tabu = TabuMemory::new(4);
    let mut sel = NeighborhoodSelection::new(4);
    let best_cost = 10.0;

    let propose = |keys: &'static [f64], cost: f64, changed: &'static [usize], kind: MoveKind| {
        NeighborProposal {
            keys,
            cost,
            changed,
            kind,
        }
    };

    sel.reset();
    sel.consider(
        propose(&[0.1, 0.2, 0.3, 0.4], 15.0, &[0], MoveKind::Mirror),
        false,
        best_cost,
    );
    sel.consider(
        propose(&[0.2, 0.2, 0.3, 0.4], 12.0, &[1], MoveKind::Reassign),
        false,
        best_cost,
    );
    sel.consider(
        propose(&[0.3, 0.2, 0.3, 0.4], 12.0, &[2], MoveKind::Insert),
        false,
        best_cost,
    );
    let chosen = sel.best().expect("admissible worse move must be accepted");
    assert_eq!(chosen.cost, 12.0);
    assert_eq!(chosen.kind, Some(MoveKind::Reassign));
    assert_eq!(chosen.changed, vec![1]);

    tabu.forbid(&chosen.changed, 1, 2);
    assert!(tabu.is_tabu(&[1], 1));
    assert!(tabu.is_tabu(&[1], 2));
    assert!(
        !tabu.is_tabu(&[1], 3),
        "tabu must expire at iteration + tenure"
    );

    sel.reset();
    let is_tabu_key1 = tabu.is_tabu(&[1], 2);
    assert!(is_tabu_key1);
    sel.consider(
        propose(&[0.9, 0.1, 0.3, 0.4], 9.5, &[1], MoveKind::Mirror),
        is_tabu_key1,
        best_cost,
    );
    sel.consider(
        propose(&[0.4, 0.2, 0.3, 0.4], 11.0, &[0], MoveKind::Swap),
        false,
        best_cost,
    );
    let aspired = sel.best().expect("aspiration must override tabu");
    assert_eq!(aspired.cost, 9.5);
    assert_eq!(aspired.kind, Some(MoveKind::Mirror));

    sel.reset();
    sel.consider(
        propose(&[0.1, 0.1, 0.1, 0.1], 14.0, &[1], MoveKind::Swap),
        true,
        best_cost,
    );
    sel.consider(
        propose(&[0.2, 0.2, 0.2, 0.2], 13.0, &[1], MoveKind::Insert),
        true,
        best_cost,
    );
    sel.consider(
        propose(&[0.3, 0.3, 0.3, 0.3], 13.0, &[1], MoveKind::Mirror),
        true,
        best_cost,
    );
    let fallback = sel
        .best()
        .expect("all-tabu iteration must pick best tabu neighbor");
    assert_eq!(fallback.cost, 13.0);
    assert_eq!(fallback.kind, Some(MoveKind::Insert));
}

/// Tenure cap and neighborhood size match `TS.h` formulas across small and larger dimensions.
#[test]
fn tenure_cap_and_neighborhood_count_match_reference() {
    assert_eq!(effective_tenure(20, 1), 1);
    assert_eq!(effective_tenure(20, 2), 1);
    assert_eq!(effective_tenure(20, 3), 1);
    assert_eq!(effective_tenure(20, 4), 1);
    assert_eq!(effective_tenure(20, 8), 2);
    assert_eq!(effective_tenure(20, 100), 20);
    assert_eq!(effective_tenure(50, 100), 25);
    assert_eq!(effective_tenure(0, 100), 0);

    assert_eq!(neighborhood_count(0.5, 1), 1);
    assert_eq!(neighborhood_count(0.5, 2), 1);
    assert_eq!(neighborhood_count(0.5, 3), 2);
    assert_eq!(neighborhood_count(0.7, 10), 7);
    assert_eq!(neighborhood_count(0.01, 1), 1);
}

/// All five move families keep keys in `[0, 1)` and handle `n = 1`, `n = 2` and larger `n`.
#[test]
fn all_five_move_families_handle_small_and_general_dimensions() {
    let mut rng = Rng::new(42);
    let mut order = Vec::new();
    let mut changed = Vec::new();
    for dimension in [1_usize, 2, 10] {
        let base: Vec<f64> = (0..dimension)
            .map(|i| (i as f64 + 0.25) / (dimension as f64 + 1.0))
            .collect();
        sort_key_order(&base, &mut order);
        for index in 0..NUM_MOVES {
            let kind = MoveKind::from_index(index);
            for _ in 0..25 {
                let mut keys = base.clone();
                apply_move(kind, &mut keys, &order, &mut rng, &mut changed);
                for &key in &keys {
                    assert!(
                        key.is_finite() && (0.0..1.0).contains(&key),
                        "move {kind:?} produced out-of-range key {key} for n={dimension}"
                    );
                }
                if dimension == 1 && kind == MoveKind::Block {
                    assert!(changed.is_empty());
                } else {
                    assert!(!changed.is_empty());
                }
                for &idx in &changed {
                    assert!(idx < dimension);
                }
            }
        }
    }
    assert!((reflect_key(-0.05) - 0.05).abs() < 1e-12);
    assert!((reflect_key(1.05) - 0.95).abs() < 1e-12);
    assert!((reflect_key(1.0) - 0.999_999).abs() < 1e-12);
    assert_eq!(reflect_key(0.0), 0.0);
}

/// Segment weight update applies exact exponential smoothing every 20 iterations and clamps at 0.05.
#[test]
fn move_weights_update_arithmetic_every_twenty_iterations() {
    let mut weights = MoveWeights::new();
    assert_eq!(weights.weights(), &[1.0; NUM_MOVES]);
    let num_neighbors = 10_usize;

    for iter in 1..SEGMENT {
        weights.record_use(MoveKind::Swap);
        weights.record_score(MoveKind::Swap, SCORE_BEST);
        weights.record_use(MoveKind::Insert);
        weights.record_score(MoveKind::Insert, SCORE_BETTER);
        weights.record_use(MoveKind::Mirror);
        weights.record_score(MoveKind::Mirror, SCORE_APPLIED);
        assert!(
            !weights.finish_iteration(num_neighbors),
            "weights must not update at iteration {iter}"
        );
        assert_eq!(weights.weights(), &[1.0; NUM_MOVES]);
    }

    weights.record_use(MoveKind::Swap);
    weights.record_score(MoveKind::Swap, SCORE_BEST);
    weights.record_use(MoveKind::Insert);
    weights.record_score(MoveKind::Insert, SCORE_BETTER);
    weights.record_use(MoveKind::Mirror);
    weights.record_score(MoveKind::Mirror, SCORE_APPLIED);
    weights.record_use(MoveKind::Block);
    assert!(weights.finish_iteration(num_neighbors));

    let expected_swap = (1.0 - REACTION) * 1.0 + REACTION * SCORE_BEST * num_neighbors as f64;
    let expected_insert = (1.0 - REACTION) * 1.0 + REACTION * SCORE_BETTER * num_neighbors as f64;
    let expected_block = (1.0 - REACTION) * 1.0;
    let expected_reassign = 1.0;
    let expected_mirror = (1.0 - REACTION) * 1.0 + REACTION * SCORE_APPLIED * num_neighbors as f64;

    let actual = weights.weights();
    assert!((actual[MoveKind::Swap.index()] - expected_swap).abs() < 1e-12);
    assert!((actual[MoveKind::Insert.index()] - expected_insert).abs() < 1e-12);
    assert!((actual[MoveKind::Block.index()] - expected_block).abs() < 1e-12);
    assert!((actual[MoveKind::Reassign.index()] - expected_reassign).abs() < 1e-12);
    assert!((actual[MoveKind::Mirror.index()] - expected_mirror).abs() < 1e-12);

    for _ in 0..40 {
        for _ in 0..SEGMENT {
            weights.record_use(MoveKind::Block);
            weights.finish_iteration(num_neighbors);
        }
    }
    assert!(
        (weights.weights()[MoveKind::Block.index()] - MIN_WEIGHT).abs() < 1e-12,
        "weight must clamp at MIN_WEIGHT"
    );
}

/// Stagnation shaking and tabu memory reset work cleanly on a flat landscape and small `n`.
#[test]
fn stagnation_diversification_and_small_dimensions_complete_cleanly() {
    for dimension in [1_usize, 2, 6] {
        let flat = ConstantProblem {
            dimension,
            value: 5.0,
        };
        let spec = ts_offline_spec(2.0, 4.0, 0.5, 0.1, 0.3);
        let result = run_ts(&flat, spec, 19, 80, |_| {});
        assert_eq!(result.reports[0].algorithm, "TS");
        assert_eq!(result.reports[0].evaluations, 80);
        assert_eq!(result.reports[0].stop, Stop::MaxEvaluations);
        assert_eq!(result.best_cost, 5.0);
        assert_eq!(result.best_keys.len(), dimension);
        assert!(result.best_keys.iter().all(|&k| (0.0..1.0).contains(&k)));
    }

    let mut tabu = TabuMemory::new(5);
    tabu.forbid(&[0, 2, 4], 10, 5);
    assert!(tabu.is_tabu(&[2], 12));
    tabu.clear();
    assert!(tabu.until().iter().all(|&v| v == 0));
    assert!(!tabu.is_tabu(&[2], 12));
}

/// Accepts valid offline/online vectors and rejects invalid parameter domains.
#[test]
fn parameter_validation_and_registry_membership() {
    assert_eq!(Algorithm::Ts.name(), "TS");
    assert_eq!(Algorithm::parse("TS"), Some(Algorithm::Ts));
    assert_eq!(Algorithm::parse("ts"), Some(Algorithm::Ts));
    assert_eq!(Algorithm::all().len(), 12);
    assert!(!Algorithm::all().contains(&Algorithm::Ts));
    assert_eq!(Algorithm::Ts.state_len(), 5);

    assert!(values_ok(&[1000.0, 20.0, 0.50, 0.05, 0.25]));
    assert!(values_ok(&[1.0, 0.0, 0.1, 0.0, 0.0]));
    assert!(!values_ok(&[1000.0, 20.0, 0.50, 0.05]));
    assert!(!values_ok(&[0.0, 20.0, 0.50, 0.05, 0.25]));
    assert!(!values_ok(&[1.5, 20.0, 0.50, 0.05, 0.25]));
    assert!(!values_ok(&[10.0, -1.0, 0.50, 0.05, 0.25]));
    assert!(!values_ok(&[10.0, 2.5, 0.50, 0.05, 0.25]));
    assert!(!values_ok(&[10.0, 5.0, 0.0, 0.05, 0.25]));
    assert!(!values_ok(&[10.0, 5.0, -0.5, 0.05, 0.25]));
    assert!(!values_ok(&[10.0, 5.0, 0.5, 0.30, 0.20]));
    assert!(!values_ok(&[10.0, 5.0, 0.5, -0.1, 0.25]));
    assert!(!values_ok(&[10.0, 5.0, 0.5, 0.05, 1.1]));
    assert!(!values_ok(&[10.0, 5.0, f64::NAN, 0.05, 0.25]));

    assert!(
        ts_offline_spec(1000.0, 20.0, 0.50, 0.05, 0.25)
            .validate()
            .is_ok()
    );
    assert!(
        ts_offline_spec(0.0, 20.0, 0.50, 0.05, 0.25)
            .validate()
            .is_err()
    );
    assert!(ts_online_spec(ActionSpace::Unrestricted).validate().is_ok());

    let mut empty_online = ts_online_spec(ActionSpace::Unrestricted);
    empty_online.states.clear();
    assert!(empty_online.validate().is_err());
}

/// Offline and adaptive TS respect exact global and nested budgets, witness and determinism.
#[test]
fn portfolio_runs_respect_budgets_witness_and_reproducibility() {
    let problem = knapsack();
    let offline = ts_offline_spec(100.0, 10.0, 0.5, 0.05, 0.25);
    let first = run_ts(&problem, offline.clone(), 7, 1500, |cfg| {
        cfg.rvnd_options = RvndOptions {
            max_sweeps: Some(4),
            ..RvndOptions::default()
        };
        cfg.nelder_mead_budget = Some(25);
    });
    let second = run_ts(&problem, offline, 7, 1500, |cfg| {
        cfg.rvnd_options = RvndOptions {
            max_sweeps: Some(4),
            ..RvndOptions::default()
        };
        cfg.nelder_mead_budget = Some(25);
    });
    assert_eq!(first.reports[0].algorithm, "TS");
    assert_eq!(first.reports[0].evaluations, 1500);
    assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);

    let online = ts_online_spec(ActionSpace::Unrestricted);
    let adaptive_a = run_ts(&problem, online.clone(), 13, 1200, |_| {});
    let adaptive_b = run_ts(&problem, online, 13, 1200, |_| {});
    assert_eq!(adaptive_a.reports[0].evaluations, 1200);
    assert_eq!(
        problem.evaluate(&adaptive_a.best_keys),
        adaptive_a.best_cost
    );
    assert_eq!(adaptive_a.best_cost, adaptive_b.best_cost);
    assert_eq!(adaptive_a.best_keys, adaptive_b.best_keys);
}

/// A cancellation flag raised before the run stops TS with zero evaluations.
#[test]
fn cancellation_before_start_stops_without_evaluations() {
    let problem = knapsack();
    let cancel = AtomicBool::new(true);
    let pool = Pool::new(4);
    let mut rng = Rng::new(3);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
        .with_max_evaluations(500);
    let mut context = Context {
        search: &mut search,
        pool: &pool,
        rng: &mut rng,
        source: 0,
        strategy: 1,
        progress_schedule: false,
        binary_epoch_reward: false,
        improvement_schedule: false,
        pso_ring_topology: false,
        pso_motion: rko_core::mh::pso::PsoMotionOptions::default(),
        pso_stagnation_restart: false,
        sa_t0_auto: false,
        shaker: rko_core::operators::Shaker::new(rko_core::operators::ShakeMoves::Classic),
        boundary: rko_core::boundary::Boundary::Reject,
        ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
        vns_options: rko_core::mh::vns::VnsOptions::default(),
        grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        relative_temperature: false,
        brkga_options: rko_core::mh::brkga::BrkgaOptions::default(),
        de_options: rko_core::mh::de::DeOptions::default(),
        ga_generation: Default::default(),
        candidate_intensification: Default::default(),
        ipr_options: rko_core::mh::ipr::IprOptions::default(),
        nm_exchange: rko_core::nm_exchange::NmExchangeGate::new(
            0,
            rko_core::nm_exchange::NmExchangeOptions::default(),
        ),
        sa_cycle: rko_core::mh::sa_cycle::SaCycleOptions::default(),
    };
    let stop = ts_offline_spec(1000.0, 20.0, 0.50, 0.05, 0.25).run(&mut context);
    assert_eq!(stop, Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}
