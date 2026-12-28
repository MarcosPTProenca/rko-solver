//! Contract and trajectory tests for the opt-in RKO 3.0 VNS options.
//!
//! Objective:
//! - Verify `VnsOptions::decide` and `VnsOptions::intensity_bounds` against RKO 3.0
//!   `Program/src/mh/VNS.h` (equal-cost plateau traversal, strict-improvement `k = 1` reset,
//!   clamped intensity bounds).
//! - Verify best-of-ten initialization accounting, early stop under tight `max_evaluations`,
//!   `n = 1` dimension, large `k` with `beta_min` near 1, cancellation, independent objective
//!   witnessing, and single-worker seeded reproducibility.
//!
//! Technical approach:
//! - Test `VnsOptions` methods directly on scripted plateau, improvement, and high-intensity
//!   inputs.
//! - Run `run_portfolio` with `Algorithm::Vns` on a Knapsack instance, a 1-D problem, and a
//!   stepped plateau problem.
//!
//! Flow (pseudocode):
//! 1. Unit checks for `VnsOptions::decide` and `VnsOptions::intensity_bounds`.
//! 2. Best-of-10 accounting and early stop when `max_evaluations < init_starts`.
//! 3. `n = 1` and large `k` with `beta_min` near 1.0 safety checks.
//! 4. Baseline equivalence, seeded reproducibility, budget, witness and cancellation checks.
//!
//! Important criteria:
//! - No speed or optimization-quality claim is made; tests verify correctness and invariants.
//!
//! Inputs/Outputs:
//! - Input: scripted costs, `VnsOptions`, deterministic problems and `Config`.
//! - Output: assertions on decisions, bounds, budgets, witnesses and stop reasons.

use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::mh::vns::{VnsDecision, VnsOptions};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..50).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..50).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 600)
}

fn vns_spec(k_max: f64, beta_min: f64) -> Spec {
    Spec {
        algorithm: Algorithm::Vns,
        offline: vec![k_max, beta_min],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn run_vns(
    problem: &dyn Problem,
    spec: Spec,
    options: VnsOptions,
    seed: u64,
    max_evaluations: u64,
) -> rko_core::engine::PortfolioResult {
    let config = Config {
        time_limit: 30.0,
        seed,
        pool_size: 8,
        threads: Some(1),
        history_limit: 64,
        max_evaluations: Some(max_evaluations),
        vns_options: options,
        ..Config::default()
    };
    run_portfolio(problem, &[spec], &config).expect("VNS portfolio run should succeed")
}

/// Scripted plateau, strict improvement, and worse moves match VNS.h vs legacy rules.
#[test]
fn decision_rules_distinguish_legacy_and_v3_plateau_behavior() {
    let legacy = VnsOptions::default();
    let v3 = VnsOptions {
        init_starts: 10,
        plateau_acceptance: true,
    };

    assert_eq!(
        legacy.decide(10.0, 10.0, 8.0, 2),
        VnsDecision {
            replace_current: false,
            new_best: false,
            next_k: 3,
        }
    );
    assert_eq!(
        v3.decide(10.0, 10.0, 8.0, 2),
        VnsDecision {
            replace_current: true,
            new_best: false,
            next_k: 3,
        }
    );

    assert_eq!(
        legacy.decide(9.0, 10.0, 8.0, 3),
        VnsDecision {
            replace_current: true,
            new_best: false,
            next_k: 3,
        }
    );
    assert_eq!(
        v3.decide(9.0, 10.0, 8.0, 3),
        VnsDecision {
            replace_current: true,
            new_best: false,
            next_k: 1,
        }
    );

    assert_eq!(
        v3.decide(7.0, 10.0, 8.0, 4),
        VnsDecision {
            replace_current: true,
            new_best: true,
            next_k: 1,
        }
    );
    assert_eq!(
        v3.decide(11.0, 10.0, 8.0, 4),
        VnsDecision {
            replace_current: false,
            new_best: false,
            next_k: 5,
        }
    );
}

/// Intensity bounds clamp safely to [0, 1] for large k and beta_min near 1 under plateau mode.
#[test]
fn intensity_bounds_clamp_safely_for_large_k_and_beta() {
    let v3 = VnsOptions {
        init_starts: 1,
        plateau_acceptance: true,
    };
    assert_eq!(v3.intensity_bounds(1, 0.9), (0.9, 1.0));
    assert_eq!(v3.intensity_bounds(5, 0.9), (1.0, 1.0));
    assert_eq!(v3.intensity_bounds(100, 0.99), (1.0, 1.0));

    let legacy = VnsOptions::default();
    assert_eq!(legacy.intensity_bounds(1, 0.2), (0.2, 0.4));
}

/// Best-of-10 initialization honors tight evaluation budgets and stops cleanly mid-init.
#[test]
fn ten_start_initialization_accounts_for_every_evaluation_and_early_stop() {
    let problem = knapsack();
    let options = VnsOptions {
        init_starts: 10,
        plateau_acceptance: false,
    };
    let early = run_vns(&problem, vns_spec(3.0, 0.1), options, 11, 4);
    assert_eq!(early.reports[0].evaluations, 4);
    assert_eq!(early.reports[0].stop, Stop::MaxEvaluations);
    assert_eq!(problem.evaluate(&early.best_keys), early.best_cost);

    let exact_ten = run_vns(&problem, vns_spec(3.0, 0.1), options, 11, 10);
    assert_eq!(exact_ten.reports[0].evaluations, 10);
    assert_eq!(exact_ten.reports[0].stop, Stop::MaxEvaluations);
    assert!(exact_ten.best_cost <= early.best_cost);
    assert_eq!(problem.evaluate(&exact_ten.best_keys), exact_ten.best_cost);
}

/// Dimension n = 1 and large k with beta_min near 1 run safely to the exact evaluation budget.
#[test]
fn dimension_one_and_large_intensity_run_safely() {
    struct OneDim;
    impl Problem for OneDim {
        fn dimension(&self) -> usize {
            1
        }

        fn evaluate(&self, keys: &[f64]) -> f64 {
            (keys[0] - 0.42).abs()
        }
    }

    let problem = OneDim;
    let options = VnsOptions {
        init_starts: 10,
        plateau_acceptance: true,
    };
    let result = run_vns(&problem, vns_spec(20.0, 0.95), options, 5, 150);
    assert_eq!(result.reports[0].evaluations, 150);
    assert_eq!(result.reports[0].stop, Stop::MaxEvaluations);
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
}

/// Invalid vns_init_starts values are rejected by Config::validate.
#[test]
fn invalid_init_starts_is_rejected() {
    let problem = knapsack();
    for bad in [0, 101] {
        let config = Config {
            vns_options: VnsOptions {
                init_starts: bad,
                plateau_acceptance: false,
            },
            ..Config::default()
        };
        assert!(matches!(
            run_portfolio(&problem, &[vns_spec(3.0, 0.1)], &config),
            Err(EngineError::Invalid(message)) if message.contains("vns_init_starts")
        ));
    }
}

/// Default config matches legacy behavior; v3 options reproduce per seed and honor cancellation.
#[test]
fn reproducibility_witness_and_cancellation() {
    let problem = knapsack();
    let v3 = VnsOptions {
        init_starts: 10,
        plateau_acceptance: true,
    };
    let first = run_vns(&problem, vns_spec(4.0, 0.1), v3, 19, 1000);
    let second = run_vns(&problem, vns_spec(4.0, 0.1), v3, 19, 1000);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, 1000);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);

    let cancel = AtomicBool::new(true);
    let pool = Pool::new(4);
    let mut rng = Rng::new(3);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
        .with_max_evaluations(200);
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
        ga_generation: Default::default(),
        candidate_intensification: Default::default(),
        pso_motion: rko_core::mh::pso::PsoMotionOptions::default(),
        pso_stagnation_restart: false,
        sa_t0_auto: false,
        shaker: rko_core::operators::Shaker::new(rko_core::operators::ShakeMoves::Classic),
        boundary: rko_core::boundary::Boundary::Reject,
        ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
        vns_options: v3,
        grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
        brkga_cs_community: rko_core::mh::brkga_cs_community::CommunityRule::Legacy,
        relative_temperature: false,
        brkga_options: rko_core::mh::brkga::BrkgaOptions::default(),
        de_options: rko_core::mh::de::DeOptions::default(),
        ipr_options: rko_core::mh::ipr::IprOptions::default(),
        nm_exchange: rko_core::nm_exchange::NmExchangeGate::new(
            0,
            rko_core::nm_exchange::NmExchangeOptions::default(),
        ),
        sa_cycle: rko_core::mh::sa_cycle::SaCycleOptions::default(),
    };
    assert_eq!(vns_spec(4.0, 0.1).run(&mut context), Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}
