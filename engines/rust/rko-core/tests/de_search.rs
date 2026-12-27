//! Integration tests for opt-in RKO 3.0 differential evolution over random keys.
//!
//! Objective:
//! - Verify that DE is selectable by name, accepts only valid `(p, Cr, F)` vectors with
//!   `p >= 4`, and runs through `run_portfolio` with exact evaluation budgets on scalar and
//!   block-scored problems, in offline and adaptive modes.
//! - Verify seeded single-worker reproducibility, cancellation before any evaluation, the
//!   opt-in Metropolis and best-trial refinement options, and their rejection without a DE search.
//!
//! Technical approach:
//! - Run `run_portfolio` on a fixed Knapsack instance and on a block-scoring wrapper of the same
//!   instance, with offline and adaptive DE specs whose adaptive grid also varies `p`.
//! - Drive `Context` directly for the cancellation case with a pre-set cancel flag.
//!
//! Flow (pseudocode):
//! 1. Check name parsing, defaults and parameter-domain validation.
//! 2. Run offline and adaptive DE on scalar and batch problems and check exact budgets.
//! 3. Check reproducibility for every option combination with one worker.
//! 4. Check cancellation and the portfolio rule that binds the DE options to a DE search.
//!
//! Important criteria:
//! - Tests verify contracts, determinism and budget invariants; no quality or speed claim is made.
//!
//! Inputs/Outputs:
//! - Input: fixed Knapsack instance, DE and BRKGA specs and `DeOptions`.
//! - Output: assertions over costs, keys, evaluation counts, stop reasons and errors.

use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::mh::de::DeOptions;
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::{ActionSpace, QLearning};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

struct BlockScored {
    inner: Knapsack,
}

impl Problem for BlockScored {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.inner.evaluate(keys)
    }

    fn batch_size(&self) -> usize {
        8
    }
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|i| 10 + (i * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|i| 5 + (i * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 450)
}

fn de_spec(offline: [f64; 3], adaptive: bool) -> Spec {
    let axes = vec![vec![4.0, 12.0, 24.0], vec![0.4, 0.7], vec![0.5, 0.8]];
    Spec {
        algorithm: Algorithm::De,
        offline: offline.to_vec(),
        states: QLearning::grid_states(&axes, |_| true),
        adaptive,
        action_space: ActionSpace::Unrestricted,
    }
}

fn config_with(options: DeOptions, max_evaluations: u64, seed: u64) -> Config {
    Config {
        time_limit: 30.0,
        seed,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(max_evaluations),
        de_options: options,
        ..Config::default()
    }
}

const COMBINATIONS: [DeOptions; 4] = [
    DeOptions {
        metropolis: false,
        best_refinement: false,
    },
    DeOptions {
        metropolis: true,
        best_refinement: false,
    },
    DeOptions {
        metropolis: false,
        best_refinement: true,
    },
    DeOptions {
        metropolis: true,
        best_refinement: true,
    },
];

#[test]
fn de_parses_by_name_and_defaults_keep_every_option_off() {
    assert_eq!(Algorithm::parse("DE"), Some(Algorithm::De));
    assert_eq!(Algorithm::parse("de"), Some(Algorithm::De));
    assert_eq!(Algorithm::De.name(), "DE");
    assert_eq!(Config::default().de_options, DeOptions::default());
    assert!(!DeOptions::default().metropolis);
    assert!(!DeOptions::default().best_refinement);
}

#[test]
fn validation_requires_population_of_at_least_four_and_valid_rates() {
    assert!(de_spec([4.0, 0.5, 0.6], false).validate().is_ok());
    assert!(de_spec([3.0, 0.5, 0.6], false).validate().is_err());
    assert!(de_spec([4.5, 0.5, 0.6], false).validate().is_err());
    assert!(de_spec([10.0, 1.5, 0.6], false).validate().is_err());
    assert!(de_spec([10.0, 0.5, 0.0], false).validate().is_err());
    assert!(de_spec([10.0, 0.5, f64::NAN], false).validate().is_err());
    let mut adaptive = de_spec([10.0, 0.5, 0.6], true);
    adaptive.states.push(vec![2.0, 0.5, 0.6]);
    assert!(adaptive.validate().is_err());
}

#[test]
fn offline_and_adaptive_de_spend_the_exact_budget_on_scalar_and_block_problems() {
    let scalar = knapsack();
    let blocks = BlockScored { inner: knapsack() };
    let problems: [(&str, &dyn Problem); 2] = [("scalar", &scalar), ("blocks", &blocks)];
    for (label, problem) in problems {
        for adaptive in [false, true] {
            let spec = [de_spec([12.0, 0.5, 0.6], adaptive)];
            let result =
                run_portfolio(problem, &spec, &config_with(DeOptions::default(), 300, 21)).unwrap();
            let report = &result.reports[0];
            assert_eq!(report.evaluations, 300, "{label} adaptive={adaptive}");
            assert_eq!(report.stop, Stop::MaxEvaluations, "{label}");
            assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
            assert!(result.best_keys.iter().all(|key| (0.0..1.0).contains(key)));
        }
    }
}

#[test]
fn every_option_combination_is_seeded_reproducible_and_budgeted() {
    let problem = knapsack();
    let spec = [de_spec([12.0, 0.5, 0.6], false)];
    for options in COMBINATIONS {
        let first = run_portfolio(&problem, &spec, &config_with(options, 320, 33)).unwrap();
        let second = run_portfolio(&problem, &spec, &config_with(options, 320, 33)).unwrap();
        assert_eq!(first.reports[0].evaluations, 320, "{options:?}");
        assert_eq!(first.best_cost, second.best_cost, "{options:?}");
        assert_eq!(first.best_keys, second.best_keys, "{options:?}");
        assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    }
}

#[test]
fn default_options_match_explicit_legacy_settings() {
    let problem = knapsack();
    let spec = [de_spec([12.0, 0.5, 0.6], true)];
    let default_run =
        run_portfolio(&problem, &spec, &config_with(DeOptions::default(), 300, 9)).unwrap();
    let explicit = run_portfolio(
        &problem,
        &spec,
        &config_with(
            DeOptions {
                metropolis: false,
                best_refinement: false,
            },
            300,
            9,
        ),
    )
    .unwrap();
    assert_eq!(default_run.best_cost, explicit.best_cost);
    assert_eq!(default_run.best_keys, explicit.best_keys);
    assert_eq!(
        default_run.reports[0].evaluations,
        explicit.reports[0].evaluations
    );
}

#[test]
fn adaptive_population_resizes_keep_the_incumbent_and_the_budget() {
    let problem = knapsack();
    let spec = [de_spec([12.0, 0.5, 0.6], true)];
    for options in COMBINATIONS {
        let result = run_portfolio(&problem, &spec, &config_with(options, 500, 5)).unwrap();
        assert_eq!(result.reports[0].evaluations, 500);
        assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
    }
}

#[test]
fn cancellation_stops_de_before_any_evaluation() {
    let problem = knapsack();
    let pool = Pool::new(4);
    let cancel = AtomicBool::new(true);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0);
    let mut rng = Rng::new(7);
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
        ga_generation: Default::default(),
        candidate_intensification: Default::default(),
        ipr_options: rko_core::mh::ipr::IprOptions::default(),
        nm_exchange: rko_core::nm_exchange::NmExchangeGate::new(
            0,
            rko_core::nm_exchange::NmExchangeOptions::default(),
        ),
        sa_cycle: rko_core::mh::sa_cycle::SaCycleOptions::default(),
        de_options: DeOptions {
            metropolis: true,
            best_refinement: true,
        },
    };
    let spec = de_spec([12.0, 0.5, 0.6], false);
    assert_eq!(spec.run(&mut context), Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}

#[test]
fn de_options_are_rejected_without_a_de_search() {
    let problem = knapsack();
    let brkga = Spec {
        algorithm: Algorithm::Brkga,
        offline: vec![20.0, 0.20, 0.10, 0.70],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    };
    for options in COMBINATIONS.into_iter().skip(1) {
        let outcome = run_portfolio(
            &problem,
            std::slice::from_ref(&brkga),
            &config_with(options, 100, 1),
        );
        assert!(
            matches!(outcome, Err(EngineError::Invalid(ref message)) if message.contains("DE")),
            "{options:?}"
        );
    }
    let plain = run_portfolio(
        &problem,
        &[brkga],
        &config_with(DeOptions::default(), 100, 1),
    );
    assert!(plain.is_ok());
}

#[test]
fn de_rejects_population_below_four_before_running() {
    let problem = knapsack();
    let outcome = run_portfolio(
        &problem,
        &[de_spec([3.0, 0.5, 0.6], false)],
        &config_with(DeOptions::default(), 100, 1),
    );
    assert!(outcome.is_err());
}
