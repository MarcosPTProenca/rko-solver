//! Contract and system tests for the opt-in Enhanced Iterated Local Search (E-ILS).
//!
//! Objective:
//! - Verify the level schedule (levels, escalation after `nmax` failures, reset on improvement
//!   and after the last level) against RKO 3.0 `Program/src/mh/EILS.h`, including degenerate
//!   bounds and exact intensity values.
//! - Verify parameter validation, registry membership (selectable, absent from `Algorithm::all`),
//!   offline-only control, budget enforcement, independent objective witness, cancellation and
//!   seeded single-worker reproducibility through the public portfolio entry point.
//!
//! Technical approach:
//! - Drive `EilsSchedule` with scripted improvement sequences and compare every level against
//!   the closed-form intensity `beta_min + p * (beta_max - beta_min) / 4`.
//! - Run `run_portfolio` with `Algorithm::Eils` on the deterministic Knapsack fixture used by the
//!   ILS tests.
//!
//! Flow (pseudocode):
//! 1. Scripted schedule checks: escalation, reset, last-level wrap, degenerate bounds.
//! 2. Parameter and registry checks through `Algorithm`, `Spec::validate` and `values_ok`.
//! 3. System checks: exact budget, witness, cancellation, seeded reproducibility.
//!
//! Important criteria:
//! - No speed or optimization-quality claim is made; tests verify correctness and invariants.
//!
//! Inputs/Outputs:
//! - Input: scripted improvement sequences, parameter vectors, deterministic Knapsack, `Config`.
//! - Output: assertions on intensities, levels, validation outcomes, incumbents and budgets.

use rko_core::engine::{Config, run_portfolio};
use rko_core::mh::eils::{EilsSchedule, NUM_LEVELS, values_ok};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..50).map(|index| 12 + (index * 29) % 83).collect();
    let weights: Vec<i64> = (0..50).map(|index| 6 + (index * 47) % 41).collect();
    Knapsack::new(&profits, &weights, 500)
}

fn eils_spec(beta_min: f64, beta_max: f64, nmax: f64) -> Spec {
    Spec {
        algorithm: Algorithm::Eils,
        offline: vec![beta_min, beta_max, nmax],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn run_eils(
    problem: &dyn Problem,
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
        ..Config::default()
    };
    run_portfolio(problem, &[eils_spec(0.10, 0.40, 3.0)], &config)
        .expect("EILS portfolio run should succeed")
}

fn expected_beta(level: usize, beta_min: f64, beta_max: f64) -> f64 {
    beta_min + level as f64 * (beta_max - beta_min) / (NUM_LEVELS - 1) as f64
}

/// Five levels are exposed and the intensities span `[beta_min, beta_max]` at exact fractions.
#[test]
fn level_intensities_span_bounds_exactly() {
    assert_eq!(NUM_LEVELS, 5);
    let mut schedule = EilsSchedule::new(0.10, 0.50, 2);
    let mut seen = Vec::new();
    for _ in 0..NUM_LEVELS {
        seen.push(schedule.beta());
        schedule.record(false);
        schedule.record(false);
    }
    let expected = [0.10, 0.20, 0.30, 0.40, 0.50];
    for (actual, wanted) in seen.iter().zip(expected) {
        assert!((actual - wanted).abs() < 1e-12, "{actual} != {wanted}");
    }
}

/// The level increases only after `nmax` consecutive failures, not before.
#[test]
fn escalation_requires_nmax_consecutive_failures() {
    let mut schedule = EilsSchedule::new(0.10, 0.40, 3);
    schedule.record(false);
    schedule.record(false);
    assert_eq!(schedule.level(), 0);
    schedule.record(false);
    assert_eq!(schedule.level(), 1);
    assert!((schedule.beta() - 0.175).abs() < 1e-12);
}

/// An improvement at any level resets the level to the minimum and clears the failure count.
#[test]
fn improvement_resets_level_and_failure_count() {
    let mut schedule = EilsSchedule::new(0.10, 0.40, 2);
    for _ in 0..4 {
        schedule.record(false);
    }
    assert_eq!(schedule.level(), 2);
    schedule.record(false);
    schedule.record(true);
    assert_eq!(schedule.level(), 0);
    schedule.record(false);
    assert_eq!(
        schedule.level(),
        0,
        "failure count must restart after the reset"
    );
    schedule.record(false);
    assert_eq!(schedule.level(), 1);
}

/// Passing the last level restarts at the minimum intensity, after exactly `nmax` failures there.
#[test]
fn last_level_wraps_to_minimum_after_nmax_failures() {
    let nmax = 2;
    let mut schedule = EilsSchedule::new(0.10, 0.40, nmax);
    for level in 0..NUM_LEVELS - 1 {
        assert_eq!(schedule.level(), level);
        for _ in 0..nmax {
            schedule.record(false);
        }
    }
    assert_eq!(schedule.level(), NUM_LEVELS - 1);
    schedule.record(false);
    assert_eq!(schedule.level(), NUM_LEVELS - 1);
    schedule.record(false);
    assert_eq!(schedule.level(), 0);
    assert!((schedule.beta() - 0.10).abs() < 1e-12);
}

/// Equal bounds keep every level at one intensity, and nmax of one escalates on each failure.
#[test]
fn degenerate_bounds_and_unit_nmax_follow_the_schedule() {
    let mut flat = EilsSchedule::new(0.25, 0.25, 4);
    for _ in 0..40 {
        assert!((flat.beta() - 0.25).abs() < 1e-12);
        flat.record(false);
    }
    let mut unit = EilsSchedule::new(0.0, 1.0, 1);
    for level in 0..NUM_LEVELS {
        assert_eq!(unit.level(), level);
        assert!((unit.beta() - expected_beta(level, 0.0, 1.0)).abs() < 1e-12);
        unit.record(false);
    }
    assert_eq!(unit.level(), 0);
}

/// Zero `nmax` is clamped to one by the constructor, so escalation never stalls.
#[test]
fn zero_nmax_is_clamped_to_one() {
    let mut schedule = EilsSchedule::new(0.10, 0.20, 0);
    schedule.record(false);
    assert_eq!(schedule.level(), 1);
}

/// Accepts well-formed offline vectors and rejects out-of-domain or non-integer nmax values.
#[test]
fn offline_values_are_validated_strictly() {
    assert!(values_ok(&[0.0, 0.0, 1.0]));
    assert!(values_ok(&[0.10, 0.40, 3.0]));
    assert!(values_ok(&[0.5, 1.0, 7.0]));
    assert!(!values_ok(&[0.10, 0.40]));
    assert!(!values_ok(&[0.10, 0.40, 3.0, 1.0]));
    assert!(!values_ok(&[]));
    assert!(!values_ok(&[-0.1, 0.4, 3.0]));
    assert!(!values_ok(&[0.1, 1.2, 3.0]));
    assert!(!values_ok(&[0.4, 0.1, 3.0]));
    assert!(!values_ok(&[0.1, 0.4, 0.0]));
    assert!(!values_ok(&[0.1, 0.4, 2.5]));
    assert!(!values_ok(&[0.1, 0.4, f64::NAN]));
}

/// EILS is selectable by its canonical and lowercase-free name but absent from every default list.
#[test]
fn eils_is_selectable_but_not_in_default_enumeration() {
    assert_eq!(Algorithm::Eils.name(), "EILS");
    assert_eq!(Algorithm::parse("EILS"), Some(Algorithm::Eils));
    assert_eq!(Algorithm::parse("eils"), Some(Algorithm::Eils));
    assert_eq!(Algorithm::all().len(), 12);
    assert!(!Algorithm::all().contains(&Algorithm::Eils));
    assert_eq!(Algorithm::Eils.state_len(), 0);
}

/// Offline validation accepts a valid spec and refuses bad parameters and online control.
#[test]
fn spec_validation_refuses_unsupported_configurations() {
    assert!(eils_spec(0.10, 0.40, 3.0).validate().is_ok());
    assert!(eils_spec(0.40, 0.10, 3.0).validate().is_err());
    assert!(eils_spec(0.10, 0.40, 0.0).validate().is_err());
    let mut online = eils_spec(0.10, 0.40, 3.0);
    online.adaptive = true;
    online.states = vec![vec![0.10, 0.40, 3.0]];
    let error = online.validate().expect_err("online EILS must be rejected");
    assert!(error.contains("online"), "{error}");
}

/// The validated spec runs through the public entry point and reports the exact evaluation budget.
#[test]
fn portfolio_run_respects_exact_budget_and_witness() {
    let problem = knapsack();
    let result = run_eils(&problem, 7, 1500);
    assert_eq!(result.reports[0].algorithm, "EILS");
    assert_eq!(result.reports[0].evaluations, 1500);
    assert_eq!(result.reports[0].stop, Stop::MaxEvaluations);
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
    for window in result.reports[0].history.windows(2) {
        assert!(
            window[1].cost <= window[0].cost,
            "global incumbent worsened"
        );
    }
}

/// A fixed seed with one worker reproduces identical incumbents and histories.
#[test]
fn seeded_single_worker_runs_reproduce() {
    let problem = knapsack();
    let first = run_eils(&problem, 11, 1200);
    let second = run_eils(&problem, 11, 1200);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    let trace = |result: &rko_core::engine::PortfolioResult| -> Vec<(u64, f64)> {
        result.reports[0]
            .history
            .iter()
            .map(|point| (point.evaluations, point.cost))
            .collect()
    };
    assert_eq!(trace(&first), trace(&second));
}

/// A cancellation flag raised before the run stops it with zero evaluations.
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
    let stop = eils_spec(0.10, 0.40, 3.0).run(&mut context);
    assert_eq!(stop, Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}

/// Canonical names and parsing agree with the variant order used by the name and runner tables.
#[test]
fn canonical_names_and_parsing_agree_for_every_variant() {
    let expected = [
        "SA",
        "ILS",
        "VNS",
        "LNS",
        "BRKGA",
        "BRKGA_CS",
        "PSO",
        "GA",
        "GRASP",
        "IPR",
        "MultiStart",
        "DE",
        "EILS",
    ];
    let variants: Vec<Algorithm> = Algorithm::all()
        .into_iter()
        .chain([Algorithm::Eils])
        .collect();
    assert_eq!(variants.len(), expected.len());
    for (algorithm, name) in variants.into_iter().zip(expected) {
        assert_eq!(algorithm.name(), name);
        assert_eq!(Algorithm::parse(name), Some(algorithm));
    }
    assert_eq!(Algorithm::parse("multi-start"), Some(Algorithm::MultiStart));
    assert_eq!(Algorithm::parse("brkga-cs"), Some(Algorithm::BrkgaCs));
    assert_eq!(Algorithm::parse("unknown"), None);
}
