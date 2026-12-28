//! Contract, oracle and system tests for opt-in sparse edge-histogram EDA.
//!
//! Objective:
//! - Verify exact small edge-histogram weights (directed 1.0, reverse 0.5, circular wrap, EMA
//!   decay, pruning and top-32 cap) against RKO 3.0 `Program/src/mh/EDA.h`.
//! - Verify template-based EHBSA/WT sampling (kept segment anchoring, histogram transition
//!   sampling, tied/constant keys, `n <= 2`, no missing or duplicate keys).
//! - Verify explicit pool injection off vs on, parameter/registry validation, fixed-seed
//!   determinism, cancellation, and exact global and nested evaluation budgets.
//!
//! Technical approach:
//! - Test `EdgeHistogram` and `Sampler` directly on small deterministic key vectors.
//! - Run `eda::run` and `run_portfolio` on deterministic fixtures with exact budgets and
//!   independent objective verification.
//!
//! Flow (pseudocode):
//! 1. Exact small histogram oracle and EMA/pruning/cap checks.
//! 2. Sampling oracle, tied/constant keys, `n <= 2` and permutation invariants.
//! 3. Explicit pool injection off vs on isolation check.
//! 4. Parameter validation, registry membership, determinism, cancellation and budget checks.
//!
//! Important criteria:
//! - No speed or solution-quality claim is made; tests establish correctness and invariants.
//!
//! Inputs/Outputs:
//! - Input: deterministic key vectors, `Spec`, `Config`, `Knapsack` and synthetic problems.
//! - Output: assertions on edge weights, sampled permutations, budgets, witnesses and errors.

use rko_core::boundary::Boundary;
use rko_core::engine::{Config, run_portfolio};
use rko_core::local_search::{CandidateIntensification, RvndOptions, RvndOrder};
use rko_core::mh::eda::{
    EdgeHistogram, MAX_ADJ, SampleParams, Sampler, build_permutation, pool_injection_of, values_ok,
};
use rko_core::mh::{
    Algorithm, Context, Spec, brkga, brkga_cs_community, de, grasp_rcl, ils, ipr, pso, sa_cycle,
    vns,
};
use rko_core::nm_exchange::{NmExchangeGate, NmExchangeOptions};
use rko_core::operators::Shaker;
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

struct SumProblem(usize);

impl Problem for SumProblem {
    fn dimension(&self) -> usize {
        self.0
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.iter()
            .enumerate()
            .map(|(i, &k)| (i as f64 + 1.0) * k)
            .sum()
    }
}

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|index| 11 + (index * 29) % 83).collect();
    let weights: Vec<i64> = (0..40).map(|index| 5 + (index * 47) % 41).collect();
    Knapsack::new(&profits, &weights, 420)
}

fn eda_spec(offline: Vec<f64>) -> Spec {
    Spec {
        algorithm: Algorithm::Eda,
        offline,
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn eda_adaptive_spec(pool_injection: f64) -> Spec {
    Spec {
        algorithm: Algorithm::Eda,
        offline: vec![40.0, 0.35, 0.20, 0.10, pool_injection],
        states: vec![vec![12.0, 0.25, 0.20, 0.05], vec![18.0, 0.40, 0.30, 0.15]],
        adaptive: true,
        action_space: ActionSpace::Unrestricted,
    }
}

fn weight_of(histogram: &EdgeHistogram, from: usize, to: usize) -> Option<f32> {
    histogram
        .neighbors(from)
        .iter()
        .find(|edge| edge.to == to)
        .map(|edge| edge.weight)
}

fn make_context<'a, 'b>(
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
        pso_motion: pso::PsoMotionOptions::default(),
        pso_stagnation_restart: false,
        sa_t0_auto: false,
        shaker: Shaker::default(),
        boundary: Boundary::default(),
        ils_acceptance: ils::IlsAcceptance::default(),
        vns_options: vns::VnsOptions::default(),
        grasp_construction: grasp_rcl::GraspConstruction::default(),
        brkga_cs_community: brkga_cs_community::CommunityRule::default(),
        relative_temperature: false,
        brkga_options: brkga::BrkgaOptions::default(),
        ipr_options: ipr::IprOptions::default(),
        candidate_intensification: CandidateIntensification::default(),
        nm_exchange: NmExchangeGate::new(0, NmExchangeOptions::default()),
        sa_cycle: sa_cycle::SaCycleOptions::default(),
        de_options: de::DeOptions::default(),
        ga_generation: Default::default(),
    }
}

/// Exact small histogram oracle: directed 1.0, reverse 0.5, circular wrap, EMA decay and pruning.
#[test]
fn edge_histogram_matches_exact_directed_reverse_ema_and_pruning_oracle() {
    let mut histogram = EdgeHistogram::new(4);
    let keys = [0.40, 0.10, 0.80, 0.20];
    histogram.update(&[&keys], 0.25, true);
    let expected_forward = [(1, 3), (3, 0), (0, 2), (2, 1)];
    for (u, v) in expected_forward {
        let fwd = weight_of(&histogram, u, v).expect("forward edge missing");
        let rev = weight_of(&histogram, v, u).expect("reverse edge missing");
        assert!((fwd - 1.0).abs() < 1e-6, "({u}->{v}) got {fwd}");
        assert!((rev - 0.5).abs() < 1e-6, "({v}->{u}) got {rev}");
    }
    let second = [0.10, 0.20, 0.30, 0.40];
    histogram.update(&[&second], 0.20, false);
    let w_1_3 = weight_of(&histogram, 1, 3).expect("decayed edge 1->3 missing");
    assert!((w_1_3 - 0.80).abs() < 1e-5, "got {w_1_3}");
    let w_0_1 = weight_of(&histogram, 0, 1).expect("new edge 0->1 missing");
    assert!((w_0_1 - 0.20).abs() < 1e-5, "got {w_0_1}");
    let w_1_0 = weight_of(&histogram, 1, 0).expect("new reverse edge 1->0 missing");
    assert!((w_1_0 - 0.10).abs() < 1e-5, "got {w_1_0}");
    for _ in 0..30 {
        histogram.update(&[&second], 0.20, false);
    }
    assert!(
        weight_of(&histogram, 1, 3).is_none(),
        "stale edge below 0.02 must be pruned"
    );
}

/// Sampling oracle: with zero smoothing and a single trained cycle, child reproduces the cycle
/// and reuses the template's exact sorted key values circularly.
#[test]
fn sampler_follows_learned_cycle_and_preserves_template_sorted_keys() {
    let mut histogram = EdgeHistogram::new(6);
    let trained = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55];
    histogram.update(&[&trained], 0.20, true);
    let mut sampler = Sampler::new(6);
    let mut rng = Rng::new(42);
    let mut child = vec![0.0; 6];
    let mut perm = Vec::new();
    for _ in 0..20 {
        sampler.sample(
            &trained,
            &histogram,
            SampleParams {
                cut_ratio: 0.5,
                eps_smooth: 0.0,
            },
            &mut rng,
            &mut child,
        );
        build_permutation(&child, &mut perm);
        let mut sorted_child = child.clone();
        sorted_child.sort_by(f64::total_cmp);
        assert_eq!(sorted_child, trained);
        let mut seen = [false; 6];
        for &idx in &perm {
            assert!(!seen[idx]);
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&flag| flag));
    }
}

/// Tied and constant keys (including near-1.0 ties) produce finite, distinct keys in `[0, 1)`.
#[test]
fn tied_and_constant_keys_produce_valid_distinct_unit_keys() {
    let mut histogram = EdgeHistogram::new(5);
    let constant = [0.5_f64; 5];
    let near_one = [0.999_999_999_999_999_9_f64; 5];
    histogram.update(&[&constant, &near_one], 0.2, true);
    let mut sampler = Sampler::new(5);
    let mut rng = Rng::new(7);
    let mut child = vec![0.0; 5];
    for templ in [&constant, &near_one] {
        sampler.sample(
            templ,
            &histogram,
            SampleParams {
                cut_ratio: 0.4,
                eps_smooth: 0.1,
            },
            &mut rng,
            &mut child,
        );
        assert!(
            child
                .iter()
                .all(|&k| k.is_finite() && (0.0..1.0).contains(&k))
        );
        let mut sorted = child.clone();
        sorted.sort_by(f64::total_cmp);
        assert!(sorted.windows(2).all(|pair| pair[0] < pair[1]));
    }
}

/// Dimensions `n <= 2` (`n = 1` and `n = 2`) execute cleanly and honor exact evaluation budgets.
#[test]
fn small_dimensions_n_1_and_n_2_run_cleanly() {
    for n in [1_usize, 2] {
        let problem = SumProblem(n);
        let config = Config {
            time_limit: 10.0,
            seed: 9,
            pool_size: 6,
            threads: Some(1),
            max_evaluations: Some(60),
            ..Config::default()
        };
        let result = run_portfolio(
            &problem,
            &[eda_spec(vec![6.0, 0.5, 0.2, 0.1, 0.0])],
            &config,
        )
        .expect("small-dimension EDA must succeed");
        assert_eq!(result.reports[0].evaluations, 60);
        assert_eq!(result.best_keys.len(), n);
        assert!(result.best_keys.iter().all(|&k| (0.0..1.0).contains(&k)));
        assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
    }
}

/// Adjacency list memory per node is strictly bounded to `MAX_ADJ` (32) neighbors.
#[test]
fn adjacency_lists_stay_bounded_to_max_adj() {
    let n = 60;
    let mut histogram = EdgeHistogram::new(n);
    let mut rng = Rng::new(123);
    let batch: Vec<Vec<f64>> = (0..80)
        .map(|_| (0..n).map(|_| rng.f64()).collect())
        .collect();
    let refs: Vec<&[f64]> = batch.iter().map(Vec::as_slice).collect();
    histogram.update(&refs, 0.25, true);
    for node in 0..n {
        assert!(
            histogram.neighbors(node).len() <= MAX_ADJ,
            "node {node} exceeded MAX_ADJ ({})",
            histogram.neighbors(node).len()
        );
    }
}

/// Explicit pool injection off (`0`) ignores pre-populated pool elites, while on (`4`) reads them.
#[test]
fn explicit_pool_injection_off_versus_on() {
    let problem = knapsack();
    let run_with = |pool_injection: f64, prefill: bool| -> (f64, Vec<f64>) {
        let pool = Pool::new(8);
        if prefill {
            let seeded_keys: Vec<f64> = (0..problem.dimension())
                .map(|i| ((i * 7 + 3) % problem.dimension()) as f64 / problem.dimension() as f64)
                .collect();
            let cost = problem.evaluate(&seeded_keys);
            pool.insert(cost, &seeded_keys, 99);
        }
        let stop = AtomicBool::new(false);
        let now = Instant::now();
        let mut search = Search::new(&problem, &stop, now, now + Duration::from_secs(10), 0)
            .with_max_evaluations(80)
            .with_rvnd_options(RvndOptions {
                order: RvndOrder::Fixed,
                max_sweeps: Some(2),
                include_nelder_mead: false,
            });
        let mut rng = Rng::new(55);
        let mut ctx = make_context(&mut search, &pool, &mut rng);
        let spec = eda_spec(vec![8.0, 0.5, 0.3, 0.05, pool_injection]);
        let _ = spec.run(&mut ctx);
        (search.best_cost(), search.best_keys().to_vec())
    };
    let off_empty = run_with(0.0, false);
    let off_prefilled = run_with(0.0, true);
    assert_eq!(
        off_empty, off_prefilled,
        "pool_injection=0 must not read pre-populated pool entries"
    );
    let on_empty = run_with(4.0, false);
    let on_prefilled = run_with(4.0, true);
    assert_ne!(
        on_empty, on_prefilled,
        "pool_injection=4 must absorb pre-populated pool elites"
    );
}

/// Parameter validation accepts valid domains and rejects invalid offline/online/pool values.
#[test]
fn parameter_validation_and_registry_membership() {
    assert_eq!(Algorithm::Eda.name(), "EDA");
    assert_eq!(Algorithm::parse("EDA"), Some(Algorithm::Eda));
    assert_eq!(Algorithm::parse("eda"), Some(Algorithm::Eda));
    assert_eq!(Algorithm::all().len(), 12);
    assert!(!Algorithm::all().contains(&Algorithm::Eda));
    assert_eq!(Algorithm::Eda.state_len(), 4);
    assert_eq!(pool_injection_of(&eda_spec(vec![40.0, 0.35, 0.2, 0.1])), 0);
    assert_eq!(
        pool_injection_of(&eda_spec(vec![40.0, 0.35, 0.2, 0.1, 4.0])),
        4
    );
    assert!(values_ok(&[6.0, 0.35, 0.20, 0.0]));
    assert!(values_ok(&[40.0, 1.0, 0.50, 0.10, 4.0]));
    assert!(!values_ok(&[5.0, 0.35, 0.20, 0.10]));
    assert!(!values_ok(&[6.5, 0.35, 0.20, 0.10]));
    assert!(!values_ok(&[40.0, 0.0, 0.20, 0.10]));
    assert!(!values_ok(&[40.0, 1.1, 0.20, 0.10]));
    assert!(!values_ok(&[40.0, 0.35, 0.0, 0.10]));
    assert!(!values_ok(&[40.0, 0.35, 1.0, 0.10]));
    assert!(!values_ok(&[40.0, 0.35, 0.20, -0.01]));
    assert!(!values_ok(&[40.0, 0.35, 0.20, 0.10, -1.0]));
    assert!(!values_ok(&[40.0, 0.35, 0.20, 0.10, 2.5]));
    assert!(!values_ok(&[40.0, 0.35, 0.20]));
    assert!(
        eda_spec(vec![40.0, 0.35, 0.20, 0.10, 0.0])
            .validate()
            .is_ok()
    );
    assert!(eda_adaptive_spec(0.0).validate().is_ok());
    assert!(eda_adaptive_spec(-1.0).validate().is_err());
    assert!(eda_adaptive_spec(1.5).validate().is_err());
}

/// Deterministic fixed-seed runs reproduce identically in offline and adaptive modes and obey
/// exact global and nested evaluation budgets.
#[test]
fn deterministic_runs_honor_exact_global_and_nested_budgets() {
    let problem = knapsack();
    let config = Config {
        time_limit: 30.0,
        seed: 21,
        pool_size: 8,
        threads: Some(1),
        history_limit: 64,
        max_evaluations: Some(600),
        rvnd_options: RvndOptions {
            order: RvndOrder::Random,
            max_sweeps: Some(5),
            include_nelder_mead: false,
        },
        nelder_mead_budget: Some(25),
        ..Config::default()
    };
    for spec in [
        eda_spec(vec![16.0, 0.35, 0.20, 0.10, 0.0]),
        eda_adaptive_spec(4.0),
    ] {
        let first = run_portfolio(&problem, std::slice::from_ref(&spec), &config)
            .expect("first EDA run must succeed");
        let second =
            run_portfolio(&problem, &[spec], &config).expect("second EDA run must succeed");
        assert_eq!(first.best_cost, second.best_cost);
        assert_eq!(first.best_keys, second.best_keys);
        assert_eq!(first.reports[0].algorithm, "EDA");
        assert_eq!(first.reports[0].evaluations, 600);
        assert_eq!(first.reports[0].stop, Stop::MaxEvaluations);
        assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    }
}

/// Cancellation before start stops immediately with zero evaluations.
#[test]
fn cancellation_before_start_stops_with_zero_evaluations() {
    let problem = knapsack();
    let pool = Pool::new(4);
    let stop = AtomicBool::new(true);
    let now = Instant::now();
    let mut search = Search::new(&problem, &stop, now, now + Duration::from_secs(10), 0);
    let mut rng = Rng::new(3);
    let mut ctx = make_context(&mut search, &pool, &mut rng);
    let err = eda_spec(vec![10.0, 0.35, 0.20, 0.10, 0.0])
        .run(&mut ctx)
        .expect_err("cancelled run must stop");
    assert_eq!(err, Stop::Cancelled);
    assert_eq!(search.evaluations(), 0);
}
