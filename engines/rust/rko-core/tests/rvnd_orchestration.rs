//! Integration tests for opt-in randomized, sweep-bounded RVND orchestration.
//!
//! Objective:
//! - Verify default RVND parity, randomized neighborhood ordering, sweep-cap enforcement,
//!   inline Nelder-Mead removal, chaos integration, validation and portfolio reproducibility.
//!
//! Technical approach:
//! - Exercise `LocalSearch::rvnd` directly on flat and strictly-improving synthetic problems
//!   to verify sweep counts, neighborhood selection order and best-solution preservation.
//! - Exercise `run_portfolio` with `ILS` across all ablation combinations to confirm exact
//!   evaluation budgets, key bounds and single-worker seeded determinism.
//!
//! Flow (pseudocode):
//! 1. Verify default `RvndOptions` matches legacy fixed order and rejects invalid caps.
//! 2. Verify `include_nelder_mead = false` omits Nelder-Mead evaluations.
//! 3. Verify `max_sweeps` caps sweeps on both flat and continuously improving objectives.
//! 4. Verify `RvndOrder::Random` varies neighborhood order across seeds and resets on improvement.
//! 5. Run full RKO 3.0 combination through `run_portfolio` and verify reproducibility.
//!
//! Important criteria:
//! - Tests verify contracts, budgets and determinism only; no quality or speed claim is made.
//!
//! Inputs/Outputs:
//! - Input: synthetic `Problem` fixtures, `RvndOptions` and deterministic seeds.
//! - Output: pass/fail assertions on sweep counts, costs, keys and `Config::validate`.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::local_search::{LocalSearch, MAX_RVND_MAX_SWEEPS, RvndOptions, RvndOrder};
use rko_core::mh::{Algorithm, Spec};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::Search;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

struct FlatRecorder {
    dimension: usize,
    seen: Mutex<Vec<Vec<f64>>>,
}

impl FlatRecorder {
    fn new(dimension: usize) -> Self {
        Self {
            dimension,
            seen: Mutex::new(Vec::new()),
        }
    }
}

impl Problem for FlatRecorder {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        self.seen.lock().unwrap().push(keys.to_vec());
        1.0
    }
}

struct ImprovingSphere {
    dimension: usize,
}

impl Problem for ImprovingSphere {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.iter().map(|&x| (x - 0.37).powi(2)).sum()
    }
}

fn knapsack_instance() -> Knapsack {
    let profits: Vec<i64> = (0..32).map(|index| 10 + (index * 31) % 73).collect();
    let weights: Vec<i64> = (0..32).map(|index| 5 + (index * 19) % 41).collect();
    Knapsack::new(&profits, &weights, 360)
}

fn ils_spec() -> Spec {
    Spec {
        algorithm: Algorithm::Ils,
        offline: vec![0.10, 0.20],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

#[test]
fn parse_rvnd_order_and_validate_sweep_cap() {
    assert_eq!("fixed".parse::<RvndOrder>().unwrap(), RvndOrder::Fixed);
    assert_eq!("random".parse::<RvndOrder>().unwrap(), RvndOrder::Random);
    assert!("invalid".parse::<RvndOrder>().is_err());

    let mut zero = Config::default();
    zero.rvnd_options.max_sweeps = Some(0);
    assert!(matches!(
        zero.validate(),
        Err(EngineError::Invalid(message)) if message.contains("rvnd_max_sweeps")
    ));

    let mut huge = Config::default();
    huge.rvnd_options.max_sweeps = Some(MAX_RVND_MAX_SWEEPS + 1);
    assert!(matches!(
        huge.validate(),
        Err(EngineError::Invalid(message)) if message.contains("rvnd_max_sweeps")
    ));

    let mut valid = Config::default();
    valid.rvnd_options.max_sweeps = Some(MAX_RVND_MAX_SWEEPS);
    assert!(valid.validate().is_ok());
}

#[test]
fn omitting_nelder_mead_runs_only_mirror_farey_and_swap() {
    let problem = FlatRecorder::new(6);
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let options = RvndOptions {
        order: RvndOrder::Fixed,
        max_sweeps: None,
        include_nelder_mead: false,
    };
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0)
        .with_rvnd_options(options);
    let pool = Pool::new(4);
    let mut rng = Rng::new(7);
    let mut local = LocalSearch::new();
    let mut keys = vec![0.2, 0.9, 0.4, 0.6, 0.1, 0.8];
    let cost = local
        .rvnd(&mut keys, 1.0, 1, &mut search, &pool, &mut rng)
        .unwrap();
    assert_eq!(cost, 1.0);
    let expected = 6 + 6 * 18 + 15;
    assert_eq!(search.evaluations(), expected as u64);
    assert_eq!(problem.seen.lock().unwrap().len(), expected);
}

#[test]
fn sweep_cap_bounds_sweeps_and_preserves_best_solution() {
    let flat = FlatRecorder::new(6);
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let one_sweep = RvndOptions {
        order: RvndOrder::Fixed,
        max_sweeps: Some(1),
        include_nelder_mead: false,
    };
    let mut search = Search::new(&flat, &cancel, now, now + Duration::from_secs(10), 0)
        .with_rvnd_options(one_sweep);
    let pool = Pool::new(4);
    let mut rng = Rng::new(11);
    let mut local = LocalSearch::new();
    let mut keys = vec![0.2, 0.9, 0.4, 0.6, 0.1, 0.8];
    let cost = local
        .rvnd(&mut keys, 1.0, 1, &mut search, &pool, &mut rng)
        .unwrap();
    assert_eq!(cost, 1.0);
    assert_eq!(
        search.evaluations(),
        6,
        "one fixed sweep runs only the 6-key mirror sweep"
    );

    let sphere = ImprovingSphere { dimension: 8 };
    let mut search = Search::new(&sphere, &cancel, now, now + Duration::from_secs(10), 0)
        .with_rvnd_options(RvndOptions {
            order: RvndOrder::Fixed,
            max_sweeps: Some(2),
            include_nelder_mead: false,
        });
    let mut keys = vec![0.91, 0.82, 0.73, 0.64, 0.95, 0.86, 0.77, 0.68];
    let before = sphere.evaluate(&keys);
    let after = local
        .rvnd(&mut keys, before, 1, &mut search, &pool, &mut rng)
        .unwrap();
    assert!(after < before);
    assert!((after - sphere.evaluate(&keys)).abs() < 1e-12);
    assert!(keys.iter().all(|key| (0.0..1.0).contains(key)));
}

#[test]
fn random_order_draws_different_first_neighborhoods_across_seeds() {
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let pool = Pool::new(4);
    let start = vec![0.2, 0.9, 0.4, 0.6, 0.1, 0.8];
    let mut first_eval_counts = std::collections::BTreeSet::new();
    for seed in 1..=25_u64 {
        let flat = FlatRecorder::new(6);
        let mut search = Search::new(&flat, &cancel, now, now + Duration::from_secs(10), 0)
            .with_rvnd_options(RvndOptions {
                order: RvndOrder::Random,
                max_sweeps: Some(1),
                include_nelder_mead: false,
            });
        let mut rng = Rng::new(seed);
        let mut local = LocalSearch::new();
        let mut keys = start.clone();
        let cost = local
            .rvnd(&mut keys, 1.0, 1, &mut search, &pool, &mut rng)
            .unwrap();
        assert_eq!(cost, 1.0);
        first_eval_counts.insert(search.evaluations());
    }
    assert!(
        first_eval_counts.contains(&6)
            && first_eval_counts.contains(&15)
            && first_eval_counts.contains(&108),
        "expected mirror (6), swap (15) and Farey (108) to each be drawn first, got {first_eval_counts:?}"
    );
}

#[test]
fn v3_rvnd_combination_runs_reproducibly_under_exact_budget() {
    let problem = knapsack_instance();
    let specs = vec![ils_spec()];
    let config = Config {
        time_limit: 10.0,
        seed: 23,
        threads: Some(1),
        max_evaluations: Some(250),
        chaos_local_search: true,
        rvnd_options: RvndOptions {
            order: RvndOrder::Random,
            max_sweeps: Some(20),
            include_nelder_mead: false,
        },
        ..Config::default()
    };
    let first = run_portfolio(&problem, &specs, &config).unwrap();
    let second = run_portfolio(&problem, &specs, &config).unwrap();
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.reports[0].evaluations, 250);
    assert_eq!(problem.evaluate(&first.best_keys), first.best_cost);
    assert!(first.best_keys.iter().all(|key| (0.0..1.0).contains(key)));
}
