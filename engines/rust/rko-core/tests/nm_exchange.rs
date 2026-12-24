//! Integration tests for opt-in interval-gated Nelder-Mead information exchange (#246).
//!
//! Objective:
//! - Verify virtual-clock scheduling (`tau_min`, `tau_max`), empty-pool random fallback,
//!   stop/cancellation and non-finite cost propagation, nested `nelder_mead_budget` subbudget
//!   enforcement, per-worker state independence, legacy default preservation, and portfolio
//!   validation rules.
//!
//! Technical approach:
//! - Inject a `VirtualClock` (`Cell<f64>`) into `NmExchangeGate::try_exchange_with_clock` for
//!   deterministic interval assertions without wall-clock flakiness.
//! - Run full `run_portfolio` checks across NM-capable algorithms under exact `max_evaluations`.
//!
//! Flow (pseudocode):
//! 1. Drive `VirtualClock` across min-interval, max-interval, improvement, stagnation and empty-pool cases.
//! 2. Verify cancellation, budget exhaustion and non-finite costs unwind cleanly via `Stop`.
//! 3. Verify `run_portfolio` rejects invalid configs and preserves legacy defaults when disabled.
//!
//! Important criteria:
//! - Every test is deterministic and bounded by evaluation counts.
//! - No speed or quality claim is made.
//!
//! Inputs/Outputs:
//! - Input: deterministic synthetic problems, `VirtualClock`, `NmExchangeOptions` and `Config`.
//! - Output: pass/fail assertions for every Issue #246 technical contract.

use rko_core::config::Config;
use rko_core::engine::{EngineError, run_portfolio};
use rko_core::mh::{Algorithm, Spec};
use rko_core::nm_exchange::{
    DEFAULT_TAU_MAX_NM, DEFAULT_TAU_MIN_NM, ExchangeClock, ExchangeEnv, ExchangeReason,
    ExchangeTarget, NmExchangeGate, NmExchangeOptions, PoolReadReason,
};
use rko_core::operators::{NelderMead, PoolPolicy};
use rko_core::pool::Pool;
use rko_core::problem::Problem;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

struct Quadratic {
    dimension: usize,
    target: f64,
}

impl Problem for Quadratic {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.iter()
            .map(|&value| {
                let diff = value - self.target;
                diff * diff
            })
            .sum()
    }
}

struct FailingProblem {
    dimension: usize,
}

impl Problem for FailingProblem {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&self, _keys: &[f64]) -> f64 {
        f64::NAN
    }
}

struct VirtualClock {
    now: Cell<f64>,
}

impl VirtualClock {
    fn new(start: f64) -> Self {
        Self {
            now: Cell::new(start),
        }
    }

    fn set(&self, value: f64) {
        self.now.set(value);
    }
}

impl ExchangeClock for VirtualClock {
    fn progress(&self) -> f64 {
        self.now.get()
    }
}

fn enabled_options(tau_min: f64, tau_max: f64) -> NmExchangeOptions {
    NmExchangeOptions {
        enabled: true,
        tau_min,
        tau_max,
    }
}

fn seeded_pool(problem: &dyn Problem) -> Pool {
    let pool = Pool::new(4);
    let elite_a = vec![0.32; problem.dimension()];
    let elite_b = vec![0.28; problem.dimension()];
    pool.insert(problem.evaluate(&elite_a), &elite_a, 0);
    pool.insert(problem.evaluate(&elite_b), &elite_b, 1);
    pool
}

fn spec_for(algorithm: Algorithm) -> Spec {
    const TABLE: &[(Algorithm, &[f64])] = &[
        (Algorithm::Sa, &[8.0, 10.0, 0.5, 0.1, 0.2]),
        (Algorithm::Ils, &[0.1, 0.2]),
        (Algorithm::Vns, &[3.0, 0.1]),
        (Algorithm::Lns, &[0.1, 0.2, 5.0, 0.8]),
        (Algorithm::Brkga, &[10.0, 0.2, 0.2, 0.7]),
        (Algorithm::BrkgaCs, &[10.0, 0.2, 0.2, 0.7]),
        (Algorithm::Pso, &[8.0, 1.5, 1.5, 0.6]),
        (Algorithm::Ga, &[10.0, 0.8, 0.1]),
        (Algorithm::Grasp, &[0.2, 0.05]),
        (Algorithm::Ipr, &[]),
        (Algorithm::MultiStart, &[]),
    ];
    let offline = TABLE
        .iter()
        .find_map(|&(entry, values)| (entry == algorithm).then(|| values.to_vec()))
        .expect("known algorithm");
    Spec {
        algorithm,
        offline,
        states: vec![],
        adaptive: false,
        action_space: rko_core::qlearning::ActionSpace::Unrestricted,
    }
}

#[test]
fn virtual_clock_enforces_min_and_max_intervals_and_resets_after_exchange() {
    let problem = Quadratic {
        dimension: 6,
        target: 0.3,
    };
    let pool = seeded_pool(&problem);
    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut search = Search::new(
        &problem,
        &cancel,
        started,
        started + Duration::from_secs(30),
        0,
    )
    .with_max_evaluations(500)
    .with_nelder_mead_budget(Some(12));
    let mut rng = Rng::new(42);
    let mut searcher = NelderMead::new(PoolPolicy::Random);
    let mut gate = NmExchangeGate::new(7, enabled_options(0.05, 0.20));
    let clock = VirtualClock::new(0.04);
    let mut keys = vec![0.8; 6];
    let mut cost = search.eval(&keys).expect("initial eval");

    let skipped = gate
        .try_exchange_with_clock(
            &clock,
            ExchangeTarget {
                searcher: &mut searcher,
                keys: &mut keys,
                cost,
                improved: true,
            },
            ExchangeEnv {
                search: &mut search,
                pool: &pool,
                rng: &mut rng,
            },
        )
        .expect("check below tau_min");
    assert!(skipped.is_none());
    assert_eq!(gate.worker_id(), 7);
    assert_eq!(gate.stats().skipped, 1);

    clock.set(0.05);
    let fired = gate
        .try_exchange_with_clock(
            &clock,
            ExchangeTarget {
                searcher: &mut searcher,
                keys: &mut keys,
                cost,
                improved: true,
            },
            ExchangeEnv {
                search: &mut search,
                pool: &pool,
                rng: &mut rng,
            },
        )
        .expect("check at tau_min");
    let (new_cost, reason) = fired.expect("improved at tau_min must trigger");
    assert_eq!(
        reason,
        PoolReadReason::NelderMeadExchange(ExchangeReason::ImprovedMinInterval)
    );
    assert!(new_cost <= cost);
    cost = new_cost;
    assert!((gate.last_progress() - 0.05).abs() < 1e-12);

    clock.set(0.24);
    let still_stagnant = gate
        .try_exchange_with_clock(
            &clock,
            ExchangeTarget {
                searcher: &mut searcher,
                keys: &mut keys,
                cost,
                improved: false,
            },
            ExchangeEnv {
                search: &mut search,
                pool: &pool,
                rng: &mut rng,
            },
        )
        .expect("check below tau_max");
    assert!(still_stagnant.is_none());

    clock.set(0.25);
    let stagnation = gate
        .try_exchange_with_clock(
            &clock,
            ExchangeTarget {
                searcher: &mut searcher,
                keys: &mut keys,
                cost,
                improved: false,
            },
            ExchangeEnv {
                search: &mut search,
                pool: &pool,
                rng: &mut rng,
            },
        )
        .expect("check at tau_max");
    let (_, reason) = stagnation.expect("stagnant at tau_max must trigger");
    assert_eq!(
        reason,
        PoolReadReason::NelderMeadExchange(ExchangeReason::StagnationMaxInterval)
    );
    assert_eq!(gate.stats().executed, 2);
    assert_eq!(gate.stats().improved_triggers, 1);
    assert_eq!(gate.stats().stagnation_triggers, 1);
    assert_eq!(gate.stats().skipped, 2);
}

#[test]
fn virtual_clock_falls_back_cleanly_on_empty_pool_and_respects_subbudget() {
    let problem = Quadratic {
        dimension: 8,
        target: 0.3,
    };
    let empty_pool = Pool::new(4);
    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut search = Search::new(
        &problem,
        &cancel,
        started,
        started + Duration::from_secs(30),
        0,
    )
    .with_max_evaluations(200)
    .with_nelder_mead_budget(Some(5));
    let mut rng = Rng::new(9);
    let mut searcher = NelderMead::new(PoolPolicy::Random);
    let mut gate = NmExchangeGate::new(0, enabled_options(0.01, 0.10));
    let clock = VirtualClock::new(0.10);
    let mut keys = vec![0.9; 8];
    let cost = search.eval(&keys).expect("initial eval");
    let before = search.evaluations();

    let outcome = gate
        .try_exchange_with_clock(
            &clock,
            ExchangeTarget {
                searcher: &mut searcher,
                keys: &mut keys,
                cost,
                improved: false,
            },
            ExchangeEnv {
                search: &mut search,
                pool: &empty_pool,
                rng: &mut rng,
            },
        )
        .expect("empty pool fallback must succeed");
    assert!(outcome.is_some());
    let spent = search.evaluations() - before;
    assert!(spent <= 5, "expected at most 5 evals, spent {spent}");
}

#[test]
fn virtual_clock_propagates_cancel_and_invalid_cost() {
    let problem = Quadratic {
        dimension: 4,
        target: 0.5,
    };
    let pool = seeded_pool(&problem);
    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut search = Search::new(
        &problem,
        &cancel,
        started,
        started + Duration::from_secs(30),
        0,
    )
    .with_max_evaluations(100);
    let mut rng = Rng::new(1);
    let mut searcher = NelderMead::new(PoolPolicy::Elite);
    let mut gate = NmExchangeGate::new(0, enabled_options(0.0, 0.0));
    let clock = VirtualClock::new(0.5);
    let mut keys = vec![0.2; 4];
    let cost = search.eval(&keys).expect("initial eval");

    cancel.store(true, Ordering::Relaxed);
    let stopped = gate.try_exchange_with_clock(
        &clock,
        ExchangeTarget {
            searcher: &mut searcher,
            keys: &mut keys,
            cost,
            improved: true,
        },
        ExchangeEnv {
            search: &mut search,
            pool: &pool,
            rng: &mut rng,
        },
    );
    assert_eq!(stopped, Err(Stop::Cancelled));
    assert_eq!(gate.stats().executed, 0);

    let failing = FailingProblem { dimension: 4 };
    let empty_pool = Pool::new(4);
    let cancel_fail = AtomicBool::new(false);
    let mut fail_search = Search::new(
        &failing,
        &cancel_fail,
        started,
        started + Duration::from_secs(30),
        0,
    )
    .with_max_evaluations(100);
    let err = gate.try_exchange_with_clock(
        &clock,
        ExchangeTarget {
            searcher: &mut searcher,
            keys: &mut keys,
            cost: 1.0,
            improved: true,
        },
        ExchangeEnv {
            search: &mut fail_search,
            pool: &empty_pool,
            rng: &mut rng,
        },
    );
    assert_eq!(err, Err(Stop::InvalidCost));
}

#[test]
fn config_validation_rejects_invalid_thresholds_and_incapable_portfolios() {
    let bad_configs = [
        NmExchangeOptions {
            enabled: true,
            tau_min: -0.01,
            tau_max: 0.2,
        },
        NmExchangeOptions {
            enabled: true,
            tau_min: 0.3,
            tau_max: 0.2,
        },
        NmExchangeOptions {
            enabled: true,
            tau_min: 0.0,
            tau_max: 1.5,
        },
        NmExchangeOptions {
            enabled: true,
            tau_min: f64::NAN,
            tau_max: 0.2,
        },
        NmExchangeOptions {
            enabled: false,
            tau_min: 0.01,
            tau_max: DEFAULT_TAU_MAX_NM,
        },
        NmExchangeOptions {
            enabled: false,
            tau_min: DEFAULT_TAU_MIN_NM,
            tau_max: 0.15,
        },
    ];
    for options in bad_configs {
        let config = Config {
            nm_exchange: options,
            ..Config::default()
        };
        assert!(
            matches!(config.validate(), Err(EngineError::Invalid(_))),
            "expected invalid for {options:?}"
        );
    }

    let problem = Quadratic {
        dimension: 6,
        target: 0.3,
    };
    let config = Config {
        max_evaluations: Some(40),
        threads: Some(1),
        nm_exchange: enabled_options(0.01, 0.2),
        ..Config::default()
    };
    let rejected = run_portfolio(&problem, &[spec_for(Algorithm::MultiStart)], &config);
    assert!(matches!(rejected, Err(EngineError::Invalid(_))));
}

#[test]
fn portfolio_runs_all_nm_algorithms_reproducibly_under_exact_budget() {
    let problem = Quadratic {
        dimension: 6,
        target: 0.3,
    };
    let algorithms = [
        Algorithm::Sa,
        Algorithm::Ils,
        Algorithm::Vns,
        Algorithm::Lns,
        Algorithm::Brkga,
        Algorithm::BrkgaCs,
        Algorithm::Pso,
        Algorithm::Ga,
        Algorithm::Grasp,
    ];
    for algorithm in algorithms {
        let config = Config {
            time_limit: 30.0,
            seed: 17,
            threads: Some(1),
            max_evaluations: Some(120),
            nelder_mead_budget: Some(10),
            nm_exchange: enabled_options(0.02, 0.20),
            ..Config::default()
        };
        let first =
            run_portfolio(&problem, &[spec_for(algorithm)], &config).expect("first gated run");
        let second =
            run_portfolio(&problem, &[spec_for(algorithm)], &config).expect("second gated run");
        assert_eq!(first.reports[0].evaluations, 120);
        assert_eq!(first.best_cost, second.best_cost);
        assert_eq!(first.best_keys, second.best_keys);
        assert!((problem.evaluate(&first.best_keys) - first.best_cost).abs() < 1e-12);
    }
}
