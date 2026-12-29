//! Integration tests for opt-in RVND candidate intensification of GA, BRKGA and PSO.
//!
//! Objective:
//! - Verify that `Intensification::Rvnd` works per method through `run_portfolio`, keeps the
//!   returned cost consistent with an independent decoding, respects the exact evaluation budget,
//!   is deterministic under a fixed seed with one worker, and that the legacy Nelder-Mead policy is
//!   the default.
//! - Verify that each RVND policy is rejected before any search starts when its method is absent.
//!
//! Technical approach:
//! - Run `run_portfolio` on a fixed Knapsack instance with one offline GA, BRKGA or PSO spec per
//!   case; `Problem::evaluate` acts as the independent objective witness.
//! - Check `Config::validate_portfolio` through `run_portfolio` against portfolios that lack the
//!   method named by the policy.
//!
//! Flow (pseudocode):
//! 1. Verify the default policy equals an explicit all-Nelder-Mead policy for every method.
//! 2. For each method run RVND twice with one seed; check equality, budget and witness.
//! 3. Run RVND under tight budgets and check the evaluation count stops exactly at the limit.
//! 4. Verify validation rejects each RVND policy when its method is missing.
//!
//! Important criteria:
//! - Tests verify contracts, determinism and budget invariants; no quality claim is made.
//!
//! Inputs/Outputs:
//! - Input: fixed Knapsack instance, GA/BRKGA/PSO specs and `CandidateIntensification`.
//! - Output: assertions over costs, keys, evaluation counts and `EngineError::Invalid`.

use rko_core::engine::{Config, EngineError, run_portfolio};
use rko_core::local_search::{CandidateIntensification, Intensification};
use rko_core::mh::{Algorithm, Spec};
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;

fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..40).map(|i| 10 + (i * 37) % 91).collect();
    let weights: Vec<i64> = (0..40).map(|i| 5 + (i * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 450)
}

fn spec(algorithm: Algorithm) -> Spec {
    let offline = match algorithm {
        Algorithm::Brkga => vec![20.0, 0.20, 0.10, 0.70],
        Algorithm::Ga => vec![20.0, 0.8, 0.02],
        Algorithm::Pso => vec![16.0, 1.5, 1.5, 0.7],
        Algorithm::Sa => vec![10.0, 100.0, 0.90, 0.10, 0.25],
        other => panic!("unsupported test algorithm {other:?}"),
    };
    Spec {
        algorithm,
        offline,
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    }
}

fn with_policy(algorithm: Algorithm, policy: Intensification) -> CandidateIntensification {
    let mut policies = CandidateIntensification::default();
    match algorithm {
        Algorithm::Brkga => policies.brkga = policy,
        Algorithm::Ga => policies.ga = policy,
        Algorithm::Pso => policies.pso = policy,
        Algorithm::Sa => policies.sa = policy,
        other => panic!("unsupported test algorithm {other:?}"),
    }
    policies
}

fn rvnd_only(algorithm: Algorithm) -> CandidateIntensification {
    with_policy(algorithm, Intensification::Rvnd)
}

fn config_with(policies: CandidateIntensification, max_evaluations: u64, seed: u64) -> Config {
    Config {
        time_limit: 30.0,
        seed,
        pool_size: 8,
        threads: Some(1),
        max_evaluations: Some(max_evaluations),
        candidate_intensification: policies,
        ..Config::default()
    }
}

const METHODS: [Algorithm; 4] = [
    Algorithm::Brkga,
    Algorithm::Ga,
    Algorithm::Pso,
    Algorithm::Sa,
];

#[test]
fn intensification_policy_names_parse_and_default_is_nelder_mead() {
    assert_eq!(
        "nelder_mead".parse::<Intensification>().unwrap(),
        Intensification::NelderMead
    );
    assert_eq!(
        "rvnd".parse::<Intensification>().unwrap(),
        Intensification::Rvnd
    );
    assert_eq!(
        "both".parse::<Intensification>().unwrap(),
        Intensification::Both
    );
    assert!("random".parse::<Intensification>().is_err());
    assert_eq!(
        CandidateIntensification::default(),
        CandidateIntensification {
            ga: Intensification::NelderMead,
            brkga: Intensification::NelderMead,
            pso: Intensification::NelderMead,
            sa: Intensification::NelderMead,
            ls_fraction: None,
        }
    );
    assert_eq!(
        Config::default().candidate_intensification,
        CandidateIntensification::default()
    );
}

#[test]
fn explicit_nelder_mead_matches_default_for_every_method() {
    let problem = knapsack();
    let explicit = CandidateIntensification {
        ga: Intensification::NelderMead,
        brkga: Intensification::NelderMead,
        pso: Intensification::NelderMead,
        sa: Intensification::NelderMead,
        ls_fraction: None,
    };
    for algorithm in METHODS {
        let spec = [spec(algorithm)];
        let default_run = run_portfolio(
            &problem,
            &spec,
            &config_with(CandidateIntensification::default(), 300, 11),
        )
        .unwrap();
        let explicit_run = run_portfolio(&problem, &spec, &config_with(explicit, 300, 11)).unwrap();
        assert_eq!(
            default_run.best_cost, explicit_run.best_cost,
            "{algorithm:?}"
        );
        assert_eq!(
            default_run.best_keys, explicit_run.best_keys,
            "{algorithm:?}"
        );
        assert_eq!(
            default_run.reports[0].evaluations, explicit_run.reports[0].evaluations,
            "{algorithm:?}"
        );
    }
}

#[test]
fn rvnd_is_deterministic_budgeted_and_witnessed_for_each_method() {
    let problem = knapsack();
    for algorithm in METHODS {
        let spec = [spec(algorithm)];
        let policies = rvnd_only(algorithm);
        let first = run_portfolio(&problem, &spec, &config_with(policies, 400, 19)).unwrap();
        let second = run_portfolio(&problem, &spec, &config_with(policies, 400, 19)).unwrap();
        assert_eq!(first.reports[0].evaluations, 400, "{algorithm:?}");
        assert_eq!(first.best_cost, second.best_cost, "{algorithm:?}");
        assert_eq!(first.best_keys, second.best_keys, "{algorithm:?}");
        assert_eq!(
            problem.evaluate(&first.best_keys),
            first.best_cost,
            "{algorithm:?}"
        );
        assert!(
            first.best_keys.iter().all(|k| (0.0..1.0).contains(k)),
            "{algorithm:?}"
        );
    }
}

#[test]
fn rvnd_changes_the_trajectory_relative_to_nelder_mead_for_each_method() {
    let problem = knapsack();
    let legacy = CandidateIntensification::default();
    for algorithm in METHODS {
        let spec = [spec(algorithm)];
        let baseline = run_portfolio(&problem, &spec, &config_with(legacy, 400, 19)).unwrap();
        let rvnd =
            run_portfolio(&problem, &spec, &config_with(rvnd_only(algorithm), 400, 19)).unwrap();
        assert_eq!(rvnd.reports[0].evaluations, 400, "{algorithm:?}");
        assert_ne!(baseline.best_keys, rvnd.best_keys, "{algorithm:?}");
    }
}

#[test]
fn rvnd_stops_exactly_at_small_evaluation_budgets_for_each_method() {
    let problem = knapsack();
    for algorithm in METHODS {
        let spec = [spec(algorithm)];
        for budget in [5_u64, 15, 30, 60] {
            let result = run_portfolio(
                &problem,
                &spec,
                &config_with(rvnd_only(algorithm), budget, 5),
            )
            .unwrap();
            assert_eq!(
                result.reports[0].evaluations, budget,
                "{algorithm:?} {budget}"
            );
            assert_eq!(
                problem.evaluate(&result.best_keys),
                result.best_cost,
                "{algorithm:?} {budget}"
            );
        }
    }
}

#[test]
fn rvnd_policy_is_rejected_before_search_when_its_method_is_absent() {
    let problem = knapsack();
    for algorithm in METHODS {
        let policies = rvnd_only(algorithm);
        let absent: Vec<Spec> = METHODS
            .into_iter()
            .filter(|&other| other != algorithm)
            .map(spec)
            .take(1)
            .collect();
        let expected = match algorithm {
            Algorithm::Brkga => "BRKGA",
            Algorithm::Ga => "GA",
            Algorithm::Pso => "PSO",
            _ => "SA",
        };
        assert!(
            matches!(
                run_portfolio(&problem, &absent, &config_with(policies, 50, 1)),
                Err(EngineError::Invalid(msg)) if msg.contains(expected)
            ),
            "{algorithm:?}"
        );
    }
}

#[test]
fn rvnd_policy_is_accepted_when_its_method_is_part_of_a_mixed_portfolio() {
    let problem = knapsack();
    let portfolio = [spec(Algorithm::Ga), spec(Algorithm::Pso)];
    let policies = CandidateIntensification {
        ga: Intensification::Rvnd,
        brkga: Intensification::NelderMead,
        pso: Intensification::Rvnd,
        sa: Intensification::NelderMead,
        ls_fraction: None,
    };
    let result = run_portfolio(&problem, &portfolio, &config_with(policies, 120, 3)).unwrap();
    assert_eq!(result.reports.len(), 2);
    assert_eq!(problem.evaluate(&result.best_keys), result.best_cost);
}

#[test]
fn both_intensification_is_deterministic_budgeted_and_witnessed_for_each_method() {
    let problem = knapsack();
    for algorithm in METHODS {
        let spec = [spec(algorithm)];
        let policies = with_policy(algorithm, Intensification::Both);
        let first = run_portfolio(&problem, &spec, &config_with(policies, 300, 17)).unwrap();
        let second = run_portfolio(&problem, &spec, &config_with(policies, 300, 17)).unwrap();
        assert_eq!(first.reports[0].evaluations, 300, "{algorithm:?}");
        assert_eq!(first.best_cost, second.best_cost, "{algorithm:?}");
        assert_eq!(first.best_keys, second.best_keys, "{algorithm:?}");
        assert_eq!(
            problem.evaluate(&first.best_keys),
            first.best_cost,
            "{algorithm:?}"
        );
    }
}

#[test]
fn ls_fraction_validation_rejects_invalid_values_and_unbounded_runs() {
    let problem = knapsack();
    let spec = [spec(Algorithm::Ga)];
    for bad in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY] {
        let policies = CandidateIntensification {
            ls_fraction: Some(bad),
            ..CandidateIntensification::default()
        };
        assert!(
            matches!(
                run_portfolio(&problem, &spec, &config_with(policies, 100, 1)),
                Err(EngineError::Invalid(msg)) if msg.contains("ls_fraction")
            ),
            "{bad:?}"
        );
    }
    let no_eval_cap = Config {
        time_limit: 1.0,
        max_evaluations: None,
        candidate_intensification: CandidateIntensification {
            ls_fraction: Some(0.25),
            ..CandidateIntensification::default()
        },
        ..Config::default()
    };
    assert!(matches!(
        run_portfolio(&problem, &spec, &no_eval_cap),
        Err(EngineError::Invalid(msg)) if msg.contains("max_evaluations")
    ));
}

#[test]
fn ls_fraction_bounds_local_search_while_completing_global_budget() {
    use rko_core::local_search::LocalSearch;
    use rko_core::pool::Pool;
    use rko_core::rng::Rng;
    use rko_core::search::Search;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let problem = knapsack();
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let cfg = config_with(
        CandidateIntensification {
            ga: Intensification::Both,
            ls_fraction: Some(0.10),
            ..CandidateIntensification::default()
        },
        200,
        23,
    );
    let mut search =
        Search::from_config(&problem, &cancel, now, now + Duration::from_secs(10), &cfg);
    assert_eq!(search.local_search_budget(), Some(20));
    let pool = Pool::new(4);
    let mut rng = Rng::new(23);
    let mut local = LocalSearch::new();
    let mut keys = vec![0.5; problem.dimension()];
    let initial_cost = search.eval(&keys).unwrap();
    let after_first = local
        .rvnd(&mut keys, initial_cost, 1, &mut search, &pool, &mut rng)
        .unwrap();
    assert_eq!(problem.evaluate(&keys), after_first);
    assert!(search.local_search_evaluations() <= 20);
    let evals_before_second = search.evaluations();
    let after_second = local
        .rvnd(&mut keys, after_first, 1, &mut search, &pool, &mut rng)
        .unwrap();
    assert!(search.local_search_evaluations() <= 20);
    assert!(after_second <= after_first);
    assert!(search.evaluations() >= evals_before_second);

    for algorithm in METHODS {
        for policy in [
            Intensification::NelderMead,
            Intensification::Rvnd,
            Intensification::Both,
        ] {
            let mut policies = with_policy(algorithm, policy);
            policies.ls_fraction = Some(0.15);
            let result = run_portfolio(
                &problem,
                &[spec(algorithm)],
                &config_with(policies, 200, 31),
            )
            .unwrap();
            assert_eq!(
                result.reports[0].evaluations, 200,
                "{algorithm:?} {policy:?}"
            );
            assert_eq!(
                problem.evaluate(&result.best_keys),
                result.best_cost,
                "{algorithm:?} {policy:?}"
            );
        }
    }
}

#[test]
fn ls_fraction_bounds_gated_nelder_mead_exchange() {
    use rko_core::nm_exchange::{ExchangeEnv, ExchangeTarget, NmExchangeGate, NmExchangeOptions};
    use rko_core::operators::{NelderMead, PoolPolicy, random_keys};
    use rko_core::pool::Pool;
    use rko_core::rng::Rng;
    use rko_core::search::Search;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let problem = knapsack();
    let cancel = AtomicBool::new(false);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(10), 0)
        .with_local_search_budget(Some(2));
    let pool = Pool::new(4);
    let mut rng = Rng::new(23);
    for _ in 0..4 {
        let mut elite = vec![0.0; problem.dimension()];
        random_keys(&mut elite, &mut rng);
        let cost = search.eval(&elite).unwrap();
        pool.insert(cost, &elite, 0);
    }
    let options = NmExchangeOptions {
        enabled: true,
        ..NmExchangeOptions::default()
    };
    let mut gate = NmExchangeGate::new(0, options);
    let mut searcher = NelderMead::new(PoolPolicy::Elite);
    let mut keys = vec![0.5; problem.dimension()];
    let cost = search.eval(&keys).unwrap();
    for progress in [0.5, 1.0] {
        let target = ExchangeTarget {
            searcher: &mut searcher,
            keys: &mut keys,
            cost,
            improved: true,
        };
        let env = ExchangeEnv {
            search: &mut search,
            pool: &pool,
            rng: &mut rng,
        };
        gate.try_exchange_at(progress, target, env).unwrap();
        assert!(search.local_search_evaluations() <= 2);
    }
    assert_eq!(search.local_search_evaluations(), 2);
    assert_eq!(gate.stats().executed, 1);
    assert_eq!(gate.stats().skipped, 1);
}
