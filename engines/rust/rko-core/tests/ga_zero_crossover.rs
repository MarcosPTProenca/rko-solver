//! Regression tests: GA must honor its budget when a generation evaluates nothing.
//!
//! Objective:
//! - Prove that a GA with zero crossover probability and RVND intensification, whose
//!   generations score no candidate, still ends at the time limit and on cancellation.
//!
//! Technical approach:
//! - Run the search on a worker thread and wait on a channel with a generous timeout, so a
//!   regression fails the test instead of hanging the whole suite.
//! - Cancellation is deterministic: the problem raises the flag on the last evaluation of the
//!   initial population, so only the between-generations check can observe it.
//!
//! Flow (pseudocode):
//! 1. Build a Knapsack and an offline GA spec with `prob_cros` zero and RVND intensification.
//! 2. Run it on a worker thread with a short deadline, or cancel it at its last evaluation.
//! 3. Require a result within 20 seconds that reports the matching stop reason.
//!
//! Important criteria:
//! - Without crossed pairs RVND has no candidate, so no evaluation reaches the budget checks.
//! - Only the initial population is evaluated and its incumbent is kept.
//!
//! Inputs/Outputs:
//! - Input: a small Knapsack and one GA spec.
//! - Output: a `Stop::TimeLimit` report or a `Stop::Cancelled` result.

use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::local_search::{CandidateIntensification, Intensification};
use rko_core::mh::{Algorithm, Context, Spec};
use rko_core::nm_exchange::{NmExchangeGate, NmExchangeOptions};
use rko_core::operators::{ShakeMoves, Shaker};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::thread::spawn;
use std::time::{Duration, Instant};

/// Population size of the GA, and so the evaluations of its initial population.
const POPULATION: usize = 10;

/// Builds the deterministic 30-item Knapsack shared by the tests.
///
/// # Returns
///
/// The problem instance.
fn knapsack() -> Knapsack {
    let profits: Vec<i64> = (0..30).map(|index| 10 + (index * 37) % 91).collect();
    let weights: Vec<i64> = (0..30).map(|index| 5 + (index * 53) % 47).collect();
    Knapsack::new(&profits, &weights, 400)
}

/// Knapsack that raises the cancel flag on the last evaluation of the initial population.
struct CancelAfterPopulation {
    inner: Knapsack,
    calls: AtomicUsize,
    cancel: Arc<AtomicBool>,
}

impl Problem for CancelAfterPopulation {
    /// Forwards the dimension of the wrapped Knapsack.
    ///
    /// # Returns
    ///
    /// The number of keys.
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// Scores `keys` and raises the cancel flag on evaluation number `POPULATION`.
    ///
    /// # Arguments
    ///
    /// * `keys` - Random keys to score.
    ///
    /// # Returns
    ///
    /// The cost of the wrapped Knapsack.
    fn evaluate(&self, keys: &[f64]) -> f64 {
        if self.calls.fetch_add(1, Ordering::Relaxed) + 1 == POPULATION {
            self.cancel.store(true, Ordering::Relaxed);
        }
        self.inner.evaluate(keys)
    }
}

/// Builds an offline GA specification with zero crossover probability.
///
/// # Returns
///
/// The specification.
fn spec() -> Spec {
    Spec {
        algorithm: Algorithm::Ga,
        offline: vec![POPULATION as f64, 0.0, 0.1],
        states: Vec::new(),
        adaptive: false,
        action_space: rko_core::qlearning::ActionSpace::Unrestricted,
    }
}

/// Selects RVND as the GA intensification, keeping the other methods at their defaults.
///
/// # Returns
///
/// The intensification policies.
fn rvnd() -> CandidateIntensification {
    CandidateIntensification {
        ga: Intensification::Rvnd,
        ..CandidateIntensification::default()
    }
}

/// Requires a portfolio run without per-generation evaluations to stop at its deadline.
///
/// # Panics
///
/// Panics when the run does not finish in time or reports another stop or evaluation count.
#[test]
fn ga_without_evaluations_per_generation_honors_the_time_limit() {
    let (sender, receiver) = channel();
    spawn(move || {
        let config = Config {
            time_limit: 0.3,
            seed: 5,
            pool_size: 10,
            candidate_intensification: rvnd(),
            ..Config::default()
        };
        sender
            .send(run_portfolio(&knapsack(), &[spec()], &config).unwrap())
            .unwrap();
    });
    let result = receiver
        .recv_timeout(Duration::from_secs(20))
        .expect("GA never checked its deadline");
    assert_eq!(result.reports[0].stop, Stop::TimeLimit);
    assert!(result.reports[0].elapsed < 5.0);
    assert_eq!(result.reports[0].evaluations, POPULATION as u64);
}

/// Requires a direct GA run without per-generation evaluations to observe cancellation.
///
/// # Panics
///
/// Panics when the run does not finish in time, is not cancelled or loses its incumbent.
#[test]
fn ga_without_evaluations_per_generation_honors_cancellation() {
    let (sender, receiver) = channel();
    spawn(move || {
        let cancel = Arc::new(AtomicBool::new(false));
        let problem = CancelAfterPopulation {
            inner: knapsack(),
            calls: AtomicUsize::new(0),
            cancel: Arc::clone(&cancel),
        };
        let now = Instant::now();
        let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(3600), 0);
        let pool = Pool::new(10);
        let mut rng = Rng::new(5);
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
            pso_motion: Default::default(),
            pso_stagnation_restart: false,
            sa_t0_auto: false,
            shaker: Shaker::new(ShakeMoves::Classic),
            boundary: rko_core::boundary::Boundary::Reject,
            ils_acceptance: rko_core::mh::ils::IlsAcceptance::Strict,
            vns_options: Default::default(),
            grasp_construction: rko_core::mh::grasp_rcl::GraspConstruction::Legacy,
            brkga_cs_community: Default::default(),
            relative_temperature: false,
            brkga_options: Default::default(),
            ipr_options: Default::default(),
            ga_generation: Default::default(),
            candidate_intensification: rvnd(),
            nm_exchange: NmExchangeGate::new(0, NmExchangeOptions::default()),
            sa_cycle: Default::default(),
            de_options: Default::default(),
        };
        let stop = spec().run(&mut context);
        sender
            .send((stop, search.evaluations(), search.best_cost()))
            .unwrap();
    });
    let (stop, evaluations, best_cost) = receiver
        .recv_timeout(Duration::from_secs(20))
        .expect("GA never checked cancellation");
    assert_eq!(stop, Err(Stop::Cancelled));
    assert_eq!(evaluations, POPULATION as u64);
    assert!(best_cost.is_finite());
}
