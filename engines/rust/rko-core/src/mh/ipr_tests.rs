//! Scripted unit tests of the IPR path strategies with separable costs.
//!
//! Objective:
//! - Pin the candidate order, evaluation counts, path bests and publication rule of every
//!   opt-in path shape on fixtures whose costs are known in closed form.
//!
//! Technical approach:
//! - The fixture is a separable linear objective `sum w_i x_i` with positive weights, so a greedy
//!   internal path from zeros toward ones always adds the cheapest remaining block first.
//! - Each test drives the private `relink` through a real `Context` built on a budgeted `Search`
//!   and checks cost, keys, evaluation count and budget stops.
//!
//! Flow (pseudocode):
//! 1. Build the weighted problem, the search budget and the context.
//! 2. Run one relinking of the requested path shape between two fixed solutions.
//! 3. Compare the path best, the evaluations and the stop reason with the closed-form values.
//!
//! Important criteria:
//! - Weights are powers of two, so every expected cost is exact in binary floating point.
//! - Expected evaluation counts follow the candidate counts of each shape: a greedy one-way
//!   internal path over `d` differing blocks evaluates `d + (d - 1) + ... + 2` candidates.
//!
//! Inputs/Outputs:
//! - Input: fixed weights, start and guide vectors, a path shape, an evaluation budget and a seed.
//! - Output: assertions over `Result<f64, Stop>`, evaluation counts and path keys.

use super::{ARM_COUNT, Bandit, IprOptions, IprStrategy};
use crate::config::Config;
use crate::mh::ipr_paths::{Blocks, PathKind, Workspace, apply_block, improves_both, relink};
use crate::pool::Pool;
use crate::problem::Problem;
use crate::rng::Rng;
use crate::search::{Search, Stop};
use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Separable linear objective `sum w_i x_i` used by the scripted fixtures.
struct Weighted {
    weights: Vec<f64>,
}

impl Problem for Weighted {
    /// Number of keys of the fixture.
    fn dimension(&self) -> usize {
        self.weights.len()
    }

    /// Scores `keys` with the weighted sum.
    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.iter()
            .zip(&self.weights)
            .map(|(key, weight)| key * weight)
            .sum()
    }
}

/// Outcome of one scripted relinking.
struct Outcome {
    result: Result<f64, Stop>,
    evaluations: u64,
    best: Vec<f64>,
}

/// Runs one relinking of `kind` on the weighted fixture.
///
/// # Arguments
///
/// * `kind` - Path shape to run.
/// * `alpha_per_mille` - Block fraction in thousandths of the key count.
/// * `endpoints` - Initial and guide solutions of the path.
/// * `weights` - Weights of the separable objective.
/// * `limits` - Evaluation budget of the search and seed of the private random stream.
///
/// # Returns
///
/// The relinking result, the evaluations spent and the path best keys.
fn relink_once(
    kind: PathKind,
    alpha_per_mille: usize,
    endpoints: (&[f64], &[f64]),
    weights: Vec<f64>,
    limits: (u64, u64),
) -> Outcome {
    let (start, guide) = endpoints;
    let (budget, seed) = limits;
    let problem = Weighted { weights };
    let cancel = AtomicBool::new(false);
    let pool = Pool::new(4);
    let mut rng = Rng::new(seed);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(60), 0)
        .with_max_evaluations(budget);
    let mut workspace = Workspace::new(start.len());
    let blocks = Blocks::new(start.len(), alpha_per_mille);
    let mut context =
        crate::mh::brkga_cs_community::tests::make_context(&mut search, &pool, &mut rng);
    context.ipr_options = IprOptions {
        strategy: IprStrategy::OneWay,
        ..IprOptions::default()
    };
    let result = relink(&mut context, &mut workspace, kind, blocks, start, guide);
    let evaluations = search.evaluations();
    Outcome {
        result,
        evaluations,
        best: workspace.best,
    }
}

/// Weights `[1, 2, 4, 8]`: from zeros toward ones the greedy order is blocks 0, 1, 2, 3.
///
/// # Returns
///
/// The four positive weights of the fixture.
fn weights4() -> Vec<f64> {
    vec![1.0, 2.0, 4.0, 8.0]
}

/// Fixture with a zero start and an all-ones guide on four unit blocks.
///
/// # Returns
///
/// The start and guide vectors.
fn zeros_to_ones() -> (Vec<f64>, Vec<f64>) {
    (vec![0.0; 4], vec![1.0; 4])
}

/// Runs `kind` on the zeros-to-ones fixture and checks its cost, path best and evaluation count.
///
/// # Arguments
///
/// * `kind` - Path shape under test.
/// * `expected` - Expected path cost, path best keys and evaluation count.
fn check_zeros_to_ones(kind: PathKind, expected: (f64, Vec<f64>, u64)) {
    let (start, guide) = zeros_to_ones();
    let outcome = relink_once(kind, 100, (&start, &guide), weights4(), (100, 7));
    assert_eq!(outcome.result, Ok(expected.0));
    assert_eq!(outcome.best, expected.1);
    assert_eq!(outcome.evaluations, expected.2);
}

#[test]
fn one_way_internal_path_follows_cheapest_blocks() {
    check_zeros_to_ones(PathKind::OneWay, (1.0, vec![1.0, 0.0, 0.0, 0.0], 9));
}

#[test]
fn truncated_path_stops_after_half_of_its_moves() {
    check_zeros_to_ones(PathKind::Truncated, (1.0, vec![1.0, 0.0, 0.0, 0.0], 7));
}

#[test]
fn external_path_writes_complements_of_the_guide() {
    let start = vec![0.0; 4];
    let guide = vec![0.25; 4];
    let outcome = relink_once(
        PathKind::External,
        100,
        (&start, &guide),
        weights4(),
        (100, 7),
    );
    assert_eq!(outcome.result, Ok(0.75));
    assert_eq!(outcome.best, vec![0.75, 0.0, 0.0, 0.0]);
    assert_eq!(outcome.evaluations, 10);
}

#[test]
fn mixed_path_alternates_sides_until_one_block_remains() {
    check_zeros_to_ones(PathKind::Mixed, (1.0, vec![1.0, 0.0, 0.0, 0.0], 9));
}

#[test]
fn back_and_forth_keeps_the_forward_path_on_ties() {
    check_zeros_to_ones(PathKind::BackAndForth, (1.0, vec![1.0, 0.0, 0.0, 0.0], 18));
}

#[test]
fn grapr_first_move_is_drawn_from_the_best_thirty_percent() {
    let (start, guide) = zeros_to_ones();
    let mut seen = BTreeSet::new();
    for seed in 1..=40 {
        let outcome = relink_once(
            PathKind::Grapr,
            100,
            (&start, &guide),
            weights4(),
            (100, seed),
        );
        seen.insert(outcome.result.unwrap().to_bits());
    }
    let allowed: BTreeSet<u64> = [1.0_f64, 2.0].iter().map(|value| value.to_bits()).collect();
    assert_eq!(seen, allowed);
}

#[test]
fn elites_without_differing_blocks_cost_no_evaluation() {
    let start = vec![0.5; 4];
    let outcome = relink_once(
        PathKind::OneWay,
        100,
        (&start, &start),
        weights4(),
        (100, 7),
    );
    assert_eq!(outcome.result, Ok(f64::INFINITY));
    assert_eq!(outcome.evaluations, 0);
}

#[test]
fn exhausted_budget_stops_the_path_without_overshoot() {
    let (start, guide) = zeros_to_ones();
    let outcome = relink_once(PathKind::OneWay, 100, (&start, &guide), weights4(), (5, 7));
    assert_eq!(outcome.result, Err(Stop::MaxEvaluations));
    assert_eq!(outcome.evaluations, 5);
}

#[test]
fn complement_blocks_are_clamped_below_one() {
    let mut row = vec![0.0; 2];
    apply_block(&mut row, &[0.0, 1.0], 0..2, true);
    assert_eq!(row, vec![0.999999, 0.0]);
}

#[test]
fn block_partition_rounds_block_size_up() {
    let blocks = Blocks::new(10, 50);
    assert_eq!((blocks.size, blocks.count), (1, 10));
    let blocks = Blocks::new(25, 50);
    assert_eq!((blocks.size, blocks.count), (2, 13));
    assert_eq!(blocks.range(12), 24..25);
    let blocks = Blocks::new(30, 100);
    assert_eq!((blocks.size, blocks.count), (3, 10));
}

#[test]
fn publication_requires_strict_improvement_over_both_endpoints() {
    assert!(improves_both(1.0, 2.0, 3.0));
    assert!(!improves_both(2.0, 2.0, 3.0));
    assert!(!improves_both(1.0, 1.0, 1.0));
    assert!(!improves_both(f64::INFINITY, 4.0, 5.0));
}

#[test]
fn bandit_tries_every_arm_before_exploiting() {
    let mut bandit = Bandit::new();
    let mut rng = Rng::new(3);
    for arm in 0..ARM_COUNT {
        assert_eq!(bandit.choose(&mut rng), arm);
        bandit.update(arm, 0.0);
    }
    bandit.update(5, 1.0);
    let picks = (0..200).filter(|_| bandit.choose(&mut rng) == 5).count();
    assert!(picks >= 160);
}

#[test]
fn strategy_names_parse_and_unknown_names_are_rejected() {
    assert_eq!(IprStrategy::from_str("legacy"), Ok(IprStrategy::Legacy));
    assert_eq!(
        IprStrategy::from_str("back_and_forth"),
        Ok(IprStrategy::BackAndForth)
    );
    assert_eq!(IprStrategy::from_str("online"), Ok(IprStrategy::Online));
    assert!(
        IprStrategy::from_str("bogus")
            .unwrap_err()
            .contains("ipr_strategy")
    );
    assert_eq!(Config::default().ipr_options.strategy, IprStrategy::Legacy);
}
