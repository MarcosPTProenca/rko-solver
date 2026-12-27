//! Integration contract for the opt-in sparse geometric-gap blending crossover.
//!
//! Objective:
//! - Verify that the sparse kernel draws the same per-gene mutation law as the dense kernel:
//!   independent Bernoulli mutations at the configured rate, uniform mutated values, and fair
//!   parent choice for every inherited gene.
//! - Verify that the default settings reproduce the legacy dense 2% crossover bit for bit, that
//!   probabilities 0 and 1 are exact, that every tail width is handled, and that invalid rates are
//!   rejected before any search starts.
//!
//! Technical approach:
//! - Parents are fixed sentinels (`0.25` and `0.75`), so an inherited gene is identified by its
//!   value and a mutated gene is any value outside the two sentinels.
//! - Frequencies are checked against binomial standard errors with a six-sigma margin; seeds are
//!   fixed, so every assertion is reproducible.
//! - Gap statistics use wide windows so geometric gaps are not truncated by the window edge.
//! - One portfolio run checks the public path end to end with an independent re-score.
//!
//! Flow (pseudocode):
//! 1. Build parents of width `w` and blend them with each kernel over many seeds.
//! 2. Classify every gene as parent A, parent B or mutated.
//! 3. Compare mutation rate, parent fairness, lag-one independence and gap mean with the law.
//! 4. Check guards, tails, reproducibility, validation and the portfolio path.
//!
//! Important criteria:
//! - Default settings equal the legacy dense kernel at 0.02, bit for bit.
//! - Probability 0 never mutates and probability 1 always mutates.
//! - Sparse output stays in `[0, 1)` for every width, including 0, 1 and 64-bit boundaries.
//!
//! Inputs/Outputs:
//! - Input: sentinel parents, kernels, rates, widths and seeds.
//! - Output: frequency and gap assertions, exact equality checks and portfolio results.

use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::{Algorithm, Spec};
use rko_core::operators::{BlendKernel, BlendSettings, NelderMead, PoolPolicy, blend, blend_with};
use rko_core::pool::Pool;
use rko_core::problem::{Knapsack, Problem};
use rko_core::qlearning::ActionSpace;
use rko_core::rng::Rng;
use rko_core::search::{Search, Stop};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

const PARENT_A: f64 = 0.25;
const PARENT_B: f64 = 0.75;
const RUNS: u64 = 2_000;
const WIDTH: usize = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    FromA,
    FromB,
    Mutated,
}

/// Maps a sentinel-parent gene value to its origin class.
fn origin(value: f64) -> Origin {
    if value == PARENT_A {
        Origin::FromA
    } else if value == PARENT_B {
        Origin::FromB
    } else {
        Origin::Mutated
    }
}

/// Builds validated blending settings, panicking on an invalid rate.
fn settings(kernel: BlendKernel, rate: f64) -> BlendSettings {
    BlendSettings::new(kernel, rate).expect("valid settings")
}

/// Blends the sentinel parents with a seed and returns the origin of every gene.
fn origins(settings: BlendSettings, seed: u64, width: usize) -> Vec<Origin> {
    let parent_a = vec![PARENT_A; width];
    let parent_b = vec![PARENT_B; width];
    let mut child = vec![0.0; width];
    blend_with(
        &parent_a,
        &parent_b,
        false,
        &mut child,
        &mut Rng::new(seed),
        settings,
    );
    child.iter().map(|&value| origin(value)).collect()
}

/// Counts mutated genes over many seeds and returns the (mutated, total) pair.
fn mutation_stats(settings: BlendSettings) -> (u64, u64) {
    let mut mutated = 0_u64;
    let mut total = 0_u64;
    for seed in 0..RUNS {
        for gene in origins(settings, seed, WIDTH) {
            total += 1;
            mutated += u64::from(gene == Origin::Mutated);
        }
    }
    (mutated, total)
}

/// Checks that an observed frequency lies within `sigmas` binomial standard errors.
fn within_sigma(observed: f64, expected: f64, samples: u64, sigmas: f64) -> bool {
    let sd = (expected * (1.0 - expected) / samples as f64).sqrt();
    (observed - expected).abs() <= sigmas * sd
}

/// The default settings equal the dense kernel at 2% and reproduce the legacy blend bit for bit.
#[test]
fn default_settings_reproduce_the_legacy_dense_crossover() {
    assert_eq!(BlendSettings::default(), settings(BlendKernel::Dense, 0.02));
    let parent_a: Vec<f64> = (0..97).map(|index| (index as f64 * 0.013) % 1.0).collect();
    let parent_b: Vec<f64> = (0..97).map(|index| (index as f64 * 0.029) % 1.0).collect();
    for seed in 0..64 {
        for complement in [false, true] {
            let mut legacy = vec![0.0; parent_a.len()];
            let mut explicit = vec![0.0; parent_a.len()];
            blend(
                &parent_a,
                &parent_b,
                complement,
                &mut legacy,
                &mut Rng::new(seed),
            );
            blend_with(
                &parent_a,
                &parent_b,
                complement,
                &mut explicit,
                &mut Rng::new(seed),
                BlendSettings::default(),
            );
            assert_eq!(legacy, explicit, "seed {seed} complement {complement}");
        }
    }
}

/// Both kernels mutate at the configured 1% and 2% rates within six sigma.
#[test]
fn both_kernels_match_the_target_mutation_rate() {
    for rate in [0.01, 0.02] {
        for kernel in [BlendKernel::Dense, BlendKernel::Sparse] {
            let (mutated, total) = mutation_stats(settings(kernel, rate));
            let observed = mutated as f64 / total as f64;
            assert!(
                within_sigma(observed, rate, total, 6.0),
                "{kernel:?} at {rate}: observed {observed}"
            );
        }
    }
}

/// Sparse inherited genes come from each parent with equal frequency.
#[test]
fn sparse_parent_choice_is_fair_for_inherited_genes() {
    let mut from_a = 0_u64;
    let mut inherited = 0_u64;
    for seed in 0..RUNS {
        for gene in origins(settings(BlendKernel::Sparse, 0.02), seed, WIDTH) {
            match gene {
                Origin::FromA => {
                    from_a += 1;
                    inherited += 1;
                }
                Origin::FromB => inherited += 1,
                Origin::Mutated => {}
            }
        }
    }
    let observed = from_a as f64 / inherited as f64;
    assert!(
        within_sigma(observed, 0.5, inherited, 6.0),
        "fraction from parent A {observed}"
    );
}

/// Sparse mutations show no lag-one dependence between neighbouring genes.
#[test]
fn sparse_mutations_are_independent_between_neighbours() {
    for rate in [0.01, 0.02] {
        let mut pairs = 0_u64;
        let mut both = 0_u64;
        let mut singles = 0_u64;
        for seed in 0..RUNS {
            let flags: Vec<bool> = origins(settings(BlendKernel::Sparse, rate), seed, WIDTH)
                .into_iter()
                .map(|gene| gene == Origin::Mutated)
                .collect();
            singles += flags.iter().filter(|&&flag| flag).count() as u64;
            for window in flags.windows(2) {
                pairs += 1;
                both += u64::from(window[0] && window[1]);
            }
        }
        let observed = both as f64 / pairs as f64;
        let expected = rate * rate;
        let sd = (expected * (1.0 - expected) / pairs as f64).sqrt();
        assert!(
            (observed - expected).abs() <= 6.0 * sd,
            "rate {rate}: adjacent pair frequency {observed}, expected {expected}, singles {singles}"
        );
    }
}

/// Sparse gaps between mutations have the geometric mean `(1 - rate) / rate`.
#[test]
fn sparse_gaps_between_mutations_follow_the_geometric_mean() {
    let rate = 0.01;
    let width = 4_000;
    let mut gaps = Vec::new();
    for seed in 0..50 {
        let mut last: Option<usize> = None;
        for (index, gene) in origins(settings(BlendKernel::Sparse, rate), seed, width)
            .into_iter()
            .enumerate()
        {
            if gene == Origin::Mutated {
                if let Some(previous) = last {
                    gaps.push((index - previous - 1) as f64);
                }
                last = Some(index);
            }
        }
    }
    let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
    let expected = (1.0 - rate) / rate;
    let sd = ((1.0 - rate) / rate) / (gaps.len() as f64).sqrt();
    assert!(
        (mean - expected).abs() <= 6.0 * sd,
        "mean gap {mean}, expected {expected} over {} gaps",
        gaps.len()
    );
}

/// Rate 0 never mutates and rate 1 always mutates, for both kernels.
#[test]
fn probability_zero_never_mutates_and_one_always_mutates() {
    for kernel in [BlendKernel::Dense, BlendKernel::Sparse] {
        let (none, _) = mutation_stats(settings(kernel, 0.0));
        assert_eq!(none, 0, "{kernel:?} at 0");
        let (all, total) = mutation_stats(settings(kernel, 1.0));
        assert_eq!(all, total, "{kernel:?} at 1");
    }
}

/// Every tail width keeps the output keys inside `[0, 1)` for both kernels.
#[test]
fn every_tail_width_is_handled_inside_the_unit_interval() {
    let widths = [0, 1, 2, 63, 64, 65, 127, 128, 129, 1_000];
    for kernel in [BlendKernel::Dense, BlendKernel::Sparse] {
        for rate in [0.0, 1e-9, 0.01, 0.5, 1.0] {
            for &width in &widths {
                for seed in 0..8 {
                    let parent_a = vec![PARENT_A; width];
                    let parent_b = vec![PARENT_B; width];
                    let mut child = vec![-1.0; width];
                    blend_with(
                        &parent_a,
                        &parent_b,
                        true,
                        &mut child,
                        &mut Rng::new(seed),
                        settings(kernel, rate),
                    );
                    assert!(
                        child.iter().all(|key| (0.0..1.0).contains(key)),
                        "{kernel:?} rate {rate} width {width} seed {seed}"
                    );
                }
            }
        }
    }
}

/// A million-gene sparse blend at a tiny rate mutates at most one gene and stays in range.
#[test]
fn sparse_handles_a_very_long_vector_with_a_tiny_rate() {
    let width = 1_000_000;
    let parent_a = vec![PARENT_A; width];
    let parent_b = vec![PARENT_B; width];
    let mut child = vec![0.0; width];
    blend_with(
        &parent_a,
        &parent_b,
        false,
        &mut child,
        &mut Rng::new(11),
        settings(BlendKernel::Sparse, 1e-9),
    );
    assert!(child.iter().all(|key| (0.0..1.0).contains(key)));
    let mutated = child
        .iter()
        .filter(|&&key| origin(key) == Origin::Mutated)
        .count();
    assert!(mutated <= 1, "mutated {mutated}");
}

/// The sparse kernel gives identical origins for the same seed.
#[test]
fn sparse_is_reproducible_for_a_fixed_seed() {
    let first = origins(settings(BlendKernel::Sparse, 0.02), 42, WIDTH);
    let second = origins(settings(BlendKernel::Sparse, 0.02), 42, WIDTH);
    assert_eq!(first, second);
}

/// NaN, infinite and out-of-range rates are rejected for both kernels.
#[test]
fn invalid_rates_are_rejected_before_use() {
    for rate in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1e-9,
        1.0 + 1e-9,
    ] {
        assert!(
            BlendSettings::new(BlendKernel::Sparse, rate).is_err(),
            "rate {rate}"
        );
        assert!(
            BlendSettings::new(BlendKernel::Dense, rate).is_err(),
            "rate {rate}"
        );
    }
    assert!(BlendSettings::new(BlendKernel::Sparse, 0.0).is_ok());
    assert!(BlendSettings::new(BlendKernel::Sparse, 1.0).is_ok());
}

/// `Config::validate` rejects a NaN blend rate and accepts a valid one.
#[test]
fn configuration_rejects_an_invalid_blend_rate() {
    let invalid = Config {
        blend: BlendSettings {
            kernel: BlendKernel::Sparse,
            mutation_rate: f64::NAN,
        },
        ..Config::default()
    };
    assert!(invalid.validate().is_err());
    let valid = Config {
        blend: settings(BlendKernel::Sparse, 0.01),
        ..Config::default()
    };
    assert!(valid.validate().is_ok());
    assert_eq!(Config::default().blend, BlendSettings::default());
}

/// Kernel names parse exactly as `dense` or `sparse` and reject all others.
#[test]
fn kernel_names_parse_and_reject_unknown_values() {
    assert_eq!("dense".parse::<BlendKernel>(), Ok(BlendKernel::Dense));
    assert_eq!("sparse".parse::<BlendKernel>(), Ok(BlendKernel::Sparse));
    for rejected in ["", "Sparse", "geometric", "fallback"] {
        assert!(rejected.parse::<BlendKernel>().is_err(), "{rejected}");
    }
}

/// A sparse portfolio run stays within its evaluation cap, is reproducible and returns a witnessed cost.
#[test]
fn portfolio_with_sparse_blending_stays_within_budget_and_verifies() {
    let profits: Vec<i64> = (0..12).map(|index| 5 + (index * 17) % 23).collect();
    let weights: Vec<i64> = (0..12).map(|index| 3 + (index * 11) % 19).collect();
    let problem = Knapsack::new(&profits, &weights, 30);
    let spec = Spec {
        algorithm: Algorithm::Lns,
        offline: vec![0.1, 0.3, 1.0, 0.95],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    };
    let config = Config {
        time_limit: 60.0,
        seed: 21,
        threads: Some(1),
        max_evaluations: Some(60),
        nelder_mead_budget: Some(5),
        blend: settings(BlendKernel::Sparse, 0.01),
        ..Config::default()
    };
    let first = run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("runs");
    let second = run_portfolio(&problem, std::slice::from_ref(&spec), &config).expect("runs");
    for report in &first.reports {
        assert!(
            report.evaluations <= 60,
            "evaluations {}",
            report.evaluations
        );
    }
    assert_eq!(first.best_keys, second.best_keys);
    assert_eq!(first.best_cost, second.best_cost);
    assert_eq!(first.best_cost, problem.evaluate(&first.best_keys));
}

/// An explicit dense 2% configuration gives the same portfolio result as the default configuration.
#[test]
fn default_portfolio_is_unchanged_by_the_explicit_dense_default() {
    let profits: Vec<i64> = (0..12).map(|index| 5 + (index * 17) % 23).collect();
    let weights: Vec<i64> = (0..12).map(|index| 3 + (index * 11) % 19).collect();
    let problem = Knapsack::new(&profits, &weights, 30);
    let spec = Spec {
        algorithm: Algorithm::Lns,
        offline: vec![0.1, 0.3, 1.0, 0.95],
        states: Vec::new(),
        adaptive: false,
        action_space: ActionSpace::Unrestricted,
    };
    let base = Config {
        time_limit: 60.0,
        seed: 21,
        threads: Some(1),
        max_evaluations: Some(60),
        ..Config::default()
    };
    let explicit = Config {
        blend: settings(BlendKernel::Dense, 0.02),
        ..base.clone()
    };
    let legacy = run_portfolio(&problem, std::slice::from_ref(&spec), &base).expect("runs");
    let named = run_portfolio(&problem, std::slice::from_ref(&spec), &explicit).expect("runs");
    assert_eq!(legacy.best_keys, named.best_keys);
    assert_eq!(legacy.best_cost, named.best_cost);
}

/// Subnormal and near-one rates keep both kernels finite, in range, and free of gap overflow.
#[test]
fn subnormal_and_near_one_rates_keep_gaps_finite_and_keys_in_range() {
    for rate in [f64::MIN_POSITIVE, 5e-324, 1e-300, 1.0 - f64::EPSILON] {
        for kernel in [BlendKernel::Dense, BlendKernel::Sparse] {
            for seed in 0..4 {
                let (parent_a, parent_b) = (vec![PARENT_A; 4_096], vec![PARENT_B; 4_096]);
                let mut child = vec![-1.0; 4_096];
                blend_with(
                    &parent_a,
                    &parent_b,
                    true,
                    &mut child,
                    &mut Rng::new(seed),
                    settings(kernel, rate),
                );
                assert!(
                    child.iter().all(|key| (0.0..1.0).contains(key)),
                    "{kernel:?} rate {rate} seed {seed}"
                );
            }
        }
    }
    let tiny = origins(settings(BlendKernel::Sparse, 1e-300), 7, 4_096);
    assert!(tiny.iter().all(|&gene| gene != Origin::Mutated));
}

/// Returns the fixed 12-item Knapsack profits and weights used by the search tests.
fn portfolio_knapsack() -> (Vec<i64>, Vec<i64>) {
    let profits = (0..12).map(|index| 5 + (index * 17) % 23).collect();
    let weights = (0..12).map(|index| 3 + (index * 11) % 19).collect();
    (profits, weights)
}

/// A cancel flag raised before the call stops cooperative Nelder-Mead with zero evaluations. Cancellation is reachable only at `Search` level: `run_portfolio` and the Python entry point create their own cancel flag and expose no caller cancel.
#[test]
fn sparse_nelder_mead_stops_with_zero_evaluations_when_cancelled() {
    let (profits, weights) = portfolio_knapsack();
    let problem = Knapsack::new(&profits, &weights, 30);
    let cancel = AtomicBool::new(true);
    let pool = Pool::new(4);
    let mut rng = Rng::new(3);
    let now = Instant::now();
    let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
        .with_blend(settings(BlendKernel::Sparse, 0.01));
    let mut keys = vec![0.5; 12];
    let outcome = NelderMead::new(PoolPolicy::Elite).run_exchange(
        &mut keys,
        f64::INFINITY,
        &mut search,
        &pool,
        &mut rng,
    );
    assert_eq!(outcome, Err(Stop::Cancelled));
    assert_eq!(search.evaluations(), 0);
}

/// Cooperative Nelder-Mead never scores more vectors than its nested budget or the global cap, and its returned cost equals the independent re-evaluation of its keys. The nested bound is exact because `NelderMead` charges each batch against `ends_at = start + budget` and refuses any batch that would exceed it (`operators.rs` `charge`); the test starts from zero evaluations, so `ends_at` equals the budget.
#[test]
fn sparse_nelder_mead_respects_nested_and_global_budgets_with_witness() {
    let (profits, weights) = portfolio_knapsack();
    let problem = Knapsack::new(&profits, &weights, 30);
    for kernel in [BlendKernel::Dense, BlendKernel::Sparse] {
        for (global, nested) in [(500_u64, 5_u64), (3, 5), (500, 1)] {
            let cancel = AtomicBool::new(false);
            let pool = Pool::new(4);
            let mut rng = Rng::new(17);
            let now = Instant::now();
            let mut search = Search::new(&problem, &cancel, now, now + Duration::from_secs(30), 0)
                .with_max_evaluations(global)
                .with_nelder_mead_budget(Some(nested))
                .with_blend(settings(kernel, 0.01));
            let mut keys = vec![0.5; 12];
            let start = problem.evaluate(&keys);
            let outcome = NelderMead::new(PoolPolicy::Elite).run_exchange(
                &mut keys,
                start,
                &mut search,
                &pool,
                &mut rng,
            );
            assert!(
                search.evaluations() <= global,
                "{kernel:?} global {global}: {}",
                search.evaluations()
            );
            assert!(
                search.evaluations() <= nested,
                "{kernel:?} nested {nested}: {}",
                search.evaluations()
            );
            if let Ok(cost) = outcome {
                assert_eq!(cost, problem.evaluate(&keys), "{kernel:?} witness");
            }
        }
    }
}
