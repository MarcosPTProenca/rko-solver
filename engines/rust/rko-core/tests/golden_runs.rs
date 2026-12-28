//! Golden seeded runs of every algorithm preset.
//!
//! Objective:
//! - Detect any unintended change in what an algorithm or a preset computes.
//!
//! Technical approach:
//! - Each preset runs alone, fixed and adaptive, and the default portfolio runs once, on a
//!   small integer Knapsack with a seed, one worker and an evaluation limit far below the
//!   time limit, so the work never depends on machine speed.
//! - `golden/runs.txt` records per case the cost, an FNV-1a fingerprint of the key bits and
//!   each search's evaluation count and stop reason.
//!
//! Flow (pseudocode):
//! 1. Read a case name from the reference.
//! 2. Run its preset.
//! 3. Compare the whole line; report every case that differs.
//!
//! Important criteria:
//! - A failure means behavior changed. If intended, run with `RKO_UPDATE_GOLDEN=1` and review
//!   the diff of the reference like code.
//! - The integer objective keeps the reference independent of floating-point summation order.
//!
//! Inputs/Outputs:
//! - Input: a 60-item Knapsack, seed 11, 400 evaluations per search.
//! - Output: pass or fail, or a rewritten reference.

use rko_core::engine::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::Algorithm;
use rko_core::mh::Spec;
use rko_core::presets;
use rko_core::problem::Problem;

/// Penalized Knapsack selecting the items whose key exceeds one half.
struct Knapsack;

impl Problem for Knapsack {
    fn dimension(&self) -> usize {
        60
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let (mut profit, mut weight) = (0_i64, 0_i64);
        for (index, _) in (0_i64..).zip(keys).filter(|(_, key)| **key > 0.5) {
            profit += 10 + (index * 37) % 91;
            weight += 5 + (index * 53) % 47;
        }
        (100_000 * (weight - 700).max(0) - profit) as f64
    }
}

/// The searches of a case named `ALGORITHM/fixed`, `ALGORITHM/adaptive` or `default-portfolio`.
fn specs(case: &str) -> Vec<Spec> {
    case.split_once('/')
        .map_or_else(presets::portfolio, |(name, mode)| {
            let algorithm = Algorithm::parse(name).expect("known algorithm");
            vec![presets::spec(algorithm, mode == "adaptive")]
        })
}

/// Runs a case and renders its reference line.
fn line(case: &str) -> String {
    let config = Config {
        seed: 11,
        time_limit: 120.0,
        max_evaluations: Some(400),
        threads: Some(1),
        ..Config::default()
    };
    let result = run_portfolio(&Knapsack, &specs(case), &config).expect("run succeeds");
    let fingerprint = result
        .best_keys
        .iter()
        .flat_map(|key| key.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    let searches: Vec<String> = result
        .reports
        .iter()
        .map(|report| {
            format!(
                "{}:{}:{:?}",
                report.algorithm, report.evaluations, report.stop
            )
        })
        .collect();
    format!(
        "{case} {} {fingerprint:016x} {}",
        result.best_cost,
        searches.join(",")
    )
}

#[test]
fn presets_reproduce_the_reference_runs() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/runs.txt");
    let reference = std::fs::read_to_string(path).expect("reference exists");
    let measured: Vec<String> = reference
        .lines()
        .map(|row| line(row.split(' ').next().expect("case name")))
        .collect();
    if std::env::var_os("RKO_UPDATE_GOLDEN").is_some() {
        std::fs::write(path, measured.join("\n") + "\n").expect("reference is writable");
        return;
    }
    let changed: Vec<&String> = measured
        .iter()
        .zip(reference.lines())
        .filter(|(new, old)| new != old)
        .map(|(new, _)| new)
        .collect();
    assert!(changed.is_empty(), "behavior changed: {changed:#?}");
}

#[test]
fn every_algorithm_and_the_default_portfolio_are_frozen() {
    let reference = include_str!("golden/runs.txt");
    let names = Algorithm::all().into_iter().chain([
        Algorithm::Eils,
        Algorithm::Ts,
        Algorithm::Eda,
        Algorithm::Acor,
        Algorithm::Ails2,
        Algorithm::Alns,
    ]);
    for algorithm in names {
        let case = format!("{}/fixed ", algorithm.name());
        assert!(reference.contains(&case), "missing {case}");
    }
    assert!(reference.contains("default-portfolio "));
}
