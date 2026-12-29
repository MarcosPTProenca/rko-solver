//! Native Rust CLI driver for the #115 multi-family non-inferiority promotion gate.
//!
//! Objective:
//! - Solve instances from any of the seven gate families (`knapsack`, `rastrigin`, `ackley`,
//!   `rosenbrock`, `tsp`, `mdkp`, `qap`) across frozen disjoint cohorts (`calibration`, `test`,
//!   `confirmation`), verify every incumbent independently, and emit machine-readable JSON.
//!
//! Technical approach:
//! - Links `rko-core` directly with zero external crates.
//! - Exposes `rko-gate solve` so `benchmarks/gate/run.py` can run paired comparisons across
//!   families without any Python solver backend, and `rko-gate verify` so the baseline binary
//!   can re-score the incumbent keys reported by the candidate binary.
//!
//! Flow (pseudocode):
//! 1. Parse `--family`, `--cohort`, `--index`, `--dimension`, `--mode`, `--evaluations`, `--seed`.
//! 2. Build the frozen cohort instance, run `rko_core::engine::run_portfolio`, and verify keys.
//! 3. Print one JSON object containing `fingerprint`, `best_cost`, `feasible`, `verified`,
//!    `evaluations.total` and `keys`.
//! 4. For `verify`, rebuild the instance and check `--keys` and `--cost` without searching.
//!
//! Important criteria:
//! - Exits non-zero if verification fails or arguments are invalid.
//!
//! Inputs/Outputs:
//! - Input: CLI flags.
//! - Output: JSON record on stdout.

mod families;

use families::{Cohort, Family, build_instance};
use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::Algorithm;
use rko_core::presets;
use std::env;
use std::process::ExitCode;

const USAGE: &str = "usage: rko-gate solve|verify --family NAME --cohort calibration|test|confirmation --index N [--dimension D] [--mode brkga_ils|default|multistart --evaluations E --seed S | --keys K1,K2,.. --cost C]";

struct Args {
    verify: bool,
    keys: Vec<f64>,
    cost: Option<f64>,
    family: Family,
    cohort: Cohort,
    index: u64,
    dimension: Option<usize>,
    mode: String,
    evaluations: u64,
    seed: u64,
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    let verify = match raw.first().map(String::as_str) {
        Some("solve") => false,
        Some("verify") => true,
        _ => return Err(USAGE.to_owned()),
    };
    let mut keys = Vec::new();
    let mut cost: Option<f64> = None;
    let mut family_name = String::new();
    let mut cohort_name = String::from("test");
    let mut index = 0_u64;
    let mut dimension: Option<usize> = None;
    let mut mode = String::from("brkga_ils");
    let mut evaluations = 200_u64;
    let mut seed = 0_u64;
    let mut i = 1;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let val = raw
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--family" => family_name = val.clone(),
            "--cohort" => cohort_name = val.clone(),
            "--index" => {
                index = val
                    .parse()
                    .map_err(|_| format!("invalid --index '{val}'"))?
            }
            "--dimension" => {
                dimension = Some(
                    val.parse()
                        .map_err(|_| format!("invalid --dimension '{val}'"))?,
                );
            }
            "--mode" => mode = val.clone(),
            "--evaluations" => {
                evaluations = val
                    .parse()
                    .map_err(|_| format!("invalid --evaluations '{val}'"))?;
            }
            "--seed" => seed = val.parse().map_err(|_| format!("invalid --seed '{val}'"))?,
            "--keys" => keys = parse_keys(val)?,
            "--cost" => {
                cost = Some(val.parse().map_err(|_| format!("invalid --cost '{val}'"))?);
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 2;
    }
    if family_name.is_empty() {
        return Err("--family is required".to_owned());
    }
    if evaluations == 0 {
        return Err("--evaluations must be positive".to_owned());
    }
    Ok(Args {
        verify,
        keys,
        cost,
        family: Family::parse(&family_name)?,
        cohort: Cohort::parse(&cohort_name)?,
        index,
        dimension,
        mode,
        evaluations,
        seed,
    })
}

fn parse_keys(text: &str) -> Result<Vec<f64>, String> {
    text.split(',')
        .map(|part| match part.parse::<f64>() {
            Ok(key) if (0.0..=1.0).contains(&key) => Ok(key),
            _ => Err(format!("invalid random key '{part}'")),
        })
        .collect()
}

fn verify(args: &Args) -> Result<(), String> {
    let dim = args
        .dimension
        .unwrap_or_else(|| args.family.default_dimension());
    let cost = args.cost.ok_or("--cost is required")?;
    if args.keys.len() != dim {
        return Err(format!(
            "--keys must hold {dim} values, got {}",
            args.keys.len()
        ));
    }
    let (problem, fingerprint) = build_instance(args.family, args.cohort, args.index, dim);
    let check = problem.verify_keys(&args.keys, cost);
    println!(
        "{{\"schema_version\":2,\"fingerprint\":\"{fingerprint:016x}\",\"feasible\":{},\"verified\":{}}}",
        check.feasible, check.verified,
    );
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    let dim = args
        .dimension
        .unwrap_or_else(|| args.family.default_dimension());
    let (problem, fingerprint) = build_instance(args.family, args.cohort, args.index, dim);
    let specs = match args.mode.as_str() {
        "brkga_ils" => vec![
            presets::spec(Algorithm::Brkga, false),
            presets::spec(Algorithm::Ils, false),
        ],
        "default" => presets::portfolio(),
        "multistart" => vec![presets::spec(Algorithm::MultiStart, false)],
        other => return Err(format!("unknown --mode '{other}'")),
    };
    let count = specs.len() as u64;
    if !args.evaluations.is_multiple_of(count) {
        return Err(format!(
            "--evaluations ({}) must be divisible by portfolio size ({count})",
            args.evaluations
        ));
    }
    let config = Config {
        time_limit: 3600.0,
        seed: args.seed,
        threads: Some(1),
        max_evaluations: Some(args.evaluations / count),
        ..Config::default()
    };
    let result =
        run_portfolio(&problem, &specs, &config).map_err(|err| format!("solver failed: {err}"))?;
    let check = problem.verify_keys(&result.best_keys, result.best_cost);
    let total_evals: u64 = result.reports.iter().map(|r| r.evaluations).sum();
    let keys: Vec<String> = result.best_keys.iter().map(f64::to_string).collect();
    println!(
        "{{\"schema_version\":2,\"family\":\"{}\",\"cohort\":\"{:?}\",\"index\":{},\"dimension\":{dim},\"fingerprint\":\"{fingerprint:016x}\",\"mode\":\"{}\",\"best_cost\":{},\"feasible\":{},\"verified\":{},\"evaluations\":{{\"total\":{total_evals}}},\"keys\":[{}]}}",
        args.family.as_str(),
        args.cohort,
        args.index,
        args.mode,
        result.best_cost,
        check.feasible,
        check.verified,
        keys.join(","),
    );
    if !check.verified {
        return Err("independent witness verification failed".to_owned());
    }
    Ok(())
}

fn main() -> ExitCode {
    let outcome = parse_args().and_then(|args| {
        if args.verify {
            verify(&args)
        } else {
            run(&args)
        }
    });
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::from(2)
        }
    }
}
