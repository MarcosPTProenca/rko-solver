//! Native Rust CLI driver for the #115 multi-family non-inferiority promotion gate.
//!
//! Objective:
//! - Solve instances from any of the seven gate families (`knapsack`, `rastrigin`, `ackley`,
//!   `rosenbrock`, `tsp`, `mdkp`, `qap`) across frozen disjoint cohorts (`calibration`, `test`,
//!   `confirmation`), verify every incumbent independently, and emit machine-readable JSON.
//!
//! Technical approach:
//! - Links `rko-core` directly with zero external crates.
//! - Exposes `rko-gate solve` so `benchmarks/gate/non_inferiority.py` can run paired comparisons
//!   across families without any Python solver backend.
//!
//! Flow (pseudocode):
//! 1. Parse `--family`, `--cohort`, `--index`, `--dimension`, `--mode`, `--evaluations`, `--seed`.
//! 2. Build the frozen cohort instance, run `rko_core::engine::run_portfolio`, and verify keys.
//! 3. Print one JSON object containing `fingerprint`, `best_cost`, `feasible`, `verified`, and `evaluations.total`.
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

struct Args {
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
    if raw.first().map(String::as_str) != Some("solve") {
        return Err("usage: rko-gate solve --family NAME --cohort calibration|test|confirmation --index N [--dimension D] [--mode brkga_ils|default|multistart] --evaluations E --seed S".to_owned());
    }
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
        family: Family::parse(&family_name)?,
        cohort: Cohort::parse(&cohort_name)?,
        index,
        dimension,
        mode,
        evaluations,
        seed,
    })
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
    println!(
        "{{\"schema_version\":1,\"family\":\"{}\",\"cohort\":\"{:?}\",\"index\":{},\"dimension\":{dim},\"fingerprint\":\"{fingerprint:016x}\",\"mode\":\"{}\",\"best_cost\":{},\"feasible\":{},\"verified\":{},\"evaluations\":{{\"total\":{total_evals}}}}}",
        args.family.as_str(),
        args.cohort,
        args.index,
        args.mode,
        result.best_cost,
        check.feasible,
        check.verified,
    );
    if !check.verified {
        return Err("independent witness verification failed".to_owned());
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse_args().and_then(|args| run(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::from(2)
        }
    }
}
