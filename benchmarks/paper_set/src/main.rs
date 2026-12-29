//! Native Rust CLI driver for the #178 paper benchmark set (TSP, MDKP, QAP).
//!
//! Objective:
//! - Solve TSPLIB, OR-Library MDKP, and QAPLIB instances through `rko-core`, verify every
//!   incumbent with an independent verifier, and emit versioned JSON compatible with
//!   `benchmarks/measurement/arms.py`.
//!
//! Technical approach:
//! - Supports `default` (the canonical 10-algorithm portfolio) and `multistart` (single
//!   `MultiStart` baseline) with equal total evaluation budgets (`per_algo = total / k`).
//! - Zero external crates beyond `rko-core`.
//!
//! Flow (pseudocode):
//! 1. Parse CLI arguments (`solve --family ... --instance ... --mode ... --total-evaluations ... --seed ...`).
//! 2. Load the instance, run `rko_core::engine::run_portfolio`, and run the independent verifier.
//! 3. Print one JSON object containing `evaluations.total`, `best_objective`, `feasible`, `verified`, and `searches`.
//!
//! Important criteria:
//! - Exits non-zero if verification fails or arguments are invalid.
//! - `verified` means the claimed cost matches an independent recomputation; for MDKP an
//!   infeasible incumbent keeps `feasible: false` and is checked against its penalized cost.
//!
//! Inputs/Outputs:
//! - Input: CLI flags and local path to a digest-verified instance file.
//! - Output: JSON summary on stdout.

mod mdkp;
mod qap;
mod tsp;

use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::ipr::{IprEndpointSelector, IprOptions, IprStrategy};
use rko_core::mh::{Algorithm, Spec};
use rko_core::pool::ReplacementPolicy;
use rko_core::presets::{self, ParameterProfile};
use rko_core::problem::Problem;
use rko_core::report::PortfolioResult;
use std::env;
use std::fs;
use std::process::ExitCode;
use std::str::FromStr;

struct Args {
    family: String,
    instance: String,
    index: usize,
    mode: String,
    profile: ParameterProfile,
    adaptive: bool,
    total_evaluations: Option<u64>,
    time_limit: Option<f64>,
    pool_size: usize,
    pool_replacement: ReplacementPolicy,
    ipr_options: IprOptions,
    history_limit: usize,
    seed: u64,
    threads: usize,
}

fn apply_flag(args: &mut Args, flag: &str, val: &str) -> Result<(), String> {
    match flag {
        "--family" => args.family = val.to_owned(),
        "--instance" => args.instance = val.to_owned(),
        "--index" => {
            args.index = val
                .parse()
                .map_err(|_| format!("invalid --index '{val}'"))?;
        }
        "--mode" => args.mode = val.to_owned(),
        "--profile" => args.profile = ParameterProfile::from_str(val)?,
        "--adaptation" => {
            args.adaptive = match val {
                "adaptive" => true,
                "fixed" => false,
                other => {
                    return Err(format!(
                        "invalid --adaptation '{other}'; use adaptive or fixed"
                    ));
                }
            };
        }
        "--total-evaluations" => {
            let parsed = val
                .parse()
                .map_err(|_| format!("invalid --total-evaluations '{val}'"))?;
            args.total_evaluations = Some(parsed);
        }
        "--time-limit" => {
            let parsed: f64 = val
                .parse()
                .map_err(|_| format!("invalid --time-limit '{val}'"))?;
            if !parsed.is_finite() || parsed <= 0.0 {
                return Err(format!("--time-limit must be positive and finite: '{val}'"));
            }
            args.time_limit = Some(parsed);
        }
        "--pool-size" => {
            args.pool_size = val
                .parse()
                .map_err(|_| format!("invalid --pool-size '{val}'"))?;
        }
        "--pool-replacement" => {
            args.pool_replacement = ReplacementPolicy::from_str(val)?;
        }
        "--ipr-strategy" => {
            args.ipr_options.strategy = IprStrategy::from_str(val)?;
        }
        "--ipr-selector" => {
            args.ipr_options.endpoint_selector = IprEndpointSelector::from_str(val)?;
        }
        "--history-limit" => {
            args.history_limit = val
                .parse()
                .map_err(|_| format!("invalid --history-limit '{val}'"))?;
        }
        "--seed" => {
            args.seed = val.parse().map_err(|_| format!("invalid --seed '{val}'"))?;
        }
        "--threads" => {
            args.threads = val
                .parse()
                .map_err(|_| format!("invalid --threads '{val}'"))?;
        }
        other => return Err(format!("unknown flag '{other}'")),
    }
    Ok(())
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    if raw.first().map(String::as_str) != Some("solve") {
        return Err("usage: rko-paper-set solve --family tsp|mdkp|qap --instance PATH [--index N] --mode default|multistart [--profile default|v3] [--adaptation adaptive|fixed] [--total-evaluations N] [--time-limit S] [--pool-size N] [--pool-replacement current|rank|rank_cosine] --seed S [--threads T]".to_owned());
    }
    let mut args = Args {
        family: String::new(),
        instance: String::new(),
        index: 0,
        mode: String::from("default"),
        profile: ParameterProfile::Default,
        adaptive: true,
        total_evaluations: None,
        time_limit: None,
        pool_size: Config::default().pool_size,
        pool_replacement: ReplacementPolicy::Current,
        ipr_options: IprOptions::default(),
        history_limit: 0,
        seed: 0,
        threads: 1,
    };
    let mut i = 1;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let val = raw
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        apply_flag(&mut args, flag, val)?;
        i += 2;
    }
    if args.family.is_empty() || args.instance.is_empty() {
        return Err("--family and --instance are required".to_owned());
    }
    if args.total_evaluations.is_none() && args.time_limit.is_none() {
        args.total_evaluations = Some(10_000);
    }
    if args.total_evaluations == Some(0) || args.threads == 0 || args.pool_size == 0 {
        return Err("--total-evaluations, --threads and --pool-size must be positive".to_owned());
    }
    Ok(args)
}

fn build_specs(args: &Args) -> Result<Vec<Spec>, String> {
    if let Some(name) = args.mode.strip_prefix("single:") {
        let algo = Algorithm::parse(name)
            .ok_or_else(|| format!("unknown algorithm '{name}' in --mode {}", args.mode))?;
        return Ok(vec![presets::spec_for_profile(
            algo,
            args.adaptive,
            args.profile,
        )?]);
    }
    if let Some(name) = args.mode.strip_prefix("drop:") {
        let algo = Algorithm::parse(name)
            .ok_or_else(|| format!("unknown algorithm '{name}' in --mode {}", args.mode))?;
        let base = presets::portfolio_for_profile(args.profile, args.adaptive);
        let kept: Vec<Spec> = base.into_iter().filter(|s| s.algorithm != algo).collect();
        if kept.is_empty() {
            return Err(format!("dropping '{name}' leaves an empty portfolio"));
        }
        return Ok(kept);
    }
    match args.mode.as_str() {
        "default" | "independent" => {
            Ok(presets::portfolio_for_profile(args.profile, args.adaptive))
        }
        "multistart" => Ok(vec![presets::spec_for_profile(
            Algorithm::MultiStart,
            false,
            args.profile,
        )?]),
        other => Err(format!(
            "unknown --mode '{other}'; expected 'default', 'independent', 'multistart', 'single:<algo>', or 'drop:<algo>'"
        )),
    }
}

fn build_config(args: &Args, spec_count: usize) -> Result<Config, String> {
    let count = spec_count as u64;
    let max_evaluations = match args.total_evaluations {
        Some(total) => {
            if !total.is_multiple_of(count) {
                return Err(format!(
                    "--total-evaluations ({total}) must be divisible by portfolio size ({count})"
                ));
            }
            Some(total / count)
        }
        None => None,
    };
    Ok(Config {
        time_limit: args.time_limit.unwrap_or(3600.0),
        seed: args.seed,
        pool_size: args.pool_size,
        pool_replacement: args.pool_replacement,
        ipr_options: args.ipr_options,
        history_limit: args.history_limit,
        threads: Some(args.threads),
        max_evaluations,
        ..Config::default()
    })
}

fn execute_mode(
    problem: &dyn Problem,
    args: &Args,
    specs: &[Spec],
    config: &Config,
) -> Result<PortfolioResult, String> {
    if args.mode != "independent" {
        return run_portfolio(problem, specs, config)
            .map_err(|err| format!("solver failed: {err}"));
    }
    let mut best_cost = f64::INFINITY;
    let mut best_keys = Vec::new();
    let mut reports = Vec::with_capacity(specs.len());
    let mut total_elapsed = 0.0;
    let per_time = if args.time_limit.is_some() {
        config.time_limit / specs.len() as f64
    } else {
        config.time_limit
    };
    for (idx, spec) in specs.iter().enumerate() {
        let mut per_cfg = config.clone();
        per_cfg.seed = config.seed.wrapping_add(idx as u64);
        per_cfg.time_limit = per_time;
        per_cfg.threads = Some(1);
        let sub = run_portfolio(problem, std::slice::from_ref(spec), &per_cfg)
            .map_err(|err| format!("independent solver failed: {err}"))?;
        if sub.best_cost < best_cost {
            best_cost = sub.best_cost;
            best_keys = sub.best_keys;
        }
        total_elapsed += sub.elapsed;
        reports.extend(sub.reports);
    }
    Ok(PortfolioResult {
        best_keys,
        best_cost,
        reports,
        elapsed: total_elapsed,
        workers: 1,
        initialization: None,
        pool_credit: None,
        cycles: 1,
    })
}

struct EmitOutcome<'a> {
    family: &'a str,
    name: &'a str,
    mode: &'a str,
    objective: f64,
    reference: Option<f64>,
    feasible: bool,
    verified: bool,
}

fn anytime_json(result: &PortfolioResult) -> String {
    let mut points = Vec::new();
    let mut cum_evals = 0u64;
    let mut cum_elapsed = 0.0f64;
    let mut best = f64::INFINITY;
    for report in &result.reports {
        for pt in &report.history {
            if pt.cost < best {
                best = pt.cost;
                points.push(format!(
                    "[{},{:.6},{}]",
                    cum_evals + pt.evaluations,
                    cum_elapsed + pt.elapsed,
                    pt.cost
                ));
            }
        }
        cum_evals += report.evaluations;
        cum_elapsed += report.elapsed;
    }
    points.join(",")
}

fn emit_json(outcome: &EmitOutcome<'_>, result: &PortfolioResult) {
    let total_evals: u64 = result.reports.iter().map(|r| r.evaluations).sum();
    let ref_json = outcome
        .reference
        .map_or_else(|| "null".to_owned(), |v| format!("{v}"));
    let searches: Vec<String> = result
        .reports
        .iter()
        .map(|r| {
            format!(
                "{{\"algorithm\":\"{}\",\"evaluations\":{},\"stop_reason\":\"{}\"}}",
                r.algorithm,
                r.evaluations,
                r.stop.label()
            )
        })
        .collect();
    let anytime = anytime_json(result);
    println!(
        "{{\"schema_version\":1,\"family\":\"{}\",\"instance\":\"{}\",\"mode\":\"{}\",\"best_objective\":{},\"header_reference\":{ref_json},\"feasible\":{},\"verified\":{},\"evaluations\":{{\"total\":{total_evals}}},\"elapsed_s\":{:.6},\"searches\":[{}],\"anytime\":[{anytime}]}}",
        outcome.family,
        outcome.name,
        outcome.mode,
        outcome.objective,
        outcome.feasible,
        outcome.verified,
        result.elapsed,
        searches.join(",")
    );
}

fn run(args: &Args) -> Result<(), String> {
    let text = fs::read_to_string(&args.instance)
        .map_err(|err| format!("failed to read '{}': {err}", args.instance))?;
    let specs = build_specs(args)?;
    let config = build_config(args, specs.len())?;
    match args.family.as_str() {
        "tsp" => {
            let inst = tsp::parse_tsp(&text)?;
            let name = inst.name.clone();
            let problem = tsp::TspProblem::new(inst);
            let result = execute_mode(&problem, args, &specs, &config)?;
            let tour = tsp::decode_tour(&result.best_keys);
            let check = tsp::verify_tour(problem.instance(), &tour);
            let verified = check.feasible && (check.length as f64 - result.best_cost).abs() == 0.0;
            emit_json(
                &EmitOutcome {
                    family: "tsp",
                    name: &name,
                    mode: &args.mode,
                    objective: check.length as f64,
                    reference: None,
                    feasible: check.feasible,
                    verified,
                },
                &result,
            );
            if !verified {
                return Err("TSP independent verification failed".to_owned());
            }
        }
        "mdkp" => {
            let all = mdkp::parse_orlib_mdkp(&text)?;
            let inst = all
                .get(args.index)
                .cloned()
                .ok_or_else(|| format!("MDKP index {} out of range ({})", args.index, all.len()))?;
            let reference = inst.optimum;
            let problem = mdkp::MdkpProblem::new(inst);
            let result = execute_mode(&problem, args, &specs, &config)?;
            let selected = mdkp::decode_selection(&result.best_keys);
            let check = mdkp::verify_selection(problem.instance(), &selected);
            let verified = problem.instance().witnesses_cost(&check, result.best_cost);
            emit_json(
                &EmitOutcome {
                    family: "mdkp",
                    name: &format!("index:{}", args.index),
                    mode: &args.mode,
                    objective: check.profit,
                    reference,
                    feasible: check.feasible,
                    verified,
                },
                &result,
            );
            if !verified {
                return Err("MDKP independent verification failed".to_owned());
            }
        }
        "qap" => {
            let inst = qap::parse_qap(&text)?;
            let reference = inst.optimum.or(inst.best_known).map(|v| v as f64);
            let problem = qap::QapProblem::new(inst);
            let result = execute_mode(&problem, args, &specs, &config)?;
            let order = qap::decode_assignment(&result.best_keys);
            let check = qap::verify_assignment(problem.instance(), &order);
            let verified = check.feasible && (check.cost - result.best_cost).abs() <= 1e-9;
            emit_json(
                &EmitOutcome {
                    family: "qap",
                    name: &format!("size:{}", problem.instance().size),
                    mode: &args.mode,
                    objective: check.cost,
                    reference,
                    feasible: check.feasible,
                    verified,
                },
                &result,
            );
            if !verified {
                return Err("QAP independent verification failed".to_owned());
            }
        }
        other => {
            return Err(format!(
                "unknown --family '{other}'; expected 'tsp', 'mdkp' or 'qap'"
            ));
        }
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
