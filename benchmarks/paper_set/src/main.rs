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
//! 2. `solve` runs `rko_core::engine::run_portfolio` and the independent verifier; `verify` re-scores
//!    given keys and a claimed cost without solving.
//! 3. Print one JSON object; `solve` includes the winning keys and the instance data fingerprint.
//!
//! Important criteria:
//! - Exits non-zero if verification fails or arguments are invalid.
//! - `verified` means the claimed cost matches an independent recomputation; for MDKP an
//!   infeasible incumbent keeps `feasible: false` and is checked against its penalized cost.
//!
//! Inputs/Outputs:
//! - Input: CLI flags and local path to a digest-verified instance file.
//! - Output: JSON summary on stdout.

mod instance;
mod mdkp;
mod pool_credit_json;
mod qap;
mod qtable_io;
mod qtable_metrics;
mod tsp;

use instance::{Instance, Judgement};
use qtable_io::{QTableIoStats, export_qtable, load_qtable};
use rko_core::boundary::Boundary;
use rko_core::config::Config;
use rko_core::engine::{ArchiveRetention, ArchiveRetrieval, RestartArchiveOptions, run_portfolio};
use rko_core::local_search::SwapNeighborhood;
use rko_core::local_search::{RvndOptions, RvndOrder};
use rko_core::mh::de::DeOptions;
use rko_core::mh::ipr::{IprEndpointSelector, IprOptions, IprStrategy};
use rko_core::mh::{Algorithm, Spec};
use rko_core::nm_exchange::NmExchangeOptions;
use rko_core::operators::NmPairSelector;
use rko_core::operators::ShakeMoves;
use rko_core::operators::{BlendKernel, BlendSettings};
use rko_core::pool::ReplacementPolicy;
use rko_core::presets::{self, ParameterProfile};
use rko_core::problem::Problem;
use rko_core::qlearning::{ActionSpace, QLearning};
use rko_core::report::PortfolioResult;
use rko_core::rng::Rng;
use rko_core::seeding::PrefillCollision;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

#[derive(Clone, Copy)]
enum NmBudgetArg {
    Legacy,
    Dimension,
    Fixed(u64),
}

#[derive(Clone, Copy)]
enum ShakeMovesArg {
    Exact(ShakeMoves),
    RankBlockHalf,
}

impl ShakeMovesArg {
    fn parse(text: &str) -> Result<Self, String> {
        if text == "rank_block:half" {
            return Ok(Self::RankBlockHalf);
        }
        ShakeMoves::from_str(text).map(Self::Exact)
    }

    fn resolve(self, dimension: usize) -> ShakeMoves {
        match self {
            Self::Exact(moves) => moves,
            Self::RankBlockHalf => ShakeMoves::RankBlockReversal {
                changed_keys: (dimension / 2).max(2),
            },
        }
    }
}

struct Args {
    command: String,
    keys: Vec<f64>,
    cost: Option<f64>,
    family: String,
    instance: String,
    index: usize,
    mode: String,
    profile: ParameterProfile,
    adaptive: bool,
    adjacent_actions: Option<bool>,
    progress_schedule: bool,
    total_evaluations: Option<u64>,
    time_limit: Option<f64>,
    pool_size: usize,
    pool_replacement: ReplacementPolicy,
    prefill: bool,
    prefill_collision: PrefillCollision,
    prefill_collision_retries: usize,
    nelder_mead_budget: NmBudgetArg,
    shake_moves: ShakeMovesArg,
    ls_strategy: u8,
    swap_neighborhood: SwapNeighborhood,
    chaos_local_search: bool,
    rvnd_options: RvndOptions,
    ipr_options: IprOptions,
    nm_pair_selector: NmPairSelector,
    nm_exchange: NmExchangeOptions,
    history_limit: usize,
    restart_fraction: f64,
    restart_archive: RestartArchiveOptions,
    blend: BlendSettings,
    boundary: Boundary,
    de_options: DeOptions,
    pool_credit: bool,
    binary_epoch_reward: bool,
    qtable_summary: bool,
    improvement_schedule: bool,
    qtable_import: Option<PathBuf>,
    qtable_export_path: Option<PathBuf>,
    seed: u64,
    threads: usize,
}

fn apply_flag(args: &mut Args, flag: &str, val: &str) -> Result<(), String> {
    match flag {
        "--family" => args.family = val.to_owned(),
        "--keys" => args.keys = parse_keys(val)?,
        "--cost" => {
            args.cost = Some(val.parse().map_err(|_| format!("invalid --cost '{val}'"))?);
        }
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
        "--action-space" => {
            args.adjacent_actions = Some(parse_action_space(val)?);
        }
        "--progress-schedule" => {
            args.progress_schedule = parse_on_off(val, "--progress-schedule")?;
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
        "--prefill-mode" => {
            let (prefill, collision) = parse_prefill_mode(val)?;
            args.prefill = prefill;
            args.prefill_collision = collision;
        }
        "--prefill-retries" => {
            args.prefill_collision_retries = val
                .parse()
                .map_err(|_| format!("invalid --prefill-retries '{val}'"))?;
        }
        "--nelder-mead-budget" => {
            args.nelder_mead_budget = parse_nm_budget(val)?;
        }
        "--shake-moves" => {
            args.shake_moves = ShakeMovesArg::parse(val)?;
        }
        "--ls-strategy" => {
            args.ls_strategy = val
                .parse()
                .map_err(|_| format!("invalid --ls-strategy '{val}'"))?;
        }
        "--swap-neighborhood" => {
            args.swap_neighborhood = SwapNeighborhood::from_str(val)?;
        }
        "--chaos-local-search" => {
            args.chaos_local_search = parse_on_off(val, "--chaos-local-search")?;
        }
        "--rvnd-order" => {
            args.rvnd_options.order = RvndOrder::from_str(val)?;
        }
        "--rvnd-max-sweeps" => {
            args.rvnd_options.max_sweeps = parse_rvnd_max_sweeps(val)?;
        }
        "--rvnd-inline-nm" => {
            args.rvnd_options.include_nelder_mead = parse_on_off(val, "--rvnd-inline-nm")?;
        }
        "--ipr-strategy" => {
            args.ipr_options.strategy = IprStrategy::from_str(val)?;
        }
        "--ipr-selector" => {
            args.ipr_options.endpoint_selector = IprEndpointSelector::from_str(val)?;
        }
        "--nm-pair-selector" => {
            args.nm_pair_selector = NmPairSelector::from_str(val)?;
        }
        "--nm-exchange" => {
            args.nm_exchange.enabled = parse_on_off(val, "--nm-exchange")?;
        }
        "--nm-tau-min" => {
            args.nm_exchange.tau_min = val
                .parse()
                .map_err(|_| format!("invalid --nm-tau-min '{val}'"))?;
        }
        "--nm-tau-max" => {
            args.nm_exchange.tau_max = val
                .parse()
                .map_err(|_| format!("invalid --nm-tau-max '{val}'"))?;
        }
        "--history-limit" => {
            args.history_limit = val
                .parse()
                .map_err(|_| format!("invalid --history-limit '{val}'"))?;
        }
        "--restart-fraction" => {
            args.restart_fraction = val
                .parse()
                .map_err(|_| format!("invalid --restart-fraction '{val}'"))?;
        }
        "--restart-archive-retention" => {
            args.restart_archive.enabled = true;
            args.restart_archive.retention = ArchiveRetention::from_str(val)?;
        }
        "--restart-archive-retrieval" => {
            args.restart_archive.enabled = true;
            args.restart_archive.retrieval = ArchiveRetrieval::from_str(val)?;
        }
        "--restart-archive-capacity" => {
            args.restart_archive.enabled = true;
            args.restart_archive.capacity = val
                .parse()
                .map_err(|_| format!("invalid --restart-archive-capacity '{val}'"))?;
        }
        "--blend-kernel" => {
            args.blend.kernel = BlendKernel::from_str(val)?;
        }
        "--blend-mutation-rate" => {
            let parsed: f64 = val
                .parse()
                .map_err(|_| format!("invalid --blend-mutation-rate '{val}'"))?;
            args.blend = BlendSettings::new(args.blend.kernel, parsed)?;
        }
        "--boundary" => {
            args.boundary = Boundary::from_str(val)?;
        }
        "--de-metropolis" => {
            args.de_options.metropolis = parse_on_off(val, "--de-metropolis")?;
        }
        "--de-refinement" => {
            args.de_options.best_refinement = parse_on_off(val, "--de-refinement")?;
        }
        "--pool-credit" => {
            args.pool_credit = parse_on_off(val, "--pool-credit")?;
        }
        "--binary-epoch-reward" => {
            args.binary_epoch_reward = parse_on_off(val, "--binary-epoch-reward")?;
        }
        "--qtable-summary" => {
            args.qtable_summary = parse_on_off(val, "--qtable-summary")?;
        }
        "--improvement-schedule" => {
            args.improvement_schedule = parse_on_off(val, "--improvement-schedule")?;
        }
        "--qtable-import" => {
            args.qtable_import = Some(PathBuf::from(val));
        }
        "--qtable-export-path" => {
            args.qtable_export_path = Some(PathBuf::from(val));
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

fn parse_action_space(text: &str) -> Result<bool, String> {
    match text {
        "unrestricted" => Ok(false),
        "adjacent" => Ok(true),
        other => Err(format!(
            "invalid --action-space '{other}'; use unrestricted or adjacent"
        )),
    }
}

fn parse_on_off(text: &str, flag: &str) -> Result<bool, String> {
    match text {
        "on" | "true" => Ok(true),
        "off" | "false" => Ok(false),
        other => Err(format!("invalid {flag} '{other}'; use on or off")),
    }
}

fn parse_prefill_mode(text: &str) -> Result<(bool, PrefillCollision), String> {
    match text {
        "none" => Ok((false, PrefillCollision::Keep)),
        "keep" => Ok((true, PrefillCollision::Keep)),
        "v3" => Ok((true, PrefillCollision::V3Perturb)),
        other => Err(format!(
            "invalid --prefill-mode '{other}'; use none, keep, or v3"
        )),
    }
}

fn parse_nm_budget(text: &str) -> Result<NmBudgetArg, String> {
    match text {
        "legacy" => Ok(NmBudgetArg::Legacy),
        "dim" => Ok(NmBudgetArg::Dimension),
        other => {
            let parsed: u64 = other.parse().map_err(|_| {
                format!(
                    "invalid --nelder-mead-budget '{other}'; use legacy, dim, or a positive integer"
                )
            })?;
            if parsed == 0 {
                return Err("--nelder-mead-budget must be positive".to_owned());
            }
            Ok(NmBudgetArg::Fixed(parsed))
        }
    }
}
fn parse_rvnd_max_sweeps(text: &str) -> Result<Option<usize>, String> {
    if text == "none" {
        return Ok(None);
    }
    text.parse::<usize>()
        .map(Some)
        .map_err(|_| format!("invalid --rvnd-max-sweeps '{text}'; use none or a positive integer"))
}

fn parse_keys(text: &str) -> Result<Vec<f64>, String> {
    text.split(',')
        .map(|part| match part.parse::<f64>() {
            Ok(key) if (0.0..=1.0).contains(&key) => Ok(key),
            _ => Err(format!("invalid random key '{part}'")),
        })
        .collect()
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    let command = raw.first().map(String::as_str);
    if !matches!(command, Some("solve" | "verify" | "graph-stats")) {
        return Err("usage: rko-paper-set solve --family tsp|mdkp|qap --instance PATH [--index N] --mode default|multistart [--profile default|v3] [--adaptation adaptive|fixed] [--action-space unrestricted|adjacent] [--progress-schedule on|off] [--total-evaluations N] [--time-limit S] [--pool-size N] [--pool-replacement current|rank|rank_cosine] --seed S [--threads T]; rko-paper-set verify --family F --instance PATH [--index N] --keys K,K,... --cost C; rko-paper-set graph-stats".to_owned());
    }
    let mut args = Args {
        command: command.unwrap_or("solve").to_owned(),
        keys: Vec::new(),
        cost: None,
        family: String::new(),
        instance: String::new(),
        index: 0,
        mode: String::from("default"),
        profile: ParameterProfile::Default,
        adaptive: true,
        adjacent_actions: None,
        progress_schedule: false,
        total_evaluations: None,
        time_limit: None,
        pool_size: Config::default().pool_size,
        pool_replacement: ReplacementPolicy::Current,
        prefill: false,
        prefill_collision: PrefillCollision::Keep,
        prefill_collision_retries: Config::default().prefill_collision_retries,
        nelder_mead_budget: NmBudgetArg::Legacy,
        shake_moves: ShakeMovesArg::Exact(ShakeMoves::Classic),
        ls_strategy: Config::default().ls_strategy,
        swap_neighborhood: SwapNeighborhood::Exhaustive,
        chaos_local_search: false,
        rvnd_options: RvndOptions::default(),
        ipr_options: IprOptions::default(),
        nm_pair_selector: NmPairSelector::Default,
        nm_exchange: NmExchangeOptions::default(),
        history_limit: 0,
        restart_fraction: 1.0,
        restart_archive: RestartArchiveOptions::default(),
        blend: BlendSettings::default(),
        boundary: Boundary::Reject,
        de_options: DeOptions::default(),
        pool_credit: false,
        binary_epoch_reward: false,
        qtable_summary: false,
        improvement_schedule: false,
        qtable_import: None,
        qtable_export_path: None,
        seed: 0,
        threads: 1,
    };
    if args.command == "graph-stats" {
        if raw.len() > 1 {
            return Err("graph-stats takes no flags".to_owned());
        }
        return Ok(args);
    }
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

fn axes_from_states(states: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let Some(first) = states.first() else {
        return Vec::new();
    };
    let mut axes = vec![Vec::new(); first.len()];
    for state in states {
        for (col, &value) in state.iter().enumerate() {
            axes[col].push(value);
        }
    }
    for axis in &mut axes {
        axis.sort_by(f64::total_cmp);
        axis.dedup_by(|a, b| a.total_cmp(b).is_eq());
    }
    axes
}

fn apply_action_space(specs: &mut [Spec], adjacent: Option<bool>) {
    let Some(adjacent) = adjacent else {
        return;
    };
    for spec in specs {
        if spec.adaptive && !spec.states.is_empty() {
            spec.action_space = if adjacent {
                ActionSpace::Adjacent {
                    axes: axes_from_states(&spec.states),
                }
            } else {
                ActionSpace::Unrestricted
            };
        }
    }
}

/// Largest worker count accepted by `repeat:<algo>:<count>`.
const MAX_REPEAT_COUNT: usize = 1024;

fn parse_repeat_specs(tail: &str, args: &Args) -> Result<Vec<Spec>, String> {
    let (name, count_text) = tail.rsplit_once(':').ok_or_else(|| {
        format!(
            "invalid --mode '{}'; expected 'repeat:<algo>:<count>'",
            args.mode
        )
    })?;
    let count: usize = count_text.parse().map_err(|_| {
        format!(
            "invalid repeat count '{count_text}' in --mode {}",
            args.mode
        )
    })?;
    if !(1..=MAX_REPEAT_COUNT).contains(&count) {
        return Err(format!(
            "repeat count must be between 1 and {MAX_REPEAT_COUNT} in --mode {}",
            args.mode
        ));
    }
    let algo = Algorithm::parse(name)
        .ok_or_else(|| format!("unknown algorithm '{name}' in --mode {}", args.mode))?;
    let spec = presets::spec_for_profile(algo, args.adaptive, args.profile)?;
    Ok(vec![spec; count])
}

fn parse_subset_specs(tail: &str, args: &Args) -> Result<Vec<Spec>, String> {
    if tail.trim().is_empty() {
        return Err(format!("empty algorithm subset in --mode {}", args.mode));
    }
    tail.split(',')
        .map(|name| {
            let trimmed = name.trim();
            let algo = Algorithm::parse(trimmed)
                .ok_or_else(|| format!("unknown algorithm '{trimmed}' in --mode {}", args.mode))?;
            presets::spec_for_profile(algo, args.adaptive, args.profile)
        })
        .collect()
}

fn build_specs(args: &Args) -> Result<Vec<Spec>, String> {
    let mut specs = if let Some(name) = args.mode.strip_prefix("single:") {
        let algo = Algorithm::parse(name)
            .ok_or_else(|| format!("unknown algorithm '{name}' in --mode {}", args.mode))?;
        vec![presets::spec_for_profile(
            algo,
            args.adaptive,
            args.profile,
        )?]
    } else if let Some(tail) = args.mode.strip_prefix("repeat:") {
        parse_repeat_specs(tail, args)?
    } else if let Some(tail) = args.mode.strip_prefix("subset:") {
        parse_subset_specs(tail, args)?
    } else if let Some(name) = args.mode.strip_prefix("drop:") {
        let algo = Algorithm::parse(name)
            .ok_or_else(|| format!("unknown algorithm '{name}' in --mode {}", args.mode))?;
        let base = presets::portfolio_for_profile(args.profile, args.adaptive);
        let kept: Vec<Spec> = base.into_iter().filter(|s| s.algorithm != algo).collect();
        if kept.is_empty() {
            return Err(format!("dropping '{name}' leaves an empty portfolio"));
        }
        kept
    } else {
        match args.mode.as_str() {
            "default" | "independent" => {
                presets::portfolio_for_profile(args.profile, args.adaptive)
            }
            "multistart" => vec![presets::spec_for_profile(
                Algorithm::MultiStart,
                false,
                args.profile,
            )?],
            "pso" => vec![presets::spec_for_profile(
                Algorithm::Pso,
                args.adaptive,
                args.profile,
            )?],
            other => {
                return Err(format!(
                    "unknown --mode '{other}'; expected 'default', 'independent', 'multistart', 'pso', 'single:<algo>', 'repeat:<algo>:<count>', 'subset:<a,b,...>', or 'drop:<algo>'"
                ));
            }
        }
    };
    apply_action_space(&mut specs, args.adjacent_actions);
    Ok(specs)
}

fn build_config(
    args: &Args,
    spec_count: usize,
    dimension: usize,
) -> Result<(Config, QTableIoStats), String> {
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
    let nelder_mead_budget = match args.nelder_mead_budget {
        NmBudgetArg::Legacy => None,
        NmBudgetArg::Dimension => Some(u64::try_from(dimension).unwrap_or(u64::MAX)),
        NmBudgetArg::Fixed(limit) => Some(limit),
    };
    let (qtable_import, io_stats) = match &args.qtable_import {
        Some(path) => {
            let (snapshot, stats) = load_qtable(path)?;
            (Some(snapshot), stats)
        }
        None => (None, QTableIoStats::default()),
    };
    let config = Config {
        time_limit: args.time_limit.unwrap_or(3600.0),
        seed: args.seed,
        pool_size: args.pool_size,
        pool_replacement: args.pool_replacement,
        prefill: args.prefill,
        prefill_collision: args.prefill_collision,
        prefill_collision_retries: args.prefill_collision_retries,
        nelder_mead_budget,
        shake_moves: args.shake_moves.resolve(dimension),
        ls_strategy: args.ls_strategy,
        swap_neighborhood: args.swap_neighborhood,
        chaos_local_search: args.chaos_local_search,
        rvnd_options: args.rvnd_options,
        ipr_options: args.ipr_options,
        nm_pair_selector: args.nm_pair_selector,
        nm_exchange: args.nm_exchange,
        history_limit: args.history_limit,
        restart_fraction: args.restart_fraction,
        restart_archive: args.restart_archive,
        progress_schedule: args.progress_schedule,
        blend: args.blend,
        boundary: args.boundary,
        de_options: args.de_options,
        pool_credit: args.pool_credit,
        binary_epoch_reward: args.binary_epoch_reward,
        qtable_export: args.qtable_summary || args.qtable_export_path.is_some(),
        improvement_schedule: args.improvement_schedule,
        qtable_import,
        threads: Some(args.threads),
        max_evaluations,
        ..Config::default()
    };
    Ok((config, io_stats))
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
    let started = Instant::now();
    let workers = args.threads.clamp(1, specs.len());
    let outcomes = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                scope.spawn(move || run_independent_worker(problem, args, specs, config, worker))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| "an independent worker panicked".to_owned())?
            })
            .collect::<Result<Vec<_>, String>>()
    })?;
    let mut indexed: Vec<(usize, PortfolioResult)> = outcomes.into_iter().flatten().collect();
    indexed.sort_by_key(|(index, _)| *index);
    let mut best_cost = f64::INFINITY;
    let mut best_keys = Vec::new();
    let mut reports = Vec::with_capacity(specs.len());
    for (_, sub) in indexed {
        if sub.best_cost < best_cost {
            best_cost = sub.best_cost;
            best_keys = sub.best_keys;
        }
        reports.extend(sub.reports);
    }
    Ok(PortfolioResult {
        best_keys,
        best_cost,
        reports,
        elapsed: started.elapsed().as_secs_f64(),
        workers,
        initialization: None,
        pool_credit: None,
        restart_archive: None,
        cycles: 1,
    })
}

/// Runs the searches of one worker without sharing: each has its own pool, and the worker takes
/// every `workers`-th spec and splits the time limit evenly, as the cooperative engine assigns them.
/// Path-relinking options reach only the IPR search, because the engine rejects them elsewhere.
fn run_independent_worker(
    problem: &dyn Problem,
    args: &Args,
    specs: &[Spec],
    config: &Config,
    worker: usize,
) -> Result<Vec<(usize, PortfolioResult)>, String> {
    let workers = args.threads.clamp(1, specs.len());
    let assigned: Vec<usize> = (worker..specs.len()).step_by(workers).collect();
    let share = if args.time_limit.is_some() {
        config.time_limit / assigned.len() as f64
    } else {
        config.time_limit
    };
    assigned
        .into_iter()
        .map(|index| {
            let mut isolated = config.clone();
            isolated.seed = config.seed.wrapping_add(index as u64);
            isolated.time_limit = share;
            isolated.threads = Some(1);
            if specs[index].algorithm != Algorithm::Ipr {
                isolated.ipr_options = IprOptions::default();
            }
            run_portfolio(problem, std::slice::from_ref(&specs[index]), &isolated)
                .map(|result| (index, result))
                .map_err(|err| format!("independent solver failed: {err}"))
        })
        .collect()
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

fn print_solve(
    instance: &Instance,
    mode: &str,
    judgement: &Judgement,
    result: &rko_core::report::PortfolioResult,
    io_stats: QTableIoStats,
    summarize: bool,
) {
    let search_evals: u64 = result.reports.iter().map(|r| r.evaluations).sum();
    let (init_evals, init_collisions, init_collision_evals, init_pool_len) =
        result.initialization.map_or((0, 0, 0, 0), |init| {
            (
                init.evaluations,
                init.collisions,
                init.collision_evaluations,
                init.pool_len,
            )
        });
    let total_evals = search_evals + init_evals;
    let ref_json = instance
        .reference()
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
    let keys: Vec<String> = result.best_keys.iter().map(f64::to_string).collect();
    let anytime = anytime_json(result);
    let credit = pool_credit_json::pool_credit_field(result.pool_credit.as_ref(), result.best_cost);
    let qtable_summary = if summarize {
        qtable_metrics::summary_field(&result.reports)
    } else {
        String::new()
    };
    let qtable_io = io_stats.json_field();
    println!(
        "{{\"schema_version\":2,\"family\":\"{}\",\"instance\":\"{}\",\"mode\":\"{mode}\",\"best_objective\":{},\"best_cost\":{},\"header_reference\":{ref_json},\"feasible\":{},\"verified\":{},\"fingerprint\":\"{:016x}\",\"evaluations\":{{\"total\":{total_evals},\"search\":{search_evals},\"initialization\":{init_evals}}},\"initialization\":{{\"evaluations\":{init_evals},\"collisions\":{init_collisions},\"collision_evaluations\":{init_collision_evals},\"pool_len\":{init_pool_len}}},\"elapsed_s\":{:.6},\"cycles\":{},{qtable_io}\"searches\":[{}],\"keys\":[{}],\"anytime\":[{anytime}]{credit}{qtable_summary}}}",
        instance.family(),
        instance.name(),
        judgement.objective,
        result.best_cost,
        judgement.feasible,
        judgement.verified,
        instance.fingerprint(),
        result.elapsed,
        result.cycles,
        searches.join(","),
        keys.join(",")
    );
}

fn load(args: &Args) -> Result<Instance, String> {
    let text = fs::read_to_string(&args.instance)
        .map_err(|err| format!("failed to read '{}': {err}", args.instance))?;
    Instance::load(&args.family, &text, args.index)
}

fn verify(args: &Args) -> Result<(), String> {
    let instance = load(args)?;
    let claimed = args.cost.ok_or("--cost is required")?;
    let dimension = instance.problem().dimension();
    if args.keys.len() != dimension {
        return Err(format!(
            "--keys must hold {dimension} values, got {}",
            args.keys.len()
        ));
    }
    let judgement = instance.judge(&args.keys, claimed);
    println!(
        "{{\"schema_version\":2,\"fingerprint\":\"{:016x}\",\"objective\":{},\"feasible\":{},\"verified\":{}}}",
        instance.fingerprint(),
        judgement.objective,
        judgement.feasible,
        judgement.verified
    );
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    let instance = load(args)?;
    let specs = build_specs(args)?;
    let (config, mut io_stats) = build_config(args, specs.len(), instance.problem().dimension())?;
    let result = execute_mode(instance.problem(), args, &specs, &config)?;
    if let Some(export_path) = &args.qtable_export_path {
        let (export_s, bytes) = export_qtable(&result, export_path)?;
        io_stats.export_s = export_s;
        if io_stats.bytes == 0 {
            io_stats.bytes = bytes;
        }
    }
    let judgement = instance.judge(&result.best_keys, result.best_cost);
    print_solve(
        &instance,
        &args.mode,
        &judgement,
        &result,
        io_stats,
        args.qtable_summary,
    );
    if !judgement.verified {
        return Err(format!(
            "{} independent verification failed",
            instance.family()
        ));
    }
    Ok(())
}

fn measure_graph_builds(
    specs: [&Spec; 2],
    iters: usize,
) -> Result<[(rko_core::qlearning::GraphStats, f64); 2], String> {
    let mut samples = [Vec::with_capacity(iters), Vec::with_capacity(iters)];
    let mut stats = [rko_core::qlearning::GraphStats::default(); 2];
    for iter in 0..iters {
        for arm in [iter % 2, 1 - iter % 2] {
            let mut rng = Rng::new(24_000 + iter as u64);
            let start = Instant::now();
            let ql = QLearning::from_spec(specs[arm], 1.0, &mut rng)?;
            samples[arm].push(start.elapsed().as_secs_f64() * 1_000_000.0);
            stats[arm] = ql.stats();
        }
    }
    Ok([0, 1].map(|arm| {
        samples[arm].sort_by(f64::total_cmp);
        (stats[arm], samples[arm][iters / 2])
    }))
}

fn graph_stats() -> Result<(), String> {
    let mut rows = Vec::new();
    for algorithm in presets::DEFAULT_PORTFOLIO {
        let spec = presets::spec(algorithm, true);
        if !spec.adaptive || spec.states.is_empty() {
            continue;
        }
        let mut adj_spec = spec.clone();
        adj_spec.action_space = ActionSpace::Adjacent {
            axes: axes_from_states(&spec.states),
        };
        let [(unr, unr_us), (adj, adj_us)] = measure_graph_builds([&spec, &adj_spec], 50)?;
        rows.push(format!(
            "{{\"algorithm\":\"{algorithm:?}\",\"states\":{},\"unrestricted\":{{\"actions\":{},\"max_actions\":{},\"isolated\":{},\"components\":{},\"bytes\":{},\"median_us\":{unr_us:.3}}},\"adjacent\":{{\"actions\":{},\"max_actions\":{},\"isolated\":{},\"components\":{},\"bytes\":{},\"median_us\":{adj_us:.3}}}}}",
            unr.states,
            unr.actions,
            unr.max_actions,
            unr.isolated,
            unr.components,
            unr.bytes,
            adj.actions,
            adj.max_actions,
            adj.isolated,
            adj.components,
            adj.bytes
        ));
    }
    println!("[{}]", rows.join(","));
    Ok(())
}

fn main() -> ExitCode {
    let outcome = parse_args().and_then(|args| match args.command.as_str() {
        "verify" => verify(&args),
        "graph-stats" => graph_stats(),
        _ => run(&args),
    });
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_args(mode: &str) -> Args {
        Args {
            command: String::from("solve"),
            keys: Vec::new(),
            cost: None,
            family: String::from("tsp"),
            instance: String::from("dummy.tsp"),
            index: 0,
            mode: mode.to_owned(),
            profile: ParameterProfile::Default,
            adaptive: true,
            adjacent_actions: None,
            progress_schedule: false,
            total_evaluations: Some(1000),
            time_limit: None,
            pool_size: Config::default().pool_size,
            pool_replacement: ReplacementPolicy::Current,
            prefill: false,
            prefill_collision: PrefillCollision::Keep,
            prefill_collision_retries: Config::default().prefill_collision_retries,
            nelder_mead_budget: NmBudgetArg::Legacy,
            shake_moves: ShakeMovesArg::Exact(ShakeMoves::Classic),
            ls_strategy: Config::default().ls_strategy,
            swap_neighborhood: SwapNeighborhood::Exhaustive,
            chaos_local_search: false,
            rvnd_options: RvndOptions::default(),
            ipr_options: IprOptions::default(),
            nm_pair_selector: NmPairSelector::Default,
            nm_exchange: NmExchangeOptions::default(),
            history_limit: 0,
            restart_fraction: 1.0,
            restart_archive: RestartArchiveOptions::default(),
            blend: BlendSettings::default(),
            boundary: Boundary::Reject,
            de_options: DeOptions::default(),
            pool_credit: false,
            binary_epoch_reward: false,
            qtable_summary: false,
            improvement_schedule: false,
            qtable_import: None,
            qtable_export_path: None,
            seed: 0,
            threads: 1,
        }
    }

    #[test]
    fn builds_repeat_and_subset_specs_and_rejects_invalid() {
        let repeated = build_specs(&sample_args("repeat:brkga:4")).expect("valid repeat");
        assert_eq!(repeated.len(), 4);
        assert!(repeated.iter().all(|s| s.algorithm == Algorithm::Brkga));

        let subset = build_specs(&sample_args("subset:brkga,sa,ils,vns")).expect("valid subset");
        assert_eq!(subset.len(), 4);
        assert_eq!(subset[0].algorithm, Algorithm::Brkga);
        assert_eq!(subset[1].algorithm, Algorithm::Sa);
        assert_eq!(subset[2].algorithm, Algorithm::Ils);
        assert_eq!(subset[3].algorithm, Algorithm::Vns);

        assert!(build_specs(&sample_args("repeat:brkga:0")).is_err());
        assert!(build_specs(&sample_args("repeat:brkga:1025")).is_err());
        assert!(build_specs(&sample_args("repeat:brkga:18446744073709551615")).is_err());
        assert!(build_specs(&sample_args("repeat:brkga")).is_err());
        assert!(build_specs(&sample_args("subset:")).is_err());
    }

    #[test]
    fn parses_nm_exchange_flags_and_wires_config() {
        let mut args = sample_args("default");
        apply_flag(&mut args, "--nm-exchange", "on").expect("parse on");
        apply_flag(&mut args, "--nm-tau-min", "0.01").expect("parse tau_min");
        apply_flag(&mut args, "--nm-tau-max", "0.25").expect("parse tau_max");
        let (cfg, _) = build_config(&args, 10, 50).expect("build config");
        assert!(cfg.nm_exchange.enabled);
        assert!((cfg.nm_exchange.tau_min - 0.01).abs() < 1e-12);
        assert!((cfg.nm_exchange.tau_max - 0.25).abs() < 1e-12);
        assert!(apply_flag(&mut args, "--nm-exchange", "maybe").is_err());
    }

    #[test]
    fn parses_de_flags_and_wires_config_for_single_de() {
        let mut args = sample_args("single:de");
        let (legacy, _) = build_config(&args, 10, 50).expect("legacy DE config");
        assert_eq!(legacy.de_options, DeOptions::default());
        apply_flag(&mut args, "--de-metropolis", "on").expect("parse metropolis");
        apply_flag(&mut args, "--de-refinement", "on").expect("parse refinement");
        let (cfg, _) = build_config(&args, 10, 50).expect("DE config");
        assert!(cfg.de_options.metropolis && cfg.de_options.best_refinement);
        assert!(apply_flag(&mut args, "--de-metropolis", "maybe").is_err());
    }

    struct Ordering;

    impl Problem for Ordering {
        fn dimension(&self) -> usize {
            12
        }

        fn evaluate(&self, keys: &[f64]) -> f64 {
            keys.windows(2).map(|pair| (pair[0] - pair[1]).abs()).sum()
        }
    }

    #[test]
    fn independent_mode_matches_across_threads_and_spends_the_exact_budget() {
        let mut args = sample_args("independent");
        args.total_evaluations = Some(10_000);
        let specs = build_specs(&args).expect("portfolio");
        let run = |threads: usize| {
            let mut local = sample_args("independent");
            local.total_evaluations = Some(10_000);
            local.threads = threads;
            apply_flag(&mut local, "--ipr-strategy", "online").expect("online IPR");
            let (config, _) = build_config(&local, specs.len(), 12).expect("config");
            execute_mode(&Ordering, &local, &specs, &config).expect("independent run")
        };
        let (single, four) = (run(1), run(4));
        assert_eq!((single.workers, four.workers), (1, 4));
        assert_eq!(single.best_cost.to_bits(), four.best_cost.to_bits());
        assert_eq!(single.best_keys, four.best_keys);
        for result in [&single, &four] {
            let names: Vec<_> = result.reports.iter().map(|r| r.algorithm).collect();
            let expected: Vec<_> = specs.iter().map(|s| s.algorithm.name()).collect();
            assert_eq!(names, expected);
            assert!(result.reports.iter().all(|r| r.evaluations == 1_000));
        }
    }

    #[test]
    fn independent_mode_uses_the_whole_time_limit_on_every_worker() {
        let mut args = sample_args("independent");
        args.total_evaluations = None;
        args.time_limit = Some(0.2);
        args.threads = 4;
        let specs = build_specs(&args).expect("portfolio");
        let (config, _) = build_config(&args, specs.len(), 12).expect("config");
        let result = execute_mode(&Ordering, &args, &specs, &config).expect("independent run");
        let four_core_time: f64 = result.reports.iter().map(|r| r.elapsed).sum();
        assert!(four_core_time > 0.7, "searches used {four_core_time} s");
    }
}
