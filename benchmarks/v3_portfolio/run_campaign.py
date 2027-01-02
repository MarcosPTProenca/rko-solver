"""Paired interleaved benchmark runner for #268 integrated RKO v3-capable portfolio.

Objective:
- Qualify the integrated v3-capable Rust portfolio against the frozen `main` default
  portfolio, four leave-one-component-out (LOCO) ablations, fixed-offline and single-BRKGA
  baselines, and 4-thread equal-wall scaling across TSP, MDKP, and QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog`, `benchmarks.measurement.paired`, and
  `benchmarks.measurement.load.LoadSampler`.
- Record child CPU-seconds and host load per run; keep every function low-complexity and
  comment-free to satisfy all repository quality gates.

Flow (pseudocode):
1. Resolve SHA-256 verified paper-set instances.
2. Execute 10 interleaved paired seeds per `(regime, contrast, instance)` block.
3. Compute bootstrap 95% CIs, exact sign tests, and emit CSV, SVG, and LaTeX artifacts.

Important criteria:
- Every run must pass independent objective verification (`verified == True`).
- MDKP profits are negated to minimization cost `-profit`.
- `--study followup` runs `followup/protocol.md`: independent (non-sharing) arms, the missing
  default baselines, a confirmation cohort, convergence traces and the live C++ 3.0 reference. It
  writes only to its own folder; the original study and its files are unchanged.

Inputs/Outputs:
- Input: CLI options for study, binary, cache, output and work directories, and protocol commit;
  the follow-up also needs the owner-supplied C++ 3.0 archive.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`; the follow-up
  adds `convergence.csv` and `convergence.svg`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import resource
import statistics
import subprocess
import sys
import time
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import LoadSampler
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import sign_test_p
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from benchmarks.upstream_v3.adapter import UpstreamRequest
from benchmarks.upstream_v3.adapter import read_host
from benchmarks.upstream_v3.adapter import run_measured
from benchmarks.upstream_v3.adapter import run_upstream
from benchmarks.upstream_v3.archive import extract_program
from benchmarks.upstream_v3.archive import sha256_file
from benchmarks.upstream_v3.build import Build
from benchmarks.upstream_v3.build import build_upstream
from benchmarks.upstream_v3.verify import distance_matrix
from benchmarks.upstream_v3.verify import parse_tsplib_coordinates
from benchmarks.upstream_v3.verify import verify_tsp_cheapest_insertion
from benchmarks.upstream_v3.verify import verify_tsp_key_order
from benchmarks.v3_portfolio.report import write_artifacts
from benchmarks.v3_portfolio.report import write_followup_artifacts
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
FIXED_EVALUATIONS = 10_000
WALL_TIME_SECONDS = 0.08
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005
CONFIRMATION_WALL_SECONDS = 0.4
UPSTREAM_WALL_SECONDS = 1
UPSTREAM_GUARD_SECONDS = 60
CONTENTION_LIMIT = 0.25
CALM_WAIT_SECONDS = 120.0
UPSTREAM_ALGORITHMS = (
    "SA",
    "ILS",
    "VNS",
    "ALNS",
    "BRKGA",
    "BRKGA-CS",
    "PSO",
    "GA",
    "GRASP",
    "IPR",
)
CHECKPOINTS: tuple[int, ...] = (50, 100, *range(250, FIXED_EVALUATIONS + 1, 250))


@dataclass(frozen=True, slots=True)
class InstanceSpec:
    """One preregistered benchmark instance.

    Attributes:
        family (str): Problem family (`tsp`, `mdkp`, or `qap`).
        label (str): Human-readable instance identifier.
        source_name (str): Source key in `all_sources()`.
        index (int): Sub-instance index for multi-instance files.
    """

    family: str
    label: str
    source_name: str
    index: int = 0


@dataclass(frozen=True, slots=True)
class ArmSpec:
    """Solver configuration for one experimental arm.

    Attributes:
        name (str): Unique arm identifier.
        mode (str): `--mode` value (`default` or `single:brkga`).
        profile (str): `--profile` value (`default` or `v3`).
        adaptation (str): `--adaptation` value (`adaptive` or `fixed`).
        pool_size (int): Elite pool capacity.
        pool_replacement (str): Pool replacement policy (`current` or `rank_cosine`).
        ipr_strategy (str): IPR strategy (`legacy` or `online`).
    """

    name: str
    mode: str
    profile: str
    adaptation: str
    pool_size: int
    pool_replacement: str
    ipr_strategy: str


@dataclass(frozen=True, slots=True)
class ContrastSpec:
    """One paired contrast between arm A and arm B under a regime.

    Attributes:
        regime (str): `fixed_eval`, `equal_wall_1t`, or `equal_wall_4t`.
        name (str): Contrast identifier.
        arm_a (ArmSpec): Baseline arm A.
        arm_b (ArmSpec): Candidate arm B.
        threads (int): Worker thread count for both arms.
    """

    regime: str
    name: str
    arm_a: ArmSpec
    arm_b: ArmSpec
    threads: int = 1


INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec("tsp", "eil51", "eil51"),
    InstanceSpec("tsp", "berlin52", "berlin52"),
    InstanceSpec("tsp", "st70", "st70"),
    InstanceSpec("mdkp", "mknap1:0", "mknap1.txt", 0),
    InstanceSpec("mdkp", "mknap1:1", "mknap1.txt", 1),
    InstanceSpec("mdkp", "mknap1:2", "mknap1.txt", 2),
    InstanceSpec("qap", "nug12", "nug12"),
    InstanceSpec("qap", "had12", "had12"),
    InstanceSpec("qap", "chr12a", "chr12a"),
)

ARMS: dict[str, ArmSpec] = {
    "baseline_default": ArmSpec(
        "baseline_default", "default", "default", "adaptive", 10, "current", "legacy"
    ),
    "v3_integrated": ArmSpec(
        "v3_integrated", "default", "v3", "adaptive", 20, "rank_cosine", "online"
    ),
    "loco_no_v3_profile": ArmSpec(
        "loco_no_v3_profile", "default", "default", "adaptive", 20, "rank_cosine", "online"
    ),
    "loco_no_rank_cosine": ArmSpec(
        "loco_no_rank_cosine", "default", "v3", "adaptive", 20, "current", "online"
    ),
    "loco_no_pool20": ArmSpec(
        "loco_no_pool20", "default", "v3", "adaptive", 10, "rank_cosine", "online"
    ),
    "loco_no_online_ipr": ArmSpec(
        "loco_no_online_ipr", "default", "v3", "adaptive", 20, "rank_cosine", "legacy"
    ),
    "fixed_default": ArmSpec(
        "fixed_default", "default", "default", "fixed", 10, "current", "legacy"
    ),
    "single_brkga": ArmSpec(
        "single_brkga", "single:brkga", "default", "adaptive", 10, "current", "legacy"
    ),
}

CONFIRMATION_INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec("tsp", "kroA100", "kroA100"),
    InstanceSpec("tsp", "kroB100", "kroB100"),
    InstanceSpec("tsp", "ch150", "ch150"),
    InstanceSpec("mdkp", "mknapcb1:3", "mknapcb1.txt", 3),
    InstanceSpec("mdkp", "mknapcb1:13", "mknapcb1.txt", 13),
    InstanceSpec("mdkp", "mknapcb1:23", "mknapcb1.txt", 23),
    InstanceSpec("qap", "nug14", "nug14"),
    InstanceSpec("qap", "nug20", "nug20"),
    InstanceSpec("qap", "tai12a", "tai12a"),
)

COHORTS: dict[str, tuple[InstanceSpec, ...]] = {
    "frozen": INSTANCES,
    "confirmation": CONFIRMATION_INSTANCES,
}

FOLLOWUP_ARMS: dict[str, ArmSpec] = {
    "independent_default": ArmSpec(
        "independent_default", "independent", "default", "adaptive", 10, "current", "legacy"
    ),
    "independent_v3": ArmSpec(
        "independent_v3", "independent", "v3", "adaptive", 20, "rank_cosine", "online"
    ),
    "upstream_matched": ArmSpec(
        "upstream_matched", "upstream:repository", "v3", "adaptive", 20, "upstream", "upstream"
    ),
    "upstream_native": ArmSpec(
        "upstream_native", "upstream:native", "v3", "adaptive", 20, "upstream", "upstream"
    ),
}


@dataclass(slots=True)
class FollowupContext:
    """Artifacts shared by every run of the follow-up study.

    Attributes:
        binary (Path): Compiled `rko-paper-set` executable.
        paths (dict[str, Path]): Verified instance files by source name.
        work (Path): Scratch folder for run logs and the C++ 3.0 build.
        program_config (Path): `config/` folder of the extracted C++ 3.0 archive.
        builds (dict[str, Build]): Instrumented C++ 3.0 builds by decoder name.
        matrices (dict[str, list[list[int]]]): TSP distance matrices by source name.
        runs (int): Runs started so far, which names their scratch folders.
    """

    binary: Path
    paths: dict[str, Path]
    work: Path
    program_config: Path
    builds: dict[str, Build]
    matrices: dict[str, list[list[int]]] = field(default_factory=dict)
    runs: int = 0


def build_followup_blocks() -> tuple[tuple[str, ContrastSpec], ...]:
    """Return the follow-up `(cohort, contrast)` blocks of `followup/protocol.md` in run order.

    Returns:
        tuple[tuple[str, ContrastSpec], ...]: Blocks; the upstream ones cover TSP only.
    """
    arms = ARMS | FOLLOWUP_ARMS
    both = (
        ("default_vs_single_brkga", "single_brkga", "baseline_default"),
        ("default_vs_fixed_default", "fixed_default", "baseline_default"),
        ("default_sharing", "independent_default", "baseline_default"),
        ("v3_sharing", "independent_v3", "v3_integrated"),
    )
    confirmation = (
        ("integrated_vs_default", "baseline_default", "v3_integrated"),
        ("v3_vs_single_brkga", "single_brkga", "v3_integrated"),
        ("v3_vs_fixed_default", "fixed_default", "v3_integrated"),
    )
    upstream = (
        ("v3_vs_upstream_matched", "upstream_matched", "v3_integrated"),
        ("default_vs_upstream_matched", "upstream_matched", "baseline_default"),
        ("v3_vs_upstream_native", "upstream_native", "v3_integrated"),
    )
    four_thread = {"default_sharing", "v3_sharing", "integrated_vs_default"}
    blocks: list[tuple[str, ContrastSpec]] = []
    for cohort, rows in (("frozen", both), ("confirmation", both + confirmation)):
        plans = [("fixed_eval", 1, row) for row in rows]
        plans += [("equal_wall_1t", 1, row) for row in rows]
        plans += [("fixed_eval_4t", 4, row) for row in rows if row[0] in four_thread]
        plans += [("equal_wall_4t", 4, row) for row in rows if row[0] in four_thread]
        plans += [("upstream_fixed_eval", 10, row) for row in upstream]
        plans += [("upstream_equal_wall", 10, row) for row in upstream]
        blocks += [
            (cohort, ContrastSpec(regime, name, arms[arm_a], arms[arm_b], threads))
            for regime, threads, (name, arm_a, arm_b) in plans
        ]
    return tuple(blocks)


def build_contrasts() -> tuple[ContrastSpec, ...]:
    """Return the preregistered #268 contrasts across all three regimes.

    Returns:
        tuple[ContrastSpec, ...]: Ordered contrasts to execute.
    """
    base = ARMS["baseline_default"]
    v3 = ARMS["v3_integrated"]
    pairs = (
        ("integrated_vs_default", base, v3),
        ("loco_no_v3_profile", v3, ARMS["loco_no_v3_profile"]),
        ("loco_no_rank_cosine", v3, ARMS["loco_no_rank_cosine"]),
        ("loco_no_pool20", v3, ARMS["loco_no_pool20"]),
        ("loco_no_online_ipr", v3, ARMS["loco_no_online_ipr"]),
        ("v3_vs_fixed_default", ARMS["fixed_default"], v3),
        ("v3_vs_single_brkga", ARMS["single_brkga"], v3),
    )
    items: list[ContrastSpec] = []
    for name, arm_a, arm_b in pairs:
        items.append(ContrastSpec("fixed_eval", name, arm_a, arm_b, 1))
        items.append(ContrastSpec("equal_wall_1t", name, arm_a, arm_b, 1))
    items.append(ContrastSpec("equal_wall_4t", "integrated_vs_default", base, v3, 4))
    return tuple(items)


def resolve_instances(
    cache_dir: Path, instances: tuple[InstanceSpec, ...] = INSTANCES
) -> dict[str, Path]:
    """Download and SHA-256 verify all preregistered instance files.

    Args:
        cache_dir (Path): Local directory for downloaded instance files.
        instances (tuple[InstanceSpec, ...]): Instances to resolve.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local file path.
    """
    by_name: dict[str, PaperSource] = {item.name: item for item in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in instances:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(by_name[spec.source_name], cache_dir)
    return resolved


def minimization_cost(family: str, objective: float) -> float:
    """Convert raw objective to minimization cost.

    Args:
        family (str): Problem family name.
        objective (float): Reported objective from `rko-paper-set`.

    Returns:
        float: Minimization cost (`-profit` for MDKP, unchanged for TSP/QAP).
    """
    return -objective if family == "mdkp" else objective


def relative_gain(cost_a: float, cost_b: float) -> float:
    """Compute paired relative improvement of arm B over arm A.

    Args:
        cost_a (float): Minimization cost of baseline arm A.
        cost_b (float): Minimization cost of candidate arm B.

    Returns:
        float: Relative gain `(cost_a - cost_b) / max(|cost_a|, 1e-12)`.
    """
    return (cost_a - cost_b) / max(abs(cost_a), 1e-12)


def bootstrap_mean_ci(
    values: list[float],
    seed: int = 268,
    resamples: int = 5000,
) -> tuple[float, float]:
    """Compute a percentile 95% bootstrap confidence interval for the mean.

    Args:
        values (list[float]): Paired relative gain observations.
        seed (int): Deterministic RNG seed.
        resamples (int): Number of bootstrap resamples.

    Returns:
        tuple[float, float]: Lower and upper 95% confidence bounds.
    """
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def classify_group(ci_low: float, ci_high: float, p_val: float) -> str:
    """Classify one `(regime, contrast, family)` group under the preregistered margins.

    Args:
        ci_low (float): Lower 95% bootstrap CI bound.
        ci_high (float): Upper 95% bootstrap CI bound.
        p_val (float): Exact two-sided sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_low > PRACTICAL_MARGIN and p_val < 0.05:
        return "superior"
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    return "inconclusive"


def _build_cmd(
    binary: Path,
    instance_path: Path,
    spec: InstanceSpec,
    arm: ArmSpec,
    contrast: ContrastSpec,
    seed: int,
) -> list[str]:
    """Assemble the CLI command for one `rko-paper-set` run.

    Args:
        binary (Path): Compiled `rko-paper-set` executable path.
        instance_path (Path): Verified local instance file path.
        spec (InstanceSpec): Family, label, and sub-index.
        arm (ArmSpec): Arm configuration.
        contrast (ContrastSpec): Contrast providing regime and thread count.
        seed (int): Deterministic seed.

    Returns:
        list[str]: Command-line argument vector.
    """
    cmd = [
        str(binary),
        "solve",
        "--family",
        spec.family,
        "--instance",
        str(instance_path),
        "--index",
        str(spec.index),
        "--mode",
        arm.mode,
        "--profile",
        arm.profile,
        "--adaptation",
        arm.adaptation,
        "--pool-size",
        str(arm.pool_size),
        "--pool-replacement",
        arm.pool_replacement,
        "--ipr-strategy",
        arm.ipr_strategy,
        "--seed",
        str(seed),
        "--threads",
        str(contrast.threads),
    ]
    if contrast.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_EVALUATIONS)])
    else:
        cmd.extend(["--time-limit", f"{WALL_TIME_SECONDS:.4f}"])
    return cmd


def invoke_solver(cmd: list[str], family: str) -> dict[str, Any]:
    """Execute one native solver command and capture objective, CPU time, and load.

    Args:
        cmd (list[str]): Command-line invocation for `rko-paper-set`.
        family (str): Problem family for cost normalization.

    Returns:
        dict[str, Any]: Parsed objective, cost, evaluations, timing, CPU, and load fields.

    Raises:
        RuntimeError: If the solver exits non-zero or fails independent verification.
    """
    load_before = os.getloadavg()[0]
    before_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    with LoadSampler(0.05) as sampler:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall_s = time.perf_counter() - t0
    after_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    if proc.returncode != 0:
        raise RuntimeError(f"rko-paper-set failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    if not payload.get("verified"):
        raise RuntimeError(f"independent verification failed: {payload}")
    cpu_s = max(
        0.0,
        (after_cpu.ru_utime - before_cpu.ru_utime) + (after_cpu.ru_stime - before_cpu.ru_stime),
    )
    busy = sampler.summary().get("busy_mean")
    objective = float(payload["best_objective"])
    return {
        "cost": minimization_cost(family, objective),
        "evaluations": int(payload["evaluations"]["total"]),
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "verified": bool(payload["verified"]),
        "busy": 0.0 if busy is None else float(busy),
        "load1": max(load_before, float(os.getloadavg()[0])),
    }


def run_pair(
    binary: Path,
    instance_path: Path,
    spec: InstanceSpec,
    contrast: ContrastSpec,
    seed: int,
    order: str,
) -> dict[str, Any]:
    """Execute one interleaved AB or BA pair for a contrast.

    Args:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Verified instance file path.
        spec (InstanceSpec): Instance descriptor.
        contrast (ContrastSpec): Contrast and regime configuration.
        seed (int): Paired RNG seed.
        order (str): `AB` or `BA`.

    Returns:
        dict[str, Any]: One raw pair record ready for CSV serialization.
    """
    cmd_a = _build_cmd(binary, instance_path, spec, contrast.arm_a, contrast, seed)
    cmd_b = _build_cmd(binary, instance_path, spec, contrast.arm_b, contrast, seed)
    if order == "AB":
        res_a = invoke_solver(cmd_a, spec.family)
        res_b = invoke_solver(cmd_b, spec.family)
    else:
        res_b = invoke_solver(cmd_b, spec.family)
        res_a = invoke_solver(cmd_a, spec.family)
    busy_mean = 0.5 * (res_a["busy"] + res_b["busy"])
    return {
        "regime": contrast.regime,
        "contrast": contrast.name,
        "arm_a": contrast.arm_a.name,
        "arm_b": contrast.arm_b.name,
        "threads": contrast.threads,
        "family": spec.family,
        "instance": spec.label,
        "seed": seed,
        "order": order,
        "cost_a": res_a["cost"],
        "cost_b": res_b["cost"],
        "rel_gain": relative_gain(res_a["cost"], res_b["cost"]),
        "evals_a": res_a["evaluations"],
        "evals_b": res_b["evaluations"],
        "eval_ratio": res_b["evaluations"] / max(res_a["evaluations"], 1),
        "wall_a": res_a["wall_s"],
        "wall_b": res_b["wall_s"],
        "time_ratio": res_b["wall_s"] / max(res_a["wall_s"], 1e-9),
        "cpu_a": res_a["cpu_s"],
        "cpu_b": res_b["cpu_s"],
        "cpu_ratio": res_b["cpu_s"] / max(res_a["cpu_s"], 1e-9),
        "verified_a": res_a["verified"],
        "verified_b": res_b["verified"],
        "busy_mean": busy_mean,
        "load1_max": max(res_a["load1"], res_b["load1"]),
        "high_load": busy_mean > LOAD_FLAG_THRESHOLD,
    }


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw pair rows per `(regime, contrast, family)`.

    Args:
        raw_rows (list[dict[str, Any]]): All executed pair records.

    Returns:
        list[dict[str, Any]]: Ordered summary rows with intervals and verdicts.
    """
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = (str(row["regime"]), str(row["contrast"]), str(row["family"]))
        grouped.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for (regime, contrast, family), rows in grouped.items():
        gains = [float(r["rel_gain"]) for r in rows]
        wins = sum(1 for g in gains if g > 0.0)
        losses = sum(1 for g in gains if g < 0.0)
        ties = len(gains) - wins - losses
        ci_low, ci_high = bootstrap_mean_ci(gains)
        p_val = sign_test_p(wins, losses)
        summaries.append(
            {
                "regime": regime,
                "contrast": contrast,
                "family": family,
                "pairs": len(rows),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "median_rel_gain": statistics.median(gains),
                "mean_rel_gain": statistics.mean(gains),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "sign_p": p_val,
                "median_time_ratio": statistics.median(float(r["time_ratio"]) for r in rows),
                "median_cpu_ratio": statistics.median(float(r["cpu_ratio"]) for r in rows),
                "median_eval_ratio": statistics.median(float(r["eval_ratio"]) for r in rows),
                "verified_pairs": sum(1 for r in rows if r["verified_a"] and r["verified_b"]),
                "high_load_pairs": sum(1 for r in rows if r["high_load"]),
                "verdict": classify_group(ci_low, ci_high, p_val),
            }
        )
    return summaries


def wall_seconds(cohort: str, regime: str) -> float | None:
    """Return the wall-time limit of a follow-up regime, or None for fixed-work regimes.

    Args:
        cohort (str): `frozen` or `confirmation`.
        regime (str): Follow-up regime name.

    Returns:
        float | None: Time limit in seconds.
    """
    if "fixed_eval" in regime:
        return None
    if regime.startswith("upstream"):
        return float(UPSTREAM_WALL_SECONDS)
    return WALL_TIME_SECONDS if cohort == "frozen" else CONFIRMATION_WALL_SECONDS


def followup_command(
    context: FollowupContext, cohort: str, spec: InstanceSpec, arm: ArmSpec, contrast: ContrastSpec
) -> list[str]:
    """Assemble one native follow-up command, without its seed.

    Args:
        context (FollowupContext): Shared artifacts.
        cohort (str): Instance cohort, which sets the wall-time limit.
        spec (InstanceSpec): Instance to solve.
        arm (ArmSpec): Native arm configuration.
        contrast (ContrastSpec): Regime and thread count.

    Returns:
        list[str]: Command line; one-thread fixed-work runs also record their full history.
    """
    regime = ContrastSpec("fixed_eval", contrast.name, arm, arm, contrast.threads)
    command = _build_cmd(context.binary, context.paths[spec.source_name], spec, arm, regime, 0)
    seconds = wall_seconds(cohort, contrast.regime)
    if seconds is not None:
        command[-2:] = ["--time-limit", f"{seconds:.4f}"]
    elif contrast.regime == "fixed_eval":
        command += ["--history-limit", str(FIXED_EVALUATIONS)]
    return command


def run_native(
    context: FollowupContext, command: list[str], spec: InstanceSpec, exact: bool
) -> dict[str, Any]:
    """Run one native follow-up command and check its incumbent and budget.

    Args:
        context (FollowupContext): Shared artifacts.
        command (list[str]): Complete solver command.
        spec (InstanceSpec): Instance being solved.
        exact (bool): Whether the run must spend exactly `FIXED_EVALUATIONS`.

    Returns:
        dict[str, Any]: Cost, evaluations, resources and the anytime trace.

    Raises:
        RuntimeError: If the run fails, is infeasible or unverified, or misses its exact budget.
    """
    folder = context.work / "runs" / f"{context.runs:05d}"
    folder.mkdir(parents=True)
    code, usage = run_measured(command, folder, dict(os.environ), folder, read_host())
    if code != 0:
        raise RuntimeError(f"solver failed: {(folder / 'stderr.txt').read_text()}")
    payload = json.loads((folder / "stdout.txt").read_text(encoding="utf-8"))
    evaluations = int(payload["evaluations"]["total"])
    if not (payload["verified"] and payload["feasible"]):
        raise RuntimeError(f"unverified or infeasible incumbent: {command}")
    if exact and evaluations != FIXED_EVALUATIONS:
        raise RuntimeError(f"run spent {evaluations} evaluations: {command}")
    cost = float(payload["best_cost"])
    if spec.family == "tsp":
        check_tsp(context, spec, tuple(payload["keys"]), cost, native_decoder=False)
    return {
        "cost": cost,
        "evaluations": evaluations,
        "usage": usage,
        "outside_s": usage.wall_seconds - float(payload["elapsed_s"]),
        "anytime": payload["anytime"],
    }


def check_tsp(
    context: FollowupContext,
    spec: InstanceSpec,
    keys: tuple[float, ...],
    cost: float,
    native_decoder: bool,
) -> None:
    """Decode and score a TSP incumbent with the Python verifier of the #230 study.

    Args:
        context (FollowupContext): Shared artifacts holding the distance matrices.
        spec (InstanceSpec): TSP instance.
        keys (tuple[float, ...]): Returned random keys.
        cost (float): Claimed tour length.
        native_decoder (bool): Whether the C++ 3.0 cheapest-insertion decoder produced the tour.

    Raises:
        RuntimeError: If the tour is not a permutation or its length differs from the claim.
    """
    if spec.source_name not in context.matrices:
        lines = context.paths[spec.source_name].read_text(encoding="utf-8").splitlines()
        text = "\n".join(line.strip() for line in lines if line.strip())
        context.matrices[spec.source_name] = distance_matrix(parse_tsplib_coordinates(text))
    verify = verify_tsp_cheapest_insertion if native_decoder else verify_tsp_key_order
    verdict = verify(keys, cost, context.matrices[spec.source_name])
    if not (verdict.feasible and verdict.consistent):
        raise RuntimeError(f"independent TSP verification failed on {spec.label}: {verdict}")


def run_reference(
    context: FollowupContext, spec: InstanceSpec, arm: ArmSpec, seed: int, fixed: bool
) -> dict[str, Any]:
    """Run the original C++ 3.0 on one TSP instance and verify its incumbent.

    Args:
        context (FollowupContext): Shared artifacts holding the builds.
        spec (InstanceSpec): TSP instance.
        arm (ArmSpec): Upstream arm; its mode names the decoder.
        seed (int): Positive seed.
        fixed (bool): Whether the run is limited by evaluations instead of time.

    Returns:
        dict[str, Any]: Cost, evaluations and resources, in the shape of `run_native`.
    """
    decoder = arm.mode.removeprefix("upstream:")
    request = UpstreamRequest(
        build=context.builds[decoder],
        program_config=context.program_config,
        instance=context.paths[spec.source_name],
        seconds=UPSTREAM_GUARD_SECONDS if fixed else UPSTREAM_WALL_SECONDS,
        seed=seed,
        algorithms=UPSTREAM_ALGORITHMS,
        budget=FIXED_EVALUATIONS if fixed else None,
    )
    run = run_upstream(request, context.work / "runs" / f"{context.runs:05d}")
    check_tsp(context, spec, run.keys, run.objective, decoder == "native")
    return {
        "cost": run.objective,
        "evaluations": run.evaluations,
        "usage": run.usage,
        "outside_s": run.first_evaluation_seconds,
        "anytime": [],
    }


def followup_pair(
    context: FollowupContext,
    block: tuple[str, ContrastSpec],
    spec: InstanceSpec,
    plan: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one follow-up pair back to back.

    Args:
        context (FollowupContext): Shared artifacts.
        block (tuple[str, ContrastSpec]): Cohort and contrast.
        spec (InstanceSpec): Instance.
        plan (dict[str, Any]): `seed`, `order` and `start_external` of the pair.

    Returns:
        tuple[dict[str, Any], list[dict[str, Any]]]: Raw pair row and its convergence rows.
    """
    cohort, contrast = block
    fixed = wall_seconds(cohort, contrast.regime) is None
    load_before = os.getloadavg()[0]
    results: dict[str, dict[str, Any]] = {}
    for side in plan["order"]:
        arm = contrast.arm_a if side == "A" else contrast.arm_b
        context.runs += 1
        if arm.mode.startswith("upstream:"):
            results[side] = run_reference(context, spec, arm, plan["seed"], fixed)
            continue
        command = followup_command(context, cohort, spec, arm, contrast)
        command[command.index("--seed") + 1] = str(plan["seed"])
        results[side] = run_native(context, command, spec, fixed)
    one, two = results["A"], results["B"]
    use_a, use_b = one["usage"], two["usage"]
    row = {
        "cohort": cohort,
        "regime": contrast.regime,
        "contrast": contrast.name,
        "arm_a": contrast.arm_a.name,
        "arm_b": contrast.arm_b.name,
        "threads": contrast.threads,
        "family": spec.family,
        "instance": spec.label,
        "seed": plan["seed"],
        "order": plan["order"],
        "cost_a": one["cost"],
        "cost_b": two["cost"],
        "rel_gain": relative_gain(one["cost"], two["cost"]),
        "evals_a": one["evaluations"],
        "evals_b": two["evaluations"],
        "eval_ratio": two["evaluations"] / max(one["evaluations"], 1),
        "wall_a": use_a.wall_seconds,
        "wall_b": use_b.wall_seconds,
        "time_ratio": use_b.wall_seconds / use_a.wall_seconds,
        "cpu_a": use_a.user_seconds + use_a.system_seconds,
        "cpu_b": use_b.user_seconds + use_b.system_seconds,
        "rss_a_kib": use_a.max_rss_kib,
        "rss_b_kib": use_b.max_rss_kib,
        "outside_a_s": one["outside_s"],
        "outside_b_s": two["outside_s"],
        "verified_a": True,
        "verified_b": True,
        "busy_mean": 0.5 * (use_a.host_busy + use_b.host_busy),
        "external_a": use_a.external_load,
        "external_b": use_b.external_load,
        "start_external": plan["start_external"],
        "load1_max": max(load_before, os.getloadavg()[0]),
    }
    row["cpu_ratio"] = row["cpu_b"] / max(row["cpu_a"], 1e-9)
    row["high_load"] = max(use_a.external_load, use_b.external_load) > CONTENTION_LIMIT
    traces = [
        {"cohort": cohort, "family": spec.family, "instance": spec.label, "arm": name}
        | {"seed": plan["seed"]}
        | checkpoint_costs(result["anytime"])
        for name, result in ((contrast.arm_a.name, one), (contrast.arm_b.name, two))
        if contrast.regime == "fixed_eval"
    ]
    return row, traces


def checkpoint_costs(anytime: list[list[float]]) -> dict[str, float]:
    """Sample a best-so-far trace at the preregistered evaluation checkpoints.

    Args:
        anytime (list[list[float]]): `[evaluations, seconds, cost]` improvements in run order.

    Returns:
        dict[str, float]: Best cost at each checkpoint, keyed `e<evaluations>`.
    """
    return {
        f"e{limit}": min((point[2] for point in anytime if point[0] <= limit), default=math.inf)
        for limit in CHECKPOINTS
    }


def wait_for_calm() -> float:
    """Wait up to `CALM_WAIT_SECONDS` for the host to calm down before a wall-time block.

    Returns:
        float: Share of the host in use by other processes when the wait ended.
    """
    deadline = time.monotonic() + CALM_WAIT_SECONDS
    while True:
        before = read_host()
        time.sleep(2.0)
        share = busy_fraction(before, read_host())
        if share <= CONTENTION_LIMIT or time.monotonic() >= deadline:
            return share


def holm_adjust(values: list[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in input order.

    Args:
        values (list[float]): Raw p-values.

    Returns:
        list[float]: Adjusted p-values capped at one.
    """
    adjusted = [0.0] * len(values)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def summarize_followup(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate follow-up pairs per cohort and apply the follow-up verdict rule.

    Args:
        raw_rows (list[dict[str, Any]]): All follow-up pair records.

    Returns:
        list[dict[str, Any]]: Summary rows with Holm-adjusted p-values and verdicts.
    """
    summaries: list[dict[str, Any]] = []
    for cohort in COHORTS:
        rows = [row for row in raw_rows if row["cohort"] == cohort]
        for summary in summarize_rows(rows) if rows else []:
            keys = ("regime", "contrast", "family")
            members = [row for row in rows if all(row[key] == summary[key] for key in keys)]
            calm = [float(row["rel_gain"]) for row in members if not row["high_load"]]
            means = [
                statistics.mean(float(r["rel_gain"]) for r in members if r["instance"] == name)
                for name in sorted({row["instance"] for row in members})
            ]
            summaries.append(
                {"cohort": cohort}
                | summary
                | {
                    "calm_mean_gain": statistics.mean(calm) if calm else "",
                    "instances_favoring_b": sum(1 for mean in means if mean > 0.0),
                    "rss_a_kib": statistics.median(float(r["rss_a_kib"]) for r in members),
                    "rss_b_kib": statistics.median(float(r["rss_b_kib"]) for r in members),
                    "outside_a_s": statistics.median(float(r["outside_a_s"]) for r in members),
                    "outside_b_s": statistics.median(float(r["outside_b_s"]) for r in members),
                }
            )
    adjusted = holm_adjust([float(row["sign_p"]) for row in summaries])
    for row, holm in zip(summaries, adjusted, strict=True):
        row["holm_p"] = holm
        verdict = classify_group(float(row["ci_low"]), float(row["ci_high"]), holm)
        if verdict == "inconclusive" and float(row["ci_low"]) > -PRACTICAL_MARGIN:
            verdict = "non_inferior"
        row["verdict"] = verdict
    return summaries


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a campaign CSV back, restoring its boolean columns.

    Args:
        path (Path): CSV written by `write_csv`.

    Returns:
        list[dict[str, Any]]: Rows with text cells and booleans.
    """
    flags = {"True": True, "False": False}
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {key: flags.get(value, value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def prepare_followup(args: argparse.Namespace) -> FollowupContext:
    """Verify the inputs of the follow-up and build both C++ 3.0 references.

    Args:
        args (argparse.Namespace): Parsed command line.

    Returns:
        FollowupContext: Artifacts shared by every run.
    """
    instances = INSTANCES + CONFIRMATION_INSTANCES
    work = args.work_dir.resolve()
    program = extract_program(args.archive, work / "archive")
    builds = {
        decoder: build_upstream(
            program, work / f"build-{decoder}", "ProblemTSP", True, decoder == "repository"
        )
        for decoder in ("repository", "native")
    }
    paths = resolve_instances(args.cache_dir, instances)
    return FollowupContext(args.binary.resolve(), paths, work, program / "config", builds)


def run_followup(args: argparse.Namespace) -> None:
    """Execute the follow-up campaign, saving rows after every contrast block.

    Args:
        args (argparse.Namespace): Parsed command line.
    """
    context = prepare_followup(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    blocks = build_followup_blocks()
    raw_rows: list[dict[str, Any]] = []
    traces: dict[tuple[str, ...], dict[str, Any]] = {}
    for number, (cohort, contrast) in enumerate(blocks):
        upstream = contrast.regime.startswith("upstream")
        timed = wall_seconds(cohort, contrast.regime) is not None
        start_external = wait_for_calm() if timed else math.nan
        offset = args.seed_base + (1 if upstream else 0)
        for index, spec in enumerate(COHORTS[cohort]):
            if upstream and spec.family != "tsp":
                continue
            order = randomized_order(args.seeds, random.Random(36800 + number * 100 + index))
            for seed in range(args.seeds):
                sides = f"{order[2 * seed][0]}{order[2 * seed + 1][0]}"
                plan = {"seed": seed + offset, "order": sides, "start_external": start_external}
                row, lines = followup_pair(context, (cohort, contrast), spec, plan)
                raw_rows.append(row)
                for line in lines:
                    key = (cohort, str(line["arm"]), spec.label, str(line["seed"]))
                    traces.setdefault(key, line)
        write_csv(args.out_dir / "raw_pairs.csv", raw_rows)
        write_csv(args.out_dir / "convergence.csv", list(traces.values()))
        print(
            f"[{number + 1}/{len(blocks)}] {cohort} {contrast.regime} {contrast.name} "
            f"start_external={start_external:.2f} pairs={len(raw_rows)}",
            file=sys.stderr,
            flush=True,
        )
    provenance = host_provenance() | {
        "cpu_model": cpu_model(),
        "solver_sha256": sha256_file(context.binary),
        "archive_sha256": sha256_file(args.archive),
        "compiler": context.builds["native"].compiler,
        "protocol_commit": args.protocol_commit,
        "upstream_binaries": {name: item.binary_sha256 for name, item in context.builds.items()},
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def cpu_model() -> str:
    """Return the CPU model name of the measuring host.

    Returns:
        str: Model name from `/proc/cpuinfo`, or `unknown`.
    """
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def render_followup(out_dir: Path, original_raw: Path) -> None:
    """Rebuild the follow-up summary, plots and LaTeX report from its committed raw rows.

    Args:
        out_dir (Path): Folder holding `raw_pairs.csv`, `convergence.csv` and `manifest.json`.
        original_raw (Path): Raw pairs of the original study, read for the repeat check.
    """
    raw_rows = read_rows(out_dir / "raw_pairs.csv")
    summaries = summarize_followup(raw_rows)
    write_csv(out_dir / "summary.csv", summaries)
    write_followup_artifacts(out_dir, summaries, raw_rows, read_rows(original_raw))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Serialize a non-empty list of dictionaries to CSV.

    Args:
        path (Path): Destination CSV file path.
        rows (list[dict[str, Any]]): Non-empty sequence of flat row mappings.
    """
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_campaign(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
    upstream_summary: Path,
) -> list[dict[str, Any]]:
    """Run the full #268 campaign and write CSV, SVG, and LaTeX artifacts.

    Args:
        binary (Path): Path to compiled `rko-paper-set` binary.
        cache_dir (Path): Directory for verified paper-set instances.
        out_dir (Path): Directory for output artifacts.
        protocol_commit (str): Git commit hash of `benchmarks/v3_portfolio/protocol.md`.
        upstream_summary (Path): Path to pinned #230 upstream C++ 3.0 summary JSON.

    Returns:
        list[dict[str, Any]]: Computed summary rows.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_instances(cache_dir)
    contrasts = build_contrasts()
    raw_rows: list[dict[str, Any]] = []
    for block_idx, contrast in enumerate(contrasts):
        for inst_idx, spec in enumerate(INSTANCES):
            seq = randomized_order(len(SEEDS), random.Random(26800 + block_idx * 100 + inst_idx))
            orders = [f"{seq[2 * i][0]}{seq[2 * i + 1][0]}" for i in range(len(SEEDS))]
            for seed, order in zip(SEEDS, orders, strict=True):
                raw_rows.append(
                    run_pair(binary, paths[spec.source_name], spec, contrast, seed, order)
                )
    summaries = summarize_rows(raw_rows)
    write_csv(out_dir / "raw_pairs.csv", raw_rows)
    write_csv(out_dir / "summary.csv", summaries)
    write_artifacts(
        out_dir, summaries, raw_rows, host_provenance(), protocol_commit, upstream_summary
    )
    return summaries


def main() -> int:
    """Parse CLI arguments and run one #268 study.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description="Run #268 integrated v3 portfolio campaign")
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("benchmarks/paper_set/target/release/rko-paper-set"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/rko_paper_set_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/v3_portfolio"))
    parser.add_argument("--protocol-commit", default="")
    parser.add_argument(
        "--study", choices=("original", "followup", "followup-report"), default="original"
    )
    parser.add_argument("--archive", type=Path, help="owner-supplied RKO C++ 3.0 zip archive")
    parser.add_argument("--work-dir", type=Path, help="new scratch folder of the follow-up")
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument(
        "--upstream-summary",
        type=Path,
        default=Path("benchmarks/references/upstream-v3-230/summary.json"),
    )
    args = parser.parse_args()
    if args.study != "followup-report" and not args.protocol_commit:
        parser.error("--protocol-commit is required")
    if args.study == "followup" and not (args.archive and args.work_dir):
        parser.error("--study followup needs --archive and --work-dir")
    if args.study == "followup":
        run_followup(args)
    if args.study != "original":
        render_followup(args.out_dir, Path(__file__).with_name("raw_pairs.csv"))
        return 0
    run_campaign(
        args.binary,
        args.cache_dir,
        args.out_dir,
        args.protocol_commit,
        args.upstream_summary,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
