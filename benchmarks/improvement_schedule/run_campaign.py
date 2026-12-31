"""Paired interleaved runner and analysis for #279 / #242 exploration schedule qualification.

Objective:
- Execute the preregistered #242 campaign comparing `Config::improvement_schedule = true`
  against legacy clock/whole-second restarts, against `Config::progress_schedule = true`,
  and against the fixed offline default portfolio on TSP, MDKP, and QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving, `/proc/stat` busy fraction,
  and exact sign tests, and `benchmarks.measurement.arms.host_provenance` for provenance.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify the nine preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per (regime, contrast, instance) block.
3. Compute bootstrap 95% CIs (2,000 resamples, seed 20260422), sign-test p-values, and ratios.
4. Emit `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every run records independent objective verification (`verified`) and feasibility (`feasible`);
  failed verifications are never silently dropped.
- Timed runs never execute concurrently; host load is recorded per run.

Inputs/Outputs:
- Input: CLI options for binary path, cache directory, output directory, and protocol commit hash.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
from benchmarks.improvement_schedule.report import write_artifacts
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import read_proc_stat
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import sign_test_p
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
POOL_SIZE = 10
FIXED_TOTAL_EVALUATIONS = 10_000
WALL_TIME_SECONDS = 0.08
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005
BOOTSTRAP_SEED = 20260422
BOOTSTRAP_RESAMPLES = 2000
TIE_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class InstanceSpec:
    """One preregistered benchmark instance.

    Attributes:
        family (str): Problem family (`tsp`, `mdkp`, or `qap`).
        label (str): Human-readable instance identifier.
        source_name (str): Key in `all_sources()`.
        index (int): Sub-instance index for multi-instance files.
    """

    family: str
    label: str
    source_name: str
    index: int = 0


@dataclass(frozen=True, slots=True)
class ArmConfig:
    """Configuration for one solver arm.

    Attributes:
        name (str): Arm label.
        adaptation (str): `adaptive` or `fixed`.
        progress_schedule (str): `on` or `off`.
        improvement_schedule (str): `on` or `off`.
    """

    name: str
    adaptation: str
    progress_schedule: str
    improvement_schedule: str


@dataclass(frozen=True, slots=True)
class ContrastSpec:
    """Paired contrast between baseline arm A and candidate arm B.

    Attributes:
        name (str): Contrast identifier.
        arm_a (ArmConfig): Baseline arm.
        arm_b (ArmConfig): Candidate arm (`improvement_schedule = on`).
    """

    name: str
    arm_a: ArmConfig
    arm_b: ArmConfig


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Parameters of one native `rko-paper-set` invocation.

    Attributes:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Local verified instance file.
        spec (InstanceSpec): Family, label, and sub-index.
        regime (str): `fixed_eval` or `equal_wall`.
        arm (ArmConfig): Solver arm configuration.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    arm: ArmConfig
    seed: int


@dataclass(frozen=True, slots=True)
class PairContext:
    """Metadata and measured outputs of one paired A/B execution.

    Attributes:
        regime (str): `fixed_eval` or `equal_wall`.
        contrast (ContrastSpec): Contrast definition.
        spec (InstanceSpec): Benchmark instance descriptor.
        seed (int): Shared paired seed.
        order (str): Execution order (`AB` or `BA`).
        out_a (dict[str, Any]): Measured output of baseline arm A.
        out_b (dict[str, Any]): Measured output of candidate arm B.
    """

    regime: str
    contrast: ContrastSpec
    spec: InstanceSpec
    seed: int
    order: str
    out_a: dict[str, Any]
    out_b: dict[str, Any]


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

CONTRASTS: tuple[ContrastSpec, ...] = (
    ContrastSpec(
        "improvement_vs_legacy",
        ArmConfig("adaptive_legacy", "adaptive", "off", "off"),
        ArmConfig("adaptive_improvement", "adaptive", "off", "on"),
    ),
    ContrastSpec(
        "improvement_vs_progress",
        ArmConfig("adaptive_progress", "adaptive", "on", "off"),
        ArmConfig("adaptive_improvement", "adaptive", "off", "on"),
    ),
    ContrastSpec(
        "improvement_vs_fixed_default",
        ArmConfig("fixed_default", "fixed", "off", "off"),
        ArmConfig("adaptive_improvement", "adaptive", "off", "on"),
    ),
)

RAW_FIELDNAMES: tuple[str, ...] = (
    "regime",
    "contrast",
    "family",
    "instance",
    "seed",
    "order",
    "cost_a",
    "cost_b",
    "obj_a",
    "obj_b",
    "rel_gain",
    "feasible_a",
    "feasible_b",
    "verified_a",
    "verified_b",
    "evals_a",
    "evals_b",
    "eval_ratio",
    "elapsed_a",
    "elapsed_b",
    "time_ratio",
    "host_busy_a",
    "host_busy_b",
    "host_busy_max",
    "load1_a",
    "load1_b",
    "load_flagged",
)

SUMMARY_FIELDNAMES: tuple[str, ...] = (
    "regime",
    "contrast",
    "family",
    "n_pairs",
    "verified_pairs",
    "wins",
    "ties",
    "losses",
    "median_rel_gain",
    "mean_rel_gain",
    "ci_low",
    "ci_high",
    "sign_p",
    "median_time_ratio",
    "median_eval_ratio",
    "load_flagged_pairs",
    "verdict",
)


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Ensure all preregistered benchmark source files are cached and SHA-256 verified.

    Args:
        cache_dir (Path): Local cache directory.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local file path.

    Raises:
        KeyError: If a required source is absent from `all_sources()`.
    """
    sources: dict[str, PaperSource] = {src.name: src for src in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in INSTANCES:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(sources[spec.source_name], cache_dir)
    return resolved


def build_command(run: RunSpec) -> list[str]:
    """Build the CLI command for one `rko-paper-set` run.

    Args:
        run (RunSpec): Run configuration.

    Returns:
        list[str]: Command token list.

    Raises:
        ValueError: If `run.regime` is unknown.
    """
    cmd = [
        str(run.binary),
        "solve",
        "--family",
        run.spec.family,
        "--instance",
        str(run.instance_path),
        "--index",
        str(run.spec.index),
        "--mode",
        "default",
        "--adaptation",
        run.arm.adaptation,
        "--pool-size",
        str(POOL_SIZE),
        "--pool-replacement",
        "current",
        "--progress-schedule",
        run.arm.progress_schedule,
        "--improvement-schedule",
        run.arm.improvement_schedule,
        "--seed",
        str(run.seed),
        "--threads",
        "1",
    ]
    if run.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS)])
    elif run.regime == "equal_wall":
        cmd.extend(["--time-limit", str(WALL_TIME_SECONDS)])
    else:
        raise ValueError(f"unknown regime {run.regime!r}")
    return cmd


def run_single(run: RunSpec) -> dict[str, Any]:
    """Execute one native `rko-paper-set` run and capture metrics and host load.

    Args:
        run (RunSpec): Run configuration.

    Returns:
        dict[str, Any]: Parsed JSON fields plus host busy fraction.
    """
    cmd = build_command(run)
    stat_before = read_proc_stat()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stat_after = read_proc_stat()
    busy = busy_fraction(stat_before, stat_after)
    if math.isnan(busy):
        busy = 0.0
    load1 = os.getloadavg()[0]
    raw_out = proc.stdout.strip()
    if not raw_out:
        return {
            "best_cost": float("nan"),
            "best_objective": float("nan"),
            "feasible": False,
            "verified": False,
            "total_evals": 0,
            "elapsed_s": 0.0,
            "host_busy": busy,
            "load1": load1,
        }
    payload = json.loads(raw_out)
    return {
        "best_cost": float(payload["best_cost"]),
        "best_objective": float(payload["best_objective"]),
        "feasible": bool(payload["feasible"]),
        "verified": bool(payload["verified"]) and proc.returncode == 0,
        "total_evals": int(payload["evaluations"]["total"]),
        "elapsed_s": float(payload["elapsed_s"]),
        "host_busy": busy,
        "load1": load1,
    }


def relative_improvement(cost_a: float, cost_b: float) -> float:
    """Compute relative minimization improvement of candidate B over baseline A.

    Args:
        cost_a (float): Baseline A minimization cost.
        cost_b (float): Candidate B minimization cost.

    Returns:
        float: `(cost_a - cost_b) / max(|cost_a|, 1e-12)`.
    """
    return (cost_a - cost_b) / max(abs(cost_a), 1e-12)


def bootstrap_ci(
    values: list[float],
    rng_seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float]:
    """Compute a deterministic percentile 95% bootstrap confidence interval for the mean.

    Args:
        values (list[float]): Observed paired differences.
        rng_seed (int): Deterministic seed for resampling.
        resamples (int): Number of bootstrap resamples.

    Returns:
        tuple[float, float]: `(ci_low, ci_high)`.
    """
    if not values:
        return (0.0, 0.0)
    rng = random.Random(rng_seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo_idx = int(0.025 * (resamples - 1))
    hi_idx = int(0.975 * (resamples - 1))
    return (means[lo_idx], means[hi_idx])


def classify_verdict(
    ci_low: float,
    ci_high: float,
    p_value: float,
    all_verified: bool = True,
) -> str:
    """Classify one `(regime, contrast, family)` summary row under preregistered margins.

    Args:
        ci_low (float): Lower 95% CI bound of mean relative gain.
        ci_high (float): Upper 95% CI bound of mean relative gain.
        p_value (float): Exact two-sided sign-test p-value.
        all_verified (bool): Whether every pair in the cell passed independent verification.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_high < -PRACTICAL_MARGIN and p_value < 0.05:
        return "regression"
    if all_verified and ci_low > PRACTICAL_MARGIN and p_value < 0.05:
        return "superior"
    return "inconclusive"


def _make_pair_row(ctx: PairContext) -> dict[str, Any]:
    """Assemble one raw pair CSV row from measured A and B outputs.

    Args:
        ctx (PairContext): Paired execution context.

    Returns:
        dict[str, Any]: Flat dictionary matching `RAW_FIELDNAMES`.
    """
    out_a = ctx.out_a
    out_b = ctx.out_b
    rel_gain = relative_improvement(float(out_a["best_cost"]), float(out_b["best_cost"]))
    evals_a = int(out_a["total_evals"])
    evals_b = int(out_b["total_evals"])
    elapsed_a = float(out_a["elapsed_s"])
    elapsed_b = float(out_b["elapsed_s"])
    busy_a = float(out_a["host_busy"])
    busy_b = float(out_b["host_busy"])
    busy_max = max(busy_a, busy_b)
    return {
        "regime": ctx.regime,
        "contrast": ctx.contrast.name,
        "family": ctx.spec.family,
        "instance": ctx.spec.label,
        "seed": ctx.seed,
        "order": ctx.order,
        "cost_a": float(out_a["best_cost"]),
        "cost_b": float(out_b["best_cost"]),
        "obj_a": float(out_a["best_objective"]),
        "obj_b": float(out_b["best_objective"]),
        "rel_gain": rel_gain,
        "feasible_a": bool(out_a["feasible"]),
        "feasible_b": bool(out_b["feasible"]),
        "verified_a": bool(out_a["verified"]),
        "verified_b": bool(out_b["verified"]),
        "evals_a": evals_a,
        "evals_b": evals_b,
        "eval_ratio": evals_b / max(evals_a, 1),
        "elapsed_a": elapsed_a,
        "elapsed_b": elapsed_b,
        "time_ratio": elapsed_b / max(elapsed_a, 1e-9),
        "host_busy_a": busy_a,
        "host_busy_b": busy_b,
        "host_busy_max": busy_max,
        "load1_a": float(out_a["load1"]),
        "load1_b": float(out_b["load1"]),
        "load_flagged": busy_max > LOAD_FLAG_THRESHOLD,
    }


def _run_block(
    binary: Path,
    instance_path: Path,
    spec: InstanceSpec,
    regime: str,
    contrast: ContrastSpec,
    block_seed: int,
) -> list[dict[str, Any]]:
    """Run all paired seeds for one `(regime, contrast, instance)` block.

    Args:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Verified local instance path.
        spec (InstanceSpec): Instance descriptor.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast (ContrastSpec): Paired contrast.
        block_seed (int): Deterministic seed for AB/BA ordering.

    Returns:
        list[dict[str, Any]]: Raw pair rows for this block.
    """
    order_seq = randomized_order(len(SEEDS), random.Random(block_seed))
    pair_order: dict[int, list[str]] = {idx: [] for idx in range(len(SEEDS))}
    results_a: dict[int, dict[str, Any]] = {}
    results_b: dict[int, dict[str, Any]] = {}
    for arm_tag, pair_idx in order_seq:
        pair_order[pair_idx].append(arm_tag)
        arm = contrast.arm_a if arm_tag == "A" else contrast.arm_b
        out = run_single(RunSpec(binary, instance_path, spec, regime, arm, SEEDS[pair_idx]))
        if arm_tag == "A":
            results_a[pair_idx] = out
        else:
            results_b[pair_idx] = out
    rows: list[dict[str, Any]] = []
    for pair_idx, seed in enumerate(SEEDS):
        order_label = "".join(pair_order[pair_idx])
        ctx = PairContext(
            regime,
            contrast,
            spec,
            seed,
            order_label,
            results_a[pair_idx],
            results_b[pair_idx],
        )
        rows.append(_make_pair_row(ctx))
    return rows


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw pair rows into per-(regime, contrast, family) summary rows.

    Args:
        raw_rows (list[dict[str, Any]]): All measured raw pair rows.

    Returns:
        list[dict[str, Any]]: Ordered summary rows matching `SUMMARY_FIELDNAMES`.
    """
    summaries: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRASTS:
            for family in ("tsp", "mdkp", "qap"):
                cell = [
                    r
                    for r in raw_rows
                    if r["regime"] == regime
                    and r["contrast"] == contrast.name
                    and r["family"] == family
                ]
                if not cell:
                    continue
                gains = [float(r["rel_gain"]) for r in cell]
                wins = sum(1 for g in gains if g > TIE_TOLERANCE)
                losses = sum(1 for g in gains if g < -TIE_TOLERANCE)
                ties = len(gains) - wins - losses
                verified_pairs = sum(1 for r in cell if r["verified_a"] and r["verified_b"])
                ci_low, ci_high = bootstrap_ci(gains, BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES)
                p_val = sign_test_p(wins, losses)
                verdict = classify_verdict(
                    ci_low,
                    ci_high,
                    p_val,
                    all_verified=verified_pairs == len(cell),
                )
                summaries.append(
                    {
                        "regime": regime,
                        "contrast": contrast.name,
                        "family": family,
                        "n_pairs": len(cell),
                        "verified_pairs": verified_pairs,
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "median_rel_gain": statistics.median(gains),
                        "mean_rel_gain": statistics.fmean(gains),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "sign_p": p_val,
                        "median_time_ratio": statistics.median(
                            [float(r["time_ratio"]) for r in cell]
                        ),
                        "median_eval_ratio": statistics.median(
                            [float(r["eval_ratio"]) for r in cell]
                        ),
                        "load_flagged_pairs": sum(1 for r in cell if r["load_flagged"]),
                        "verdict": verdict,
                    }
                )
    return summaries


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Write rows to a UTF-8 CSV file with fixed column order.

    Args:
        path (Path): Target CSV path.
        fieldnames (tuple[str, ...]): Ordered header names.
        rows (list[dict[str, Any]]): Dictionaries to serialize.
    """
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_campaign(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute the full preregistered #279 / #242 campaign and emit all artifacts.

    Args:
        binary (Path): Path to native `rko-paper-set` executable.
        cache_dir (Path): Directory for cached verified benchmark files.
        out_dir (Path): Output directory for CSV, SVG, and LaTeX artifacts.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]]]: `(raw_rows, summaries)`.
    """
    paths = resolve_instances(cache_dir)
    raw_rows: list[dict[str, Any]] = []
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRASTS:
            for spec in INSTANCES:
                block_idx += 1
                raw_rows.extend(
                    _run_block(
                        binary,
                        paths[spec.source_name],
                        spec,
                        regime,
                        contrast,
                        BOOTSTRAP_SEED + block_idx,
                    )
                )
    summaries = summarize_rows(raw_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "raw_pairs.csv", RAW_FIELDNAMES, raw_rows)
    _write_csv(out_dir / "summary.csv", SUMMARY_FIELDNAMES, summaries)
    write_artifacts(out_dir, summaries, raw_rows, host_provenance(), protocol_commit)
    return (raw_rows, summaries)


def main() -> int:
    """Parse CLI arguments and run the #279 / #242 qualification campaign.

    Returns:
        int: Process exit code (`0` on completion).
    """
    parser = argparse.ArgumentParser(
        description="Run the preregistered #279/#242 improvement-schedule campaign."
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("benchmarks/paper_set/target/release/rko-paper-set"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/paper_set"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/improvement_schedule"),
    )
    parser.add_argument(
        "--protocol-commit",
        type=str,
        required=True,
    )
    args = parser.parse_args()
    run_campaign(args.binary, args.cache_dir, args.out_dir, args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
