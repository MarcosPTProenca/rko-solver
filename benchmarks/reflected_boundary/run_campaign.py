"""Paired interleaved runner and analysis for #279 / #239 reflected-boundary qualification.

Objective:
- Execute the preregistered #239 campaign comparing `Boundary::Reflect` against legacy
  `Boundary::Reject` across isolated adaptive PSO, isolated fixed PSO, and the default
  10-algorithm adaptive portfolio on TSP, MDKP, and QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving, `/proc/stat` busy fraction,
  and exact sign tests, and `benchmarks.measurement.arms.host_provenance` for provenance.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.
- Record winning-key boundary mass (`key < 0.05` or `key >= 0.95`) for every run.

Flow (pseudocode):
1. Fetch and SHA-256 verify the nine preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per (regime, contrast, instance) block.
3. Compute bootstrap 95% CIs, sign-test p-values, timing/evaluation ratios, and boundary mass.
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
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import read_proc_stat
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import sign_test_p
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from benchmarks.reflected_boundary.report import write_artifacts
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
POOL_SIZE = 10
FIXED_TOTAL_EVALUATIONS = 10_000
WALL_TIME_SECONDS = 0.08
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005
BOUNDARY_EDGE = 0.05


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
        mode (str): `rko-paper-set` mode (`pso` or `default`).
        adaptation (str): `adaptive` or `fixed`.
        boundary (str): `reject` or `reflect`.
    """

    name: str
    mode: str
    adaptation: str
    boundary: str


@dataclass(frozen=True, slots=True)
class ContrastSpec:
    """Paired contrast between baseline arm A and candidate arm B.

    Attributes:
        name (str): Contrast identifier.
        arm_a (ArmConfig): Baseline arm (`Boundary::Reject`).
        arm_b (ArmConfig): Candidate arm (`Boundary::Reflect`).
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
        "reflect_vs_reject_pso_adaptive",
        ArmConfig("pso_adaptive_reject", "pso", "adaptive", "reject"),
        ArmConfig("pso_adaptive_reflect", "pso", "adaptive", "reflect"),
    ),
    ContrastSpec(
        "reflect_vs_reject_pso_fixed",
        ArmConfig("pso_fixed_reject", "pso", "fixed", "reject"),
        ArmConfig("pso_fixed_reflect", "pso", "fixed", "reflect"),
    ),
    ContrastSpec(
        "reflect_vs_reject_portfolio",
        ArmConfig("portfolio_reject", "default", "adaptive", "reject"),
        ArmConfig("portfolio_reflect", "default", "adaptive", "reflect"),
    ),
)


def boundary_mass(keys: list[float], edge: float = BOUNDARY_EDGE) -> float:
    """Compute the fraction of keys within `edge` of 0 or 1.

    Args:
        keys (list[float]): Random-key vector in `[0, 1)`.
        edge (float): Wall band width from 0 and 1.

    Returns:
        float: Fraction of keys in `[0, edge)` or `[1 - edge, 1)`, or `0.0` if empty.
    """
    if not keys:
        return 0.0
    near_wall = sum(1 for key in keys if key < edge or key >= 1.0 - edge)
    return near_wall / len(keys)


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
        run.arm.mode,
        "--adaptation",
        run.arm.adaptation,
        "--pool-size",
        str(POOL_SIZE),
        "--pool-replacement",
        "current",
        "--boundary",
        run.arm.boundary,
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
        dict[str, Any]: Parsed JSON fields plus host busy fraction and boundary mass.

    Raises:
        RuntimeError: If the binary fails to produce valid JSON output.
    """
    cmd = build_command(run)
    stat_before = read_proc_stat()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stat_after = read_proc_stat()
    busy = busy_fraction(stat_before, stat_after)
    if math.isnan(busy):
        busy = 0.0
    load1 = os.getloadavg()[0]
    if proc.returncode != 0 and not proc.stdout.strip():
        raise RuntimeError(f"rko-paper-set failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    keys = [float(k) for k in payload.get("keys", [])]
    return {
        "best_cost": float(payload["best_cost"]),
        "best_objective": float(payload["best_objective"]),
        "feasible": bool(payload["feasible"]),
        "verified": bool(payload["verified"]) and proc.returncode == 0,
        "total_evals": int(payload["evaluations"]["total"]),
        "elapsed_s": float(payload["elapsed_s"]),
        "boundary_mass": boundary_mass(keys),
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


def bootstrap_ci(values: list[float], rng_seed: int, resamples: int = 5000) -> tuple[float, float]:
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


def classify_verdict(ci_low: float, ci_high: float, p_value: float) -> str:
    """Classify one `(regime, contrast, family)` summary row under preregistered margins.

    Args:
        ci_low (float): Lower 95% CI bound of mean relative gain.
        ci_high (float): Upper 95% CI bound of mean relative gain.
        p_value (float): Exact two-sided sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    if ci_low > PRACTICAL_MARGIN and p_value < 0.05:
        return "superior"
    return "inconclusive"


def _make_pair_row(ctx: PairContext) -> dict[str, Any]:
    """Assemble one raw paired-run record from baseline and candidate outputs.

    Args:
        ctx (PairContext): Context and measured outputs for one pair.

    Returns:
        dict[str, Any]: Flat dictionary suitable for CSV serialization.
    """
    rel_gain = relative_improvement(ctx.out_a["best_cost"], ctx.out_b["best_cost"])
    time_ratio = ctx.out_b["elapsed_s"] / max(ctx.out_a["elapsed_s"], 1e-9)
    eval_ratio = ctx.out_b["total_evals"] / max(ctx.out_a["total_evals"], 1)
    host_busy_max = max(ctx.out_a["host_busy"], ctx.out_b["host_busy"])
    return {
        "regime": ctx.regime,
        "contrast": ctx.contrast.name,
        "family": ctx.spec.family,
        "instance": ctx.spec.label,
        "seed": ctx.seed,
        "order": ctx.order,
        "arm_a": ctx.contrast.arm_a.name,
        "arm_b": ctx.contrast.arm_b.name,
        "cost_a": ctx.out_a["best_cost"],
        "cost_b": ctx.out_b["best_cost"],
        "rel_gain": rel_gain,
        "elapsed_a": ctx.out_a["elapsed_s"],
        "elapsed_b": ctx.out_b["elapsed_s"],
        "time_ratio": time_ratio,
        "evals_a": ctx.out_a["total_evals"],
        "evals_b": ctx.out_b["total_evals"],
        "eval_ratio": eval_ratio,
        "bmass_a": ctx.out_a["boundary_mass"],
        "bmass_b": ctx.out_b["boundary_mass"],
        "feasible_a": ctx.out_a["feasible"],
        "feasible_b": ctx.out_b["feasible"],
        "verified_a": ctx.out_a["verified"],
        "verified_b": ctx.out_b["verified"],
        "host_busy_a": ctx.out_a["host_busy"],
        "host_busy_b": ctx.out_b["host_busy"],
        "host_busy_max": host_busy_max,
        "load_flagged": host_busy_max > LOAD_FLAG_THRESHOLD,
        "load1_max": max(ctx.out_a["load1"], ctx.out_b["load1"]),
    }


def _run_block(
    binary: Path,
    paths: dict[str, Path],
    regime: str,
    contrast: ContrastSpec,
    spec: InstanceSpec,
    block_idx: int,
) -> list[dict[str, Any]]:
    """Run all 10 interleaved pairs for one `(regime, contrast, instance)` block.

    Args:
        binary (Path): Path to `rko-paper-set`.
        paths (dict[str, Path]): Verified instance path map.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast (ContrastSpec): Contrast definition.
        spec (InstanceSpec): Instance specification.
        block_idx (int): Sequential block index for deterministic AB/BA seeding.

    Returns:
        list[dict[str, Any]]: Ten paired raw rows.
    """
    order_seq = randomized_order(len(SEEDS), random.Random(23900 + block_idx))
    by_pair: dict[int, dict[str, dict[str, Any]]] = {idx: {} for idx in range(len(SEEDS))}
    pair_order: dict[int, str] = {}
    for arm_tag, pair_idx in order_seq:
        seed = SEEDS[pair_idx]
        arm_cfg = contrast.arm_a if arm_tag == "A" else contrast.arm_b
        run_spec = RunSpec(binary, paths[spec.source_name], spec, regime, arm_cfg, seed)
        by_pair[pair_idx][arm_tag] = run_single(run_spec)
        pair_order[pair_idx] = pair_order.get(pair_idx, "") + arm_tag
    return [
        _make_pair_row(
            PairContext(
                regime=regime,
                contrast=contrast,
                spec=spec,
                seed=SEEDS[pair_idx],
                order=pair_order[pair_idx],
                out_a=by_pair[pair_idx]["A"],
                out_b=by_pair[pair_idx]["B"],
            )
        )
        for pair_idx in range(len(SEEDS))
    ]


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw pair records by `(regime, contrast, family)`.

    Args:
        raw_rows (list[dict[str, Any]]): All paired raw records.

    Returns:
        list[dict[str, Any]]: Ordered summary rows with CIs, sign-test p-values, and verdicts.
    """
    regimes = ("fixed_eval", "equal_wall")
    families = ("tsp", "mdkp", "qap")
    summaries: list[dict[str, Any]] = []
    for idx, (regime, contrast, family) in enumerate(
        (r, c.name, f) for r in regimes for c in CONTRASTS for f in families
    ):
        group = [
            row
            for row in raw_rows
            if row["regime"] == regime and row["contrast"] == contrast and row["family"] == family
        ]
        if not group:
            continue
        gains = [float(r["rel_gain"]) for r in group]
        wins = sum(1 for r in group if float(r["cost_b"]) < float(r["cost_a"]) - 1e-12)
        losses = sum(1 for r in group if float(r["cost_b"]) > float(r["cost_a"]) + 1e-12)
        ties = len(group) - wins - losses
        ci_low, ci_high = bootstrap_ci(gains, rng_seed=239 + idx)
        p_value = sign_test_p(wins, losses)
        summaries.append(
            {
                "regime": regime,
                "contrast": contrast,
                "family": family,
                "pairs": len(group),
                "verified_pairs": sum(1 for r in group if r["verified_a"] and r["verified_b"]),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "median_rel_gain": statistics.median(gains),
                "mean_rel_gain": statistics.fmean(gains),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "sign_p": p_value,
                "median_time_ratio": statistics.median([float(r["time_ratio"]) for r in group]),
                "median_eval_ratio": statistics.median([float(r["eval_ratio"]) for r in group]),
                "median_bmass_a": statistics.median([float(r["bmass_a"]) for r in group]),
                "median_bmass_b": statistics.median([float(r["bmass_b"]) for r in group]),
                "load_flagged": sum(1 for r in group if r["load_flagged"]),
                "verdict": classify_verdict(ci_low, ci_high, p_value),
            }
        )
    return summaries


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a non-empty list of flat dictionaries to CSV.

    Args:
        path (Path): Target CSV path.
        rows (list[dict[str, Any]]): Ordered row dictionaries.
    """
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_campaign(binary: Path, cache_dir: Path, out_dir: Path, protocol_commit: str) -> None:
    """Execute the full preregistered #279/#239 campaign and write all artifacts.

    Args:
        binary (Path): Path to `rko-paper-set`.
        cache_dir (Path): Local instance cache directory.
        out_dir (Path): Output directory for CSVs, SVG, and LaTeX report.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.
    """
    paths = resolve_instances(cache_dir)
    raw_rows: list[dict[str, Any]] = []
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRASTS:
            for spec in INSTANCES:
                raw_rows.extend(_run_block(binary, paths, regime, contrast, spec, block_idx))
                block_idx += 1
    summaries = summarize_rows(raw_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "raw_pairs.csv", raw_rows)
    _write_csv(out_dir / "summary.csv", summaries)
    write_artifacts(out_dir, summaries, raw_rows, host_provenance(), protocol_commit)


def main() -> int:
    """Parse CLI arguments and run the #279/#239 campaign.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("benchmarks/paper_set/target/release/rko-paper-set"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/paper_set"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/reflected_boundary"))
    parser.add_argument("--protocol-commit", required=True)
    args = parser.parse_args()
    run_campaign(args.binary, args.cache_dir, args.out_dir, args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
