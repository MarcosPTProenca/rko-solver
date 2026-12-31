"""Paired interleaved runner and analysis for #279 / #238 blend crossover qualification.

Objective:
- Execute the preregistered #238 campaign comparing `legacy` (dense, p=0.02),
  `sparse_p02` (sparse, p=0.02), `dense_p01` (dense, p=0.01), and `sparse_p01`
  (sparse, p=0.01) across TSP, MDKP, and QAP (small and larger dimensions).

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving and exact sign tests, and
  `benchmarks.measurement.load.LoadSampler` for per-run host CPU busy fraction.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify the twelve preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per (regime, contrast, instance) block.
3. Compute bootstrap 95% CIs, sign-test p-values, and timing/evaluation ratios.
4. Emit `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every run is checked by the independent verifier (`verified == True`).
- Timed runs never execute concurrently; host load is recorded per run.
- Any verification failure is recorded explicitly and never silently dropped.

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
import time
from benchmarks.blend_crossover.report import CONTRAST_ORDER
from benchmarks.blend_crossover.report import write_artifacts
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
ARMS: dict[str, tuple[str, str]] = {
    "legacy": ("dense", "0.02"),
    "sparse_p02": ("sparse", "0.02"),
    "dense_p01": ("dense", "0.01"),
    "sparse_p01": ("sparse", "0.01"),
}
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("sparse_vs_dense_p02", "legacy", "sparse_p02"),
    ("sparse_vs_dense_p01", "dense_p01", "sparse_p01"),
    ("p01_vs_p02_dense", "legacy", "dense_p01"),
    ("v3_blend_vs_legacy", "legacy", "sparse_p01"),
)
POOL_SIZE = 10
FIXED_TOTAL_EVALUATIONS = 10_000
WALL_TIME_SECONDS = 0.08
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005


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


INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec("tsp", "eil51", "eil51"),
    InstanceSpec("tsp", "berlin52", "berlin52"),
    InstanceSpec("tsp", "st70", "st70"),
    InstanceSpec("tsp", "a280", "a280"),
    InstanceSpec("mdkp", "mknap1:0", "mknap1.txt", 0),
    InstanceSpec("mdkp", "mknap1:1", "mknap1.txt", 1),
    InstanceSpec("mdkp", "mknap1:2", "mknap1.txt", 2),
    InstanceSpec("mdkp", "mknapcb1:0", "mknapcb1.txt", 0),
    InstanceSpec("qap", "nug12", "nug12"),
    InstanceSpec("qap", "had12", "had12"),
    InstanceSpec("qap", "chr12a", "chr12a"),
    InstanceSpec("qap", "nug20", "nug20"),
)


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Parameters of one native `rko-paper-set` invocation.

    Attributes:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Local verified instance file.
        spec (InstanceSpec): Family, label, and sub-index.
        regime (str): `fixed_eval` or `equal_wall`.
        arm (str): Arm identifier from `ARMS`.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    arm: str
    seed: int


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Ensure all preregistered instance files are present and SHA-256 verified.

    Args:
        cache_dir (Path): Local cache directory for downloaded benchmark files.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local file path.

    Raises:
        KeyError: If a required instance name is missing from the catalog.
    """
    catalog: dict[str, PaperSource] = {src.name: src for src in all_sources()}
    resolved: dict[str, Path] = {}
    for inst in INSTANCES:
        if inst.source_name not in resolved:
            resolved[inst.source_name] = verify_or_fetch(catalog[inst.source_name], cache_dir)
    return resolved


def build_command(run: RunSpec) -> list[str]:
    """Construct the `rko-paper-set` CLI command for one run.

    Args:
        run (RunSpec): Invocation specification.

    Returns:
        list[str]: Command token list.

    Raises:
        ValueError: If `regime` or `arm` is unknown.
    """
    if run.arm not in ARMS:
        raise ValueError(f"unknown blend arm '{run.arm}'")
    kernel, rate = ARMS[run.arm]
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
        "--pool-size",
        str(POOL_SIZE),
        "--pool-replacement",
        "current",
        "--blend-kernel",
        kernel,
        "--blend-mutation-rate",
        rate,
        "--seed",
        str(run.seed),
        "--threads",
        "1",
    ]
    if run.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS)])
    elif run.regime == "equal_wall":
        cmd.extend(["--time-limit", f"{WALL_TIME_SECONDS:.4f}"])
    else:
        raise ValueError(f"unknown regime '{run.regime}'")
    return cmd


def run_single(run: RunSpec) -> dict[str, Any]:
    """Execute one native solver run and capture verified metrics and host load.

    Args:
        run (RunSpec): Invocation specification.

    Returns:
        dict[str, Any]: Parsed solver output augmented with host load metadata.

    Raises:
        RuntimeError: If the solver exits non-zero or fails independent verification.
    """
    cmd = build_command(run)
    stat_before = read_proc_stat()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    wall_s = time.perf_counter() - t0
    stat_after = read_proc_stat()
    busy_raw = busy_fraction(stat_before, stat_after)
    busy = 0.0 if math.isnan(busy_raw) else float(busy_raw)
    load_1m = os.getloadavg()[0]
    if proc.returncode != 0:
        raise RuntimeError(f"rko-paper-set failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    if not payload.get("verified", False):
        raise RuntimeError(f"independent verification failed for {run.spec.label} {run.arm}")
    return {
        "cost": float(payload["best_cost"]),
        "objective": float(payload["best_objective"]),
        "feasible": bool(payload["feasible"]),
        "verified": bool(payload["verified"]),
        "total_evals": int(payload["evaluations"]["total"]),
        "elapsed_s": float(payload["elapsed_s"]),
        "wall_s": wall_s,
        "busy": float(busy),
        "load_1m": float(load_1m),
    }


def paired_relative_gain(cost_a: float, cost_b: float) -> float:
    """Compute relative minimization improvement of candidate B over baseline A.

    Args:
        cost_a (float): Baseline A minimization cost.
        cost_b (float): Candidate B minimization cost.

    Returns:
        float: `(cost_a - cost_b) / max(|cost_a|, 1e-12)`.
    """
    return (cost_a - cost_b) / max(abs(cost_a), 1e-12)


def bootstrap_mean_ci(
    values: list[float],
    resamples: int = 5000,
    seed: int = 238,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap confidence interval for the sample mean.

    Args:
        values (list[float]): Observed paired differences.
        resamples (int): Number of bootstrap resamples.
        seed (int): Deterministic RNG seed.

    Returns:
        tuple[float, float]: `(ci_low, ci_high)`.
    """
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo_idx = int(0.025 * resamples)
    hi_idx = min(resamples - 1, int(0.975 * resamples))
    return (means[lo_idx], means[hi_idx])


def classify_verdict(ci_low: float, ci_high: float, p_value: float) -> str:
    """Classify one `(regime, contrast, family)` summary row.

    Args:
        ci_low (float): Lower 95% bootstrap CI bound.
        ci_high (float): Upper 95% bootstrap CI bound.
        p_value (float): Two-sided exact sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    if ci_low > PRACTICAL_MARGIN and p_value < 0.05:
        return "superior"
    return "inconclusive"


@dataclass(frozen=True, slots=True)
class PairContext:
    """Metadata identifying one paired A/B comparison.

    Attributes:
        spec (InstanceSpec): Problem instance metadata.
        regime (str): Budget regime (`fixed_eval` or `equal_wall`).
        contrast (str): Contrast identifier.
        seed (int): Deterministic seed.
        order_label (str): Execution order (`AB` or `BA`).
        arm_a (str): Baseline arm name.
        arm_b (str): Candidate arm name.
    """

    spec: InstanceSpec
    regime: str
    contrast: str
    seed: int
    order_label: str
    arm_a: str
    arm_b: str


def _make_pair_row(
    ctx: PairContext,
    res_a: dict[str, Any],
    res_b: dict[str, Any],
) -> dict[str, Any]:
    """Assemble one flat raw pair dictionary for CSV serialization.

    Args:
        ctx (PairContext): Paired comparison metadata.
        res_a (dict[str, Any]): Baseline run metrics.
        res_b (dict[str, Any]): Candidate run metrics.

    Returns:
        dict[str, Any]: Flat pair record.
    """
    rel_gain = paired_relative_gain(res_a["cost"], res_b["cost"])
    time_ratio = res_b["elapsed_s"] / max(res_a["elapsed_s"], 1e-9)
    eval_ratio = res_b["total_evals"] / max(res_a["total_evals"], 1)
    return {
        "regime": ctx.regime,
        "contrast": ctx.contrast,
        "family": ctx.spec.family,
        "instance": ctx.spec.label,
        "seed": ctx.seed,
        "order": ctx.order_label,
        "arm_a": ctx.arm_a,
        "arm_b": ctx.arm_b,
        "cost_a": res_a["cost"],
        "cost_b": res_b["cost"],
        "rel_gain": rel_gain,
        "evals_a": res_a["total_evals"],
        "evals_b": res_b["total_evals"],
        "eval_ratio": eval_ratio,
        "elapsed_a": res_a["elapsed_s"],
        "elapsed_b": res_b["elapsed_s"],
        "time_ratio": time_ratio,
        "feasible_a": res_a["feasible"],
        "feasible_b": res_b["feasible"],
        "verified_a": res_a["verified"],
        "verified_b": res_b["verified"],
        "busy_a": res_a["busy"],
        "busy_b": res_b["busy"],
        "load_1m_a": res_a["load_1m"],
        "load_1m_b": res_b["load_1m"],
        "load_flagged": max(res_a["busy"], res_b["busy"]) > LOAD_FLAG_THRESHOLD,
    }


def _run_block(
    binary: Path,
    paths: dict[str, Path],
    regime: str,
    contrast_spec: tuple[str, str, str],
    spec: InstanceSpec,
    block_idx: int,
) -> list[dict[str, Any]]:
    """Run all 10 interleaved paired seeds for one `(regime, contrast, instance)` block.

    Args:
        binary (Path): Native `rko-paper-set` binary path.
        paths (dict[str, Path]): Resolved instance paths.
        regime (str): Budget regime.
        contrast_spec (tuple[str, str, str]): `(contrast_name, arm_a, arm_b)`.
        spec (InstanceSpec): Target instance.
        block_idx (int): Sequential block index for deterministic AB/BA order.

    Returns:
        list[dict[str, Any]]: Ten paired result records.
    """
    contrast, arm_a, arm_b = contrast_spec
    order = randomized_order(len(SEEDS), random.Random(23800 + block_idx))
    inst_path = paths[spec.source_name]
    results: dict[tuple[str, int], dict[str, Any]] = {}
    first_arm: dict[int, str] = {}
    for slot, pair_idx in order:
        seed = SEEDS[pair_idx]
        arm = arm_a if slot == "A" else arm_b
        if pair_idx not in first_arm:
            first_arm[pair_idx] = "AB" if slot == "A" else "BA"
        results[(slot, pair_idx)] = run_single(
            RunSpec(binary, inst_path, spec, regime, arm, seed),
        )
    return [
        _make_pair_row(
            PairContext(
                spec,
                regime,
                contrast,
                SEEDS[pair_idx],
                first_arm[pair_idx],
                arm_a,
                arm_b,
            ),
            results[("A", pair_idx)],
            results[("B", pair_idx)],
        )
        for pair_idx in range(len(SEEDS))
    ]


def summarize_pairs(raw_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw paired runs by `(regime, contrast, family)`.

    Args:
        raw_pairs (list[dict[str, Any]]): Flat pair records.

    Returns:
        list[dict[str, Any]]: Ordered family summary rows with CIs and verdicts.
    """
    summaries: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRAST_ORDER:
            for family in ("tsp", "mdkp", "qap"):
                rows = [
                    r
                    for r in raw_pairs
                    if r["regime"] == regime and r["contrast"] == contrast and r["family"] == family
                ]
                if not rows:
                    continue
                gains = [float(r["rel_gain"]) for r in rows]
                wins = sum(1 for g in gains if g > 1e-12)
                losses = sum(1 for g in gains if g < -1e-12)
                ties = len(gains) - wins - losses
                ci_low, ci_high = bootstrap_mean_ci(gains)
                p_value = sign_test_p(wins, losses)
                summaries.append(
                    {
                        "regime": regime,
                        "contrast": contrast,
                        "family": family,
                        "n_pairs": len(rows),
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "median_rel_gain": statistics.median(gains),
                        "mean_rel_gain": statistics.fmean(gains),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "sign_p": p_value,
                        "median_time_ratio": statistics.median(
                            [float(r["time_ratio"]) for r in rows]
                        ),
                        "median_eval_ratio": statistics.median(
                            [float(r["eval_ratio"]) for r in rows]
                        ),
                        "flagged_pairs": sum(1 for r in rows if r["load_flagged"]),
                        "verdict": classify_verdict(ci_low, ci_high, p_value),
                    }
                )
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a non-empty list of flat dictionaries to a UTF-8 CSV file.

    Args:
        path (Path): Output CSV file path.
        rows (list[dict[str, Any]]): Records sharing identical keys.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_campaign(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute the full preregistered #238 campaign and write all output artifacts.

    Args:
        binary (Path): Path to compiled `rko-paper-set` release binary.
        cache_dir (Path): Directory for digest-verified benchmark instances.
        out_dir (Path): Destination directory for CSV, SVG, and LaTeX outputs.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]]]: `(raw_pairs, summaries)`.
    """
    paths = resolve_instances(cache_dir)
    raw_pairs: list[dict[str, Any]] = []
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast_spec in CONTRASTS:
            for spec in INSTANCES:
                raw_pairs.extend(_run_block(binary, paths, regime, contrast_spec, spec, block_idx))
                block_idx += 1
    summaries = summarize_pairs(raw_pairs)
    write_csv(out_dir / "raw_pairs.csv", raw_pairs)
    write_csv(out_dir / "summary.csv", summaries)
    write_artifacts(out_dir, summaries, raw_pairs, host_provenance(), protocol_commit)
    return raw_pairs, summaries


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the #279 / #238 blend crossover campaign runner.

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
        default=Path("benchmarks/blend_crossover"),
    )
    parser.add_argument("--protocol-commit", required=True)
    return parser.parse_args()


def main() -> int:
    """CLI entry point for the #279 / #238 qualification campaign.

    Returns:
        int: Zero on completion.
    """
    args = parse_args()
    run_campaign(args.binary, args.cache_dir, args.out_dir, args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
