"""Paired interleaved runner and analysis for #279 / #235 swap-neighborhood qualification.

Objective:
- Execute the preregistered #235 campaign comparing `SwapNeighborhood::Sampled` against
  `SwapNeighborhood::Exhaustive` under both `ls_strategy = 1` (sequential acceptance) and
  `ls_strategy = 2` (fixed-base best-improvement) on TSP, MDKP, and QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving and exact sign tests, and
  `benchmarks.measurement.load.LoadSampler` for per-run host CPU busy fraction.
- Keep equal-evaluation (`10_000` evaluations) and equal-wall-time (`0.10 s`) regimes strictly
  separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify the nine preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per `(regime, contrast, instance)` block (360 pairs).
3. Compute bootstrap 95% CIs, sign-test p-values, and timing/evaluation ratios.
4. Emit `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every run must pass independent objective verification (`verified == True`).
- Active-sampling instances (`eil51`, `kroA100`, `ch150`, `mknapcb1:0..2`) have `n >= 51 > 41`
  so Floyd sampling caps the swap neighborhood at `20n`; QAP (`nug12`, `nug14`, `nug20`) has
  `n <= 20 <= 41` and verifies exact-enumeration parity.
- Timed runs never execute concurrently; host load is recorded per run.

Inputs/Outputs:
- Input: CLI options for binary path, cache directory, output directory, and protocol commit hash.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import resource
import statistics
import subprocess
import time
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import LoadSampler
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import sign_test_p
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from benchmarks.swap_neighborhood.report import emit_report_artifacts
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
POOL_SIZE = 10
FIXED_TOTAL_EVALUATIONS = 10_000
WALL_TIME_SECONDS = 0.10
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005


@dataclass(frozen=True, slots=True)
class ArmConfig:
    """Configuration of one swap-neighborhood arm.

    Attributes:
        name (str): Arm identifier.
        swap_neighborhood (str): `exhaustive` or `sampled`.
        ls_strategy (int): `1` (sequential) or `2` (best-improvement).
    """

    name: str
    swap_neighborhood: str
    ls_strategy: int


ARMS: dict[str, ArmConfig] = {
    "exhaustive_s1": ArmConfig("exhaustive_s1", "exhaustive", 1),
    "sampled_s1": ArmConfig("sampled_s1", "sampled", 1),
    "exhaustive_s2": ArmConfig("exhaustive_s2", "exhaustive", 2),
    "sampled_s2": ArmConfig("sampled_s2", "sampled", 2),
}

CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("sampled_vs_exhaustive_s1", "exhaustive_s1", "sampled_s1"),
    ("sampled_vs_exhaustive_s2", "exhaustive_s2", "sampled_s2"),
)


@dataclass(frozen=True, slots=True)
class BenchmarkItem:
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


INSTANCES: tuple[BenchmarkItem, ...] = (
    BenchmarkItem("tsp", "eil51", "eil51"),
    BenchmarkItem("tsp", "kroA100", "kroA100"),
    BenchmarkItem("tsp", "ch150", "ch150"),
    BenchmarkItem("mdkp", "mknapcb1:0", "mknapcb1.txt", 0),
    BenchmarkItem("mdkp", "mknapcb1:1", "mknapcb1.txt", 1),
    BenchmarkItem("mdkp", "mknapcb1:2", "mknapcb1.txt", 2),
    BenchmarkItem("qap", "nug12", "nug12"),
    BenchmarkItem("qap", "nug14", "nug14"),
    BenchmarkItem("qap", "nug20", "nug20"),
)


@dataclass(frozen=True, slots=True)
class RunJob:
    """Parameters of one native `rko-paper-set` invocation.

    Attributes:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Local verified instance file.
        item (BenchmarkItem): Family, label, and sub-index.
        regime (str): `fixed_eval` or `equal_wall`.
        arm_name (str): Key in `ARMS`.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    item: BenchmarkItem
    regime: str
    arm_name: str
    seed: int


def fetch_verified_instances(cache_dir: Path) -> dict[str, Path]:
    """Download and SHA-256 verify all preregistered instance files.

    Args:
        cache_dir (Path): Local cache directory.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local path.
    """
    by_name: dict[str, PaperSource] = {item.name: item for item in all_sources()}
    resolved: dict[str, Path] = {}
    for item in INSTANCES:
        if item.source_name not in resolved:
            resolved[item.source_name] = verify_or_fetch(by_name[item.source_name], cache_dir)
    return resolved


def to_minimization_cost(family: str, objective: float) -> float:
    """Convert reported objective to minimization cost.

    Args:
        family (str): Problem family name.
        objective (float): Reported objective from `rko-paper-set`.

    Returns:
        float: `-objective` for MDKP profit maximization, `objective` otherwise.
    """
    return -objective if family == "mdkp" else objective


def assemble_command(job: RunJob) -> list[str]:
    """Build the `rko-paper-set solve` argument vector for one run.

    Args:
        job (RunJob): Single run specification.

    Returns:
        list[str]: Command-line arguments.
    """
    arm = ARMS[job.arm_name]
    cmd = [
        str(job.binary),
        "solve",
        "--family",
        job.item.family,
        "--instance",
        str(job.instance_path),
        "--index",
        str(job.item.index),
        "--mode",
        "default",
        "--pool-size",
        str(POOL_SIZE),
        "--ls-strategy",
        str(arm.ls_strategy),
        "--swap-neighborhood",
        arm.swap_neighborhood,
        "--seed",
        str(job.seed),
        "--threads",
        "1",
    ]
    if job.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS)])
    else:
        cmd.extend(["--time-limit", str(WALL_TIME_SECONDS)])
    return cmd


def invoke_solver(job: RunJob) -> dict[str, Any]:
    """Execute one `rko-paper-set` run with host load and CPU accounting.

    Args:
        job (RunJob): Single run specification.

    Returns:
        dict[str, Any]: Parsed objective, evaluations, timing, and load metrics.

    Raises:
        RuntimeError: If the binary fails or independent verification returns false.
    """
    cmd = assemble_command(job)
    load_before = os.getloadavg()[0]
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with LoadSampler(0.05) as sampler:
        start = time.perf_counter()
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = time.perf_counter() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_seconds = usage.ru_utime + usage.ru_stime - usage_before.ru_utime - usage_before.ru_stime
    if done.returncode != 0:
        raise RuntimeError(f"rko-paper-set failed ({done.returncode}): {done.stderr.strip()}")
    doc = json.loads(done.stdout)
    if not doc.get("verified", False):
        raise RuntimeError(f"verification failed for {job.item.label} seed={job.seed}")
    busy = sampler.summary().get("busy_mean")
    return {
        "cost": to_minimization_cost(job.item.family, float(doc["best_objective"])),
        "objective": float(doc["best_objective"]),
        "feasible": bool(doc["feasible"]),
        "verified": bool(doc["verified"]),
        "evals": int(doc["evaluations"]["total"]),
        "elapsed_s": float(doc["elapsed_s"]),
        "wall_s": elapsed,
        "cpu_s": cpu_seconds,
        "load_1m": load_before,
        "busy": busy,
    }


def compute_bootstrap_ci(
    values: list[float],
    seed: int = 235,
    resamples: int = 5000,
) -> tuple[float, float]:
    """Compute a deterministic percentile 95% bootstrap CI for the sample mean.

    Args:
        values (list[float]): Paired relative improvement observations.
        seed (int): Deterministic RNG seed.
        resamples (int): Bootstrap resample count.

    Returns:
        tuple[float, float]: `(ci_low, ci_high)`.
    """
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def verdict_for_cell(ci_low: float, ci_high: float, sign_p: float) -> str:
    """Classify one `(regime, contrast, family)` cell against the preregistered margin.

    Args:
        ci_low (float): Lower bound of the 95% bootstrap CI.
        ci_high (float): Upper bound of the 95% bootstrap CI.
        sign_p (float): Exact two-sided sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_low > PRACTICAL_MARGIN and sign_p < 0.05:
        return "superior"
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    return "inconclusive"


def _build_pair_record(
    regime: str,
    contrast_def: tuple[str, str, str],
    item: BenchmarkItem,
    seed: int,
    order: str,
    res_a: dict[str, Any],
    res_b: dict[str, Any],
) -> dict[str, Any]:
    """Assemble one raw paired comparison row.

    Args:
        regime (str): Budget regime.
        contrast_def (tuple[str, str, str]): `(contrast_name, arm_a, arm_b)`.
        item (BenchmarkItem): Benchmark instance specification.
        seed (int): Paired RNG seed.
        order (str): Execution order (`AB` or `BA`).
        res_a (dict[str, Any]): Baseline run metrics.
        res_b (dict[str, Any]): Candidate run metrics.

    Returns:
        dict[str, Any]: Flat dictionary ready for CSV output.
    """
    contrast, arm_a, arm_b = contrast_def
    denom = max(abs(res_a["cost"]), 1e-12)
    rel_gain = (res_a["cost"] - res_b["cost"]) / denom
    flagged = any(b is not None and b > LOAD_FLAG_THRESHOLD for b in (res_a["busy"], res_b["busy"]))
    return {
        "regime": regime,
        "contrast": contrast,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "family": item.family,
        "instance": item.label,
        "seed": seed,
        "order": order,
        "cost_a": res_a["cost"],
        "cost_b": res_b["cost"],
        "rel_gain": rel_gain,
        "evals_a": res_a["evals"],
        "evals_b": res_b["evals"],
        "elapsed_a": res_a["elapsed_s"],
        "elapsed_b": res_b["elapsed_s"],
        "feasible_a": res_a["feasible"],
        "feasible_b": res_b["feasible"],
        "verified_a": res_a["verified"],
        "verified_b": res_b["verified"],
        "busy_a": res_a["busy"],
        "busy_b": res_b["busy"],
        "load_flagged": flagged,
    }


def _run_pair(
    binary: Path,
    instance_path: Path,
    item: BenchmarkItem,
    regime: str,
    contrast_def: tuple[str, str, str],
    seed: int,
    order: str,
) -> dict[str, Any]:
    """Run one interleaved AB or BA pair and return its flat row.

    Args:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Verified local instance path.
        item (BenchmarkItem): Instance metadata.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast_def (tuple[str, str, str]): `(contrast_name, arm_a, arm_b)`.
        seed (int): Paired RNG seed.
        order (str): `AB` or `BA`.

    Returns:
        dict[str, Any]: Paired comparison row.
    """
    _, arm_a, arm_b = contrast_def
    job_a = RunJob(binary, instance_path, item, regime, arm_a, seed)
    job_b = RunJob(binary, instance_path, item, regime, arm_b, seed)
    if order == "AB":
        res_a = invoke_solver(job_a)
        res_b = invoke_solver(job_b)
    else:
        res_b = invoke_solver(job_b)
        res_a = invoke_solver(job_a)
    return _build_pair_record(regime, contrast_def, item, seed, order, res_a, res_b)


def execute_campaign(binary: Path, paths: dict[str, Path]) -> list[dict[str, Any]]:
    """Execute all preregistered `(regime, contrast, instance, seed)` pairs.

    Args:
        binary (Path): Path to `rko-paper-set`.
        paths (dict[str, Path]): Mapping from `source_name` to verified local path.

    Returns:
        list[dict[str, Any]]: Complete list of raw paired rows.
    """
    rows: list[dict[str, Any]] = []
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast_def in CONTRASTS:
            for item in INSTANCES:
                block_idx += 1
                orders = randomized_order(len(SEEDS), random.Random(23500 + block_idx))
                for pos in range(0, len(orders), 2):
                    first_arm, pair_idx = orders[pos]
                    order = "AB" if first_arm == "A" else "BA"
                    seed = SEEDS[pair_idx]
                    rows.append(
                        _run_pair(
                            binary,
                            paths[item.source_name],
                            item,
                            regime,
                            contrast_def,
                            seed,
                            order,
                        )
                    )
    return rows


def aggregate_campaign(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw paired rows into per-`(regime, contrast, family)` summaries.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired rows.

    Returns:
        list[dict[str, Any]]: Ordered summary rows with bootstrap CIs and sign tests.
    """
    summaries: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast, _, _ in CONTRASTS:
            for family in ("tsp", "mdkp", "qap"):
                cell = [
                    r
                    for r in raw_rows
                    if r["regime"] == regime and r["contrast"] == contrast and r["family"] == family
                ]
                if not cell:
                    continue
                gains = [float(r["rel_gain"]) for r in cell]
                wins = sum(1 for g in gains if g > 1e-12)
                losses = sum(1 for g in gains if g < -1e-12)
                ties = len(gains) - wins - losses
                ci_low, ci_high = compute_bootstrap_ci(gains)
                p_val = sign_test_p(wins, losses)
                time_ratios = [
                    float(r["elapsed_b"]) / max(float(r["elapsed_a"]), 1e-9) for r in cell
                ]
                eval_ratios = [float(r["evals_b"]) / max(float(r["evals_a"]), 1.0) for r in cell]
                summaries.append(
                    {
                        "regime": regime,
                        "contrast": contrast,
                        "family": family,
                        "pairs": len(cell),
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "median_rel_gain": statistics.median(gains),
                        "mean_rel_gain": statistics.mean(gains),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "sign_p": p_val,
                        "median_time_ratio": statistics.median(time_ratios),
                        "median_eval_ratio": statistics.median(eval_ratios),
                        "verdict": verdict_for_cell(ci_low, ci_high, p_val),
                    }
                )
    return summaries


def dump_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of uniform dictionaries to a UTF-8 CSV file.

    Args:
        path (Path): Destination CSV file path.
        rows (list[dict[str, Any]]): Non-empty sequence of row dictionaries.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Run the #279 / #235 qualification campaign and emit all artifacts.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description="Run #279/#235 swap-neighborhood campaign.")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/rko-paper-set-cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/swap_neighborhood"))
    parser.add_argument("--protocol-commit", type=str, required=True)
    args = parser.parse_args()
    paths = fetch_verified_instances(args.cache_dir)
    raw_rows = execute_campaign(args.binary, paths)
    summaries = aggregate_campaign(raw_rows)
    dump_csv(args.out_dir / "raw_pairs.csv", raw_rows)
    dump_csv(args.out_dir / "summary.csv", summaries)
    emit_report_artifacts(
        args.out_dir, summaries, raw_rows, host_provenance(), args.protocol_commit
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
