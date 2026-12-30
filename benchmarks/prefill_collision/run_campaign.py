"""Paired interleaved runner and analysis for #279 / #232 prefill collision qualification.

Objective:
- Execute the preregistered #232 campaign comparing `none` (prefill=false), `keep`
  (prefill=true, Keep), and `v3` (prefill=true, V3Perturb, retries=5) on TSP, MDKP, and QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving and exact sign tests, and
  `benchmarks.measurement.load.LoadSampler` for per-run host CPU busy fraction.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify the nine preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per (regime, contrast, instance) block.
3. Compute bootstrap 95% CIs, sign-test p-values, timing/evaluation ratios, and collision counts.
4. Emit `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every run must pass independent objective verification (`verified == True`).
- Fixed-work `keep` and `v3` subtract 10 prefill evaluations from search evaluations so
  `none` and `keep` execute identically 10,000 total evaluations, while `v3` collision
  re-evaluations are recorded transparently.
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
from benchmarks.prefill_collision.report import write_artifacts
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("keep_vs_none", "none", "keep"),
    ("v3_vs_none", "none", "v3"),
    ("v3_vs_keep", "keep", "v3"),
)
POOL_SIZE = 10
V3_RETRIES = 5
FIXED_TOTAL_EVALUATIONS = 10_000
FIXED_PREFILL_SEARCH_EVALUATIONS = 9_990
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
    InstanceSpec("mdkp", "mknap1:0", "mknap1.txt", 0),
    InstanceSpec("mdkp", "mknap1:1", "mknap1.txt", 1),
    InstanceSpec("mdkp", "mknap1:2", "mknap1.txt", 2),
    InstanceSpec("qap", "nug12", "nug12"),
    InstanceSpec("qap", "had12", "had12"),
    InstanceSpec("qap", "chr12a", "chr12a"),
)


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Parameters of one native `rko-paper-set` invocation.

    Attributes:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Local verified instance file.
        spec (InstanceSpec): Family, label, and sub-index.
        regime (str): `fixed_eval` or `equal_wall`.
        mode (str): `none`, `keep`, or `v3`.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    mode: str
    seed: int


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Download and SHA-256 verify all preregistered instance files.

    Args:
        cache_dir (Path): Local cache directory.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local path.
    """
    by_name: dict[str, PaperSource] = {item.name: item for item in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in INSTANCES:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(by_name[spec.source_name], cache_dir)
    return resolved


def minimization_cost(family: str, objective: float) -> float:
    """Convert reported objective to minimization cost.

    Args:
        family (str): Problem family name.
        objective (float): Reported objective from `rko-paper-set`.

    Returns:
        float: `-objective` for MDKP profit maximization, `objective` otherwise.
    """
    return -objective if family == "mdkp" else objective


def build_command(cfg: RunSpec) -> list[str]:
    """Build the `rko-paper-set solve` argument vector for one run.

    Args:
        cfg (RunSpec): Single run specification.

    Returns:
        list[str]: Command-line arguments.
    """
    cmd = [
        str(cfg.binary),
        "solve",
        "--family",
        cfg.spec.family,
        "--instance",
        str(cfg.instance_path),
        "--index",
        str(cfg.spec.index),
        "--mode",
        "default",
        "--pool-size",
        str(POOL_SIZE),
        "--prefill-mode",
        cfg.mode,
        "--seed",
        str(cfg.seed),
        "--threads",
        "1",
    ]
    if cfg.mode == "v3":
        cmd.extend(["--prefill-retries", str(V3_RETRIES)])
    if cfg.regime == "fixed_eval":
        budget = FIXED_TOTAL_EVALUATIONS if cfg.mode == "none" else FIXED_PREFILL_SEARCH_EVALUATIONS
        cmd.extend(["--total-evaluations", str(budget)])
    else:
        cmd.extend(["--time-limit", str(WALL_TIME_SECONDS)])
    return cmd


def run_single(cfg: RunSpec) -> dict[str, Any]:
    """Execute one `rko-paper-set` run with host load and CPU accounting.

    Args:
        cfg (RunSpec): Single run specification.

    Returns:
        dict[str, Any]: Parsed objective, evaluations, initialization stats, timing, and load.

    Raises:
        RuntimeError: If the binary fails or independent verification returns false.
    """
    cmd = build_command(cfg)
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
        raise RuntimeError(f"verification failed for {cfg.spec.label} seed={cfg.seed}")
    init = doc.get("initialization", {})
    busy = sampler.summary().get("busy_mean")
    return {
        "cost": minimization_cost(cfg.spec.family, float(doc["best_objective"])),
        "objective": float(doc["best_objective"]),
        "feasible": bool(doc["feasible"]),
        "verified": bool(doc["verified"]),
        "evals": int(doc["evaluations"]["total"]),
        "init_evals": int(init.get("evaluations", 0)),
        "collisions": int(init.get("collisions", 0)),
        "collision_evals": int(init.get("collision_evaluations", 0)),
        "elapsed_s": float(doc["elapsed_s"]),
        "wall_s": elapsed,
        "cpu_s": cpu_seconds,
        "load_1m": load_before,
        "busy": busy,
    }


def bootstrap_ci(
    values: list[float],
    seed: int = 232,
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


def classify_cell(ci_low: float, ci_high: float, sign_p: float) -> str:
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


def _make_pair_row(
    regime: str,
    contrast: str,
    arm_a: str,
    arm_b: str,
    spec: InstanceSpec,
    seed: int,
    order: str,
    res_a: dict[str, Any],
    res_b: dict[str, Any],
) -> dict[str, Any]:
    """Assemble one raw paired comparison row.

    Args:
        regime (str): Budget regime.
        contrast (str): Contrast identifier.
        arm_a (str): Baseline arm name.
        arm_b (str): Candidate arm name.
        spec (InstanceSpec): Benchmark instance specification.
        seed (int): Paired RNG seed.
        order (str): Execution order (`AB` or `BA`).
        res_a (dict[str, Any]): Baseline run metrics.
        res_b (dict[str, Any]): Candidate run metrics.

    Returns:
        dict[str, Any]: Flat dictionary ready for CSV output.
    """
    denom = max(abs(res_a["cost"]), 1e-12)
    rel_gain = (res_a["cost"] - res_b["cost"]) / denom
    flagged = any(b is not None and b > LOAD_FLAG_THRESHOLD for b in (res_a["busy"], res_b["busy"]))
    return {
        "regime": regime,
        "contrast": contrast,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "family": spec.family,
        "instance": spec.label,
        "seed": seed,
        "order": order,
        "cost_a": res_a["cost"],
        "cost_b": res_b["cost"],
        "rel_gain": rel_gain,
        "evals_a": res_a["evals"],
        "evals_b": res_b["evals"],
        "init_evals_b": res_b["init_evals"],
        "collisions_b": res_b["collisions"],
        "collision_evals_b": res_b["collision_evals"],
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


def _execute_pair(
    binary: Path,
    instance_path: Path,
    spec: InstanceSpec,
    regime: str,
    contrast_def: tuple[str, str, str],
    seed: int,
    order: str,
) -> dict[str, Any]:
    """Run one interleaved AB or BA pair and return its flat row.

    Args:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Verified local instance path.
        spec (InstanceSpec): Instance metadata.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast_def (tuple[str, str, str]): `(contrast_name, arm_a, arm_b)`.
        seed (int): Paired RNG seed.
        order (str): `AB` or `BA`.

    Returns:
        dict[str, Any]: Paired comparison row.
    """
    contrast, arm_a, arm_b = contrast_def
    cfg_a = RunSpec(binary, instance_path, spec, regime, arm_a, seed)
    cfg_b = RunSpec(binary, instance_path, spec, regime, arm_b, seed)
    if order == "AB":
        res_a = run_single(cfg_a)
        res_b = run_single(cfg_b)
    else:
        res_b = run_single(cfg_b)
        res_a = run_single(cfg_a)
    return _make_pair_row(regime, contrast, arm_a, arm_b, spec, seed, order, res_a, res_b)


def run_all_pairs(binary: Path, paths: dict[str, Path]) -> list[dict[str, Any]]:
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
            for spec in INSTANCES:
                block_idx += 1
                orders = randomized_order(len(SEEDS), random.Random(23200 + block_idx))
                for pos in range(0, len(orders), 2):
                    first_arm, pair_idx = orders[pos]
                    order = "AB" if first_arm == "A" else "BA"
                    seed = SEEDS[pair_idx]
                    rows.append(
                        _execute_pair(
                            binary,
                            paths[spec.source_name],
                            spec,
                            regime,
                            contrast_def,
                            seed,
                            order,
                        )
                    )
    return rows


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
                ci_low, ci_high = bootstrap_ci(gains)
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
                        "mean_b_collision_evals": statistics.mean(
                            float(r["collision_evals_b"]) for r in cell
                        ),
                        "verdict": classify_cell(ci_low, ci_high, p_val),
                    }
                )
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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
    """Run the #279 / #232 qualification campaign and emit all artifacts.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description="Run #279/#232 prefill collision campaign.")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/rko-paper-set-cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/prefill_collision"))
    parser.add_argument("--protocol-commit", type=str, required=True)
    args = parser.parse_args()
    paths = resolve_instances(args.cache_dir)
    raw_rows = run_all_pairs(args.binary, paths)
    summaries = summarize_rows(raw_rows)
    write_csv(args.out_dir / "raw_pairs.csv", raw_rows)
    write_csv(args.out_dir / "summary.csv", summaries)
    write_artifacts(args.out_dir, summaries, raw_rows, host_provenance(), args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
