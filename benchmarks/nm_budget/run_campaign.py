"""Paired interleaved runner and analysis for #279 / #233 bounded Nelder-Mead budget.

Objective:
- Execute the preregistered #233 campaign comparing `legacy` (nelder_mead_budget=None),
  `dim` (Some(dimension)), and `cap20` (Some(20)) on TSP, MDKP, and QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving and exact sign tests, and
  `benchmarks.measurement.load.LoadSampler` for per-run host CPU busy fraction.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify the nine preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per (regime, contrast, instance) block.
3. Compute bootstrap 95% CIs, sign-test p-values, and timing/evaluation ratios.
4. Emit `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every run must pass independent objective verification (`verified == True`).
- Fixed-work arms execute identically 10,000 total evaluations across all contrasts.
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
from benchmarks.nm_budget.report import write_artifacts
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("dim_vs_legacy", "legacy", "dim"),
    ("cap20_vs_legacy", "legacy", "cap20"),
    ("dim_vs_cap20", "cap20", "dim"),
)
ARM_FLAGS: dict[str, str] = {
    "legacy": "legacy",
    "dim": "dim",
    "cap20": "20",
}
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
        arm (str): `legacy`, `dim`, or `cap20`.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    arm: str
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
        "--nelder-mead-budget",
        ARM_FLAGS[cfg.arm],
        "--seed",
        str(cfg.seed),
        "--threads",
        "1",
    ]
    if cfg.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS)])
    else:
        cmd.extend(["--time-limit", str(WALL_TIME_SECONDS)])
    return cmd


def run_single(cfg: RunSpec) -> dict[str, Any]:
    """Execute one `rko-paper-set` run with host load and CPU accounting.

    Args:
        cfg (RunSpec): Single run specification.

    Returns:
        dict[str, Any]: Parsed objective, evaluations, timing, and load.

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
    busy = sampler.summary().get("busy_mean")
    return {
        "cost": minimization_cost(cfg.spec.family, float(doc["best_objective"])),
        "objective": float(doc["best_objective"]),
        "feasible": bool(doc["feasible"]),
        "verified": bool(doc["verified"]),
        "evals": int(doc["evaluations"]["total"]),
        "elapsed": float(doc["elapsed_s"]),
        "wall": elapsed,
        "cpu": cpu_seconds,
        "load_1m": load_before,
        "busy": float(busy) if busy is not None else 0.0,
    }


def _pair_record(
    regime: str,
    contrast: tuple[str, str, str],
    spec: InstanceSpec,
    seed: int,
    order: str,
    arms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble one flat pair record from completed arms A and B.

    Args:
        regime (str): Budget regime (`fixed_eval` or `equal_wall`).
        contrast (tuple[str, str, str]): `(contrast_name, arm_a, arm_b)`.
        spec (InstanceSpec): Instance specification.
        seed (int): Seed index.
        order (str): Executed arm order (`AB` or `BA`).
        arms (dict[str, dict[str, Any]]): Run outcomes keyed by `"A"` and `"B"`.

    Returns:
        dict[str, Any]: Flat pair dictionary for CSV serialization.
    """
    name, arm_a, arm_b = contrast
    res_a = arms["A"]
    res_b = arms["B"]
    denom = max(abs(res_a["cost"]), 1e-12)
    rel_gain = (res_a["cost"] - res_b["cost"]) / denom
    busy_max = max(res_a["busy"], res_b["busy"])
    return {
        "regime": regime,
        "contrast": name,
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
        "elapsed_a": res_a["elapsed"],
        "elapsed_b": res_b["elapsed"],
        "feasible_a": res_a["feasible"],
        "feasible_b": res_b["feasible"],
        "verified_a": res_a["verified"],
        "verified_b": res_b["verified"],
        "busy_a": res_a["busy"],
        "busy_b": res_b["busy"],
        "load_flagged": busy_max > LOAD_FLAG_THRESHOLD,
    }


def _bootstrap_ci(
    values: list[float],
    rng: random.Random,
    resamples: int = 5000,
) -> tuple[float, float, float]:
    """Compute mean and 95% percentile bootstrap confidence interval.

    Args:
        values (list[float]): Paired relative gains.
        rng (random.Random): Deterministic bootstrap generator.
        resamples (int): Number of bootstrap resamples.

    Returns:
        tuple[float, float, float]: `(mean, ci_low, ci_high)`.
    """
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    lo = means[int(0.025 * resamples)]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return (statistics.fmean(values), lo, hi)


def _classify_row(ci_low: float, ci_high: float, sign_p: float) -> str:
    """Classify one `(regime, contrast, family)` summary row.

    Args:
        ci_low (float): Lower bound of the 95% bootstrap CI.
        ci_high (float): Upper bound of the 95% bootstrap CI.
        sign_p (float): Exact two-sided sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    if ci_low > PRACTICAL_MARGIN and sign_p < 0.05:
        return "superior"
    return "inconclusive"


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw pair rows by `(regime, contrast, family)`.

    Args:
        raw_rows (list[dict[str, Any]]): Raw pair records.

    Returns:
        list[dict[str, Any]]: Ordered summary records with CIs, p-values, and verdicts.
    """
    rng = random.Random(233)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = (str(row["regime"]), str(row["contrast"]), str(row["family"]))
        grouped.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for (regime, contrast, family), group in grouped.items():
        gains = [float(r["rel_gain"]) for r in group]
        wins = sum(1 for g in gains if g > 0.0)
        losses = sum(1 for g in gains if g < 0.0)
        ties = len(gains) - wins - losses
        pval = sign_test_p(wins, losses)
        mean_val, ci_lo, ci_hi = _bootstrap_ci(gains, rng)
        time_ratios = [float(r["elapsed_b"]) / max(float(r["elapsed_a"]), 1e-9) for r in group]
        eval_ratios = [float(r["evals_b"]) / max(float(r["evals_a"]), 1.0) for r in group]
        summaries.append(
            {
                "regime": regime,
                "contrast": contrast,
                "family": family,
                "pairs": len(group),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "median_rel_gain": statistics.median(gains),
                "mean_rel_gain": mean_val,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "sign_p": pval,
                "median_time_ratio": statistics.median(time_ratios),
                "median_eval_ratio": statistics.median(eval_ratios),
                "verdict": _classify_row(ci_lo, ci_hi, pval),
            }
        )
    return summaries


def run_all_pairs(binary: Path, paths: dict[str, Path]) -> list[dict[str, Any]]:
    """Run all preregistered interleaved paired blocks across both regimes.

    Args:
        binary (Path): Path to compiled `rko-paper-set` binary.
        paths (dict[str, Path]): Verified instance paths by source name.

    Returns:
        list[dict[str, Any]]: Complete list of 540 flat pair records.
    """
    raw_rows: list[dict[str, Any]] = []
    block_index = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRASTS:
            _, arm_a, arm_b = contrast
            for spec in INSTANCES:
                rng = random.Random(23300 + block_index)
                block_index += 1
                schedule = randomized_order(len(SEEDS), rng)
                for idx in range(0, len(schedule), 2):
                    first_arm, pair_idx = schedule[idx]
                    second_arm, _ = schedule[idx + 1]
                    seed = SEEDS[pair_idx]
                    order = f"{first_arm}{second_arm}"
                    arms: dict[str, dict[str, Any]] = {}
                    for tag in (first_arm, second_arm):
                        arm_name = arm_a if tag == "A" else arm_b
                        cfg = RunSpec(
                            binary=binary,
                            instance_path=paths[spec.source_name],
                            spec=spec,
                            regime=regime,
                            arm=arm_name,
                            seed=seed,
                        )
                        arms[tag] = run_single(cfg)
                    raw_rows.append(_pair_record(regime, contrast, spec, seed, order, arms))
    return raw_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of flat dictionaries to CSV.

    Args:
        path (Path): Target CSV path.
        rows (list[dict[str, Any]]): Non-empty sequence of row dictionaries.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the #279 / #233 campaign runner.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Run #279/#233 NM budget qualification campaign")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/tmp/rko-paper-set-cache"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--protocol-commit", type=str, required=True)
    return parser.parse_args()


def main() -> int:
    """Run the #279 / #233 campaign and write CSV, SVG, and LaTeX artifacts.

    Returns:
        int: Process exit code (`0` on success).
    """
    args = parse_args()
    paths = resolve_instances(args.cache_dir)
    raw_rows = run_all_pairs(args.binary, paths)
    summaries = summarize_rows(raw_rows)
    _write_csv(args.out_dir / "raw_pairs.csv", raw_rows)
    _write_csv(args.out_dir / "summary.csv", summaries)
    write_artifacts(args.out_dir, summaries, raw_rows, host_provenance(), args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
