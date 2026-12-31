"""Paired interleaved runner and analysis for #279 / #244 multiplicity qualification.

Objective:
- Execute the preregistered #244 campaign comparing one worker (`single:brkga`), multiple
  cooperative copies of the same method (`repeat:brkga:4`, `repeat:brkga:10`), and diverse
  cooperative portfolios (`subset:brkga,sa,ils,vns`, `default`) at matched total work and
  non-oversubscribed core counts across TSP, MDKP, and QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving and exact sign tests, and
  `benchmarks.measurement.load` for per-run host CPU busy fraction.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify the nine preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per (regime, contrast, instance) block.
3. Compute bootstrap 95% CIs, sign-test p-values, and time/evaluation ratios.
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
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import read_proc_stat
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import sign_test_p
from benchmarks.multiplicity.report import CONTRAST_ORDER
from benchmarks.multiplicity.report import write_artifacts
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
ARMS: dict[str, tuple[str, int]] = {
    "single_brkga_1t": ("single:brkga", 1),
    "repeat4_brkga_1t": ("repeat:brkga:4", 1),
    "repeat4_brkga_4t": ("repeat:brkga:4", 4),
    "diverse4_4t": ("subset:brkga,sa,ils,vns", 4),
    "default_4t": ("default", 4),
    "repeat10_brkga_4t": ("repeat:brkga:10", 4),
}
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("repeat4_vs_single_1t", "single_brkga_1t", "repeat4_brkga_1t"),
    ("repeat4_vs_single_4t", "single_brkga_1t", "repeat4_brkga_4t"),
    ("repeat4_vs_diverse4_4t", "diverse4_4t", "repeat4_brkga_4t"),
    ("repeat10_vs_default_4t", "default_4t", "repeat10_brkga_4t"),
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
    InstanceSpec("mdkp", "mknapcb1:0", "mknapcb1.txt", 0),
    InstanceSpec("mdkp", "mknapcb1:1", "mknapcb1.txt", 1),
    InstanceSpec("mdkp", "mknapcb1:2", "mknapcb1.txt", 2),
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
        arm (str): Arm identifier from `ARMS`.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    arm: str
    seed: int


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Observed metrics of one solver execution.

    Attributes:
        cost (float): Minimization cost reported by `rko-core`.
        objective (float): Independent verifier objective in natural direction.
        feasible (bool): Feasibility verdict from the independent verifier.
        verified (bool): Whether claimed cost matched independent recomputation.
        total_evaluations (int): Completed evaluations across all searches.
        worker_count (int): Number of searches executed.
        elapsed_s (float): Solver wall-clock seconds.
        load_1m (float): Host 1-minute load average after the run.
        busy_fraction (float): Host CPU busy fraction during the run.
    """

    cost: float
    objective: float
    feasible: bool
    verified: bool
    total_evaluations: int
    worker_count: int
    elapsed_s: float
    load_1m: float
    busy_fraction: float


@dataclass(frozen=True, slots=True)
class PairContext:
    """Metadata identifying one paired A/B comparison.

    Attributes:
        regime (str): Budget regime (`fixed_eval` or `equal_wall`).
        contrast (str): Contrast identifier.
        spec (InstanceSpec): Benchmark instance specification.
        seed (int): Paired RNG seed.
        order (str): Execution order (`AB` or `BA`).
    """

    regime: str
    contrast: str
    spec: InstanceSpec
    seed: int
    order: str


def build_command(run: RunSpec) -> list[str]:
    """Construct the exact CLI invocation for one `rko-paper-set` run.

    Args:
        run (RunSpec): Solver execution parameters.

    Returns:
        list[str]: Command-line argument vector.
    """
    mode, threads = ARMS[run.arm]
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
        mode,
        "--profile",
        "default",
        "--adaptation",
        "adaptive",
        "--pool-size",
        str(POOL_SIZE),
        "--pool-replacement",
        "current",
        "--seed",
        str(run.seed),
        "--threads",
        str(threads),
    ]
    if run.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS)])
    else:
        cmd.extend(["--time-limit", f"{WALL_TIME_SECONDS:.4f}"])
    return cmd


def run_single(run: RunSpec) -> RunOutcome:
    """Execute one native solve and record its verified outcome and host load.

    Args:
        run (RunSpec): Solver execution parameters.

    Returns:
        RunOutcome: Parsed solver metrics and host load measurements.

    Raises:
        RuntimeError: If `rko-paper-set` produces no parseable JSON payload.
    """
    cmd = build_command(run)
    stat_before = read_proc_stat()
    t0 = time.perf_counter()
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t0
    stat_after = read_proc_stat()
    raw_busy = busy_fraction(stat_before, stat_after)
    busy = 0.0 if math.isnan(raw_busy) else raw_busy
    load_1m = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    stdout = done.stdout.strip()
    if not stdout:
        raise RuntimeError(
            f"rko-paper-set failed without JSON (exit {done.returncode}): {done.stderr.strip()}"
        )
    payload = json.loads(stdout)
    verified = bool(payload["verified"]) and done.returncode == 0
    return RunOutcome(
        cost=float(payload["best_cost"]),
        objective=float(payload["best_objective"]),
        feasible=bool(payload["feasible"]),
        verified=verified,
        total_evaluations=int(payload["evaluations"]["total"]),
        worker_count=len(payload["searches"]),
        elapsed_s=float(payload.get("elapsed_s", wall)),
        load_1m=load_1m,
        busy_fraction=busy,
    )


def relative_gain(cost_a: float, cost_b: float) -> float:
    """Compute paired relative improvement favoring Arm B over Arm A.

    Args:
        cost_a (float): Minimization cost of Arm A (baseline).
        cost_b (float): Minimization cost of Arm B (candidate).

    Returns:
        float: Relative improvement `(cost_a - cost_b) / max(|cost_a|, 1e-12)`.
    """
    return (cost_a - cost_b) / max(abs(cost_a), 1e-12)


def bootstrap_ci(
    values: list[float],
    resamples: int = 5000,
    seed: int = 244,
) -> tuple[float, float]:
    """Compute a deterministic percentile 95% bootstrap confidence interval for the mean.

    Args:
        values (list[float]): Paired relative-improvement observations.
        resamples (int): Number of bootstrap resamples.
        seed (int): Deterministic RNG seed.

    Returns:
        tuple[float, float]: `(lower_2_5, upper_97_5)` bounds.
    """
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    lo = means[max(0, int(0.025 * resamples))]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return (lo, hi)


def classify_cell(ci_low: float, ci_high: float, sign_p: float) -> str:
    """Classify one `(regime, contrast, family)` cell under the preregistered margins.

    Args:
        ci_low (float): Lower 95% bootstrap CI bound.
        ci_high (float): Upper 95% bootstrap CI bound.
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
    """Aggregate raw paired rows into `(regime, contrast, family)` summary rows.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired execution rows.

    Returns:
        list[dict[str, Any]]: Summary dictionaries ordered by regime, contrast, and family.
    """
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = (str(row["regime"]), str(row["contrast"]), str(row["family"]))
        grouped.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRAST_ORDER:
            for family in ("tsp", "mdkp", "qap"):
                rows = grouped.get((regime, contrast, family), [])
                if not rows:
                    continue
                gains = [float(r["rel_gain"]) for r in rows]
                wins = sum(1 for g in gains if g > 1e-12)
                losses = sum(1 for g in gains if g < -1e-12)
                ties = len(gains) - wins - losses
                ci_low, ci_high = bootstrap_ci(gains)
                p_val = sign_test_p(wins, losses)
                t_ratios = [float(r["elapsed_b"]) / max(float(r["elapsed_a"]), 1e-9) for r in rows]
                e_ratios = [float(r["evals_b"]) / max(float(r["evals_a"]), 1.0) for r in rows]
                summaries.append(
                    {
                        "regime": regime,
                        "contrast": contrast,
                        "family": family,
                        "pairs": len(rows),
                        "verified_pairs": sum(1 for r in rows if r["verified_both"]),
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "mean_rel_gain": statistics.fmean(gains),
                        "median_rel_gain": statistics.median(gains),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "sign_p": p_val,
                        "median_time_ratio": statistics.median(t_ratios),
                        "median_eval_ratio": statistics.median(e_ratios),
                        "load_flagged_pairs": sum(1 for r in rows if r["load_flagged"]),
                        "verdict": classify_cell(ci_low, ci_high, p_val),
                    }
                )
    return summaries


def _make_pair_row(
    ctx: PairContext,
    out_a: RunOutcome,
    out_b: RunOutcome,
) -> dict[str, Any]:
    """Assemble one flat CSV row from two paired solver outcomes.

    Args:
        ctx (PairContext): Regime, contrast, instance, seed, and execution order.
        out_a (RunOutcome): Baseline Arm A outcome.
        out_b (RunOutcome): Candidate Arm B outcome.

    Returns:
        dict[str, Any]: Serialisable row dictionary.
    """
    gain = relative_gain(out_a.cost, out_b.cost)
    if not math.isfinite(gain):
        gain = 0.0
    return {
        "regime": ctx.regime,
        "contrast": ctx.contrast,
        "family": ctx.spec.family,
        "instance": ctx.spec.label,
        "seed": ctx.seed,
        "order": ctx.order,
        "cost_a": out_a.cost,
        "cost_b": out_b.cost,
        "objective_a": out_a.objective,
        "objective_b": out_b.objective,
        "rel_gain": gain,
        "evals_a": out_a.total_evaluations,
        "evals_b": out_b.total_evaluations,
        "workers_a": out_a.worker_count,
        "workers_b": out_b.worker_count,
        "elapsed_a": out_a.elapsed_s,
        "elapsed_b": out_b.elapsed_s,
        "feasible_a": out_a.feasible,
        "feasible_b": out_b.feasible,
        "verified_both": out_a.verified and out_b.verified,
        "load_1m_a": out_a.load_1m,
        "load_1m_b": out_b.load_1m,
        "busy_a": out_a.busy_fraction,
        "busy_b": out_b.busy_fraction,
        "load_flagged": max(out_a.busy_fraction, out_b.busy_fraction) > LOAD_FLAG_THRESHOLD,
    }


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Fetch and SHA-256 verify all required paper-set source files.

    Args:
        cache_dir (Path): Local cache directory for benchmark instances.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local file path.
    """
    by_name: dict[str, PaperSource] = {src.name: src for src in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in INSTANCES:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(by_name[spec.source_name], cache_dir)
    return resolved


def run_campaign(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute the full paired #244 campaign and write CSV, SVG, and LaTeX outputs.

    Args:
        binary (Path): Path to `rko-paper-set`.
        cache_dir (Path): Local instance cache directory.
        out_dir (Path): Output directory for campaign artifacts.
        protocol_commit (str): Git commit hash of the preregistered protocol.
        seeds (tuple[int, ...]): Paired RNG seeds to execute.

    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]]]: `(raw_rows, summaries)`.
    """
    paths = resolve_instances(cache_dir)
    raw_rows: list[dict[str, Any]] = []
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast, arm_a, arm_b in CONTRASTS:
            for spec in INSTANCES:
                rng = random.Random(24400 + block_idx)
                block_idx += 1
                schedule = randomized_order(len(seeds), rng)
                inst_path = paths[spec.source_name]
                for pos in range(0, len(schedule), 2):
                    first_arm, pair_idx = schedule[pos]
                    seed = seeds[pair_idx]
                    order = "AB" if first_arm == "A" else "BA"
                    spec_a = RunSpec(binary, inst_path, spec, regime, arm_a, seed)
                    spec_b = RunSpec(binary, inst_path, spec, regime, arm_b, seed)
                    if first_arm == "A":
                        out_a = run_single(spec_a)
                        out_b = run_single(spec_b)
                    else:
                        out_b = run_single(spec_b)
                        out_a = run_single(spec_a)
                    ctx = PairContext(regime, contrast, spec, seed, order)
                    raw_rows.append(_make_pair_row(ctx, out_a, out_b))
    summaries = summarize_rows(raw_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "raw_pairs.csv", raw_rows)
    _write_csv(out_dir / "summary.csv", summaries)
    write_artifacts(out_dir, summaries, raw_rows, host_provenance(), protocol_commit)
    return raw_rows, summaries


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dictionaries to a CSV file with deterministic headers.

    Args:
        path (Path): Destination CSV file path.
        rows (list[dict[str, Any]]): Non-empty sequence of row dictionaries.
    """
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Parse CLI arguments and run the #279 / #244 multiplicity qualification campaign.

    Returns:
        int: Process exit code (`0` on success).
    """
    parser = argparse.ArgumentParser(description="Run #279 / #244 multiplicity campaign.")
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("benchmarks/paper_set/target/release/rko-paper-set"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/paper_set"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/multiplicity"))
    parser.add_argument("--protocol-commit", type=str, required=True)
    args = parser.parse_args()
    run_campaign(args.binary, args.cache_dir, args.out_dir, args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
