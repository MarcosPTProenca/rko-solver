"""Paired interleaved runner and analysis for #279 / #240 adjacent Q-learning qualification.

Objective:
- Execute Part A (graph construction memory and time microbenchmark across all 9 adaptive
  algorithms) and Part B (preregistered paired optimization campaign comparing
  `ActionSpace::Adjacent` vs `ActionSpace::Unrestricted` under legacy and progress schedules
  on TSP, MDKP, and QAP).

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving, CPU busy fraction, and exact sign
  tests, and `benchmarks.measurement.load.read_proc_stat` for per-run host CPU busy fraction.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Run `rko-paper-set graph-stats` and write `graph_stats.csv`.
2. Fetch and SHA-256 verify the nine preregistered paper-set instances.
3. Execute 10 interleaved paired seeds per `(regime, contrast, instance)` block.
4. Compute bootstrap 95% CIs, sign-test p-values, and timing/evaluation ratios.
5. Emit `graph_stats.csv`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and
   `report.tex`.

Important criteria:
- Every run records `verified` explicitly; verification failures are recorded and never dropped.
- Timed runs never execute concurrently; host load is recorded per run.

Inputs/Outputs:
- Input: CLI options for binary path, cache directory, output directory, and protocol commit hash.
- Output: `graph_stats.csv`, `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and
  `report.tex`.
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
from benchmarks.adjacent_qlearning.report import write_artifacts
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
CONTRASTS: tuple[tuple[str, str], ...] = (
    ("adjacent_vs_unrestricted_legacy_sched", "off"),
    ("adjacent_vs_unrestricted_progress_sched", "on"),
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
        action_space (str): `unrestricted` or `adjacent`.
        progress_schedule (str): `off` or `on`.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    action_space: str
    progress_schedule: str
    seed: int


@dataclass(frozen=True, slots=True)
class PairContext:
    """Context metadata for building one paired measurement row.

    Attributes:
        regime (str): Budget regime (`fixed_eval` or `equal_wall`).
        contrast (str): Contrast identifier.
        spec (InstanceSpec): Instance specification.
        seed (int): Shared RNG seed.
        order (str): Execution order (`AB` or `BA`).
    """

    regime: str
    contrast: str
    spec: InstanceSpec
    seed: int
    order: str


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Fetch and SHA-256 verify every preregistered instance file.

    Args:
        cache_dir (Path): Local directory for cached instance downloads.

    Returns:
        dict[str, Path]: Map from `source_name` to verified local file path.

    Raises:
        KeyError: If a preregistered source is absent from the catalog.
    """
    catalog: dict[str, PaperSource] = {src.name: src for src in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in INSTANCES:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(catalog[spec.source_name], cache_dir)
    return resolved


def run_graph_stats(binary: Path) -> list[dict[str, Any]]:
    """Run `rko-paper-set graph-stats` and parse the JSON output.

    Args:
        binary (Path): Path to `rko-paper-set`.

    Returns:
        list[dict[str, Any]]: Per-algorithm graph construction records.

    Raises:
        RuntimeError: If the binary exits non-zero.
    """
    completed = subprocess.run(
        [str(binary), "graph-stats"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"graph-stats failed: {completed.stderr.strip()}")
    return list(json.loads(completed.stdout))


def build_command(run: RunSpec) -> list[str]:
    """Build the native CLI command line for one solver run.

    Args:
        run (RunSpec): Run configuration.

    Returns:
        list[str]: Argument vector suitable for `subprocess.run`.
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
        "adaptive",
        "--action-space",
        run.action_space,
        "--progress-schedule",
        run.progress_schedule,
        "--pool-size",
        str(POOL_SIZE),
        "--pool-replacement",
        "current",
        "--seed",
        str(run.seed),
        "--threads",
        "1",
    ]
    if run.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS)])
    else:
        cmd.extend(["--time-limit", f"{WALL_TIME_SECONDS:.6f}"])
    return cmd


def run_single(run: RunSpec) -> dict[str, Any]:
    """Execute one native solver invocation and record wall time and host load.

    Args:
        run (RunSpec): Run configuration.

    Returns:
        dict[str, Any]: Parsed solver JSON plus `wall_s`, `busy_fraction`, `load_1m`, and `ok`.
    """
    before = read_proc_stat()
    start = time.perf_counter()
    completed = subprocess.run(build_command(run), capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - start
    after = read_proc_stat()
    busy = busy_fraction(before, after)
    if math.isnan(busy):
        busy = 0.0
    load_1m = os.getloadavg()[0]
    if completed.returncode != 0:
        return {
            "ok": False,
            "best_cost": math.nan,
            "feasible": False,
            "verified": False,
            "evaluations": {"total": 0},
            "elapsed_s": wall_s,
            "wall_s": wall_s,
            "busy_fraction": busy,
            "load_1m": load_1m,
        }
    payload: dict[str, Any] = json.loads(completed.stdout)
    payload["ok"] = bool(payload.get("verified"))
    payload["wall_s"] = wall_s
    payload["busy_fraction"] = busy
    payload["load_1m"] = load_1m
    return payload


def relative_gain(cost_a: float, cost_b: float) -> float:
    """Compute paired relative improvement `(cost_a - cost_b) / max(|cost_a|, 1e-12)`.

    Args:
        cost_a (float): Baseline minimization cost.
        cost_b (float): Candidate minimization cost.

    Returns:
        float: Relative improvement; positive favors candidate B.
    """
    return (cost_a - cost_b) / max(abs(cost_a), 1e-12)


def bootstrap_mean_ci(
    values: list[float],
    seed: int = 240,
    resamples: int = 5_000,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap confidence interval for the mean.

    Args:
        values (list[float]): Paired sample values.
        seed (int): Deterministic RNG seed.
        resamples (int): Number of bootstrap resamples.

    Returns:
        tuple[float, float]: `(ci_low, ci_high)` at the 2.5th and 97.5th percentiles.
    """
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo_idx = int(0.025 * resamples)
    hi_idx = min(resamples - 1, int(0.975 * resamples))
    return means[lo_idx], means[hi_idx]


def classify_verdict(ci_low: float, ci_high: float, p_value: float) -> str:
    """Classify one `(regime, contrast, family)` summary row under preregistered margins.

    Args:
        ci_low (float): Lower 95% bootstrap CI bound of relative gain.
        ci_high (float): Upper 95% bootstrap CI bound of relative gain.
        p_value (float): Exact two-sided sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    if ci_low > PRACTICAL_MARGIN and p_value < 0.05:
        return "superior"
    return "inconclusive"


def _make_pair_row(
    ctx: PairContext,
    res_a: dict[str, Any],
    res_b: dict[str, Any],
) -> dict[str, Any]:
    """Combine baseline A and candidate B run results into one CSV row.

    Args:
        ctx (PairContext): Block and seed metadata.
        res_a (dict[str, Any]): Baseline (`unrestricted`) result.
        res_b (dict[str, Any]): Candidate (`adjacent`) result.

    Returns:
        dict[str, Any]: Flat dictionary ready for `raw_pairs.csv`.
    """
    cost_a = float(res_a["best_cost"])
    cost_b = float(res_b["best_cost"])
    evals_a = int(res_a["evaluations"]["total"])
    evals_b = int(res_b["evaluations"]["total"])
    time_a = float(res_a["elapsed_s"])
    time_b = float(res_b["elapsed_s"])
    busy_a = float(res_a["busy_fraction"])
    busy_b = float(res_b["busy_fraction"])
    return {
        "regime": ctx.regime,
        "contrast": ctx.contrast,
        "family": ctx.spec.family,
        "instance": ctx.spec.label,
        "seed": ctx.seed,
        "order": ctx.order,
        "cost_a": cost_a,
        "cost_b": cost_b,
        "rel_gain": relative_gain(cost_a, cost_b),
        "evals_a": evals_a,
        "evals_b": evals_b,
        "eval_ratio": evals_b / max(evals_a, 1),
        "elapsed_a": time_a,
        "elapsed_b": time_b,
        "time_ratio": time_b / max(time_a, 1e-9),
        "feasible_a": bool(res_a["feasible"]),
        "feasible_b": bool(res_b["feasible"]),
        "verified_a": bool(res_a["verified"]),
        "verified_b": bool(res_b["verified"]),
        "busy_a": busy_a,
        "busy_b": busy_b,
        "load_1m_a": float(res_a["load_1m"]),
        "load_1m_b": float(res_b["load_1m"]),
        "load_flagged": max(busy_a, busy_b) > LOAD_FLAG_THRESHOLD,
    }


def _run_block(
    binary: Path,
    paths: dict[str, Path],
    regime: str,
    contrast_spec: tuple[str, str],
    spec: InstanceSpec,
    block_idx: int,
) -> list[dict[str, Any]]:
    """Run all 10 interleaved paired seeds for one `(regime, contrast, instance)` block.

    Args:
        binary (Path): Path to `rko-paper-set`.
        paths (dict[str, Path]): Resolved instance paths.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast_spec (tuple[str, str]): `(contrast_name, progress_schedule)`.
        spec (InstanceSpec): Target instance.
        block_idx (int): Sequential block index seeding the AB/BA interleaving.

    Returns:
        list[dict[str, Any]]: Ten paired raw measurement rows.
    """
    contrast, progress_schedule = contrast_spec
    schedule = randomized_order(len(SEEDS), random.Random(24_000 + block_idx))
    by_seed: dict[int, dict[str, dict[str, Any]]] = {seed: {} for seed in SEEDS}
    orders: dict[int, str] = {}
    for arm, pair_idx in schedule:
        seed = SEEDS[pair_idx]
        if seed not in orders:
            orders[seed] = "AB" if arm == "A" else "BA"
        action_space = "unrestricted" if arm == "A" else "adjacent"
        run = RunSpec(
            binary=binary,
            instance_path=paths[spec.source_name],
            spec=spec,
            regime=regime,
            action_space=action_space,
            progress_schedule=progress_schedule,
            seed=seed,
        )
        by_seed[seed][arm] = run_single(run)
    return [
        _make_pair_row(
            PairContext(regime, contrast, spec, seed, orders[seed]),
            by_seed[seed]["A"],
            by_seed[seed]["B"],
        )
        for seed in SEEDS
    ]


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw pair rows by `(regime, contrast, family)`.

    Args:
        raw_rows (list[dict[str, Any]]): All paired raw rows.

    Returns:
        list[dict[str, Any]]: Ordered summary rows with bootstrap CIs and sign-test p-values.
    """
    summaries: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast, _ in CONTRASTS:
            for family in ("tsp", "mdkp", "qap"):
                group = [
                    r
                    for r in raw_rows
                    if r["regime"] == regime and r["contrast"] == contrast and r["family"] == family
                ]
                if not group:
                    continue
                gains = [float(r["rel_gain"]) for r in group]
                wins = sum(1 for g in gains if g > 1e-12)
                losses = sum(1 for g in gains if g < -1e-12)
                ties = len(gains) - wins - losses
                ci_low, ci_high = bootstrap_mean_ci(gains, seed=240)
                p_val = sign_test_p(wins, losses)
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
                        "mean_rel_gain": statistics.fmean(gains),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "sign_test_p": p_val,
                        "median_time_ratio": statistics.median(
                            float(r["time_ratio"]) for r in group
                        ),
                        "median_eval_ratio": statistics.median(
                            float(r["eval_ratio"]) for r in group
                        ),
                        "verified_pairs": sum(
                            1 for r in group if r["verified_a"] and r["verified_b"]
                        ),
                        "load_flagged_pairs": sum(1 for r in group if r["load_flagged"]),
                        "verdict": classify_verdict(ci_low, ci_high, p_val),
                    }
                )
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of uniform dictionaries to a CSV file.

    Args:
        path (Path): Destination CSV file path.
        rows (list[dict[str, Any]]): Non-empty row list.
    """
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def flatten_graph_stats(graph_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten nested graph-stats JSON records into CSV-ready rows.

    Args:
        graph_rows (list[dict[str, Any]]): Records returned by `run_graph_stats`.

    Returns:
        list[dict[str, Any]]: Flat dictionaries for `graph_stats.csv`.
    """
    flat: list[dict[str, Any]] = []
    for row in graph_rows:
        unr = row["unrestricted"]
        adj = row["adjacent"]
        flat.append(
            {
                "algorithm": row["algorithm"],
                "states": row["states"],
                "unr_actions": unr["actions"],
                "adj_actions": adj["actions"],
                "unr_max_actions": unr["max_actions"],
                "adj_max_actions": adj["max_actions"],
                "unr_isolated": unr["isolated"],
                "adj_isolated": adj["isolated"],
                "unr_components": unr["components"],
                "adj_components": adj["components"],
                "unr_bytes": unr["bytes"],
                "adj_bytes": adj["bytes"],
                "bytes_ratio": float(adj["bytes"]) / max(1, int(unr["bytes"])),
                "unr_median_us": unr["median_us"],
                "adj_median_us": adj["median_us"],
                "time_ratio": float(adj["median_us"]) / max(1e-9, float(unr["median_us"])),
            }
        )
    return flat


def run_campaign(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
) -> list[dict[str, Any]]:
    """Execute the full #279 / #240 qualification campaign and emit all artifacts.

    Args:
        binary (Path): Path to `rko-paper-set`.
        cache_dir (Path): Local cache for verified benchmark instances.
        out_dir (Path): Output directory for CSV, SVG, and LaTeX artifacts.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        list[dict[str, Any]]: Summary rows across all regimes, contrasts, and families.
    """
    graph_rows = run_graph_stats(binary)
    paths = resolve_instances(cache_dir)
    raw_rows: list[dict[str, Any]] = []
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast_spec in CONTRASTS:
            for spec in INSTANCES:
                raw_rows.extend(_run_block(binary, paths, regime, contrast_spec, spec, block_idx))
                block_idx += 1
    summaries = summarize_rows(raw_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "graph_stats.csv", flatten_graph_stats(graph_rows))
    write_csv(out_dir / "raw_pairs.csv", raw_rows)
    write_csv(out_dir / "summary.csv", summaries)
    write_artifacts(
        out_dir=out_dir,
        summaries=summaries,
        raw_rows=raw_rows,
        graph_rows=graph_rows,
        protocol_commit=protocol_commit,
        provenance=host_provenance(),
    )
    return summaries


def main() -> int:
    """Parse CLI arguments and run the #279 / #240 campaign.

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
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/adjacent_qlearning"))
    parser.add_argument("--protocol-commit", required=True)
    args = parser.parse_args()
    run_campaign(args.binary, args.cache_dir, args.out_dir, args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
