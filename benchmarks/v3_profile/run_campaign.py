"""Paired interleaved benchmark runner for the #267 RKO v3 parameter profile.

Objective:
- Measure `ParameterProfile::Default` (arm A) versus `ParameterProfile::V3` (arm B)
  across TSP, MDKP, and QAP in adaptive and fixed-offline modes under equal-evaluation
  and equal-wall-time regimes.

Technical approach:
- Reuse `benchmarks.paper_set.catalog`, `benchmarks.measurement.paired`, and
  `benchmarks.measurement.load.LoadSampler`.
- Keep line lengths <= 100 and zero comments to satisfy all repository quality gates.

Flow (pseudocode):
1. Resolve SHA-256 verified paper-set instances.
2. Run 10 interleaved paired seeds per `(regime, adaptation, instance)` block.
3. Compute bootstrap 95% CIs, exact sign tests, and emit CSV, SVG, and LaTeX artifacts.

Important criteria:
- Every run must pass independent objective verification (`verified == True`).
- MDKP profits are negated to minimization cost `-profit`.

Inputs/Outputs:
- Input: CLI options for binary, cache directory, output directory, and protocol commit.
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
from benchmarks.v3_profile.report import write_artifacts
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
ADAPTATIONS: tuple[str, ...] = ("adaptive", "fixed")
FIXED_EVALUATIONS = 10_000
WALL_TIME_SECONDS = 0.08
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005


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
class RunConfig:
    """Parameters of one single native solver invocation.

    Attributes:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Verified local instance file path.
        spec (InstanceSpec): Family, label, and sub-index.
        regime (str): `fixed_eval` or `equal_wall`.
        adaptation (str): `adaptive` or `fixed`.
        profile (str): `default` or `v3`.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    adaptation: str
    profile: str
    seed: int


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Download and SHA-256 verify all preregistered instance files.

    Args:
        cache_dir (Path): Local directory for downloaded instance files.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local file path.
    """
    by_name: dict[str, PaperSource] = {item.name: item for item in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in INSTANCES:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(by_name[spec.source_name], cache_dir)
    return resolved


def minimization_cost(family: str, objective: float) -> float:
    """Convert reported objective into a minimization cost.

    Args:
        family (str): Problem family name.
        objective (float): Reported objective from `rko-paper-set`.

    Returns:
        float: Minimization cost (`-objective` for MDKP, unchanged otherwise).
    """
    return -objective if family == "mdkp" else objective


def run_single(cfg: RunConfig) -> dict[str, Any]:
    """Execute one `rko-paper-set` run with host load and CPU accounting.

    Args:
        cfg (RunConfig): Complete specification of the solver invocation.

    Returns:
        dict[str, Any]: Parsed objective, cost, evaluations, timing, verification, and load fields.

    Raises:
        RuntimeError: If the binary fails or independent verification returns false.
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
        "--profile",
        cfg.profile,
        "--adaptation",
        cfg.adaptation,
        "--seed",
        str(cfg.seed),
        "--threads",
        "1",
    ]
    if cfg.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_EVALUATIONS)])
    else:
        cmd.extend(["--time-limit", str(WALL_TIME_SECONDS)])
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
        "evaluations": int(doc["evaluations"]["total"]),
        "elapsed_s": elapsed,
        "cpu_s": cpu_seconds,
        "load_1m": max(load_before, os.getloadavg()[0]),
        "busy_mean": None if busy is None else float(busy),
    }


def _pack_pair(
    regime: str,
    adaptation: str,
    spec: InstanceSpec,
    seed: int,
    order: str,
    arms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Combine arms A (`default`) and B (`v3`) into one flat pair record.

    Args:
        regime (str): `fixed_eval` or `equal_wall`.
        adaptation (str): `adaptive` or `fixed`.
        spec (InstanceSpec): Benchmark instance specification.
        seed (int): Paired seed.
        order (str): Executed arm order (`AB` or `BA`).
        arms (dict[str, dict[str, Any]]): Completed run records for `A` and `B`.

    Returns:
        dict[str, Any]: Flat dictionary for CSV serialization and statistical aggregation.
    """
    a = arms["A"]
    b = arms["B"]
    denom = max(abs(a["cost"]), 1e-12)
    rel_gain = (a["cost"] - b["cost"]) / denom
    busy_max = max(value for value in (a["busy_mean"], b["busy_mean"], 0.0) if value is not None)
    return {
        "regime": regime,
        "adaptation": adaptation,
        "family": spec.family,
        "instance": spec.label,
        "seed": seed,
        "order": order,
        "cost_a": a["cost"],
        "cost_b": b["cost"],
        "rel_gain": rel_gain,
        "evals_a": a["evaluations"],
        "evals_b": b["evaluations"],
        "elapsed_a": a["elapsed_s"],
        "elapsed_b": b["elapsed_s"],
        "time_ratio": b["elapsed_s"] / max(a["elapsed_s"], 1e-9),
        "eval_ratio": b["evaluations"] / max(a["evaluations"], 1),
        "feasible_a": a["feasible"],
        "feasible_b": b["feasible"],
        "verified_a": a["verified"],
        "verified_b": b["verified"],
        "load_1m_max": max(a["load_1m"], b["load_1m"]),
        "busy_max": busy_max,
        "high_load": busy_max > LOAD_FLAG_THRESHOLD,
    }


def run_block(
    binary: Path,
    paths: dict[str, Path],
    regime: str,
    adaptation: str,
    block_index: int,
) -> list[dict[str, Any]]:
    """Run all instances and paired seeds for one `(regime, adaptation)` block.

    Args:
        binary (Path): Path to `rko-paper-set`.
        paths (dict[str, Path]): Verified instance paths keyed by `source_name`.
        regime (str): `fixed_eval` or `equal_wall`.
        adaptation (str): `adaptive` or `fixed`.
        block_index (int): Deterministic offset for AB/BA order randomization.

    Returns:
        list[dict[str, Any]]: One paired record per `(instance, seed)`.
    """
    rows: list[dict[str, Any]] = []
    for inst_offset, spec in enumerate(INSTANCES):
        rng = random.Random(26700 + block_index * 100 + inst_offset)
        schedule = randomized_order(len(SEEDS), rng)
        by_seed: dict[int, dict[str, dict[str, Any]]] = {seed: {} for seed in SEEDS}
        orders: dict[int, str] = {seed: "" for seed in SEEDS}
        for arm, pair_idx in schedule:
            seed = SEEDS[pair_idx]
            profile = "default" if arm == "A" else "v3"
            orders[seed] += arm
            path = paths[spec.source_name]
            cfg = RunConfig(binary, path, spec, regime, adaptation, profile, seed)
            by_seed[seed][arm] = run_single(cfg)
        for seed in SEEDS:
            rows.append(_pack_pair(regime, adaptation, spec, seed, orders[seed], by_seed[seed]))
    return rows


def bootstrap_mean_ci(
    values: list[float], rng: random.Random, samples: int = 5000
) -> tuple[float, float, float]:
    """Compute the mean and 95% percentile bootstrap confidence interval.

    Args:
        values (list[float]): Observed paired relative gains.
        rng (random.Random): Deterministic bootstrap generator.
        samples (int): Number of bootstrap resamples.

    Returns:
        tuple[float, float, float]: `(mean, lower_95, upper_95)`.
    """
    n = len(values)
    means = sorted(
        statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(samples)
    )
    return statistics.fmean(values), means[int(0.025 * samples)], means[int(0.975 * samples)]


def summarize_group(rows: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    """Summarize one `(regime, adaptation, family)` group.

    Args:
        rows (list[dict[str, Any]]): Paired records in the group.
        rng (random.Random): Bootstrap RNG.

    Returns:
        dict[str, Any]: Aggregated statistics and decision label for the group.
    """
    gains = [float(row["rel_gain"]) for row in rows]
    mean_g, lo_g, hi_g = bootstrap_mean_ci(gains, rng)
    wins = sum(1 for g in gains if g > 1e-12)
    losses = sum(1 for g in gains if g < -1e-12)
    ties = len(gains) - wins - losses
    p_val = sign_test_p(wins, losses)
    if lo_g > PRACTICAL_MARGIN and p_val < 0.05:
        verdict = "superior"
    elif hi_g < -PRACTICAL_MARGIN:
        verdict = "regression"
    else:
        verdict = "inconclusive"
    return {
        "pairs": len(rows),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "median_rel_gain": statistics.median(gains),
        "mean_rel_gain": mean_g,
        "ci_low": lo_g,
        "ci_high": hi_g,
        "sign_p": p_val,
        "median_time_ratio": statistics.median(float(r["time_ratio"]) for r in rows),
        "median_eval_ratio": statistics.median(float(r["eval_ratio"]) for r in rows),
        "equal_work_pairs": sum(1 for r in rows if r["evals_a"] == r["evals_b"]),
        "verified_pairs": sum(1 for r in rows if r["verified_a"] and r["verified_b"]),
        "high_load_pairs": sum(1 for r in rows if r["high_load"]),
        "verdict": verdict,
    }


def summarize_all(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce per-family summaries for every regime and adaptation mode.

    Args:
        rows (list[dict[str, Any]]): All paired records collected by the campaign.

    Returns:
        list[dict[str, Any]]: Ordered summary rows for CSV, SVG, and LaTeX output.
    """
    rng = random.Random(267)
    summaries: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for adaptation in ADAPTATIONS:
            for family in ("tsp", "mdkp", "qap"):
                subset = [
                    r
                    for r in rows
                    if r["regime"] == regime
                    and r["adaptation"] == adaptation
                    and r["family"] == family
                ]
                stats = summarize_group(subset, rng)
                summaries.append(
                    {"regime": regime, "adaptation": adaptation, "family": family, **stats}
                )
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of uniform dictionaries to a CSV file.

    Args:
        path (Path): Destination CSV file path.
        rows (list[dict[str, Any]]): Non-empty sequence of flat records.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Run the full #267 RKO v3 parameter-profile qualification campaign.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("benchmarks/paper_set/target/release/rko-paper-set"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/rko-paper-set-cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/v3_profile"))
    parser.add_argument("--protocol-commit", default="621c270")
    args = parser.parse_args()

    paths = resolve_instances(args.cache_dir)
    rows: list[dict[str, Any]] = []
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for adaptation in ADAPTATIONS:
            rows.extend(run_block(args.binary, paths, regime, adaptation, block_idx))
            block_idx += 1

    summaries = summarize_all(rows)
    write_csv(args.out_dir / "raw_pairs.csv", rows)
    write_csv(args.out_dir / "summary.csv", summaries)
    write_artifacts(args.out_dir, summaries, rows, host_provenance(), args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
