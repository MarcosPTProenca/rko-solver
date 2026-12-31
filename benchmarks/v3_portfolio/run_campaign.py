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
from benchmarks.v3_portfolio.report import write_artifacts
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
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
    """Parse CLI arguments and run the #268 integrated v3 portfolio campaign.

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
    parser.add_argument("--protocol-commit", required=True)
    parser.add_argument(
        "--upstream-summary",
        type=Path,
        default=Path("benchmarks/references/upstream-v3-230/summary.json"),
    )
    args = parser.parse_args()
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
