"""Paired interleaved runner and analysis for #279 / #241 binary epoch-reward qualification.

Objective:
- Execute the preregistered #241 campaign comparing `Config::binary_epoch_reward = true`
  against legacy magnitude rewards (`legacy` and `progress` schedules) and against the
  fixed offline default portfolio on TSP, MDKP, and QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving, `/proc/stat` busy fraction,
  and exact sign tests, and `benchmarks.measurement.arms.host_provenance` for provenance.
- Export final Q-table summaries (`--qtable-summary on`) on adaptive arms to compute
  greedy-action diversity and pairwise seed-to-seed learned-state stability.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify the nine preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per (regime, contrast, instance) block.
3. Compute bootstrap 95% CIs, sign-test p-values, timing/evaluation ratios, action
   diversity, and seed-to-seed policy stability.
4. Emit `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every run records independent objective verification (`verified`) and feasibility (`feasible`);
  failed or unverified runs are recorded explicitly and never silently dropped.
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
from benchmarks.binary_epoch_reward.report import write_artifacts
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


@dataclass(frozen=True, slots=True)
class InstanceSpec:
    """One preregistered benchmark instance.

    Attributes:
        family (str): Problem family (`tsp`, `mdkp`, or `qap`).
        source_name (str): Key in `benchmarks.paper_set.catalog`.
        index (int): Sub-instance index (`0` for single-instance files).
        label (str): Human-readable instance label.
    """

    family: str
    source_name: str
    index: int
    label: str


@dataclass(frozen=True, slots=True)
class ArmConfig:
    """Solver configuration for one arm of a paired contrast.

    Attributes:
        name (str): Arm identifier.
        adaptation (str): `adaptive` or `fixed`.
        binary_epoch_reward (bool): Whether `Config::binary_epoch_reward` is enabled.
        progress_schedule (bool): Whether `Config::progress_schedule` is enabled.
    """

    name: str
    adaptation: str
    binary_epoch_reward: bool
    progress_schedule: bool


@dataclass(frozen=True, slots=True)
class ContrastSpec:
    """One preregistered A-vs-B contrast.

    Attributes:
        name (str): Contrast identifier.
        arm_a (ArmConfig): Baseline arm.
        arm_b (ArmConfig): Candidate arm (`binary_epoch_reward = true`).
    """

    name: str
    arm_a: ArmConfig
    arm_b: ArmConfig


INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec("tsp", "eil51", 0, "eil51"),
    InstanceSpec("tsp", "berlin52", 0, "berlin52"),
    InstanceSpec("tsp", "st70", 0, "st70"),
    InstanceSpec("mdkp", "mknap1.txt", 0, "mknap1:0"),
    InstanceSpec("mdkp", "mknap1.txt", 1, "mknap1:1"),
    InstanceSpec("mdkp", "mknap1.txt", 2, "mknap1:2"),
    InstanceSpec("qap", "nug12", 0, "nug12"),
    InstanceSpec("qap", "had12", 0, "had12"),
    InstanceSpec("qap", "chr12a", 0, "chr12a"),
)

CONTRASTS: tuple[ContrastSpec, ...] = (
    ContrastSpec(
        name="binary_vs_magnitude_legacy",
        arm_a=ArmConfig("magnitude_legacy", "adaptive", False, False),
        arm_b=ArmConfig("binary_legacy", "adaptive", True, False),
    ),
    ContrastSpec(
        name="binary_vs_magnitude_progress",
        arm_a=ArmConfig("magnitude_progress", "adaptive", False, True),
        arm_b=ArmConfig("binary_progress", "adaptive", True, True),
    ),
    ContrastSpec(
        name="binary_vs_fixed_default",
        arm_a=ArmConfig("fixed_default", "fixed", False, False),
        arm_b=ArmConfig("binary_legacy", "adaptive", True, False),
    ),
)


def relative_gain(cost_a: float, cost_b: float) -> float:
    """Compute paired relative cost gain favoring candidate arm B.

    Args:
        cost_a (float): Baseline arm A cost (lower is better).
        cost_b (float): Candidate arm B cost (lower is better).

    Returns:
        float: `(cost_a - cost_b) / max(|cost_a|, 1e-12)`.
    """
    return (cost_a - cost_b) / max(abs(cost_a), 1e-12)


def bootstrap_mean_ci(
    values: list[float],
    resamples: int = 2000,
    seed: int = 241,
) -> tuple[float, float]:
    """Compute a deterministic percentile 95% bootstrap CI for the sample mean.

    Args:
        values (list[float]): Paired relative gains.
        resamples (int): Number of bootstrap resamples.
        seed (int): Deterministic RNG seed.

    Returns:
        tuple[float, float]: `(ci_low, ci_high)` bounds.
    """
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo_idx = max(0, int(math.floor(0.025 * resamples)))
    hi_idx = min(resamples - 1, int(math.ceil(0.975 * resamples)) - 1)
    return (means[lo_idx], means[hi_idx])


def classify_verdict(ci_low: float, ci_high: float, sign_p: float) -> str:
    """Classify one `(regime, contrast, family)` cell under the preregistered rules.

    Args:
        ci_low (float): Lower bound of 95% bootstrap CI.
        ci_high (float): Upper bound of 95% bootstrap CI.
        sign_p (float): Two-sided exact sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_low > PRACTICAL_MARGIN and sign_p < 0.05:
        return "superior"
    if ci_high < -PRACTICAL_MARGIN and sign_p < 0.05:
        return "regression"
    return "inconclusive"


def policy_agreement(targets_x: list[list[int]], targets_y: list[list[int]]) -> float:
    """Compute mean state-wise greedy-action agreement between two Q-table policy snapshots.

    Args:
        targets_x (list[list[int]]): Greedy target vectors per adaptive algorithm (run X).
        targets_y (list[list[int]]): Greedy target vectors per adaptive algorithm (run Y).

    Returns:
        float: Mean fraction of states with identical greedy destination across algorithms.
    """
    if not targets_x or len(targets_x) != len(targets_y):
        return 0.0
    scores: list[float] = []
    for vec_x, vec_y in zip(targets_x, targets_y, strict=True):
        if not vec_x or len(vec_x) != len(vec_y):
            continue
        matches = sum(1 for a, b in zip(vec_x, vec_y, strict=True) if a == b)
        scores.append(matches / len(vec_x))
    return statistics.fmean(scores) if scores else 0.0


def seed_stability(policies_by_seed: list[list[list[int]]]) -> float | None:
    """Compute mean pairwise greedy-policy agreement across seeds for one instance.

    Args:
        policies_by_seed (list[list[list[int]]]): Non-empty greedy target lists per seed.

    Returns:
        float | None: Mean pairwise agreement in `[0, 1]`, or `None` if fewer than 2 policies.
    """
    valid = [p for p in policies_by_seed if p]
    if len(valid) < 2:
        return None
    pair_scores: list[float] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            pair_scores.append(policy_agreement(valid[i], valid[j]))
    return statistics.fmean(pair_scores) if pair_scores else None


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Verify or fetch all nine preregistered paper-set instances.

    Args:
        cache_dir (Path): Local cache directory.

    Returns:
        dict[str, Path]: Mapping from catalog source name to verified file path.
    """
    sources: dict[str, PaperSource] = {s.name: s for s in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in INSTANCES:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(sources[spec.source_name], cache_dir)
    return resolved


def build_command(
    binary: Path,
    instance_path: Path,
    spec: InstanceSpec,
    arm: ArmConfig,
    regime: str,
    seed: int,
) -> list[str]:
    """Construct the `rko-paper-set solve` CLI command for one run.

    Args:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Path to verified instance file.
        spec (InstanceSpec): Instance specification.
        arm (ArmConfig): Arm configuration.
        regime (str): `fixed_eval` or `equal_wall`.
        seed (int): Random seed.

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
        "default",
        "--profile",
        "default",
        "--adaptation",
        arm.adaptation,
        "--pool-size",
        str(POOL_SIZE),
        "--pool-replacement",
        "current",
        "--prefill-mode",
        "none",
        "--progress-schedule",
        "on" if arm.progress_schedule else "off",
        "--binary-epoch-reward",
        "on" if arm.binary_epoch_reward else "off",
        "--qtable-summary",
        "on" if arm.adaptation == "adaptive" else "off",
        "--seed",
        str(seed),
        "--threads",
        "1",
    ]
    if regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS), "--time-limit", "3600"])
    else:
        cmd.extend(["--time-limit", str(WALL_TIME_SECONDS)])
    return cmd


def run_single(cmd: list[str]) -> dict[str, Any]:
    """Execute one `rko-paper-set` command and capture host CPU load.

    Args:
        cmd (list[str]): Command-line argument vector.

    Returns:
        dict[str, Any]: Parsed JSON output enriched with `host_busy` and `returncode`.
    """
    stat_before = read_proc_stat()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stat_after = read_proc_stat()
    busy = busy_fraction(stat_before, stat_after)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "returncode": proc.returncode,
            "verified": False,
            "feasible": False,
            "best_cost": math.nan,
            "elapsed_s": math.nan,
            "evaluations": {"total": 0},
            "qtable_summary": None,
            "host_busy": busy,
        }
    payload = json.loads(proc.stdout.strip())
    payload["returncode"] = proc.returncode
    payload["host_busy"] = busy
    return payload


def _extract_qtable(payload: dict[str, Any]) -> tuple[Any, Any, Any, list[list[int]]]:
    """Extract scalar diversity metrics and greedy target vectors from a run payload.

    Args:
        payload (dict[str, Any]): Parsed `rko-paper-set` JSON output.

    Returns:
        tuple[Any, Any, Any, list[list[int]]]: `(entropy, unique_frac, self_frac, targets)`.
    """
    summary = payload.get("qtable_summary")
    if not isinstance(summary, dict):
        return ("", "", "", [])
    return (
        float(summary["greedy_entropy_norm"]),
        float(summary["greedy_unique_frac"]),
        float(summary["greedy_self_frac"]),
        summary.get("greedy_targets", []),
    )


def _make_pair_row(
    meta: tuple[str, ContrastSpec, InstanceSpec, int, str],
    res_a: dict[str, Any],
    res_b: dict[str, Any],
) -> tuple[dict[str, Any], list[list[int]], list[list[int]]]:
    """Assemble one paired raw row and return the arm greedy-target vectors.

    Args:
        meta (tuple[str, ContrastSpec, InstanceSpec, int, str]): Block metadata tuple.
        res_a (dict[str, Any]): Baseline arm A result.
        res_b (dict[str, Any]): Candidate arm B result.

    Returns:
        tuple[dict[str, Any], list[list[int]], list[list[int]]]: Raw row and A/B target lists.
    """
    regime, contrast, spec, seed, order_label = meta
    cost_a = float(res_a["best_cost"])
    cost_b = float(res_b["best_cost"])
    elapsed_a = float(res_a["elapsed_s"])
    elapsed_b = float(res_b["elapsed_s"])
    evals_a = int(res_a["evaluations"]["total"])
    evals_b = int(res_b["evaluations"]["total"])
    busy_a = float(res_a["host_busy"])
    busy_b = float(res_b["host_busy"])
    busy_max = max(busy_a, busy_b)
    ent_a, uniq_a, self_a, targets_a = _extract_qtable(res_a)
    ent_b, uniq_b, self_b, targets_b = _extract_qtable(res_b)
    row = {
        "regime": regime,
        "contrast": contrast.name,
        "family": spec.family,
        "instance": spec.label,
        "seed": seed,
        "order": order_label,
        "cost_a": cost_a,
        "cost_b": cost_b,
        "rel_gain": relative_gain(cost_a, cost_b),
        "elapsed_a": elapsed_a,
        "elapsed_b": elapsed_b,
        "time_ratio": elapsed_b / max(elapsed_a, 1e-12),
        "evals_a": evals_a,
        "evals_b": evals_b,
        "eval_ratio": evals_b / max(evals_a, 1),
        "verified_a": bool(res_a["verified"]),
        "verified_b": bool(res_b["verified"]),
        "feasible_a": bool(res_a["feasible"]),
        "feasible_b": bool(res_b["feasible"]),
        "host_busy_a": busy_a,
        "host_busy_b": busy_b,
        "host_busy_max": busy_max,
        "load_flagged": busy_max > LOAD_FLAG_THRESHOLD,
        "q_entropy_a": ent_a,
        "q_entropy_b": ent_b,
        "q_unique_a": uniq_a,
        "q_unique_b": uniq_b,
        "q_self_a": self_a,
        "q_self_b": self_b,
    }
    return (row, targets_a, targets_b)


def _run_block(
    binary: Path,
    paths: dict[str, Path],
    regime: str,
    contrast: ContrastSpec,
    spec: InstanceSpec,
    block_idx: int,
) -> tuple[list[dict[str, Any]], float | None, float | None]:
    """Execute 10 interleaved paired seeds for one `(regime, contrast, instance)` block.

    Args:
        binary (Path): Path to `rko-paper-set`.
        paths (dict[str, Path]): Verified instance file paths.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast (ContrastSpec): Contrast definition.
        spec (InstanceSpec): Instance specification.
        block_idx (int): Deterministic block index for AB/BA order RNG.

    Returns:
        tuple[list[dict[str, Any]], float | None, float | None]:
            Raw rows and `(stability_a, stability_b)` for this block.
    """
    inst_path = paths[spec.source_name]
    schedule = randomized_order(len(SEEDS), random.Random(241 + block_idx))
    by_seed: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in SEEDS}
    first_arm: dict[int, str] = {}
    for arm_tag, pair_idx in schedule:
        seed = SEEDS[pair_idx]
        if seed not in first_arm:
            first_arm[seed] = "AB" if arm_tag == "A" else "BA"
        arm_cfg = contrast.arm_a if arm_tag == "A" else contrast.arm_b
        cmd = build_command(binary, inst_path, spec, arm_cfg, regime, seed)
        by_seed[seed][arm_tag] = run_single(cmd)
    rows: list[dict[str, Any]] = []
    policies_a: list[list[list[int]]] = []
    policies_b: list[list[list[int]]] = []
    for seed in SEEDS:
        meta = (regime, contrast, spec, seed, first_arm[seed])
        row, targets_a, targets_b = _make_pair_row(meta, by_seed[seed]["A"], by_seed[seed]["B"])
        rows.append(row)
        policies_a.append(targets_a)
        policies_b.append(targets_b)
    return (rows, seed_stability(policies_a), seed_stability(policies_b))


def _opt_median(values: list[Any]) -> float | str:
    """Compute the median of non-empty numeric values, or return empty string.

    Args:
        values (list[Any]): Values that may contain empty strings.

    Returns:
        float | str: Median float or empty string.
    """
    nums = [float(v) for v in values if v != "" and v is not None]
    return statistics.median(nums) if nums else ""


def _opt_mean(values: list[float | None]) -> float | str:
    """Compute the mean of non-None float values, or return empty string.

    Args:
        values (list[float | None]): Optional float values.

    Returns:
        float | str: Mean float or empty string.
    """
    nums = [v for v in values if v is not None]
    return statistics.fmean(nums) if nums else ""


def summarize_rows(
    raw_rows: list[dict[str, Any]],
    block_stabilities: dict[tuple[str, str, str], list[tuple[float | None, float | None]]],
) -> list[dict[str, Any]]:
    """Aggregate raw pair rows and policy stabilities by `(regime, contrast, family)`.

    Args:
        raw_rows (list[dict[str, Any]]): All paired raw rows.
        block_stabilities (dict[tuple[str, str, str], list[tuple[float | None, float | None]]]):
            Per-family list of `(stability_a, stability_b)` values across instances.

    Returns:
        list[dict[str, Any]]: Ordered summary rows with bootstrap CIs, sign-test p-values,
            and Q-table diversity/stability diagnostics.
    """
    summaries: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRASTS:
            for family in ("tsp", "mdkp", "qap"):
                group = [
                    r
                    for r in raw_rows
                    if r["regime"] == regime
                    and r["contrast"] == contrast.name
                    and r["family"] == family
                ]
                if not group:
                    continue
                gains = [float(r["rel_gain"]) for r in group]
                wins = sum(1 for g in gains if g > 1e-12)
                losses = sum(1 for g in gains if g < -1e-12)
                ties = len(gains) - wins - losses
                ci_low, ci_high = bootstrap_mean_ci(gains, seed=241)
                p_val = sign_test_p(wins, losses)
                stabs = block_stabilities.get((regime, contrast.name, family), [])
                summaries.append(
                    {
                        "regime": regime,
                        "contrast": contrast.name,
                        "family": family,
                        "pairs": len(group),
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "median_rel_gain": statistics.median(gains),
                        "mean_rel_gain": statistics.fmean(gains),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "sign_p": p_val,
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
                        "median_q_entropy_a": _opt_median([r["q_entropy_a"] for r in group]),
                        "median_q_entropy_b": _opt_median([r["q_entropy_b"] for r in group]),
                        "median_q_unique_a": _opt_median([r["q_unique_a"] for r in group]),
                        "median_q_unique_b": _opt_median([r["q_unique_b"] for r in group]),
                        "median_q_self_a": _opt_median([r["q_self_a"] for r in group]),
                        "median_q_self_b": _opt_median([r["q_self_b"] for r in group]),
                        "q_stability_a": _opt_mean([s[0] for s in stabs]),
                        "q_stability_b": _opt_mean([s[1] for s in stabs]),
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_campaign(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
) -> list[dict[str, Any]]:
    """Execute the full #279 / #241 qualification campaign and emit all artifacts.

    Args:
        binary (Path): Path to `rko-paper-set`.
        cache_dir (Path): Local cache for verified benchmark instances.
        out_dir (Path): Output directory for CSV, SVG, and LaTeX artifacts.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        list[dict[str, Any]]: Summary rows across all regimes, contrasts, and families.
    """
    paths = resolve_instances(cache_dir)
    raw_rows: list[dict[str, Any]] = []
    block_stabilities: dict[tuple[str, str, str], list[tuple[float | None, float | None]]] = {}
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRASTS:
            for spec in INSTANCES:
                rows, stab_a, stab_b = _run_block(binary, paths, regime, contrast, spec, block_idx)
                raw_rows.extend(rows)
                key = (regime, contrast.name, spec.family)
                block_stabilities.setdefault(key, []).append((stab_a, stab_b))
                block_idx += 1
    summaries = summarize_rows(raw_rows, block_stabilities)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "raw_pairs.csv", raw_rows)
    write_csv(out_dir / "summary.csv", summaries)
    write_artifacts(
        out_dir=out_dir,
        summaries=summaries,
        raw_rows=raw_rows,
        host=host_provenance(),
        protocol_commit=protocol_commit,
    )
    return summaries


def main() -> int:
    """Parse CLI arguments and run the #279 / #241 campaign.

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
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/binary_epoch_reward"))
    parser.add_argument("--protocol-commit", required=True)
    args = parser.parse_args()
    os.environ.setdefault("LC_ALL", "C")
    run_campaign(args.binary, args.cache_dir, args.out_dir, args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
