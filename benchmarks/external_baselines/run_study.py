"""End-to-end paired study runner for #191 external baselines and cooperative ablations.

Objective:
- Run disjoint calibration selection of the best single algorithm, paired interleaved
  confirmation contrasts (cooperative vs independent, best_single, multistart, and 4 LOAO
  ablations) under fixed-evaluation (`9_990`) and equal-wall (`0.10s`) regimes, plus
  reproducible external specialized/exact baselines (TSP 2-opt, QAP RoTS, MDKP HiGHS).

Technical approach:
- Drive the native Rust `rko-paper-set` executable for all RKO arms with `history_limit = 32`
  to capture anytime trajectories, startup overhead, CPU-seconds, and `/proc/stat` host load.
- Reuse `benchmarks.paper_set.catalog`, `benchmarks.measurement.paired`, and `LoadSampler`.
- Write a SHA-256 digest `manifest.json` over all raw CSV artifacts.

Flow (pseudocode):
1. Resolve SHA-256 verified `#178` calibration and confirmation instances.
2. Run calibration across 9 standalone algorithms (5 seeds) and freeze `best_single`.
3. Run confirmation across 7 paired contrasts (10 interleaved seeds, 2 regimes).
4. Run external baselines on confirmation instances with independent verification.
5. Aggregate anytime curves, summary CIs/sign tests, digest manifest, SVG plots, and LaTeX.

Important criteria:
- Calibration and confirmation cohorts are strictly disjoint.
- Every solver run must pass independent objective verification (`verified == True`).

Inputs/Outputs:
- Input: CLI options for binary, cache directory, output directory, and protocol commit.
- Output: `calibration.csv`, `raw_pairs.csv`, `summary.csv`, `external_baselines.csv`,
  `anytime.csv`, `manifest.json`, `paired_differences.svg`, `anytime_curves.svg`, `report.tex`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import resource
import statistics
import subprocess
import time
from benchmarks.external_baselines.report import load_upstream_reference
from benchmarks.external_baselines.report import write_artifacts
from benchmarks.external_baselines.solvers import solve_mdkp_highs
from benchmarks.external_baselines.solvers import solve_qap_rots
from benchmarks.external_baselines.solvers import solve_tsp_2opt
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import LoadSampler
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import sign_test_p
from benchmarks.paper_set.catalog import REFERENCE_VALUES
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CAL_SEEDS: tuple[int, ...] = tuple(range(5))
CONF_SEEDS: tuple[int, ...] = tuple(range(10))
STANDALONE_ALGOS: tuple[str, ...] = (
    "sa",
    "ils",
    "vns",
    "lns",
    "brkga",
    "brkga_cs",
    "pso",
    "ga",
    "grasp",
)
REGIMES: tuple[str, ...] = ("fixed_eval", "equal_wall")
FIXED_EVALUATIONS = 9_990
WALL_TIME_SECONDS = 0.10
HISTORY_LIMIT = 32
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005
TARGET_GAP_TOL = 0.05
ANYTIME_BINS: tuple[int, ...] = (500, 1000, 2000, 4000, 6000, 8000, 9990)


@dataclass(frozen=True, slots=True)
class InstanceSpec:
    """One preregistered benchmark instance.

    Attributes:
        family (str): Problem family (`tsp`, `mdkp`, or `qap`).
        label (str): Instance identifier matching `REFERENCE_VALUES`.
        source_name (str): Source key in `all_sources()`.
        index (int): Sub-instance index for multi-instance files.
    """

    family: str
    label: str
    source_name: str
    index: int = 0


CALIBRATION_INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec("tsp", "eil51", "eil51"),
    InstanceSpec("tsp", "berlin52", "berlin52"),
    InstanceSpec("mdkp", "mknap1:0", "mknap1.txt", 0),
    InstanceSpec("mdkp", "mknap1:1", "mknap1.txt", 1),
    InstanceSpec("qap", "nug12", "nug12"),
    InstanceSpec("qap", "had12", "had12"),
)

CONFIRMATION_INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec("tsp", "st70", "st70"),
    InstanceSpec("tsp", "kroA100", "kroA100"),
    InstanceSpec("tsp", "kroB100", "kroB100"),
    InstanceSpec("mdkp", "mknap1:2", "mknap1.txt", 2),
    InstanceSpec("mdkp", "mknap1:3", "mknap1.txt", 3),
    InstanceSpec("mdkp", "mknap1:4", "mknap1.txt", 4),
    InstanceSpec("qap", "chr12a", "chr12a"),
    InstanceSpec("qap", "nug14", "nug14"),
    InstanceSpec("qap", "tai12a", "tai12a"),
)


@dataclass(frozen=True, slots=True)
class PairJob:
    """Parameters of one paired confirmation execution.

    Attributes:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Verified local instance file path.
        spec (InstanceSpec): Confirmation instance metadata.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast (str): Contrast identifier.
        mode_b (str): `--mode` argument for Arm B.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    contrast: str
    mode_b: str


def reference_cost(spec: InstanceSpec) -> float:
    """Return the minimization reference cost for an instance.

    Args:
        spec (InstanceSpec): Benchmark instance specification.

    Returns:
        float: Reference minimization cost (`-profit` for MDKP).
    """
    val = float(REFERENCE_VALUES[spec.family][spec.label]["value"])
    return -val if spec.family == "mdkp" else val


def minimization_cost(family: str, objective: float) -> float:
    """Convert raw objective to minimization cost.

    Args:
        family (str): Problem family.
        objective (float): Reported objective value.

    Returns:
        float: Minimization cost.
    """
    return -objective if family == "mdkp" else objective


def relative_gap(cost: float, ref_cost: float) -> float:
    """Compute non-negative relative gap to a reference minimization cost.

    Args:
        cost (float): Achieved minimization cost.
        ref_cost (float): Reference minimization cost.

    Returns:
        float: Relative gap `(cost - ref_cost) / max(|ref_cost|, 1e-12)`.
    """
    return max(0.0, (cost - ref_cost) / max(abs(ref_cost), 1e-12))


def relative_gain(cost_a: float, cost_b: float) -> float:
    """Compute paired relative improvement of Arm B over Arm A.

    Args:
        cost_a (float): Cooperative baseline cost.
        cost_b (float): Candidate arm cost.

    Returns:
        float: Positive when Arm B improves over Arm A.
    """
    return (cost_a - cost_b) / max(abs(cost_a), 1e-12)


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Download and SHA-256 verify all calibration and confirmation instance files.

    Args:
        cache_dir (Path): Local cache directory.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local path.
    """
    by_name: dict[str, PaperSource] = {item.name: item for item in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in CALIBRATION_INSTANCES + CONFIRMATION_INSTANCES:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(by_name[spec.source_name], cache_dir)
    return resolved


def invoke_rko(
    binary: Path,
    instance_path: Path,
    spec: InstanceSpec,
    mode: str,
    regime: str,
    seed: int,
) -> dict[str, Any]:
    """Invoke `rko-paper-set` once and capture solution, anytime trace, and load.

    Args:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Verified instance file path.
        spec (InstanceSpec): Instance specification.
        mode (str): CLI `--mode` value.
        regime (str): `fixed_eval` or `equal_wall`.
        seed (int): Deterministic seed.

    Returns:
        dict[str, Any]: Verified run record with anytime trace and resource metrics.

    Raises:
        RuntimeError: If the solver exits non-zero or fails independent verification.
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
        mode,
        "--seed",
        str(seed),
        "--threads",
        "1",
        "--history-limit",
        str(HISTORY_LIMIT),
    ]
    if regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_EVALUATIONS)])
    else:
        cmd.extend(["--time-limit", str(WALL_TIME_SECONDS)])
    load_before = os.getloadavg()[0]
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with LoadSampler(0.05) as sampler:
        start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall_s = time.perf_counter() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = usage.ru_utime + usage.ru_stime - usage_before.ru_utime - usage_before.ru_stime
    if proc.returncode != 0:
        raise RuntimeError(f"rko-paper-set failed ({proc.returncode}): {proc.stderr.strip()}")
    doc = json.loads(proc.stdout)
    if not doc.get("verified", False):
        raise RuntimeError(f"verification failed for {spec.label} mode={mode} seed={seed}")
    busy = sampler.summary().get("busy_mean")
    solver_elapsed = float(doc["elapsed_s"])
    return {
        "cost": minimization_cost(spec.family, float(doc["best_objective"])),
        "objective": float(doc["best_objective"]),
        "feasible": bool(doc["feasible"]),
        "verified": bool(doc["verified"]),
        "evaluations": int(doc["evaluations"]["total"]),
        "wall_s": wall_s,
        "elapsed_s": solver_elapsed,
        "startup_ms": max(0.0, (wall_s - solver_elapsed) * 1000.0),
        "cpu_s": max(0.0, cpu_s),
        "load_1m": max(load_before, os.getloadavg()[0]),
        "busy_mean": None if busy is None else float(busy),
        "anytime": list(doc.get("anytime", [])),
    }


def run_calibration(
    binary: Path, paths: dict[str, Path]
) -> tuple[dict[tuple[str, str], str], list[dict[str, Any]]]:
    """Select the best single algorithm per `(regime, family)` strictly on calibration instances.

    Args:
        binary (Path): Path to `rko-paper-set`.
        paths (dict[str, Path]): Verified instance paths.

    Returns:
        tuple[dict[tuple[str, str], str], list[dict[str, Any]]]:
            `(selected_map, calibration_summary_rows)`.
    """
    selected: dict[tuple[str, str], str] = {}
    rows: list[dict[str, Any]] = []
    for regime in REGIMES:
        for family in ("tsp", "mdkp", "qap"):
            fam_specs = [s for s in CALIBRATION_INSTANCES if s.family == family]
            scores: list[tuple[float, str]] = []
            for algo in STANDALONE_ALGOS:
                gaps: list[float] = []
                for spec in fam_specs:
                    ref_c = reference_cost(spec)
                    for seed in CAL_SEEDS:
                        res = invoke_rko(
                            binary, paths[spec.source_name], spec, f"single:{algo}", regime, seed
                        )
                        gaps.append(relative_gap(res["cost"], ref_c))
                scores.append((statistics.fmean(gaps), algo))
            scores.sort(key=lambda item: (item[0], item[1]))
            best_gap, best_algo = scores[0]
            selected[(regime, family)] = best_algo
            rows.append(
                {
                    "regime": regime,
                    "family": family,
                    "selected_algo": best_algo,
                    "mean_gap": best_gap,
                    "runner_up_algo": scores[1][1],
                    "runner_up_gap": scores[1][0],
                }
            )
    return (selected, rows)


def _gap_at_eval(anytime: list[list[float]], ref_cost: float, budget: int) -> float:
    """Evaluate best achieved relative gap at or before `budget` evaluations.

    Args:
        anytime (list[list[float]]): `[evals, elapsed_s, cost]` points.
        ref_cost (float): Reference minimization cost.
        budget (int): Evaluation threshold.

    Returns:
        float: Relative gap at `budget`.
    """
    best = float("inf")
    for pt in anytime:
        if int(pt[0]) <= budget and float(pt[2]) < best:
            best = float(pt[2])
    if best == float("inf") and anytime:
        best = float(anytime[0][2])
    return relative_gap(best, ref_cost)


def _time_to_target(anytime: list[list[float]], ref_cost: float) -> float | None:
    """Return elapsed seconds to reach within `TARGET_GAP_TOL` of reference, or `None`.

    Args:
        anytime (list[list[float]]): `[evals, elapsed_s, cost]` points.
        ref_cost (float): Reference minimization cost.

    Returns:
        float | None: Seconds to target, or `None` if censored.
    """
    for pt in anytime:
        if relative_gap(float(pt[2]), ref_cost) <= TARGET_GAP_TOL:
            return float(pt[1])
    return None


def bootstrap_mean_ci(values: list[float], seed: int) -> tuple[float, float]:
    """Compute a 95% percentile bootstrap confidence interval for the mean.

    Args:
        values (list[float]): Paired relative gain values.
        seed (int): Deterministic RNG seed.

    Returns:
        tuple[float, float]: `(ci_low, ci_high)`.
    """
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(5_000))
    return (means[int(0.025 * len(means))], means[int(0.975 * len(means))])


def classify_group(ci_low: float, ci_high: float, sign_p: float) -> str:
    """Classify one confirmation contrast under preregistered margins.

    Args:
        ci_low (float): Lower 95% CI bound.
        ci_high (float): Upper 95% CI bound.
        sign_p (float): Two-sided sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    if ci_low > PRACTICAL_MARGIN and sign_p < 0.05:
        return "superior"
    return "inconclusive"


def _run_pair(job: PairJob, seed: int, order: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one interleaved AB/BA confirmation pair.

    Args:
        job (PairJob): Pair job parameters.
        seed (int): Paired seed.
        order (str): `AB` or `BA`.

    Returns:
        tuple[dict[str, Any], dict[str, Any]]: `(res_a, res_b)`.
    """
    if order == "AB":
        res_a = invoke_rko(job.binary, job.instance_path, job.spec, "default", job.regime, seed)
        res_b = invoke_rko(job.binary, job.instance_path, job.spec, job.mode_b, job.regime, seed)
    else:
        res_b = invoke_rko(job.binary, job.instance_path, job.spec, job.mode_b, job.regime, seed)
        res_a = invoke_rko(job.binary, job.instance_path, job.spec, "default", job.regime, seed)
    return (res_a, res_b)


def _pack_pair_row(
    job: PairJob, seed: int, order: str, res_a: dict[str, Any], res_b: dict[str, Any]
) -> dict[str, Any]:
    """Build one flat confirmation CSV row from arms A and B.

    Args:
        job (PairJob): Pair job parameters.
        seed (int): Paired seed.
        order (str): `AB` or `BA`.
        res_a (dict[str, Any]): Cooperative arm A result.
        res_b (dict[str, Any]): Candidate arm B result.

    Returns:
        dict[str, Any]: Flat CSV-serializable row.
    """
    ref_c = reference_cost(job.spec)
    busy_vals = [v for v in (res_a["busy_mean"], res_b["busy_mean"]) if v is not None]
    busy = max(busy_vals) if busy_vals else None
    ttt_a = _time_to_target(res_a["anytime"], ref_c)
    ttt_b = _time_to_target(res_b["anytime"], ref_c)
    return {
        "regime": job.regime,
        "contrast": job.contrast,
        "mode_b": job.mode_b,
        "family": job.spec.family,
        "instance": job.spec.label,
        "seed": seed,
        "order": order,
        "cost_a": res_a["cost"],
        "cost_b": res_b["cost"],
        "gap_a": relative_gap(res_a["cost"], ref_c),
        "gap_b": relative_gap(res_b["cost"], ref_c),
        "rel_gain": relative_gain(res_a["cost"], res_b["cost"]),
        "evals_a": res_a["evaluations"],
        "evals_b": res_b["evaluations"],
        "elapsed_a": res_a["elapsed_s"],
        "elapsed_b": res_b["elapsed_s"],
        "startup_ms_a": res_a["startup_ms"],
        "startup_ms_b": res_b["startup_ms"],
        "cpu_s_a": res_a["cpu_s"],
        "cpu_s_b": res_b["cpu_s"],
        "ttt_a": "" if ttt_a is None else f"{ttt_a:.6f}",
        "ttt_b": "" if ttt_b is None else f"{ttt_b:.6f}",
        "feasible_a": res_a["feasible"],
        "feasible_b": res_b["feasible"],
        "verified_a": res_a["verified"],
        "verified_b": res_b["verified"],
        "busy_mean": busy,
        "high_load": bool(busy is not None and busy > LOAD_FLAG_THRESHOLD),
    }


def _contrast_list(
    selected: dict[tuple[str, str], str], regime: str, family: str
) -> list[tuple[str, str]]:
    """Build the 7 preregistered confirmation contrasts for one `(regime, family)`.

    Args:
        selected (dict[tuple[str, str], str]): Calibration-selected single algorithms.
        regime (str): `fixed_eval` or `equal_wall`.
        family (str): `tsp`, `mdkp`, or `qap`.

    Returns:
        list[tuple[str, str]]: Ordered `(contrast_name, mode_b)` pairs.
    """
    best_algo = selected[(regime, family)]
    return [
        ("independent_vs_coop", "independent"),
        ("best_single_vs_coop", f"single:{best_algo}"),
        ("multistart_vs_coop", "multistart"),
        ("loao_no_ils_vs_coop", "drop:ils"),
        ("loao_no_brkga_vs_coop", "drop:brkga"),
        ("loao_no_sa_vs_coop", "drop:sa"),
        ("loao_no_ipr_vs_coop", "drop:ipr"),
    ]


def summarize_confirmation(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate confirmation pairs per `(regime, contrast, family)`.

    Args:
        raw_rows (list[dict[str, Any]]): Raw confirmation pair records.

    Returns:
        list[dict[str, Any]]: Ordered summary rows.
    """
    keys: list[tuple[str, str, str]] = []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = (str(row["regime"]), str(row["contrast"]), str(row["family"]))
        if key not in grouped:
            keys.append(key)
            grouped[key] = []
        grouped[key].append(row)
    summaries: list[dict[str, Any]] = []
    for idx, key in enumerate(keys):
        rows = grouped[key]
        gains = [float(r["rel_gain"]) for r in rows]
        wins = sum(1 for g in gains if g > 1e-12)
        losses = sum(1 for g in gains if g < -1e-12)
        ties = len(gains) - wins - losses
        ci_low, ci_high = bootstrap_mean_ci(gains, 191 + idx)
        p_val = sign_test_p(wins, losses)
        summaries.append(
            {
                "regime": key[0],
                "contrast": key[1],
                "family": key[2],
                "pairs": len(rows),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "median_rel_gain": statistics.median(gains),
                "mean_rel_gain": statistics.fmean(gains),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "sign_p": p_val,
                "verified_pairs": sum(1 for r in rows if r["verified_a"] and r["verified_b"]),
                "high_load_pairs": sum(1 for r in rows if r["high_load"]),
                "verdict": classify_group(ci_low, ci_high, p_val),
            }
        )
    return summaries


def run_external_baselines(
    paths: dict[str, Path], raw_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Run reproducible external baselines on all confirmation instances.

    Args:
        paths (dict[str, Path]): Verified instance paths.
        raw_rows (list[dict[str, Any]]): Confirmation raw rows (for cooperative equal-wall gap).

    Returns:
        list[dict[str, Any]]: Per-instance external baseline summary rows.
    """
    rows: list[dict[str, Any]] = []
    for spec in CONFIRMATION_INSTANCES:
        ref_c = reference_cost(spec)
        coop_gaps = [
            float(r["gap_a"])
            for r in raw_rows
            if r["regime"] == "equal_wall"
            and r["contrast"] == "independent_vs_coop"
            and r["instance"] == spec.label
        ]
        coop_med = statistics.median(coop_gaps) if coop_gaps else 0.0
        if spec.family == "mdkp":
            res = solve_mdkp_highs(paths[spec.source_name], spec.index, WALL_TIME_SECONDS)
            runs = [res]
        elif spec.family == "tsp":
            runs = [
                solve_tsp_2opt(paths[spec.source_name], seed, WALL_TIME_SECONDS)
                for seed in CONF_SEEDS
            ]
        else:
            runs = [
                solve_qap_rots(paths[spec.source_name], seed, WALL_TIME_SECONDS)
                for seed in CONF_SEEDS
            ]
        if not all(r["verified"] for r in runs):
            raise RuntimeError(f"external baseline verification failed on {spec.label}")
        gaps = [relative_gap(float(r["cost"]), ref_c) for r in runs]
        rows.append(
            {
                "family": spec.family,
                "instance": spec.label,
                "solver": runs[0]["solver"],
                "provenance": runs[0]["provenance"],
                "runs": len(runs),
                "median_objective": statistics.median(float(r["objective"]) for r in runs),
                "median_gap": statistics.median(gaps),
                "coop_wall_gap": coop_med,
                "dual_bound": runs[0]["dual_bound"],
                "median_elapsed_s": statistics.median(float(r["elapsed_s"]) for r in runs),
                "status": runs[0]["status"],
                "verified_runs": sum(1 for r in runs if r["verified"]),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of uniform dictionaries to CSV.

    Args:
        path (Path): Destination CSV file path.
        rows (list[dict[str, Any]]): Non-empty row list.
    """
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(out_dir: Path, protocol_commit: str, files: list[str]) -> None:
    """Write a SHA-256 digest manifest covering all generated raw data files.

    Args:
        out_dir (Path): Study output directory.
        protocol_commit (str): Committed protocol hash.
        files (list[str]): File names inside `out_dir`.
    """
    digests = {name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest() for name in files}
    payload = {
        "issue": 191,
        "protocol_commit": protocol_commit,
        "host": host_provenance(),
        "files": digests,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _aggregate_anytime(
    samples: dict[tuple[str, str, int], list[float]],
) -> list[dict[str, Any]]:
    """Convert collected fixed-eval anytime gap lists into summary rows.

    Args:
        samples (dict[tuple[str, str, int], list[float]]): `(family, arm, eval_bin) -> gaps`.

    Returns:
        list[dict[str, Any]]: Ordered anytime summary rows.
    """
    rows: list[dict[str, Any]] = []
    for (family, arm, ev_bin), gaps in sorted(samples.items()):
        rows.append(
            {
                "family": family,
                "arm": arm,
                "eval_bin": ev_bin,
                "median_gap": statistics.median(gaps),
                "mean_gap": statistics.fmean(gaps),
                "samples": len(gaps),
            }
        )
    return rows


def run_study(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
    upstream_summary: Path,
) -> list[dict[str, Any]]:
    """Execute the full #191 calibration, confirmation, and external baseline study.

    Args:
        binary (Path): Path to `rko-paper-set`.
        cache_dir (Path): Local digest-verified instance cache.
        out_dir (Path): Destination directory for artifacts.
        protocol_commit (str): Git hash of `protocol.md`.
        upstream_summary (Path): Path to pinned `#230` `summary.json`.

    Returns:
        list[dict[str, Any]]: Confirmation summary rows.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_instances(cache_dir)
    selected, cal_rows = run_calibration(binary, paths)
    raw_rows: list[dict[str, Any]] = []
    anytime_samples: dict[tuple[str, str, int], list[float]] = {}
    block_idx = 0
    for regime in REGIMES:
        for spec in CONFIRMATION_INSTANCES:
            ref_c = reference_cost(spec)
            for contrast, mode_b in _contrast_list(selected, regime, spec.family):
                block_idx += 1
                seq = randomized_order(len(CONF_SEEDS), random.Random(19100 + block_idx))
                orders = [f"{seq[2 * i][0]}{seq[2 * i + 1][0]}" for i in range(len(CONF_SEEDS))]
                job = PairJob(binary, paths[spec.source_name], spec, regime, contrast, mode_b)
                for seed, order in zip(CONF_SEEDS, orders, strict=True):
                    res_a, res_b = _run_pair(job, seed, order)
                    raw_rows.append(_pack_pair_row(job, seed, order, res_a, res_b))
                    if regime == "fixed_eval":
                        if contrast == "independent_vs_coop":
                            for ev_bin in ANYTIME_BINS:
                                anytime_samples.setdefault(
                                    (spec.family, "cooperative", ev_bin), []
                                ).append(_gap_at_eval(res_a["anytime"], ref_c, ev_bin))
                                anytime_samples.setdefault(
                                    (spec.family, "independent", ev_bin), []
                                ).append(_gap_at_eval(res_b["anytime"], ref_c, ev_bin))
                        elif contrast == "best_single_vs_coop":
                            for ev_bin in ANYTIME_BINS:
                                anytime_samples.setdefault(
                                    (spec.family, "best_single", ev_bin), []
                                ).append(_gap_at_eval(res_b["anytime"], ref_c, ev_bin))
                        elif contrast == "multistart_vs_coop":
                            for ev_bin in ANYTIME_BINS:
                                anytime_samples.setdefault(
                                    (spec.family, "multistart", ev_bin), []
                                ).append(_gap_at_eval(res_b["anytime"], ref_c, ev_bin))
    summaries = summarize_confirmation(raw_rows)
    external_rows = run_external_baselines(paths, raw_rows)
    anytime_rows = _aggregate_anytime(anytime_samples)
    write_csv(out_dir / "calibration.csv", cal_rows)
    write_csv(out_dir / "raw_pairs.csv", raw_rows)
    write_csv(out_dir / "summary.csv", summaries)
    write_csv(out_dir / "external_baselines.csv", external_rows)
    write_csv(out_dir / "anytime.csv", anytime_rows)
    write_manifest(
        out_dir,
        protocol_commit,
        [
            "calibration.csv",
            "raw_pairs.csv",
            "summary.csv",
            "external_baselines.csv",
            "anytime.csv",
        ],
    )
    write_artifacts(
        out_dir,
        {
            "summaries": summaries,
            "calibration": cal_rows,
            "external_rows": external_rows,
            "raw_rows": raw_rows,
            "anytime_rows": anytime_rows,
            "provenance": host_provenance(),
            "protocol_commit": protocol_commit,
            "upstream_rows": load_upstream_reference(upstream_summary),
        },
    )
    return summaries


def main() -> int:
    """Parse CLI arguments and run the #191 study.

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
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/external_baselines"))
    parser.add_argument("--protocol-commit", required=True)
    parser.add_argument(
        "--upstream-summary",
        type=Path,
        default=Path("benchmarks/references/upstream-v3-230/summary.json"),
    )
    args = parser.parse_args()
    run_study(
        args.binary,
        args.cache_dir,
        args.out_dir,
        args.protocol_commit,
        args.upstream_summary,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
