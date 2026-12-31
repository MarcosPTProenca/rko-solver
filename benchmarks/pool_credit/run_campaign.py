"""Paired interleaved runner and analysis for #279 / #245 pool-credit qualification.

Objective:
- Execute the preregistered #245 campaign comparing `Config::pool_credit = true` vs `false`
  across 1-thread adaptive, 4-thread adaptive, and 1-thread fixed portfolios on TSP, MDKP,
  and QAP, audit global-best trajectory reconstruction, and juxtapose per-algorithm credit
  shares with committed #191 leave-one-out results.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving and exact sign tests, and
  `benchmarks.measurement.load.read_proc_stat` for per-run host CPU busy fraction.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify the nine preregistered paper-set instances.
2. Execute 10 interleaved paired seeds per `(regime, contrast, instance)` block.
3. Audit every `pool_credit = true` run for trajectory monotonicity, chaining, gain
   conservation, and incumbent reconstruction.
4. Join mean per-algorithm credit shares against committed #191 leave-one-out rows.
5. Emit `raw_pairs.csv`, `summary.csv`, `worker_shares.csv`, `credit_vs_loao.csv`,
   `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every run is checked by the independent verifier; failed runs are recorded explicitly and
  never silently dropped.
- Timed runs execute sequentially with host load recorded per run.

Inputs/Outputs:
- Input: CLI options for binary path, cache directory, output directory, protocol commit hash,
  and optional #191 summary path.
- Output: CSV tables, SVG plot, and standalone LaTeX report.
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
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import read_proc_stat
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import sign_test_p
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from benchmarks.pool_credit.report import CONTRAST_ORDER
from benchmarks.pool_credit.report import write_artifacts
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
CONTRASTS: tuple[tuple[str, str, int], ...] = (
    ("credit_on_vs_off_1t", "adaptive", 1),
    ("credit_on_vs_off_4t", "adaptive", 4),
    ("credit_on_vs_off_fixed_1t", "fixed", 1),
)
POOL_SIZE = 10
FIXED_TOTAL_EVALUATIONS = 10_000
WALL_TIME_SECONDS = 0.08
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005
PARITY_TOLERANCE = 1e-12
BOOTSTRAP_RESAMPLES = 5_000
BOOTSTRAP_SEED = 245

LOAO_MAP: dict[str, str] = {
    "BRKGA": "loao_no_brkga_vs_coop",
    "ILS": "loao_no_ils_vs_coop",
    "SA": "loao_no_sa_vs_coop",
    "IPR": "loao_no_ipr_vs_coop",
}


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
        adaptation (str): `adaptive` or `fixed`.
        threads (int): Worker thread count.
        pool_credit (bool): Whether `Config::pool_credit` is enabled.
        seed (int): Deterministic RNG seed.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    adaptation: str
    threads: int
    pool_credit: bool
    seed: int


def build_command(run: RunSpec) -> list[str]:
    """Build the CLI command for one `rko-paper-set solve` execution.

    Args:
        run (RunSpec): Run configuration.

    Returns:
        list[str]: Command-line argument vector.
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
        run.adaptation,
        "--pool-size",
        str(POOL_SIZE),
        "--pool-credit",
        "on" if run.pool_credit else "off",
        "--seed",
        str(run.seed),
        "--threads",
        str(run.threads),
    ]
    if run.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS)])
    else:
        cmd.extend(["--time-limit", f"{WALL_TIME_SECONDS:.6f}"])
    return cmd


def _failed_payload(returncode: int, stderr: str) -> dict[str, Any]:
    """Construct a structured failure record without dropping a failed run.

    Args:
        returncode (int): Subprocess exit code.
        stderr (str): Captured standard error text.

    Returns:
        dict[str, Any]: Fallback payload marked unverified and infeasible.
    """
    return {
        "best_cost": math.nan,
        "elapsed_s": math.nan,
        "evaluations": {"total": 0},
        "feasible": False,
        "verified": False,
        "returncode": returncode,
        "error": stderr.strip()[:200],
    }


def run_single(run: RunSpec) -> dict[str, Any]:
    """Execute one native solve and attach host load measurements.

    Args:
        run (RunSpec): Run specification.

    Returns:
        dict[str, Any]: Parsed JSON payload augmented with `busy_fraction` and `load1`.
    """
    before = read_proc_stat()
    done = subprocess.run(build_command(run), capture_output=True, text=True, check=False)
    after = read_proc_stat()
    busy = busy_fraction(before, after)
    if math.isnan(busy):
        busy = 0.0
    load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    if done.returncode != 0 or not done.stdout.strip():
        payload = _failed_payload(done.returncode, done.stderr)
    else:
        payload = json.loads(done.stdout.strip())
    payload["busy_fraction"] = busy
    payload["load1"] = load1
    return payload


def _audit_credit(payload: dict[str, Any]) -> tuple[bool, int, int]:
    """Inspect the `pool_credit` JSON object emitted by `rko-paper-set`.

    Args:
        payload (dict[str, Any]): Parsed JSON output from a `pool_credit = on` run.

    Returns:
        tuple[bool, int, int]: `(audit_ok, trajectory_len, trajectory_dropped)`.
    """
    credit = payload.get("pool_credit")
    if not isinstance(credit, dict):
        return (False, 0, 0)
    ok = (
        bool(credit.get("strict_descent"))
        and bool(credit.get("chained"))
        and bool(credit.get("endpoints_match"))
        and bool(credit.get("gain_conserved"))
        and bool(credit.get("final_matches_best"))
        and int(credit.get("trajectory_len", 0)) <= 4096
    )
    return (
        ok,
        int(credit.get("trajectory_len", 0)),
        int(credit.get("trajectory_dropped", 0)),
    )


def _pair_row(
    meta: tuple[str, str, InstanceSpec, int, str],
    res_a: dict[str, Any],
    res_b: dict[str, Any],
) -> dict[str, Any]:
    """Build one raw paired observation dictionary.

    Args:
        meta (tuple[str, str, InstanceSpec, int, str]):
            `(regime, contrast, spec, seed, order)`.
        res_a (dict[str, Any]): Arm A (`pool_credit = off`) payload.
        res_b (dict[str, Any]): Arm B (`pool_credit = on`) payload.

    Returns:
        dict[str, Any]: Raw paired row for `raw_pairs.csv`.
    """
    regime, contrast, spec, seed, order = meta
    cost_a = float(res_a["best_cost"])
    cost_b = float(res_b["best_cost"])
    rel_gain = (
        (cost_a - cost_b) / max(abs(cost_a), 1e-12)
        if math.isfinite(cost_a) and math.isfinite(cost_b)
        else math.nan
    )
    time_a = float(res_a["elapsed_s"])
    time_b = float(res_b["elapsed_s"])
    evals_a = int(res_a["evaluations"]["total"])
    evals_b = int(res_b["evaluations"]["total"])
    audit_ok, traj_len, traj_dropped = _audit_credit(res_b)
    pair_max_busy = max(float(res_a["busy_fraction"]), float(res_b["busy_fraction"]))
    exact_parity = (
        math.isfinite(cost_a)
        and math.isfinite(cost_b)
        and (abs(cost_b - cost_a) <= PARITY_TOLERANCE)
    )
    return {
        "regime": regime,
        "contrast": contrast,
        "family": spec.family,
        "instance": spec.label,
        "seed": seed,
        "order": order,
        "cost_a": cost_a,
        "cost_b": cost_b,
        "rel_gain": rel_gain,
        "time_a": time_a,
        "time_b": time_b,
        "time_ratio": time_b / max(time_a, 1e-9),
        "evals_a": evals_a,
        "evals_b": evals_b,
        "eval_ratio": evals_b / max(evals_a, 1),
        "exact_parity": exact_parity,
        "audit_ok": audit_ok,
        "trajectory_len": traj_len,
        "trajectory_dropped": traj_dropped,
        "verified_a": bool(res_a["verified"]),
        "verified_b": bool(res_b["verified"]),
        "feasible_a": bool(res_a["feasible"]),
        "feasible_b": bool(res_b["feasible"]),
        "pair_max_busy": pair_max_busy,
        "load_flagged": pair_max_busy > LOAD_FLAG_THRESHOLD,
    }


def _bootstrap_ci(values: list[float], rng: random.Random) -> tuple[float, float]:
    """Compute a 95% percentile bootstrap confidence interval for the mean.

    Args:
        values (list[float]): Paired relative-difference observations.
        rng (random.Random): Deterministic generator.

    Returns:
        tuple[float, float]: `(ci_low, ci_high)`.
    """
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP_RESAMPLES)
    )
    lo_idx = int(0.025 * (BOOTSTRAP_RESAMPLES - 1))
    hi_idx = int(0.975 * (BOOTSTRAP_RESAMPLES - 1))
    return (means[lo_idx], means[hi_idx])


def _cell_verdict(ci_low: float, ci_high: float, sign_p: float) -> str:
    """Classify one `(regime, contrast, family)` cell under practical margins.

    Args:
        ci_low (float): Lower 95% bootstrap CI bound.
        ci_high (float): Upper 95% bootstrap CI bound.
        sign_p (float): Two-sided exact sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    if ci_low > PRACTICAL_MARGIN and sign_p < 0.05:
        return "superior"
    return "inconclusive"


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw paired rows into per-`(regime, contrast, family)` summaries.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired observations.

    Returns:
        list[dict[str, Any]]: Summary rows in preregistered order.
    """
    rng = random.Random(BOOTSTRAP_SEED)
    summaries: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRAST_ORDER:
            for family in ("tsp", "mdkp", "qap"):
                cell = [
                    r
                    for r in raw_rows
                    if r["regime"] == regime and r["contrast"] == contrast and r["family"] == family
                ]
                if not cell:
                    continue
                gains = [float(r["rel_gain"]) for r in cell if math.isfinite(float(r["rel_gain"]))]
                wins = sum(1 for g in gains if g > PARITY_TOLERANCE)
                losses = sum(1 for g in gains if g < -PARITY_TOLERANCE)
                ties = len(gains) - wins - losses
                ci_low, ci_high = _bootstrap_ci(gains, rng)
                p_val = sign_test_p(wins, losses)
                summaries.append(
                    {
                        "regime": regime,
                        "contrast": contrast,
                        "family": family,
                        "pairs": len(cell),
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "median_rel_gain": statistics.median(gains) if gains else 0.0,
                        "mean_rel_gain": statistics.fmean(gains) if gains else 0.0,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "sign_p": p_val,
                        "median_time_ratio": statistics.median(
                            float(r["time_ratio"]) for r in cell
                        ),
                        "median_eval_ratio": statistics.median(
                            float(r["eval_ratio"]) for r in cell
                        ),
                        "parity_pairs": sum(1 for r in cell if bool(r["exact_parity"])),
                        "audit_pass_pairs": sum(1 for r in cell if bool(r["audit_ok"])),
                        "verified_pairs": sum(
                            1 for r in cell if bool(r["verified_a"]) and bool(r["verified_b"])
                        ),
                        "verdict": _cell_verdict(ci_low, ci_high, p_val),
                    }
                )
    return summaries


def summarize_worker_shares(worker_obs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-worker credit observations by `(regime, contrast, family, algorithm)`.

    Args:
        worker_obs (list[dict[str, Any]]): Raw per-run worker credit records.

    Returns:
        list[dict[str, Any]]: Mean admitted, best_updates, gain, and share per group.
    """
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for obs in worker_obs:
        key = (
            str(obs["regime"]),
            str(obs["contrast"]),
            str(obs["family"]),
            str(obs["algorithm"]),
        )
        grouped.setdefault(key, []).append(obs)
    rows: list[dict[str, Any]] = []
    for (regime, contrast, family, algo), items in sorted(grouped.items()):
        rows.append(
            {
                "regime": regime,
                "contrast": contrast,
                "family": family,
                "algorithm": algo,
                "runs": len(items),
                "mean_admitted": statistics.fmean(float(i["admitted"]) for i in items),
                "mean_best_updates": statistics.fmean(float(i["best_updates"]) for i in items),
                "mean_gain": statistics.fmean(float(i["gain"]) for i in items),
                "mean_share": statistics.fmean(float(i["share"]) for i in items),
            }
        )
    return rows


def join_loao_comparison(
    worker_rows: list[dict[str, Any]],
    loao_summary_path: Path,
) -> list[dict[str, Any]]:
    """Join `credit_on_vs_off_1t` algorithm shares against committed #191 LOAO rows.

    Args:
        worker_rows (list[dict[str, Any]]): Aggregated worker-share rows.
        loao_summary_path (Path): Path to `benchmarks/external_baselines/summary.csv`.

    Returns:
        list[dict[str, Any]]: Joined comparison rows ordered by regime, family, algorithm.
    """
    if not loao_summary_path.is_file():
        return []
    loao_lookup: dict[tuple[str, str, str], dict[str, str]] = {}
    with loao_summary_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            loao_lookup[(row["regime"], row["family"], row["contrast"])] = row
    share_lookup: dict[tuple[str, str, str], float] = {
        (str(r["regime"]), str(r["family"]), str(r["algorithm"])): float(r["mean_share"])
        for r in worker_rows
        if r["contrast"] == "credit_on_vs_off_1t"
    }
    joined: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for family in ("tsp", "mdkp", "qap"):
            for algo, loao_contrast in LOAO_MAP.items():
                loao = loao_lookup.get((regime, family, loao_contrast))
                share = share_lookup.get((regime, family, algo))
                if loao is None or share is None:
                    continue
                joined.append(
                    {
                        "regime": regime,
                        "family": family,
                        "algorithm": algo,
                        "mean_credit_share": share,
                        "loao_contrast": loao_contrast,
                        "loao_mean_rel_gain": float(loao["mean_rel_gain"]),
                        "loao_verdict": loao["verdict"],
                    }
                )
    return joined


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a non-empty list of dictionaries to a CSV file.

    Args:
        path (Path): Destination CSV path.
        rows (list[dict[str, Any]]): Ordered row mappings.
    """
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Fetch and SHA-256 verify all nine preregistered benchmark instances.

    Args:
        cache_dir (Path): Local cache directory for benchmark files.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local file path.
    """
    by_name: dict[str, PaperSource] = {src.name: src for src in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in INSTANCES:
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(by_name[spec.source_name], cache_dir)
    return resolved


def _extract_worker_obs(
    regime: str,
    contrast: str,
    spec: InstanceSpec,
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract per-worker credit rows from one `pool_credit = on` payload.

    Args:
        regime (str): Budget regime.
        contrast (str): Contrast identifier.
        spec (InstanceSpec): Instance specification.
        payload (dict[str, Any]): Parsed JSON payload from Arm B.

    Returns:
        list[dict[str, Any]]: Per-worker observation records.
    """
    credit = payload.get("pool_credit")
    if not isinstance(credit, dict):
        return []
    workers = credit.get("workers")
    if not isinstance(workers, list):
        return []
    return [
        {
            "regime": regime,
            "contrast": contrast,
            "family": spec.family,
            "algorithm": str(w["algorithm"]),
            "admitted": int(w["admitted"]),
            "best_updates": int(w["best_updates"]),
            "gain": float(w["gain"]),
            "share": float(w["share"]),
        }
        for w in workers
    ]


def run_campaign(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
    loao_path: Path,
    seeds: tuple[int, ...] = SEEDS,
) -> list[dict[str, Any]]:
    """Run the full preregistered #279 / #245 campaign and write all artifacts.

    Args:
        binary (Path): Compiled `rko-paper-set` executable path.
        cache_dir (Path): Local instance cache directory.
        out_dir (Path): Destination directory for CSV, SVG, and LaTeX outputs.
        protocol_commit (str): Short commit hash of the preregistered protocol.
        loao_path (Path): Path to committed #191 `summary.csv`.
        seeds (tuple[int, ...]): Paired RNG seeds per block.

    Returns:
        list[dict[str, Any]]: Aggregated summary rows.
    """
    paths = resolve_instances(cache_dir)
    raw_rows: list[dict[str, Any]] = []
    worker_obs: list[dict[str, Any]] = []
    block_idx = 0
    for regime in ("fixed_eval", "equal_wall"):
        for contrast, adaptation, threads in CONTRASTS:
            for spec in INSTANCES:
                rng = random.Random(24500 + block_idx)
                block_idx += 1
                schedule = randomized_order(len(seeds), rng)
                for pos in range(0, len(schedule), 2):
                    first_arm, pair_idx = schedule[pos]
                    second_arm, _ = schedule[pos + 1]
                    seed = seeds[pair_idx]
                    order = f"{first_arm}{second_arm}"
                    run_a = RunSpec(
                        binary,
                        paths[spec.source_name],
                        spec,
                        regime,
                        adaptation,
                        threads,
                        False,
                        seed,
                    )
                    run_b = RunSpec(
                        binary,
                        paths[spec.source_name],
                        spec,
                        regime,
                        adaptation,
                        threads,
                        True,
                        seed,
                    )
                    if first_arm == "A":
                        res_a = run_single(run_a)
                        res_b = run_single(run_b)
                    else:
                        res_b = run_single(run_b)
                        res_a = run_single(run_a)
                    raw_rows.append(_pair_row((regime, contrast, spec, seed, order), res_a, res_b))
                    worker_obs.extend(_extract_worker_obs(regime, contrast, spec, res_b))
    summaries = summarize_rows(raw_rows)
    worker_rows = summarize_worker_shares(worker_obs)
    loao_rows = join_loao_comparison(worker_rows, loao_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "raw_pairs.csv", raw_rows)
    _write_csv(out_dir / "summary.csv", summaries)
    _write_csv(out_dir / "worker_shares.csv", worker_rows)
    _write_csv(out_dir / "credit_vs_loao.csv", loao_rows)
    write_artifacts(out_dir, summaries, raw_rows, loao_rows, host_provenance(), protocol_commit)
    return summaries


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the #279 / #245 pool-credit campaign.

    Args:
        argv (list[str] | None): Optional CLI argument list.

    Returns:
        int: Process exit code (`0` on success).
    """
    parser = argparse.ArgumentParser(description="Run #279 / #245 pool-credit qualification.")
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("benchmarks/paper_set/target/release/rko-paper-set"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/rko-paper-set"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/pool_credit"),
    )
    parser.add_argument("--protocol-commit", required=True)
    parser.add_argument(
        "--loao-summary",
        type=Path,
        default=Path("benchmarks/external_baselines/summary.csv"),
    )
    args = parser.parse_args(argv)
    run_campaign(args.binary, args.cache_dir, args.out_dir, args.protocol_commit, args.loao_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
