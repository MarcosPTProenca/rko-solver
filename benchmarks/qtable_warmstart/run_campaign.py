"""Paired interleaved runner and analysis for #279 / #243 Q-table warm-start qualification.

Objective:
- Execute the preregistered #243 campaign comparing warm-started adaptive `single:brkga`
  (in-family and cross-family `RKO-QTABLE 1` snapshots trained on disjoint instances) against
  cold-started adaptive `single:brkga` and fixed offline `single:brkga` across TSP, MDKP, QAP.

Technical approach:
- Reuse `benchmarks.paper_set.catalog` for SHA-256 verified instances,
  `benchmarks.measurement.paired` for AB/BA interleaving, `/proc/stat` busy fraction, and
  exact sign tests, and `benchmarks.measurement.arms.host_provenance` for provenance.
- Train three deterministic snapshots on disjoint training instances into a temporary directory
  so no snapshot files are committed to Git, while recording export I/O time and byte size.
- Keep equal-evaluation and equal-wall-time regimes strictly separate.

Flow (pseudocode):
1. Fetch and SHA-256 verify all training and confirmation instances.
2. Export three `RKO-QTABLE 1` snapshots on the disjoint training cohort.
3. Execute 10 interleaved paired seeds per `(regime, contrast, confirmation_instance)` block.
4. Compute bootstrap 95% CIs (seed 243, 2,000 resamples), sign-test p-values, timing/eval
   ratios, and import I/O overhead.
5. Emit `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.

Important criteria:
- Every run records independent objective verification (`verified`) and feasibility (`feasible`);
  failed verifications and load-flagged pairs are recorded and never silently dropped.
- Timed runs never execute concurrently; host load is recorded per run.

Inputs/Outputs:
- Input: CLI options for binary path, cache directory, output directory, protocol commit hash.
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
import tempfile
import zlib
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import read_proc_stat
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import sign_test_p
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from benchmarks.qtable_warmstart.report import CONTRAST_ORDER
from benchmarks.qtable_warmstart.report import write_artifacts
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEEDS: tuple[int, ...] = tuple(range(10))
POOL_SIZE = 10
TRAIN_EVALUATIONS = 20_000
TRAIN_SEED = 243
FIXED_TOTAL_EVALUATIONS = 10_000
WALL_TIME_SECONDS = 0.08
LOAD_FLAG_THRESHOLD = 0.85
PRACTICAL_MARGIN = 0.005
BOOTSTRAP_SEED = 243
BOOTSTRAP_RESAMPLES = 2000
ORDER_SEED = 243
TIE_TOLERANCE = 1e-12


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


@dataclass(frozen=True, slots=True)
class ArmConfig:
    """Configuration for one solver arm.

    Attributes:
        name (str): Arm label.
        adaptation (str): `adaptive` or `fixed`.
        snapshot_kind (str): `none`, `in_family`, or `cross_family`.
    """

    name: str
    adaptation: str
    snapshot_kind: str


@dataclass(frozen=True, slots=True)
class ContrastSpec:
    """Paired contrast between baseline arm A and candidate arm B.

    Attributes:
        name (str): Contrast identifier.
        arm_a (ArmConfig): Baseline arm.
        arm_b (ArmConfig): Candidate arm (warm-started adaptive BRKGA).
    """

    name: str
    arm_a: ArmConfig
    arm_b: ArmConfig


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Parameters of one native `rko-paper-set` invocation.

    Attributes:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Local verified instance file.
        spec (InstanceSpec): Family, label, and sub-index.
        regime (str): `fixed_eval` or `equal_wall`.
        arm (ArmConfig): Solver arm configuration.
        seed (int): Deterministic RNG seed.
        qtable_import (Path | None): Optional snapshot file path to import.
    """

    binary: Path
    instance_path: Path
    spec: InstanceSpec
    regime: str
    arm: ArmConfig
    seed: int
    qtable_import: Path | None = None


@dataclass(frozen=True, slots=True)
class PairContext:
    """Metadata and measured outputs of one paired A/B execution.

    Attributes:
        regime (str): `fixed_eval` or `equal_wall`.
        contrast (ContrastSpec): Contrast definition.
        spec (InstanceSpec): Confirmation instance descriptor.
        seed (int): Shared paired seed.
        order (str): Execution order (`AB` or `BA`).
        out_a (dict[str, Any]): Measured output of baseline arm A.
        out_b (dict[str, Any]): Measured output of candidate arm B.
    """

    regime: str
    contrast: ContrastSpec
    spec: InstanceSpec
    seed: int
    order: str
    out_a: dict[str, Any]
    out_b: dict[str, Any]


TRAIN_INSTANCES: dict[str, InstanceSpec] = {
    "tsp": InstanceSpec("tsp", "eil51", "eil51"),
    "mdkp": InstanceSpec("mdkp", "mknapcb1:0", "mknapcb1.txt", 0),
    "qap": InstanceSpec("qap", "nug12", "nug12"),
}

CONFIRM_INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec("tsp", "berlin52", "berlin52"),
    InstanceSpec("tsp", "st70", "st70"),
    InstanceSpec("tsp", "kroA100", "kroA100"),
    InstanceSpec("mdkp", "mknapcb1:1", "mknapcb1.txt", 1),
    InstanceSpec("mdkp", "mknapcb1:2", "mknapcb1.txt", 2),
    InstanceSpec("mdkp", "mknapcb1:3", "mknapcb1.txt", 3),
    InstanceSpec("qap", "had12", "had12"),
    InstanceSpec("qap", "chr12a", "chr12a"),
    InstanceSpec("qap", "tai12a", "tai12a"),
)

CROSS_FAMILY_SOURCE: dict[str, str] = {
    "tsp": "qap",
    "mdkp": "tsp",
    "qap": "mdkp",
}

CONTRASTS: tuple[ContrastSpec, ...] = (
    ContrastSpec(
        "warm_in_family_vs_cold",
        ArmConfig("cold_adaptive", "adaptive", "none"),
        ArmConfig("warm_in_family", "adaptive", "in_family"),
    ),
    ContrastSpec(
        "warm_cross_family_vs_cold",
        ArmConfig("cold_adaptive", "adaptive", "none"),
        ArmConfig("warm_cross_family", "adaptive", "cross_family"),
    ),
    ContrastSpec(
        "warm_in_family_vs_fixed",
        ArmConfig("fixed_offline", "fixed", "none"),
        ArmConfig("warm_in_family", "adaptive", "in_family"),
    ),
)


def resolve_instances(cache_dir: Path) -> dict[str, Path]:
    """Ensure all training and confirmation source files are cached and SHA-256 verified.

    Args:
        cache_dir (Path): Local cache directory.

    Returns:
        dict[str, Path]: Mapping from `source_name` to verified local file path.

    Raises:
        KeyError: If a required source is absent from `all_sources()`.
    """
    sources: dict[str, PaperSource] = {src.name: src for src in all_sources()}
    resolved: dict[str, Path] = {}
    for spec in (*TRAIN_INSTANCES.values(), *CONFIRM_INSTANCES):
        if spec.source_name not in resolved:
            resolved[spec.source_name] = verify_or_fetch(sources[spec.source_name], cache_dir)
    return resolved


def build_train_command(
    binary: Path,
    instance_path: Path,
    spec: InstanceSpec,
    export_path: Path,
) -> list[str]:
    """Build the CLI command that trains and exports one `RKO-QTABLE 1` snapshot.

    Args:
        binary (Path): Path to `rko-paper-set`.
        instance_path (Path): Verified training instance file path.
        spec (InstanceSpec): Training instance descriptor.
        export_path (Path): Destination snapshot file path.

    Returns:
        list[str]: Command token list.
    """
    return [
        str(binary),
        "solve",
        "--family",
        spec.family,
        "--instance",
        str(instance_path),
        "--index",
        str(spec.index),
        "--mode",
        "single:brkga",
        "--adaptation",
        "adaptive",
        "--progress-schedule",
        "on",
        "--pool-size",
        str(POOL_SIZE),
        "--pool-replacement",
        "current",
        "--total-evaluations",
        str(TRAIN_EVALUATIONS),
        "--seed",
        str(TRAIN_SEED),
        "--threads",
        "1",
        "--qtable-export-path",
        str(export_path),
    ]


def build_command(run: RunSpec) -> list[str]:
    """Build the CLI command for one confirmation `rko-paper-set` run.

    Args:
        run (RunSpec): Run configuration.

    Returns:
        list[str]: Command token list.

    Raises:
        ValueError: If `run.regime` is unknown.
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
        "single:brkga",
        "--adaptation",
        run.arm.adaptation,
        "--pool-size",
        str(POOL_SIZE),
        "--pool-replacement",
        "current",
        "--seed",
        str(run.seed),
        "--threads",
        "1",
    ]
    if run.arm.adaptation == "adaptive":
        cmd.extend(["--progress-schedule", "on"])
    if run.qtable_import is not None:
        cmd.extend(["--qtable-import", str(run.qtable_import)])
    if run.regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_TOTAL_EVALUATIONS)])
    elif run.regime == "equal_wall":
        cmd.extend(["--time-limit", str(WALL_TIME_SECONDS)])
    else:
        raise ValueError(f"unknown regime {run.regime!r}")
    return cmd


def _parse_payload(proc: subprocess.CompletedProcess[str], busy: float) -> dict[str, Any]:
    """Parse one `rko-paper-set` JSON stdout payload into normalized run metrics.

    Args:
        proc (subprocess.CompletedProcess[str]): Finished subprocess result.
        busy (float): Measured `/proc/stat` CPU busy fraction.

    Returns:
        dict[str, Any]: Extracted cost, verification, timing, and Q-table I/O metrics.

    Raises:
        RuntimeError: If stdout is empty on a failed process.
    """
    if proc.returncode != 0 and not proc.stdout.strip():
        raise RuntimeError(f"rko-paper-set failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    qtable_io = payload.get("qtable_io") or {}
    return {
        "best_cost": float(payload["best_cost"]),
        "best_objective": float(payload["best_objective"]),
        "feasible": bool(payload["feasible"]),
        "verified": bool(payload["verified"]) and proc.returncode == 0,
        "total_evals": int(payload["evaluations"]["total"]),
        "elapsed_s": float(payload["elapsed_s"]),
        "qtable_import_io_s": float(qtable_io.get("import_s", 0.0)),
        "qtable_export_io_s": float(qtable_io.get("export_s", 0.0)),
        "qtable_bytes": int(qtable_io.get("bytes", 0)),
        "host_busy": busy,
        "load1": os.getloadavg()[0],
    }


def run_single(run: RunSpec) -> dict[str, Any]:
    """Execute one native `rko-paper-set` confirmation run and capture metrics and host load.

    Args:
        run (RunSpec): Run configuration.

    Returns:
        dict[str, Any]: Parsed JSON metrics plus host load and Q-table I/O stats.
    """
    cmd = build_command(run)
    stat_before = read_proc_stat()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stat_after = read_proc_stat()
    busy = busy_fraction(stat_before, stat_after)
    if math.isnan(busy):
        busy = 0.0
    return _parse_payload(proc, busy)


def train_snapshots(
    binary: Path,
    paths: dict[str, Path],
    work_dir: Path,
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    """Train and export one disjoint `RKO-QTABLE 1` snapshot per problem family.

    Args:
        binary (Path): Path to `rko-paper-set`.
        paths (dict[str, Path]): Verified local instance file paths.
        work_dir (Path): Temporary directory where snapshot files are written.

    Returns:
        tuple[dict[str, Path], list[dict[str, Any]]]: `(family_to_snapshot_path, train_metadata)`.
    """
    snapshots: dict[str, Path] = {}
    meta: list[dict[str, Any]] = []
    for family, spec in TRAIN_INSTANCES.items():
        export_path = work_dir / f"{family}_{spec.label.replace(':', '_')}.qtable"
        cmd = build_train_command(binary, paths[spec.source_name], spec, export_path)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        parsed = _parse_payload(proc, 0.0)
        snapshots[family] = export_path
        meta.append(
            {
                "family": family,
                "instance": spec.label,
                "bytes": parsed["qtable_bytes"],
                "export_s": parsed["qtable_export_io_s"],
                "verified": parsed["verified"],
                "feasible": parsed["feasible"],
            }
        )
    return snapshots, meta


def snapshot_for_arm(
    arm: ArmConfig,
    family: str,
    snapshots: dict[str, Path],
) -> Path | None:
    """Resolve the snapshot file path for an arm and confirmation family.

    Args:
        arm (ArmConfig): Solver arm configuration.
        family (str): Confirmation instance family.
        snapshots (dict[str, Path]): Mapping from training family to snapshot path.

    Returns:
        Path | None: Snapshot file path, or `None` for cold/fixed baselines.

    Raises:
        ValueError: If `arm.snapshot_kind` is unknown.
    """
    if arm.snapshot_kind == "none":
        return None
    if arm.snapshot_kind == "in_family":
        return snapshots[family]
    if arm.snapshot_kind == "cross_family":
        return snapshots[CROSS_FAMILY_SOURCE[family]]
    raise ValueError(f"unknown snapshot_kind {arm.snapshot_kind!r}")


def relative_improvement(cost_a: float, cost_b: float) -> float:
    """Compute relative minimization improvement of candidate B over baseline A.

    Args:
        cost_a (float): Baseline A minimization cost.
        cost_b (float): Candidate B minimization cost.

    Returns:
        float: `(cost_a - cost_b) / max(|cost_a|, 1e-12)`.
    """
    return (cost_a - cost_b) / max(abs(cost_a), 1e-12)


def bootstrap_ci(
    values: list[float],
    rng_seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float]:
    """Compute a deterministic percentile 95% bootstrap confidence interval for the mean.

    Args:
        values (list[float]): Observed paired differences.
        rng_seed (int): Deterministic seed for resampling.
        resamples (int): Number of bootstrap resamples.

    Returns:
        tuple[float, float]: `(ci_low, ci_high)`.
    """
    if not values:
        return (0.0, 0.0)
    rng = random.Random(rng_seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo_idx = int(0.025 * (resamples - 1))
    hi_idx = int(0.975 * (resamples - 1))
    return (means[lo_idx], means[hi_idx])


def classify_verdict(ci_low: float, ci_high: float, p_value: float) -> str:
    """Classify one `(regime, contrast, family)` summary row under preregistered margins.

    Args:
        ci_low (float): Lower 95% CI bound of mean relative gain.
        ci_high (float): Upper 95% CI bound of mean relative gain.
        p_value (float): Exact two-sided sign-test p-value.

    Returns:
        str: `superior`, `regression`, or `inconclusive`.
    """
    if ci_high < -PRACTICAL_MARGIN:
        return "regression"
    if ci_low > PRACTICAL_MARGIN and p_value < 0.05:
        return "superior"
    return "inconclusive"


def _make_pair_row(ctx: PairContext) -> dict[str, Any]:
    """Assemble one raw paired-run record dictionary.

    Args:
        ctx (PairContext): Paired execution context and arm outputs.

    Returns:
        dict[str, Any]: Flat dictionary matching `raw_pairs.csv` columns.
    """
    gain = relative_improvement(ctx.out_a["best_cost"], ctx.out_b["best_cost"])
    busy_max = max(float(ctx.out_a["host_busy"]), float(ctx.out_b["host_busy"]))
    return {
        "regime": ctx.regime,
        "contrast": ctx.contrast.name,
        "family": ctx.spec.family,
        "instance": ctx.spec.label,
        "seed": ctx.seed,
        "order": ctx.order,
        "cost_a": ctx.out_a["best_cost"],
        "cost_b": ctx.out_b["best_cost"],
        "rel_gain": gain,
        "evals_a": ctx.out_a["total_evals"],
        "evals_b": ctx.out_b["total_evals"],
        "elapsed_a": ctx.out_a["elapsed_s"],
        "elapsed_b": ctx.out_b["elapsed_s"],
        "import_io_s_b": ctx.out_b["qtable_import_io_s"],
        "qtable_bytes_b": ctx.out_b["qtable_bytes"],
        "verified_a": ctx.out_a["verified"],
        "verified_b": ctx.out_b["verified"],
        "feasible_a": ctx.out_a["feasible"],
        "feasible_b": ctx.out_b["feasible"],
        "host_busy_max": busy_max,
        "load_flagged": busy_max > LOAD_FLAG_THRESHOLD,
    }


def _run_block(
    binary: Path,
    paths: dict[str, Path],
    snapshots: dict[str, Path],
    regime: str,
    contrast: ContrastSpec,
    spec: InstanceSpec,
) -> list[dict[str, Any]]:
    """Run all 10 interleaved paired seeds for one `(regime, contrast, instance)` block.

    Args:
        binary (Path): Path to `rko-paper-set`.
        paths (dict[str, Path]): Verified local instance file paths.
        snapshots (dict[str, Path]): Training snapshot paths by family.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast (ContrastSpec): Contrast definition.
        spec (InstanceSpec): Confirmation instance descriptor.

    Returns:
        list[dict[str, Any]]: Raw paired-run rows for this block.
    """
    block_key = f"{regime}|{contrast.name}|{spec.label}".encode()
    block_seed = ORDER_SEED + zlib.crc32(block_key) % 10_000
    order_seq = randomized_order(len(SEEDS), random.Random(block_seed))
    pair_outputs: dict[int, dict[str, dict[str, Any]]] = {idx: {} for idx in range(len(SEEDS))}
    first_arm: dict[int, str] = {}
    instance_path = paths[spec.source_name]
    snap_a = snapshot_for_arm(contrast.arm_a, spec.family, snapshots)
    snap_b = snapshot_for_arm(contrast.arm_b, spec.family, snapshots)
    for arm_label, pair_idx in order_seq:
        first_arm.setdefault(pair_idx, arm_label)
        arm = contrast.arm_a if arm_label == "A" else contrast.arm_b
        snap = snap_a if arm_label == "A" else snap_b
        run = RunSpec(binary, instance_path, spec, regime, arm, SEEDS[pair_idx], snap)
        pair_outputs[pair_idx][arm_label] = run_single(run)
    rows: list[dict[str, Any]] = []
    for pair_idx in range(len(SEEDS)):
        order = "AB" if first_arm[pair_idx] == "A" else "BA"
        ctx = PairContext(
            regime=regime,
            contrast=contrast,
            spec=spec,
            seed=SEEDS[pair_idx],
            order=order,
            out_a=pair_outputs[pair_idx]["A"],
            out_b=pair_outputs[pair_idx]["B"],
        )
        rows.append(_make_pair_row(ctx))
    return rows


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw paired rows into preregistered `(regime, contrast, family)` summaries.

    Args:
        raw_rows (list[dict[str, Any]]): All raw paired-run records.

    Returns:
        list[dict[str, Any]]: Ordered summary rows matching `summary.csv`.
    """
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
                gains = [float(r["rel_gain"]) for r in cell]
                wins = sum(1 for g in gains if g > TIE_TOLERANCE)
                losses = sum(1 for g in gains if g < -TIE_TOLERANCE)
                ties = len(gains) - wins - losses
                ci_low, ci_high = bootstrap_ci(gains, BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES)
                p_value = sign_test_p(wins, losses)
                time_ratios = [
                    float(r["elapsed_b"]) / max(float(r["elapsed_a"]), 1e-9) for r in cell
                ]
                eval_ratios = [float(r["evals_b"]) / max(float(r["evals_a"]), 1.0) for r in cell]
                io_ms = [float(r["import_io_s_b"]) * 1000.0 for r in cell]
                summaries.append(
                    {
                        "regime": regime,
                        "contrast": contrast,
                        "family": family,
                        "pairs": len(cell),
                        "verified_pairs": sum(
                            1 for r in cell if r["verified_a"] and r["verified_b"]
                        ),
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "median_rel_gain": statistics.median(gains),
                        "mean_rel_gain": statistics.fmean(gains),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "sign_p": p_value,
                        "median_time_ratio": statistics.median(time_ratios),
                        "median_eval_ratio": statistics.median(eval_ratios),
                        "median_import_io_ms": statistics.median(io_ms),
                        "load_flagged_pairs": sum(1 for r in cell if r["load_flagged"]),
                        "verdict": classify_verdict(ci_low, ci_high, p_value),
                    }
                )
    return summaries


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a non-empty list of flat dictionaries to a UTF-8 CSV file.

    Args:
        path (Path): Destination CSV file path.
        rows (list[dict[str, Any]]): Records to serialize.
    """
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_campaign(
    binary: Path,
    cache_dir: Path,
    out_dir: Path,
    protocol_commit: str,
) -> list[dict[str, Any]]:
    """Run the full preregistered 540-pair #279 / #243 Q-table warm-start campaign.

    Args:
        binary (Path): Path to `rko-paper-set`.
        cache_dir (Path): Local instance cache directory.
        out_dir (Path): Destination directory for CSV, SVG, and LaTeX artifacts.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        list[dict[str, Any]]: Aggregated summary rows.
    """
    paths = resolve_instances(cache_dir)
    host = host_provenance()
    raw_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rko_qtable_243_") as tmp_dir:
        snapshots, train_meta = train_snapshots(binary, paths, Path(tmp_dir))
        for regime in ("fixed_eval", "equal_wall"):
            for contrast in CONTRASTS:
                for spec in CONFIRM_INSTANCES:
                    raw_rows.extend(_run_block(binary, paths, snapshots, regime, contrast, spec))
    summaries = summarize_rows(raw_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "raw_pairs.csv", raw_rows)
    _write_csv(out_dir / "summary.csv", summaries)
    write_artifacts(out_dir, summaries, raw_rows, train_meta, host, protocol_commit)
    return summaries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the #279 / #243 campaign runner.

    Args:
        argv (list[str] | None): Optional argument vector.

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser = argparse.ArgumentParser(
        description="Run the preregistered #279 / #243 Q-table warm-start campaign."
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("benchmarks/paper_set/target/release/rko-paper-set"),
        help="Path to the compiled rko-paper-set binary.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/paper_set"),
        help="Directory for SHA-256 verified benchmark instance files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/qtable_warmstart"),
        help="Destination directory for raw CSV, summary CSV, SVG, and LaTeX report.",
    )
    parser.add_argument(
        "--protocol-commit",
        required=True,
        help="Short Git commit hash of the preregistered protocol commit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the #279 / #243 Q-table warm-start campaign.

    Args:
        argv (list[str] | None): Optional argument vector.

    Returns:
        int: Zero on success.
    """
    args = parse_args(argv)
    run_campaign(args.binary, args.cache_dir, args.out_dir, args.protocol_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
