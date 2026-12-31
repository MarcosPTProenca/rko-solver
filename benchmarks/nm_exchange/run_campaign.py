"""Paired benchmark campaign runner for #279 / #246 interval-gated NM exchange.

Objective:
- Execute the preregistered 540-pair qualification campaign comparing `Config::nm_exchange`
  (`on` vs `off`) under adaptive and fixed portfolios, and against the independent
  no-cooperation baseline, across fixed-work and equal-wall regimes.

Technical approach:
- Resolves digest-verified `#178` instances via `benchmarks.paper_set.catalog`, executes
  back-to-back balanced AB/BA pairs with `/proc/stat` CPU busy sampling (`LoadSampler`),
  records every run including failures without dropping rows, and generates `raw_pairs.csv`,
  `summary.csv`, `paired_differences.svg`, and `report.tex`.

Flow (pseudocode):
1. Parse CLI flags (`--binary`, `--out-dir`, `--cache-dir`, `--protocol-commit`, `--seeds`).
2. Resolve the 9 digest-verified TSP/MDKP/QAP instances.
3. For each regime, contrast, and instance, generate balanced AB/BA pair order and run arms.
4. Write `raw_pairs.csv` and invoke `report.write_artifacts`.

Important criteria:
- Failed or unverified solver runs are recorded explicitly and never silently dropped.
- Uses `benchmarks.measurement.paired.randomized_order(len(seeds), rng)` with integer pair count.

Inputs/Outputs:
- Input: path to compiled `rko-paper-set` binary, output directory, and protocol commit hash.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg`, and `report.tex`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import LoadSampler
from benchmarks.measurement.paired import randomized_order
from benchmarks.nm_exchange.report import LOAD_FLAG_LIMIT
from benchmarks.nm_exchange.report import relative_gain
from benchmarks.nm_exchange.report import summarize_rows
from benchmarks.nm_exchange.report import write_artifacts
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ORDER_SEED = 246279
DEFAULT_SEEDS = tuple(range(10))
FIXED_EVAL_BUDGET = 10_000
EQUAL_WALL_SECONDS = 0.08
POOL_SIZE = 10

COHORT: tuple[tuple[str, str, str, int], ...] = (
    ("tsp", "eil51", "eil51", 0),
    ("tsp", "berlin52", "berlin52", 0),
    ("tsp", "st70", "st70", 0),
    ("mdkp", "mknapcb1:0", "mknapcb1.txt", 0),
    ("mdkp", "mknapcb1:1", "mknapcb1.txt", 1),
    ("mdkp", "mknapcb1:2", "mknapcb1.txt", 2),
    ("qap", "nug12", "nug12", 0),
    ("qap", "had12", "had12", 0),
    ("qap", "chr12a", "chr12a", 0),
)

RAW_FIELDS = (
    "regime",
    "contrast",
    "family",
    "instance",
    "seed",
    "order",
    "objective_a",
    "objective_b",
    "rel_gain",
    "elapsed_a",
    "elapsed_b",
    "time_ratio",
    "evals_a",
    "evals_b",
    "eval_ratio",
    "verified_a",
    "verified_b",
    "feasible_a",
    "feasible_b",
    "cpu_busy_a",
    "cpu_busy_b",
    "max_cpu_busy",
    "load_flagged",
)


@dataclass(frozen=True)
class ArmSpec:
    """CLI configuration for one solver arm.

    Attributes:
        mode (str): `default` or `independent`.
        adaptation (str): `adaptive` or `fixed`.
        nm_exchange (str): `on` or `off`.
    """

    mode: str
    adaptation: str
    nm_exchange: str


@dataclass(frozen=True)
class ContrastSpec:
    """Paired contrast definition.

    Attributes:
        name (str): Contrast identifier.
        arm_a (ArmSpec): Baseline arm.
        arm_b (ArmSpec): Treatment arm.
    """

    name: str
    arm_a: ArmSpec
    arm_b: ArmSpec


@dataclass(frozen=True)
class ResolvedInstance:
    """Digest-verified instance path ready for native execution.

    Attributes:
        family (str): Problem family (`tsp`, `mdkp`, or `qap`).
        label (str): Human-readable instance label.
        path (Path): Local verified file path.
        index (int): Sub-instance index inside multi-instance files.
    """

    family: str
    label: str
    path: Path
    index: int


@dataclass(frozen=True)
class ArmOutcome:
    """Captured result of one native solver invocation.

    Attributes:
        objective (float): Independent objective value, or `nan` on failure.
        elapsed_s (float): Solver elapsed seconds, or `nan` on failure.
        total_evals (int): Total evaluations performed, or `0` on failure.
        verified (bool): Whether independent verification succeeded.
        feasible (bool): Whether the returned incumbent is feasible.
        cpu_busy (float): Sampled CPU busy fraction during the run.
    """

    objective: float
    elapsed_s: float
    total_evals: int
    verified: bool
    feasible: bool
    cpu_busy: float


CONTRASTS: tuple[ContrastSpec, ...] = (
    ContrastSpec(
        "gated_vs_current_1t",
        ArmSpec("default", "adaptive", "off"),
        ArmSpec("default", "adaptive", "on"),
    ),
    ContrastSpec(
        "gated_vs_current_fixed_1t",
        ArmSpec("default", "fixed", "off"),
        ArmSpec("default", "fixed", "on"),
    ),
    ContrastSpec(
        "gated_vs_independent_1t",
        ArmSpec("independent", "adaptive", "off"),
        ArmSpec("default", "adaptive", "on"),
    ),
)

REGIMES: tuple[str, ...] = ("fixed_eval", "equal_wall")


def resolve_instances(cache_dir: Path) -> list[ResolvedInstance]:
    """Resolve and digest-verify the nine `#178` cohort instances.

    Args:
        cache_dir (Path): Local cache directory for verified instance files.

    Returns:
        list[ResolvedInstance]: Verified local paths in protocol order.

    Raises:
        KeyError: If a catalog source name is missing.
    """
    source_map = {(src.family, src.name): src for src in all_sources(("tsp", "mdkp", "qap"))}
    resolved: list[ResolvedInstance] = []
    for family, label, src_name, index in COHORT:
        source = source_map[(family, src_name)]
        path = verify_or_fetch(source, cache_dir)
        resolved.append(ResolvedInstance(family, label, path, index))
    return resolved


def build_command(
    binary: Path,
    instance: ResolvedInstance,
    arm: ArmSpec,
    regime: str,
    seed: int,
) -> list[str]:
    """Construct the `rko-paper-set solve` command line for one arm execution.

    Args:
        binary (Path): Path to compiled `rko-paper-set` binary.
        instance (ResolvedInstance): Target instance metadata.
        arm (ArmSpec): Arm configuration.
        regime (str): `fixed_eval` or `equal_wall`.
        seed (int): Deterministic solver seed.

    Returns:
        list[str]: Subprocess argument list.
    """
    cmd = [
        str(binary),
        "solve",
        "--family",
        instance.family,
        "--instance",
        str(instance.path),
        "--index",
        str(instance.index),
        "--mode",
        arm.mode,
        "--adaptation",
        arm.adaptation,
        "--pool-size",
        str(POOL_SIZE),
        "--nm-exchange",
        arm.nm_exchange,
        "--seed",
        str(seed),
        "--threads",
        "1",
    ]
    if regime == "fixed_eval":
        cmd.extend(["--total-evaluations", str(FIXED_EVAL_BUDGET)])
    else:
        cmd.extend(["--time-limit", str(EQUAL_WALL_SECONDS)])
    return cmd


def run_single(cmd: list[str]) -> ArmOutcome:
    """Execute one solver invocation while sampling host CPU load, never dropping failures.

    Args:
        cmd (list[str]): Subprocess command line.

    Returns:
        ArmOutcome: Parsed outcome or a failed-run record with `verified=False`.
    """
    with LoadSampler() as sampler:
        proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    mean_busy = sampler.summary().get("busy_mean")
    busy = (
        float(mean_busy) if mean_busy is not None and math.isfinite(float(mean_busy)) else math.nan
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return ArmOutcome(math.nan, math.nan, 0, False, False, busy)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return ArmOutcome(math.nan, math.nan, 0, False, False, busy)
    return ArmOutcome(
        objective=float(payload["best_objective"]),
        elapsed_s=float(payload["elapsed_s"]),
        total_evals=int(payload["evaluations"]["total"]),
        verified=bool(payload["verified"]),
        feasible=bool(payload["feasible"]),
        cpu_busy=busy,
    )


def make_pair_row(
    context: tuple[str, str, ResolvedInstance, int, str],
    out_a: ArmOutcome,
    out_b: ArmOutcome,
) -> dict[str, Any]:
    """Assemble one raw paired row from Arm A and Arm B outcomes.

    Args:
        context (tuple[str, str, ResolvedInstance, int, str]): Pair metadata tuple
            `(regime, contrast, inst, seed, order)`.
        out_a (ArmOutcome): Baseline arm result.
        out_b (ArmOutcome): Treatment arm result.

    Returns:
        dict[str, Any]: Row dictionary matching `RAW_FIELDS`.
    """
    regime, contrast, inst, seed, order = context
    gain = relative_gain(inst.family, out_a.objective, out_b.objective)
    time_r = (
        out_b.elapsed_s / out_a.elapsed_s
        if math.isfinite(out_a.elapsed_s)
        and out_a.elapsed_s > 0.0
        and math.isfinite(out_b.elapsed_s)
        else math.nan
    )
    eval_r = out_b.total_evals / out_a.total_evals if out_a.total_evals > 0 else math.nan
    busies = [v for v in (out_a.cpu_busy, out_b.cpu_busy) if math.isfinite(v)]
    max_busy = max(busies) if busies else math.nan
    flagged = math.isfinite(max_busy) and max_busy > LOAD_FLAG_LIMIT
    return {
        "regime": regime,
        "contrast": contrast,
        "family": inst.family,
        "instance": inst.label,
        "seed": seed,
        "order": order,
        "objective_a": out_a.objective,
        "objective_b": out_b.objective,
        "rel_gain": gain,
        "elapsed_a": out_a.elapsed_s,
        "elapsed_b": out_b.elapsed_s,
        "time_ratio": time_r,
        "evals_a": out_a.total_evals,
        "evals_b": out_b.total_evals,
        "eval_ratio": eval_r,
        "verified_a": out_a.verified,
        "verified_b": out_b.verified,
        "feasible_a": out_a.feasible,
        "feasible_b": out_b.feasible,
        "cpu_busy_a": out_a.cpu_busy,
        "cpu_busy_b": out_b.cpu_busy,
        "max_cpu_busy": max_busy,
        "load_flagged": flagged,
    }


def _run_block(
    binary: Path,
    regime: str,
    contrast: ContrastSpec,
    inst: ResolvedInstance,
    seeds: tuple[int, ...],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Run all paired seeds for one `(regime, contrast, instance)` block in balanced AB/BA order.

    Args:
        binary (Path): Path to `rko-paper-set`.
        regime (str): `fixed_eval` or `equal_wall`.
        contrast (ContrastSpec): Contrast definition.
        inst (ResolvedInstance): Verified instance.
        seeds (tuple[int, ...]): Seed tuple.
        rng (random.Random): Shared deterministic RNG for AB/BA ordering.

    Returns:
        list[dict[str, Any]]: Raw paired rows for this block.
    """
    schedule = randomized_order(len(seeds), rng)
    rows: list[dict[str, Any]] = []
    for pos in range(0, len(schedule), 2):
        first_arm, pair_idx = schedule[pos]
        second_arm, _ = schedule[pos + 1]
        seed = seeds[pair_idx]
        order = f"{first_arm}{second_arm}"
        cmd_a = build_command(binary, inst, contrast.arm_a, regime, seed)
        cmd_b = build_command(binary, inst, contrast.arm_b, regime, seed)
        if first_arm == "A":
            out_a = run_single(cmd_a)
            out_b = run_single(cmd_b)
        else:
            out_b = run_single(cmd_b)
            out_a = run_single(cmd_a)
        rows.append(make_pair_row((regime, contrast.name, inst, seed, order), out_a, out_b))
    return rows


def run_campaign(
    binary: Path,
    out_dir: Path,
    cache_dir: Path,
    protocol_commit: str,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> list[dict[str, Any]]:
    """Execute the full `#279` / `#246` campaign and write all CSV, SVG, and LaTeX artifacts.

    Args:
        binary (Path): Compiled `rko-paper-set` executable.
        out_dir (Path): Destination directory for campaign outputs.
        cache_dir (Path): Local cache for digest-verified instances.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.
        seeds (tuple[int, ...]): Paired seeds to execute.

    Returns:
        list[dict[str, Any]]: All recorded raw paired rows.
    """
    instances = resolve_instances(cache_dir)
    rng = random.Random(ORDER_SEED)
    raw_rows: list[dict[str, Any]] = []
    for regime in REGIMES:
        for contrast in CONTRASTS:
            for inst in instances:
                raw_rows.extend(_run_block(binary, regime, contrast, inst, seeds, rng))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw_pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RAW_FIELDS))
        writer.writeheader()
        writer.writerows(raw_rows)
    summaries = summarize_rows(raw_rows)
    write_artifacts(out_dir, summaries, raw_rows, host_provenance(), protocol_commit)
    return raw_rows


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the `#279` / `#246` campaign runner.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Run #279 / #246 NM exchange qualification.")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/rko-paper-set"))
    parser.add_argument("--protocol-commit", type=str, required=True)
    parser.add_argument("--seeds", type=int, default=len(DEFAULT_SEEDS))
    return parser.parse_args()


def main() -> None:
    """CLI entry point for running the `#279` / `#246` qualification campaign."""
    args = _parse_args()
    run_campaign(
        binary=args.binary,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        protocol_commit=args.protocol_commit,
        seeds=tuple(range(args.seeds)),
    )


if __name__ == "__main__":
    main()
