"""Paired campaign runner for the #279 / #248 differential evolution qualification.

Objective:
- Run the preregistered 720-pair campaign that compares DE selection and refinement variants
  with greedy DE, and greedy DE with single BRKGA and single PSO, on the #178 paper set.

Technical approach:
- Resolves digest-verified instances through `benchmarks.paper_set.catalog`, runs balanced
  AB/BA pairs back-to-back with `/proc/stat` CPU sampling and records every run, including
  failures, with evaluations and elapsed time from the `rko-paper-set` JSON.

Flow (pseudocode):
1. Parse flags (`--binary`, `--out-dir`, `--cache-dir`, `--protocol-commit`, `--seeds`,
   `--instances`).
2. Resolve the cohort instances.
3. For each regime, contrast and instance, draw the AB/BA order and run both arms per seed.
4. Write `raw_pairs.csv` and the report artifacts.

Important criteria:
- A non-zero exit, missing output or unparsable JSON yields a failed row, never an exception.
- `randomized_order` receives the integer pair count.
- Each arm is a `--mode single:<algo>` run with optional DE option flags.
- `CampaignDesign` carries the contrasts, order seed and report wording, so other
  single-search qualifications (the #249 ACOR study) reuse this runner unchanged.

Inputs/Outputs:
- Input: `rko-paper-set` binary, output directory, instance cache and protocol commit.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
from benchmarks.de_variants.report import DE_TEXT
from benchmarks.de_variants.report import ReportText
from benchmarks.de_variants.report import relative_gain
from benchmarks.de_variants.report import write_artifacts
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.load import LoadSampler
from benchmarks.measurement.paired import randomized_order
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ORDER_SEED = 248279
DEFAULT_SEEDS = 10
TOTAL_EVALUATIONS = 10_000
TIME_LIMIT_SECONDS = 0.1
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

REGIMES = ("fixed_eval", "equal_wall")

GREEDY_DE: tuple[str, ...] = ("single:de",)

CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("metropolis_vs_greedy", GREEDY_DE, ("single:de", "--de-metropolis", "on")),
    ("refinement_vs_greedy", GREEDY_DE, ("single:de", "--de-refinement", "on")),
    ("de_vs_brkga", ("single:brkga",), GREEDY_DE),
    ("de_vs_pso", ("single:pso",), GREEDY_DE),
)


@dataclass(frozen=True)
class CampaignDesign:
    """Preregistered contrasts, order seed and report wording of one campaign.

    Attributes:
        contrasts (tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]): Contrast name,
            Arm A and Arm B definitions (`--mode` value followed by flag and value pairs).
        order_seed (int): Seed of the shared AB/BA order generator.
        text (ReportText): Study-specific report wording.
    """

    contrasts: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]
    order_seed: int
    text: ReportText


DE_DESIGN = CampaignDesign(CONTRASTS, ORDER_SEED, DE_TEXT)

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
)


@dataclass(frozen=True)
class ResolvedInstance:
    """Digest-verified instance ready for the native driver.

    Attributes:
        family (str): `tsp`, `mdkp` or `qap`.
        label (str): Instance label used in reports.
        path (Path): Verified local file.
        index (int): Sub-instance index inside multi-instance files.
    """

    family: str
    label: str
    path: Path
    index: int


@dataclass(frozen=True)
class ArmOutcome:
    """Result of one solver run; failed runs carry NaN objective and `verified=False`.

    Attributes:
        objective (float): Independent objective value.
        elapsed_s (float): Solver elapsed seconds.
        total_evals (int): Total evaluations.
        verified (bool): Whether independent verification succeeded.
        feasible (bool): Whether the incumbent is feasible.
        cpu_busy (float): Mean CPU busy fraction sampled during the run.
    """

    objective: float
    elapsed_s: float
    total_evals: int
    verified: bool
    feasible: bool
    cpu_busy: float


def resolve_instances(cache_dir: Path, labels: set[str] | None = None) -> list[ResolvedInstance]:
    """Resolve and digest-verify the cohort instances.

    Args:
        cache_dir (Path): Cache directory for verified instance files.
        labels (set[str] | None): Optional subset of instance labels, for smoke runs.

    Returns:
        list[ResolvedInstance]: Verified instances in protocol order.

    Raises:
        KeyError: If a cohort source is missing from the catalog.
    """
    sources = {(src.family, src.name): src for src in all_sources(("tsp", "mdkp", "qap"))}
    return [
        ResolvedInstance(family, label, verify_or_fetch(sources[(family, name)], cache_dir), index)
        for family, label, name, index in COHORT
        if labels is None or label in labels
    ]


def build_command(
    binary: Path, instance: ResolvedInstance, arm: tuple[str, ...], regime: str, seed: int
) -> list[str]:
    """Build the `rko-paper-set solve` command for one arm.

    Args:
        binary (Path): `rko-paper-set` executable.
        instance (ResolvedInstance): Target instance.
        arm (tuple[str, ...]): `--mode` value followed by optional flag and value pairs.
        regime (str): `fixed_eval`, `capped` or `equal_wall`.
        seed (int): Solver seed.

    Returns:
        list[str]: Subprocess arguments.
    """
    command = [
        str(binary),
        "solve",
        "--family",
        instance.family,
        "--instance",
        str(instance.path),
        "--index",
        str(instance.index),
        "--mode",
        arm[0],
        *arm[1:],
        "--pool-size",
        str(POOL_SIZE),
        "--seed",
        str(seed),
        "--threads",
        "1",
    ]
    if regime == "fixed_eval":
        command += ["--total-evaluations", str(TOTAL_EVALUATIONS)]
    else:
        command += ["--time-limit", str(TIME_LIMIT_SECONDS)]
    return command


def run_single(command: list[str]) -> ArmOutcome:
    """Run one solver invocation under CPU sampling and never raise on solver failure.

    Args:
        command (list[str]): Subprocess arguments.

    Returns:
        ArmOutcome: Parsed result, or a failed record with NaN objective.
    """
    with LoadSampler() as sampler:
        proc = subprocess.run(command, text=True, capture_output=True, check=False)
    raw_busy = sampler.summary().get("busy_mean")
    busy = float(raw_busy) if raw_busy is not None else math.nan
    failed = ArmOutcome(math.nan, math.nan, 0, False, False, busy)
    if proc.returncode != 0 or not proc.stdout.strip():
        return failed
    try:
        payload = json.loads(proc.stdout)
        return ArmOutcome(
            objective=float(payload["best_objective"]),
            elapsed_s=float(payload["elapsed_s"]),
            total_evals=int(payload["evaluations"]["total"]),
            verified=bool(payload["verified"]),
            feasible=bool(payload["feasible"]),
            cpu_busy=busy,
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return failed


def _ratio(numerator: float, denominator: float) -> float:
    """Divide two finite positive quantities, or return NaN.

    Args:
        numerator (float): Arm B quantity.
        denominator (float): Arm A quantity.

    Returns:
        float: Ratio B/A, or NaN when either side is unusable.
    """
    if math.isfinite(numerator) and math.isfinite(denominator) and denominator > 0:
        return numerator / denominator
    return math.nan


def make_pair_row(
    context: tuple[str, str, ResolvedInstance, int, str], out_a: ArmOutcome, out_b: ArmOutcome
) -> dict[str, Any]:
    """Assemble one raw row from the two arm outcomes.

    Args:
        context (tuple[str, str, ResolvedInstance, int, str]): Regime, contrast, instance,
            seed and execution order.
        out_a (ArmOutcome): Reference arm.
        out_b (ArmOutcome): Candidate arm.

    Returns:
        dict[str, Any]: Row matching `RAW_FIELDS`.
    """
    regime, contrast, instance, seed, order = context
    busies = [value for value in (out_a.cpu_busy, out_b.cpu_busy) if math.isfinite(value)]
    return {
        "regime": regime,
        "contrast": contrast,
        "family": instance.family,
        "instance": instance.label,
        "seed": seed,
        "order": order,
        "objective_a": out_a.objective,
        "objective_b": out_b.objective,
        "rel_gain": relative_gain(instance.family, out_a.objective, out_b.objective),
        "elapsed_a": out_a.elapsed_s,
        "elapsed_b": out_b.elapsed_s,
        "time_ratio": _ratio(out_b.elapsed_s, out_a.elapsed_s),
        "evals_a": out_a.total_evals,
        "evals_b": out_b.total_evals,
        "eval_ratio": _ratio(float(out_b.total_evals), float(out_a.total_evals)),
        "verified_a": out_a.verified,
        "verified_b": out_b.verified,
        "feasible_a": out_a.feasible,
        "feasible_b": out_b.feasible,
        "cpu_busy_a": out_a.cpu_busy,
        "cpu_busy_b": out_b.cpu_busy,
        "max_cpu_busy": max(busies) if busies else math.nan,
    }


def run_block(
    binary: Path,
    block: tuple[str, str, tuple[tuple[str, ...], tuple[str, ...]], ResolvedInstance],
    seeds: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Run every paired seed of one `(regime, contrast, instance)` block in AB/BA order.

    Args:
        binary (Path): `rko-paper-set` executable.
        block (tuple[str, str, tuple[tuple[str, ...], tuple[str, ...]], ResolvedInstance]):
            Regime, contrast, the two arm definitions and instance.
        seeds (int): Number of paired seeds, seeds `0..seeds-1`.
        rng (random.Random): Shared order generator.

    Returns:
        list[dict[str, Any]]: One raw row per seed.
    """
    regime, contrast, (arm_a, arm_b), instance = block
    schedule = randomized_order(seeds, rng)
    rows = []
    for position in range(0, len(schedule), 2):
        first, seed = schedule[position]
        command_a = build_command(binary, instance, arm_a, regime, seed)
        command_b = build_command(binary, instance, arm_b, regime, seed)
        if first == "A":
            out_a, out_b = run_single(command_a), run_single(command_b)
        else:
            out_b, out_a = run_single(command_b), run_single(command_a)
        order = "AB" if first == "A" else "BA"
        rows.append(make_pair_row((regime, contrast, instance, seed, order), out_a, out_b))
    return rows


def run_campaign(
    binary: Path,
    out_dir: Path,
    cache_dir: Path,
    protocol_commit: str,
    selection: tuple[int, set[str] | None] = (DEFAULT_SEEDS, None),
    design: CampaignDesign = DE_DESIGN,
) -> list[dict[str, Any]]:
    """Run the campaign and write every artifact.

    Args:
        binary (Path): `rko-paper-set` executable.
        out_dir (Path): Output directory.
        cache_dir (Path): Instance cache directory.
        protocol_commit (str): Git hash of the preregistered protocol commit.
        selection (tuple[int, set[str] | None]): Seed count and optional instance subset.
        design (CampaignDesign): Contrasts, order seed and report wording.

    Returns:
        list[dict[str, Any]]: All raw rows.
    """
    seeds, labels = selection
    instances = resolve_instances(cache_dir, labels)
    rng = random.Random(design.order_seed)
    rows: list[dict[str, Any]] = []
    for regime in REGIMES:
        for contrast, arm_a, arm_b in design.contrasts:
            for instance in instances:
                block = (regime, contrast, (arm_a, arm_b), instance)
                rows.extend(run_block(binary, block, seeds, rng))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw_pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RAW_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    write_artifacts(out_dir, rows, host_provenance(), protocol_commit, design.text)
    return rows


def main(
    design: CampaignDesign = DE_DESIGN, description: str = "Run the #279 / #248 DE campaign."
) -> None:
    """Parse command-line flags and run the campaign.

    Args:
        design (CampaignDesign): Contrasts, order seed and report wording.
        description (str): Command-line help description.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/rko-paper-set"))
    parser.add_argument("--protocol-commit", required=True)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--instances", nargs="*", default=None)
    args = parser.parse_args()
    labels = set(args.instances) if args.instances else None
    run_campaign(
        args.binary,
        args.out_dir,
        args.cache_dir,
        args.protocol_commit,
        (args.seeds, labels),
        design,
    )


if __name__ == "__main__":
    main()
