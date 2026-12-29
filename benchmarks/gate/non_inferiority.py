"""Paired bootstrap non-inferiority gate with Holm-Bonferroni family correction (#115).

Objective:
- Evaluate whether a candidate solver configuration is non-inferior to a baseline across
  Knapsack, ordering (TSP), constrained (MDKP), quadratic permutation (QAP), and multiple
  distinct continuous landscapes (Rastrigin, Ackley, Rosenbrock).

Technical approach:
- Computes paired cost differences `diff_i = candidate_i - baseline_i` (lower is better).
- Uses a deterministic paired bootstrap (default 2,000 resamples) to estimate the one-sided
  upper confidence bound and p-value against `effective_margin = max(margin * |med|, floor)`.
- Applies Holm-Bonferroni step-down correction across all evaluated families so aggregate gains
  never mask a material regression in an individual family.

Flow (pseudocode):
1. Validate equal evaluation counts and independent verification on every paired observation.
2. Compute per-family median baseline cost, effective margin, bootstrap upper bound and p-value.
3. Apply Holm-Bonferroni correction across families and pass only when every family passes.

Important criteria:
- Default selection preserves `("knapsack", "rastrigin")` when callers do not pass `--families`.
- Extended families (`tsp`, `mdkp`, `qap`, `ackley`, `rosenbrock`) are selectable individually
  or via `all`.

Inputs/Outputs:
- Input: per-family paired candidate/baseline records, margin, floor and alpha.
- Output: `GateVerdict` with per-family statistics and overall pass/fail status.
"""

from __future__ import annotations

import json
import random
import statistics
import subprocess
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_FAMILIES: tuple[str, ...] = ("knapsack", "rastrigin")
ALL_FAMILIES: tuple[str, ...] = (
    "knapsack",
    "rastrigin",
    "ackley",
    "rosenbrock",
    "tsp",
    "mdkp",
    "qap",
)


@dataclass(frozen=True, slots=True)
class FamilyOutcome:
    """Summarize the non-inferiority test for one problem family.

    Attributes:
        family (str): Family name.
        pairs (int): Number of paired observations.
        mean_diff (float): Mean `candidate - baseline` cost difference.
        upper_bound (float): Bootstrap `(1 - alpha_adj)` upper bound on `mean_diff`.
        effective_margin (float): Allowed non-inferiority margin `max(margin * |med|, floor)`.
        p_value (float): One-sided bootstrap p-value for `mean_diff > effective_margin`.
        holm_threshold (float): Holm-Bonferroni adjusted significance level for this family.
        passed (bool): Whether `upper_bound <= effective_margin` and Holm check passed.
    """

    family: str
    pairs: int
    mean_diff: float
    upper_bound: float
    effective_margin: float
    p_value: float
    holm_threshold: float
    passed: bool


@dataclass(frozen=True, slots=True)
class GateVerdict:
    """Aggregate multi-family non-inferiority gate verdict.

    Attributes:
        passed (bool): True iff every evaluated family passed non-inferiority.
        alpha (float): Family-wise significance level.
        families (tuple[FamilyOutcome, ...]): Per-family outcomes in input order.
    """

    passed: bool
    alpha: float
    families: tuple[FamilyOutcome, ...]


def resolve_families(spec: str | None) -> tuple[str, ...]:
    """Parse a comma-separated family list, preserving the two-family default when omitted.

    Args:
        spec (str | None): `None` for default, `"all"` for all 7 families, or comma-separated names.

    Returns:
        tuple[str, ...]: Validated tuple of family names.

    Raises:
        ValueError: If any requested family name is unknown or the list is empty.
    """
    if spec is None or not spec.strip():
        return DEFAULT_FAMILIES
    if spec.strip().lower() == "all":
        return ALL_FAMILIES
    chosen = tuple(part.strip().lower() for part in spec.split(",") if part.strip())
    if not chosen:
        raise ValueError("family list cannot be empty")
    unknown = [name for name in chosen if name not in ALL_FAMILIES]
    if unknown:
        raise ValueError(f"unknown gate families: {', '.join(unknown)}")
    return chosen


def evaluate_non_inferiority(
    paired_costs: Mapping[str, Sequence[tuple[float, float]]],
    margin: float = 0.02,
    floors: Mapping[str, float] | None = None,
    alpha: float = 0.05,
    resamples: int = 2000,
    seed: int = 20261121,
) -> GateVerdict:
    """Run paired bootstrap non-inferiority with Holm-Bonferroni correction across families.

    Args:
        paired_costs (Mapping[str, Sequence[tuple[float, float]]]): Per-family candidate/baseline
            cost pairs (lower cost is better).
        margin (float): Relative tolerance multiplied by `abs(median(baseline))`.
        floors (Mapping[str, float] | None): Optional additive margin floor per family.
        alpha (float): Family-wise significance level in `(0, 1)`.
        resamples (int): Number of deterministic bootstrap resamples.
        seed (int): Deterministic RNG seed for bootstrap resampling.

    Returns:
        GateVerdict: Overall verdict and per-family statistics.

    Raises:
        ValueError: If `paired_costs` is empty, any family has no pairs, or `alpha` is invalid.
    """
    if not paired_costs:
        raise ValueError("paired_costs must contain at least one family")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    floor_map = {} if floors is None else dict(floors)
    rng = random.Random(seed)
    raw: list[tuple[str, int, float, float, float, list[float]]] = []
    for family, pairs in paired_costs.items():
        if not pairs:
            raise ValueError(f"family '{family}' has no paired observations")
        diffs = [cand - base for cand, base in pairs]
        base_median = abs(statistics.median(base for _, base in pairs))
        eff_margin = max(margin * base_median, floor_map.get(family, 0.0))
        mean_diff = statistics.fmean(diffs)
        n = len(diffs)
        boot_means = sorted(
            statistics.fmean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(resamples)
        )
        exceeds = sum(1 for val in boot_means if val > eff_margin)
        p_val = (exceeds + 1) / (resamples + 1)
        raw.append((family, n, mean_diff, eff_margin, p_val, boot_means))

    order = sorted(range(len(raw)), key=lambda idx: raw[idx][4])
    m = len(raw)
    holm_thresholds = [0.0] * m
    for rank, idx in enumerate(order):
        holm_thresholds[idx] = alpha / (m - rank)

    outcomes: list[FamilyOutcome] = []
    for idx, (family, n, mean_diff, eff_margin, p_val, boot_means) in enumerate(raw):
        adj_alpha = holm_thresholds[idx]
        q_idx = min(resamples - 1, max(0, int((1.0 - adj_alpha) * resamples)))
        upper_bound = boot_means[q_idx]
        passed = upper_bound <= eff_margin
        outcomes.append(
            FamilyOutcome(
                family=family,
                pairs=n,
                mean_diff=mean_diff,
                upper_bound=upper_bound,
                effective_margin=eff_margin,
                p_value=p_val,
                holm_threshold=adj_alpha,
                passed=passed,
            )
        )
    return GateVerdict(
        passed=all(item.passed for item in outcomes),
        alpha=alpha,
        families=tuple(outcomes),
    )


def run_gate_cell(
    binary: Path,
    family: str,
    cohort: str,
    index: int,
    mode: str,
    evaluations: int,
    seed: int,
) -> dict[str, Any]:
    """Run one native `rko-gate solve` cell and enforce independent witness verification.

    Args:
        binary (Path): Path to compiled `rko-gate` executable.
        family (str): One of `ALL_FAMILIES`.
        cohort (str): `calibration`, `test`, or `confirmation`.
        index (int): 0-based instance index inside the cohort.
        mode (str): `brkga_ils`, `default`, or `multistart`.
        evaluations (int): Total evaluation budget.
        seed (int): Solver RNG seed.

    Returns:
        dict[str, Any]: Parsed JSON output document.

    Raises:
        RuntimeError: If the executable fails or returns an unverified result.
    """
    cmd = [
        str(binary),
        "solve",
        "--family",
        family,
        "--cohort",
        cohort,
        "--index",
        str(index),
        "--mode",
        mode,
        "--evaluations",
        str(evaluations),
        "--seed",
        str(seed),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"rko-gate failed ({done.returncode}): {done.stderr.strip()}")
    payload: dict[str, Any] = json.loads(done.stdout)
    if not payload.get("verified", False):
        raise RuntimeError(f"rko-gate returned unverified result: {payload}")
    return payload
