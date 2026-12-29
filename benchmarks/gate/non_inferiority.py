"""Paired bootstrap non-inferiority statistics with a Holm step-down across families (#115).

Objective:
- Decide, per problem family, whether the candidate's paired cost difference stays below a margin
  fixed before the trials, without aggregate gains masking a regression in one family.

Technical approach:
- One paired difference `candidate - baseline` per instance (lower cost is better), so the
  bootstrap unit is the instance and repeated seeds of one instance are collapsed by the caller.
- A deterministic percentile bootstrap over instances gives a one-sided p-value for the null
  hypothesis `mean difference >= margin` and the matching upper confidence bound.
- Holm step-down over the families: after the first family that is not rejected, every family
  with a larger p-value also fails. The gate passes only when every family passes, an
  intersection-union test that would already control the false-pass rate without correction; Holm
  is kept because issue 115 requires it and can only make the gate stricter.

Flow (pseudocode):
1. Freeze each margin as `max(fraction * |median baseline cost|, floor)`.
2. Per family, resample instances and count resample means at or above the margin.
3. Order the p-values, apply the step-down thresholds and report every family.

Important criteria:
- Margins are strictly positive, so identical arms pass and a zero-width test is refused.
- Each family draws from its own seeded generator, so a verdict does not depend on which other
  families were selected (only its Holm threshold does).

Inputs/Outputs:
- Input: per-family paired differences and margins, alpha, resample count and seed.
- Output: `GateVerdict` with per-family statistics and the overall result.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass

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
PAPER_FAMILIES: tuple[str, ...] = ("paper-tsp", "paper-mdkp", "paper-qap")
MIN_INSTANCES = 15
RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261121


@dataclass(frozen=True, slots=True)
class FamilyOutcome:
    """Summarize the non-inferiority test of one problem family.

    Attributes:
        family (str): Family name.
        pairs (int): Number of paired instances.
        mean_diff (float): Mean `candidate - baseline` difference.
        upper_bound (float): Bootstrap upper bound of the mean at the family's Holm level.
        margin (float): Allowed difference, frozen before the trials.
        p_value (float): One-sided bootstrap p-value for `mean difference >= margin`.
        holm_threshold (float): Significance level of this family in the step-down.
        passed (bool): Whether the family was shown non-inferior.
    """

    family: str
    pairs: int
    mean_diff: float
    upper_bound: float
    margin: float
    p_value: float
    holm_threshold: float
    passed: bool


@dataclass(frozen=True, slots=True)
class GateVerdict:
    """Aggregate multi-family verdict.

    Attributes:
        passed (bool): True only when every family passed.
        alpha (float): Family-wise significance level.
        families (tuple[FamilyOutcome, ...]): Per-family outcomes in input order.
    """

    passed: bool
    alpha: float
    families: tuple[FamilyOutcome, ...]


def resolve_families(spec: str | None) -> tuple[str, ...]:
    """Parse a comma-separated family list, keeping the two-family default when omitted.

    Args:
        spec (str | None): None for the default, "all" for the seven generated families, or
            comma-separated names, which may include the public `paper-*` families.

    Returns:
        tuple[str, ...]: Validated family names without repetitions.

    Raises:
        ValueError: If a name is unknown or repeated, or the list is empty.
    """
    if spec is None or not spec.strip():
        return DEFAULT_FAMILIES
    if spec.strip().lower() == "all":
        return ALL_FAMILIES
    chosen = tuple(part.strip().lower() for part in spec.split(",") if part.strip())
    if not chosen:
        raise ValueError("family list cannot be empty")
    unknown = [name for name in chosen if name not in ALL_FAMILIES + PAPER_FAMILIES]
    if unknown:
        raise ValueError(f"unknown gate families: {', '.join(unknown)}")
    if len(set(chosen)) != len(chosen):
        raise ValueError("a gate family is listed twice")
    return chosen


def freeze_margin(baseline_costs: Sequence[float], fraction: float, floor: float) -> float:
    """Turn the margin rule into an absolute margin from baseline costs only.

    Args:
        baseline_costs (Sequence[float]): Baseline costs of the calibration instances.
        fraction (float): Relative tolerance applied to `|median cost|`.
        floor (float): Smallest margin, in cost units, for medians near zero.

    Returns:
        float: `max(fraction * |median|, floor)`.

    Raises:
        ValueError: If there are no costs, or the fraction or floor cannot give a positive margin.
    """
    if not baseline_costs:
        raise ValueError("a margin needs at least one baseline cost")
    if not (math.isfinite(fraction) and fraction >= 0.0 and math.isfinite(floor) and floor > 0.0):
        raise ValueError("the margin fraction must be >= 0 and the floor > 0")
    return max(fraction * abs(statistics.median(baseline_costs)), floor)


def evaluate_non_inferiority(
    differences: Mapping[str, Sequence[float]],
    margins: Mapping[str, float],
    alpha: float = 0.05,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> GateVerdict:
    """Test every family against its margin and apply the Holm step-down.

    Args:
        differences (Mapping[str, Sequence[float]]): Per-family `candidate - baseline`
            differences, one per instance.
        margins (Mapping[str, float]): Positive margin of every family.
        alpha (float): Family-wise significance level in `(0, 1)`.
        resamples (int): Number of bootstrap resamples.
        seed (int): Seed of the bootstrap.

    Returns:
        GateVerdict: Overall verdict and per-family statistics.

    Raises:
        ValueError: If there is no family, a family has no or non-finite differences, a margin is
            not positive or alpha is invalid.
    """
    if not differences:
        raise ValueError("differences must contain at least one family")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    draws: dict[str, list[float]] = {}
    p_values: dict[str, float] = {}
    for family, diffs in differences.items():
        if not diffs or not all(math.isfinite(value) for value in diffs):
            raise ValueError(f"family '{family}' needs finite paired differences")
        if not margins[family] > 0.0:
            raise ValueError(f"family '{family}' needs a positive margin")
        rng = random.Random(f"{seed}:{family}")
        draws[family] = sorted(
            statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples)
        )
        reached = sum(1 for mean in draws[family] if mean >= margins[family])
        p_values[family] = (reached + 1) / (resamples + 1)

    thresholds: dict[str, float] = {}
    rejected: dict[str, bool] = {}
    still_rejecting = True
    for rank, family in enumerate(sorted(p_values, key=p_values.__getitem__)):
        thresholds[family] = alpha / (len(p_values) - rank)
        still_rejecting = still_rejecting and p_values[family] <= thresholds[family]
        rejected[family] = still_rejecting

    outcomes = tuple(
        FamilyOutcome(
            family=family,
            pairs=len(diffs),
            mean_diff=statistics.fmean(diffs),
            upper_bound=draws[family][
                min(resamples - 1, math.ceil((1.0 - thresholds[family]) * resamples))
            ],
            margin=margins[family],
            p_value=p_values[family],
            holm_threshold=thresholds[family],
            passed=rejected[family],
        )
        for family, diffs in differences.items()
    )
    return GateVerdict(all(item.passed for item in outcomes), alpha, outcomes)
