"""Frozen arms, comparisons and protocol parameters of the upstream RKO C++ 3.0 study.

Objective:
- Hold every constant the study, the analysis and the report must agree on, so that the
  preregistered values live in exactly one place.

Technical approach:
- Arms are plain names; the comparisons are pairs of an arm and its reference. The `Protocol`
  record is frozen and validated at construction, so an inconsistent study cannot start.
- Arm order is rotated per seed so that each arm leads an equal share of the pairs.

Flow (pseudocode):
1. Define the arms, the reference arms and the comparisons that the decision rule reads.
2. Validate the protocol parameters at construction.
3. Rotate the arm order for a given paired seed.

Important criteria:
- Budgets must divide evenly among the workers, so that the per-search limit of the repository
  engines sums exactly to the global budget of the upstream build.
- The final decision budget must be one of the grid budgets.

Inputs/Outputs:
- Input: protocol overrides for tests, or the defaults that are the preregistered values.
- Output: `Protocol` records, arm tuples and the raw CSV field order.
"""

from __future__ import annotations

from dataclasses import dataclass

NATIVE_REFERENCE = "upstream_v3"
REPOSITORY_REFERENCE = "upstream_v3_repo_decoder"
ARMS = ("rko_main", "rko_v2_cpp", NATIVE_REFERENCE, REPOSITORY_REFERENCE)
COMPARISONS = (
    ("rko_main", NATIVE_REFERENCE),
    ("rko_v2_cpp", NATIVE_REFERENCE),
    ("rko_main", REPOSITORY_REFERENCE),
    ("rko_v2_cpp", REPOSITORY_REFERENCE),
)
UPSTREAM_DECODER = {NATIVE_REFERENCE: "native", REPOSITORY_REFERENCE: "repository"}
RAW_FIELDS = (
    "family",
    "instance",
    "size",
    "regime",
    "budget",
    "seed",
    "arm",
    "position",
    "exit_code",
    "wall_seconds",
    "user_seconds",
    "system_seconds",
    "max_rss_kib",
    "host_busy",
    "external_load",
    "clean",
    "evaluations",
    "refused",
    "first_evaluation_seconds",
    "objective",
    "quality",
    "feasible",
    "recomputed",
    "consistent",
    "binary_sha256",
)


@dataclass(frozen=True, slots=True)
class Protocol:
    """Frozen parameters of the preregistered study.

    Attributes:
        seeds (tuple[int, ...]): Paired seeds, one run per arm and seed.
        algorithms (tuple[str, ...]): Metaheuristics, one worker each, identical in all arms.
        budgets (tuple[int, ...]): Total evaluation budgets of the fixed-work grid.
        final_budget (int): Budget used for the fixed-work decision; must be in `budgets`.
        seconds (int): Wall-clock limit of the equal-time regime, in whole seconds.
        guard_seconds (int): Safety time limit of fixed-work runs; the budget ends them first.
        max_external_load (float): Largest share of host capacity used by other processes for an
            equal-time run to count; fixed-work runs are not affected by host load.
        margin (float): Non-inferiority tolerance as a fraction of quality.
        alpha (float): Two-sided significance level of the sign test.
        bootstrap_samples (int): Resamples of the bootstrap interval.
        bootstrap_seed (int): Seed of the bootstrap resampling.
    """

    seeds: tuple[int, ...] = tuple(range(1, 11))
    algorithms: tuple[str, ...] = ("BRKGA", "SA", "ILS", "VNS")
    budgets: tuple[int, ...] = (1000, 2000, 5000, 10000, 20000, 50000)
    final_budget: int = 20000
    seconds: int = 2
    guard_seconds: int = 60
    max_external_load: float = 0.25
    margin: float = 0.01
    alpha: float = 0.05
    bootstrap_samples: int = 5000
    bootstrap_seed: int = 230

    def __post_init__(self) -> None:
        """Validate that the protocol is internally consistent.

        Raises:
            ValueError: If the final budget is not part of the grid, a budget does not divide
                evenly among the workers, or a parameter is out of range.
        """
        _check_grid(self.final_budget, self.budgets, len(self.algorithms))
        _check_ranges(self.seeds, self.max_external_load, self.alpha, self.margin)


def arm_position(seed: int, arms: tuple[str, ...]) -> tuple[str, ...]:
    """Return the arm order of one pair, rotated so every arm leads an equal share of pairs.

    Args:
        seed (int): Paired seed; the rotation is `seed % len(arms)`.
        arms (tuple[str, ...]): Arms in their canonical order.

    Returns:
        tuple[str, ...]: The arms rotated to start at the position given by the seed.
    """
    shift = seed % len(arms)
    return arms[shift:] + arms[:shift]


def _check_grid(final_budget: int, budgets: tuple[int, ...], workers: int) -> None:
    """Check the budget grid against the decision budget and the worker count.

    Args:
        final_budget (int): Budget used for the fixed-work decision.
        budgets (tuple[int, ...]): Fixed-work budget grid.
        workers (int): Number of workers that must divide every budget.

    Raises:
        ValueError: If the decision budget is not in the grid or a budget is not divisible.
    """
    if final_budget not in budgets:
        raise ValueError("final_budget must belong to budgets")
    if any(budget % workers for budget in budgets):
        raise ValueError("every budget must divide evenly among the workers")


def _check_ranges(
    seeds: tuple[int, ...], max_external_load: float, alpha: float, margin: float
) -> None:
    """Check the seeds and the scalar protocol parameters.

    Args:
        seeds (tuple[int, ...]): Paired seeds, which must be distinct and positive.
        max_external_load (float): Admissible external load, in [0, 1].
        alpha (float): Significance level, in (0, 1).
        margin (float): Non-inferiority margin, in [0, 1).

    Raises:
        ValueError: If a seed repeats or is not positive, or a parameter is out of range.
    """
    if len(set(seeds)) != len(seeds) or 0 in seeds:
        raise ValueError("seeds must be distinct and positive")
    if not 0 <= max_external_load <= 1:
        raise ValueError("max_external_load must be in [0, 1]")
    if not 0 < alpha < 1 or not 0 <= margin < 1:
        raise ValueError("alpha must be in (0, 1) and margin in [0, 1)")
