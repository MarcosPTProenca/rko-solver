"""Contract tests for the opt-in prefill collision policy of the native `run` entry point.

Objective:
- Verify that the fourth element of the flags tuple selects the prefill collision policy,
  that `keep` is the default, that unknown names and `v3` without `prefill` are rejected, and
  that the initialization report counts the collision work inside its evaluations.

Technical approach:
- Call the compiled `run` on a small Knapsack with one SA search and a global evaluation budget,
  so each case is fast and its evaluation count is deterministic.

Flow (pseudocode):
1. Reject an unknown collision name and `v3` without prefill with ValueError before any search.
2. Run `v3` with prefill and check the report: collision evaluations are part of the total.
3. Run the default flags and check that no collision work is reported.

Important criteria:
- Quality is not compared here; the benchmark study is the place for that.

Inputs/Outputs:
- Input: a Knapsack instance, one SA specification, flags tuples.
- Output: result dictionaries or ValueError.
"""

import pytest

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 500
MAX_EVALUATIONS = 200
POOL_SIZE = 8


def run_with(flags: tuple) -> dict:
    """Runs one SA search on the Knapsack with the given flags tuple.

    Args:
        flags (tuple): Run flags `(prefill, progress_schedule, replacement, collision)`.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the flags.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("SA", [100.0, 1e5, 0.98, 0.01, 0.05], [], False)],
        30.0,
        3,
        POOL_SIZE,
        1,
        0,
        1,
        flags,
        "rust",
        max_evaluations=MAX_EVALUATIONS,
        initial_keys=None,
    )


def test_unknown_collision_policy_is_rejected() -> None:
    """A collision name outside keep and v3 raises ValueError before any search."""
    with pytest.raises(ValueError, match="unknown prefill collision policy"):
        run_with((True, False, "current", "perturb"))


def test_v3_collision_policy_requires_prefill() -> None:
    """The v3 collision policy without prefill is rejected as an unsupported configuration."""
    with pytest.raises(ValueError, match="requires prefill"):
        run_with((False, False, "current", "v3"))


def test_v3_collision_work_is_part_of_the_initialization_evaluations() -> None:
    """The prefill report separates collision re-evaluations from the random evaluations."""
    result = run_with((True, False, "current", "v3"))
    initialization = result["initialization"]
    assert initialization["collisions"] >= 0
    assert initialization["collision_evaluations"] >= 0
    assert initialization["evaluations"] == POOL_SIZE + initialization["collision_evaluations"]


def test_default_collision_policy_reports_no_collision_work() -> None:
    """Omitting the fourth element keeps the original prefill, with zero collision work."""
    result = run_with((True, False, "current"))
    initialization = result["initialization"]
    assert initialization["collisions"] == 0
    assert initialization["collision_evaluations"] == 0
    assert initialization["evaluations"] == POOL_SIZE
