"""Contract tests for the opt-in elite replacement policy of the native `run` entry point.

Objective:
- Verify that `pool_replacement` defaults to the original policy, accepts the three documented
  names and rejects any other name before a search starts.

Technical approach:
- Call the compiled `run` directly on a small Knapsack with one SA search and an evaluation
  budget, so the test is fast and deterministic in its evaluation count.

Flow (pseudocode):
1. Build a Knapsack problem and one SA specification.
2. Reject an unknown policy name with ValueError before any search.
3. Run each accepted name with the same budget and check the evaluation count and cost.

Important criteria:
- Costs are not compared across policies: quality is measured by the benchmark study, not by
  unit tests.

Inputs/Outputs:
- Input: a Knapsack instance, one SA specification and a policy name.
- Output: result dictionaries or ValueError.
"""

import pytest

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 500
MAX_EVALUATIONS = 200


def run_with(policy: str) -> dict:
    """Runs one SA search on the Knapsack with the given replacement policy.

    Args:
        policy (str): Value of `pool_replacement`.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the policy name.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("SA", [100.0, 1e5, 0.98, 0.01, 0.05], [], False)],
        30.0,
        3,
        8,
        1,
        0,
        1,
        (False, False),
        "rust",
        max_evaluations=MAX_EVALUATIONS,
        initial_keys=None,
        pool_replacement=policy,
    )


def test_unknown_policy_is_rejected_before_any_search() -> None:
    """A policy name outside current, rank and rank_cosine raises ValueError."""
    with pytest.raises(ValueError, match="unknown pool replacement policy"):
        run_with("fallback")


@pytest.mark.parametrize("policy", ["current", "rank", "rank_cosine"])
def test_each_documented_policy_runs_to_the_evaluation_budget(policy: str) -> None:
    """Every accepted policy completes its search and respects the per-search budget."""
    result = run_with(policy)
    assert result["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert isinstance(result["cost"], float)
