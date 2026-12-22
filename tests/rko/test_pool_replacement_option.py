"""Contract tests for the opt-in elite replacement policy of the native `run` entry point.

Objective:
- Verify that `pool_replacement` defaults to the original policy, accepts the three documented
  names and rejects any other name before a search starts.
- Exercise the public solver with a seeded fixture that reads different pool survivors.

Technical approach:
- Call the compiled `run` directly on a small Knapsack with one SA search.
- Exercise implicit path relinking through `RKO.solve` on a bounded two-key problem.

Flow (pseudocode):
1. Build a Knapsack problem and one SA specification.
2. Reject an unknown policy name with ValueError before any search.
3. Run each accepted name with the same budget and check the evaluation count and cost.
4. Compare public-solver witnesses and evaluation counts under each replacement policy.

Important criteria:
- The two-key witnesses distinguish wired policies without making a quality claim.

Inputs/Outputs:
- Input: fixed problems, algorithm selections and policy names.
- Output: objective witnesses, work counts or configuration errors.
"""

import numpy as np
import pytest
from pathlib import Path
from rko_solver import RKO
from rko_solver.result import RKOResult
from typing import Literal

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
        (False, False, policy),
        "rust",
        max_evaluations=MAX_EVALUATIONS,
        initial_keys=None,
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


INITIAL_KEYS = [(0.0625, 0.0625), (0.125, 0.125), (0.75, 0.0), (0.0, 0.75), (0.5, 0.0)]


def relink_fixture(
    params_dir: Path,
    replacement: str | None,
    engine: Literal["rust", "python", "cpp", "auto"] = "rust",
) -> RKOResult:
    """Run a bounded relinking fixture with two different eviction candidates.

    Args:
        params_dir (Path): Directory for the run's settings.
        replacement (str | None): Optional replacement policy override.
        engine (Literal): Requested execution engine.

    Returns:
        RKOResult: Witness and evaluation accounting for the seeded run.

    Raises:
        ValueError: If the policy is unsupported by the selected engine.
        OSError: If the temporary settings cannot be written.
    """
    override = f'pool_replacement = "{replacement}"\n' if replacement is not None else ""
    (params_dir / "config.toml").write_text(
        f'[run]\ncontrol = 0\npool_size = 4\n{override}[active_metaheuristics]\nlist = ["IPR"]\n',
        encoding="utf-8",
    )

    def decode(keys: np.ndarray) -> tuple[float, float]:
        """Decode keys into two feasible coordinates.

        Args:
            keys (np.ndarray): Key vector supplied by the search.

        Returns:
            tuple[float, float]: Coordinate witness.
        """
        return float(keys[0]), float(keys[1])

    def objective(point: tuple[float, float]) -> float:
        """Score the decoded coordinates.

        Args:
            point (tuple[float, float]): Feasible coordinate witness.

        Returns:
            float: Linear cost to minimize.
        """
        return point[0] + 2.0 * point[1]

    (params_dir / "ipr.toml").write_text("[offline]\n", encoding="utf-8")
    return RKO(
        decode,
        objective,
        2,
        engine=engine,
        initial_keys=INITIAL_KEYS,
        params_dir=params_dir,
        n_jobs=1 if engine == "rust" else None,
        max_evaluations=9,
        random_state=3,
    ).solve(30.0)


@pytest.mark.parametrize(
    ("replacement", "expected_keys"),
    [
        (None, (0.125, 0.0)),
        ("current", (0.125, 0.0)),
        ("rank", (0.125, 0.0)),
        ("rank_cosine", (0.0, 0.0)),
    ],
)
def test_public_solver_relinks_pool_survivors_within_budget(
    tmp_path: Path, replacement: str | None, expected_keys: tuple[float, float]
) -> None:
    """Verify eviction wiring, feasible witnesses and deterministic bounded work.

    Args:
        tmp_path (Path): Directory for temporary settings.
        replacement (str | None): Explicit option or omitted legacy default.
        expected_keys (tuple[float, float]): Seeded result for the expected survivors.
    """
    first = relink_fixture(tmp_path, replacement)
    second = relink_fixture(tmp_path, replacement)
    assert first.keys == second.keys == expected_keys
    for result in (first, second):
        assert all(0.0 <= key < 1.0 for key in result.keys)
        assert result.cost == sum(
            key * weight for key, weight in zip(result.keys, (1, 2), strict=True)
        )
        assert result.searches[0].stop_reason == "max_evaluations"
        assert result.searches[0].n_evaluations == 9
        assert result.n_evaluations == 14


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_public_solver_refuses_policy_outside_rust(
    tmp_path: Path, engine: Literal["python", "cpp", "auto"]
) -> None:
    """Reject unsupported configurations rather than running the default policy.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (Literal): Requested engine without replacement policy support.
    """
    with pytest.raises(ValueError, match="pool_replacement.*only.*rust"):
        relink_fixture(tmp_path, "rank_cosine", engine)


def test_public_solver_refuses_unknown_policy(tmp_path: Path) -> None:
    """Reject unsupported policy names at the public configuration boundary.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    with pytest.raises(ValueError, match="pool_replacement.*must be"):
        relink_fixture(tmp_path, "fallback")


def test_nested_failure_cancels_remaining_searches() -> None:
    """Propagate a callback failure from relinking without running a second search."""
    calls = 0

    def score(keys: np.ndarray) -> float:
        """Fail on the first neighbor scored inside the relinking path.

        Args:
            keys (np.ndarray): Two coordinates to score.

        Returns:
            float: Linear cost before the injected failure.

        Raises:
            RuntimeError: On the eighth call, after five startup rows and two search rows.
        """
        nonlocal calls
        calls += 1
        if calls == 8:
            raise RuntimeError("relinking failed")
        return float(keys[0] + 2.0 * keys[1])

    problem = native.CallbackProblem(np.asarray, score, 2)
    with pytest.raises(RuntimeError, match="relinking failed"):
        native.run(
            problem,
            [("IPR", [], [], False), ("MultiStart", [], [], False)],
            30.0,
            3,
            4,
            1,
            flags=(False, False, "rank_cosine"),
            max_evaluations=9,
            initial_keys=INITIAL_KEYS,
        )
    assert calls == 8


def test_native_cpp_refuses_policy() -> None:
    """Reject unsupported C++ options before dispatch, even in builds without C++."""
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    with pytest.raises(ValueError, match="pool_replacement.*only.*Rust"):
        native.run(
            problem, [("IPR", [], [], False)], 1.0, 3, 4, flags=(False, False, "rank"), engine="cpp"
        )
