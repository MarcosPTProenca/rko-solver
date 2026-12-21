"""Verify the experimental adjacent action space through the public solver.

Objective:
- Protect the adaptive Rust solve path, exact evaluation limits and legacy default.

Technical approach:
- Load a small parameter grid from real configuration files and count objective calls.
- Check the returned knapsack witness independently of the engine's scoring callback.

Flow (pseudocode):
1. Solve with the adjacent option at an initial local-search cap and a larger search cap.
2. Repeat each run with the same seed and independently check feasibility and profit.
3. Fail inside local search, distinguish adjacent from legacy policy in a fixed fixture,
   and check that the Python engine refuses the adjacent option.

Important criteria:
- One worker, no pool prefill, and fixed evaluation limits make the fixture repeatable.

Inputs/Outputs:
- Input: temporary parameter files, knapsack callbacks and evaluation caps.
- Output: assertions on witnesses, objective-call counts, stop reasons and errors.
"""

from __future__ import annotations

import numpy as np
import pytest
from collections.abc import Callable
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver import RKOResult

PROFITS = np.array([10, 47, 84, 30, 67, 13, 50, 87])
WEIGHTS = np.array([5, 11, 17, 23, 29, 35, 41, 47])
CAPACITY = 120


def decode(keys: np.ndarray) -> np.ndarray:
    """Convert random keys to a knapsack selection.

    Args:
        keys (np.ndarray): Random keys in item order.

    Returns:
        np.ndarray: Boolean mask selecting keys above one half.
    """
    return np.asarray(keys) > 0.5


def cost(selection: np.ndarray) -> float:
    """Score a selection with negative profit and an excess-weight penalty.

    Args:
        selection (np.ndarray): Boolean item mask.

    Returns:
        float: Penalized cost to minimize.
    """
    return float(1000 * max(0, int(selection @ WEIGHTS) - CAPACITY) - int(selection @ PROFITS))


@pytest.fixture
def params_dir(tmp_path: Path) -> Path:
    """Create a small adaptive grid with a singleton and invalid combinations.

    Args:
        tmp_path (Path): Temporary test directory.

    Returns:
        Path: Directory containing the algorithm parameters.

    Raises:
        OSError: If the parameter file cannot be written.
    """
    (tmp_path / "ils.toml").write_text(
        "[offline]\nbeta_min = 0.10\nbeta_max = 0.20\n"
        "[online]\nbeta_min = [0.10, 0.15, 0.20, 0.25]\nbeta_max = [0.20]\n",
        encoding="utf-8",
    )
    return tmp_path


def configure(params_dir: Path, action_space: str | None) -> None:
    """Write the run configuration, omitting the policy when testing the default.

    Args:
        params_dir (Path): Temporary parameter directory.
        action_space (str | None): Policy name, or None to omit the key.

    Raises:
        OSError: If the configuration file cannot be written.
    """
    policy = f'action_space = "{action_space}"\n' if action_space else ""
    (params_dir / "config.toml").write_text(
        "[run]\ncontrol = 1\npool_size = 3\nprogress_schedule = true\n"
        f'{policy}[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )


def solve(
    params_dir: Path,
    engine: str = "rust",
    evaluations: int = 400,
    objective: Callable[[np.ndarray], float] = cost,
) -> RKOResult:
    """Run one seeded adaptive knapsack search through the public entry point.

    Args:
        params_dir (Path): Parameter and run configuration directory.
        engine (str): Engine to dispatch.
        evaluations (int): Exact search evaluation cap.
        objective (Callable[[np.ndarray], float]): Scoring callback.

    Returns:
        RKOResult: Solve result with the incumbent and evaluation metadata.

    Raises:
        ValueError: If the chosen engine does not support the action policy.
        RuntimeError: If the objective callback signals a failure.
    """
    return RKO(
        Callbacks(decode, objective, len(PROFITS)),
        params_dir=params_dir,
        max_evaluations=evaluations,
        random_state=3,
        engine=engine,
        execution="sequential" if engine == "python" else None,
        n_jobs=1 if engine == "rust" else None,
    ).solve(120.0)


@pytest.mark.parametrize("evaluations", [2, 400], ids=["nested-budget", "adaptive-smoke"])
def test_adjacent_rust_solve_is_reproducible_and_independently_scored(
    params_dir: Path, evaluations: int
) -> None:
    """Check nested and whole-solve work caps, replay and the knapsack witness.

    Args:
        params_dir (Path): Temporary parameter directory.
        evaluations (int): Cap applied inside initial local search or later adaptive search.
    """
    configure(params_dir, "adjacent")
    calls = 0

    def counted(selection: np.ndarray) -> float:
        """Count objective calls separately from the solver's reports.

        Args:
            selection (np.ndarray): Candidate item mask.

        Returns:
            float: Penalized cost to minimize.
        """
        nonlocal calls
        calls += 1
        return cost(selection)

    first = solve(params_dir, evaluations=evaluations, objective=counted)
    assert calls == first.n_evaluations == first.searches[0].n_evaluations == evaluations
    assert first.stop_reason == "max_evaluations"
    second = solve(params_dir, evaluations=evaluations, objective=counted)
    assert calls == 2 * evaluations
    assert second.n_evaluations == evaluations
    assert second.cost == first.cost
    np.testing.assert_array_equal(second.keys, first.keys)
    selected = [index for index, key in enumerate(first.keys) if key > 0.5]
    assert sum(WEIGHTS[index] for index in selected) <= CAPACITY
    assert first.cost == -sum(PROFITS[index] for index in selected)


def test_adjacent_rust_solve_stops_after_a_nested_callback_failure(params_dir: Path) -> None:
    """Propagate a local-search failure without evaluating another candidate.

    Args:
        params_dir (Path): Temporary parameter directory.
    """
    configure(params_dir, "adjacent")
    calls = 0

    def fail_inside_local_search(selection: np.ndarray) -> float:
        """Fail on the first nested objective call after initial scoring.

        Args:
            selection (np.ndarray): Candidate item mask.

        Returns:
            float: Penalized cost of candidates before the failure.

        Raises:
            RuntimeError: On the second evaluation, inside local search.
        """
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("nested objective failed")
        return cost(selection)

    with pytest.raises(RuntimeError, match="nested objective failed"):
        solve(params_dir, objective=fail_inside_local_search)
    assert calls == 2


def test_only_adjacent_changes_the_seeded_legacy_result(params_dir: Path) -> None:
    """Detect silent fallback to the legacy policy on this fixed fixture.

    Args:
        params_dir (Path): Temporary parameter directory.
    """
    configure(params_dir, None)
    default = solve(params_dir)
    configure(params_dir, "unrestricted")
    explicit = solve(params_dir)
    assert default.n_evaluations == explicit.n_evaluations == 400
    assert default.cost == explicit.cost
    np.testing.assert_array_equal(default.keys, explicit.keys)
    configure(params_dir, "adjacent")
    adjacent = solve(params_dir)
    assert adjacent.n_evaluations == explicit.n_evaluations
    assert not np.array_equal(adjacent.keys, explicit.keys)


def test_adjacent_is_refused_by_the_python_engine(params_dir: Path) -> None:
    """Refuse the adjacent policy on the Python engine instead of falling back.

    Args:
        params_dir (Path): Temporary parameter directory.
    """
    configure(params_dir, "adjacent")
    with pytest.raises(ValueError, match="supported only by engine='rust'"):
        solve(params_dir, engine="python")
