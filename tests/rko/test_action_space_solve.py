"""End-to-end tests for `action_space = "adjacent"` through the public `RKO` solver.

Objective:
- Verify that the adjacent policy solves through the Rust engine, reproduces for a fixed seed and
  evaluation cap, returns an objective that independent scoring confirms, and is refused by the
  Python engine before any search starts.

Technical approach:
- Force `run.action_space` through the loaded configuration, as the progress-schedule tests do.
- Score the returned keys with the same decoder and cost callbacks, outside the engine.

Flow (pseudocode):
1. Solve a small knapsack adaptively with the adjacent policy on the Rust engine, twice.
2. Compare the two outcomes and re-score the returned keys independently.
3. Solve the same configuration on the Python engine and expect a refusal.

Important criteria:
- The evaluation cap is exact per search and the run is deterministic for one worker.
- An unsupported engine raises `ValueError` rather than silently using the unrestricted policy.

Inputs/Outputs:
- Input: a seeded knapsack and the forced configuration.
- Output: assertions over results and raised errors.
"""

from __future__ import annotations

import numpy as np
import pytest
import rko_solver.solver as solver_module
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks

PROFITS = np.array([10 + (index * 37) % 91 for index in range(30)])
WEIGHTS = np.array([5 + (index * 53) % 47 for index in range(30)])


def decode(keys: np.ndarray) -> np.ndarray:
    """Select items whose key exceeds one half.

    Args:
        keys (np.ndarray): Random keys.

    Returns:
        np.ndarray: Boolean selection.
    """
    return np.asarray(keys) > 0.5


def cost(selection: np.ndarray) -> float:
    """Score a selection with a penalized negative profit.

    Args:
        selection (np.ndarray): Boolean selection.

    Returns:
        float: Cost to minimize.
    """
    chosen = np.asarray(selection)
    return float(1000 * max(0, int(chosen @ WEIGHTS) - 300) - int(chosen @ PROFITS))


def force_adjacent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load the packaged configuration with the adjacent action space.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scope the configuration override to the test.
    """
    load = solver_module.load_config

    def forced(params_dir: Path | None = None) -> dict[str, object]:
        """Return the packaged configuration with `action_space` set to `adjacent`.

        Args:
            params_dir (Path | None): Parameter directory.

        Returns:
            dict[str, object]: Raw configuration.
        """
        raw = load(params_dir)
        run = raw["run"]
        assert isinstance(run, dict)
        run["action_space"] = "adjacent"
        return raw

    monkeypatch.setattr(solver_module, "load_config", forced)


def solve(engine: str) -> tuple[float, list[float]]:
    """Solve the knapsack adaptively with the adjacent policy.

    Args:
        engine (str): Engine name.

    Returns:
        tuple[float, list[float]]: Reported cost and keys.
    """
    solver = RKO(
        Callbacks(decode, cost, len(PROFITS)),
        algorithms=["GA"],
        adaptation="adaptive",
        max_evaluations=3000,
        random_state=3,
        engine=engine,
        execution="sequential" if engine == "python" else None,
        n_jobs=1 if engine == "rust" else None,
    )
    result = solver.solve(120.0)
    return result.cost, list(result.keys)


def test_adjacent_rust_solve_is_reproducible_and_independently_scored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce the adjacent search and confirm its objective by independent scoring.

    Args:
        monkeypatch (pytest.MonkeyPatch): Configuration override fixture.
    """
    force_adjacent(monkeypatch)
    first_cost, first_keys = solve("rust")
    second_cost, second_keys = solve("rust")
    assert first_cost == second_cost
    assert first_keys == second_keys
    assert cost(decode(np.asarray(first_keys))) == pytest.approx(first_cost)


def test_adjacent_is_refused_by_the_python_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse the adjacent policy on the Python engine instead of falling back.

    Args:
        monkeypatch (pytest.MonkeyPatch): Configuration override fixture.
    """
    force_adjacent(monkeypatch)
    with pytest.raises(ValueError, match="supported only by engine='rust'"):
        solve("python")
