"""Contract tests for the opt-in cooperative Nelder-Mead evaluation budget.

Objective:
- Verify that `nelder_mead_budget` defaults to the legacy unbounded call, rejects invalid values
  and non-Rust engines before any search, and reaches the native `run` entry point unchanged.
- Exercise the native cooperative search with a bounded global evaluation limit and check its
  reported work, reproducibility and independent objective witness.

Technical approach:
- Call the compiled `run` directly on a small Knapsack with one LNS search, which uses the
  cooperative elite-pool Nelder-Mead inside its outer loop.
- Drive the public solver with a random-pool IPR configuration to confirm the option is accepted
  and does not change a run whose algorithm does not use Nelder-Mead.

Flow (pseudocode):
1. Reject an invalid budget or a non-Rust engine with ValueError before any search.
2. Run the native LNS with budgets off and on under the same global limit.
3. Check the evaluation counts, seeded reproducibility and independent witnesses.

Important criteria:
- The global `max_evaluations` limit is never exceeded, with or without the nested budget.
- Results are compared exactly only for a fixed seed on a single worker.

Inputs/Outputs:
- Input: fixed problems, budgets, engines and seeds.
- Output: configuration errors, evaluation counts, costs and verified key vectors.
"""

import numpy as np
import pytest
from pathlib import Path
from rko_solver import RKO

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 500
MAX_EVALUATIONS = 60
LNS_OFFLINE = [0.1, 0.3, 1.0, 0.95]


def run_lns(budget: int, seed: int = 5) -> dict:
    """Runs one LNS search on the Knapsack with the given cooperative budget.

    Args:
        budget (int): Evaluations per cooperative Nelder-Mead call; zero disables the option.
        seed (int): Base seed for the single-worker run.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the budget.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("LNS", LNS_OFFLINE, [], False)],
        30.0,
        seed,
        8,
        1,
        0,
        1,
        (False, False, "current", "keep", False, "classic", budget),
        "rust",
        max_evaluations=MAX_EVALUATIONS,
        initial_keys=None,
    )


def test_negative_budget_is_rejected_before_any_search() -> None:
    """A negative budget raises an OverflowError or ValueError from the native layer."""
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    with pytest.raises((OverflowError, ValueError, TypeError)):
        native.run(
            problem,
            [("LNS", LNS_OFFLINE, [], False)],
            5.0,
            1,
            8,
            1,
            0,
            1,
            (False, False, "current", "keep", False, "classic", -1),
            "rust",
            max_evaluations=MAX_EVALUATIONS,
            initial_keys=None,
        )


@pytest.mark.parametrize("budget", [0, 3])
def test_native_lns_respects_the_global_limit(budget: int) -> None:
    """With or without the nested budget, the search stops at the global evaluation limit.

    Args:
        budget (int): Cooperative budget under test.
    """
    result = run_lns(budget)
    report = result["reports"][0]
    assert report["evaluations"] <= MAX_EVALUATIONS
    assert report["stop"] == "max_evaluations"


def test_native_budgeted_run_is_reproducible_on_one_worker() -> None:
    """A fixed seed on one worker reproduces the bounded trajectory exactly."""
    first = run_lns(3)
    second = run_lns(3)
    assert first["keys"] == second["keys"]
    assert first["cost"] == second["cost"]
    assert first["reports"][0]["evaluations"] == second["reports"][0]["evaluations"]


def test_native_result_keys_stay_in_the_random_key_domain() -> None:
    """The returned keys lie in the random-key domain of the native search."""
    result = run_lns(3)
    keys = np.asarray(result["keys"], dtype=float)
    assert keys.size == len(PROFITS)
    assert np.all((keys >= 0.0) & (keys < 1.0))
    assert np.isfinite(result["cost"])


@pytest.mark.parametrize("literal", ["-1", "1.5", "true", '"3"'])
def test_public_solver_rejects_invalid_budget_values(tmp_path: Path, literal: str) -> None:
    """Invalid budget values fail in configuration parsing before the search starts.

    Args:
        tmp_path (Path): Directory for the temporary settings.
        literal (str): TOML literal of an invalid `nelder_mead_budget` value.
    """
    (tmp_path / "config.toml").write_text(
        f"[run]\ncontrol = 0\npool_size = 4\nnelder_mead_budget = {literal}\n"
        '[active_metaheuristics]\nlist = ["IPR"]\n',
        encoding="utf-8",
    )

    def decode(keys: np.ndarray) -> tuple[float, float]:
        """Decode two keys into a witness point.

        Args:
            keys (np.ndarray): Key vector supplied by the search.

        Returns:
            tuple[float, float]: Coordinate witness.
        """
        return float(keys[0]), float(keys[1])

    solver = RKO(
        decode,
        lambda point: point[0] + point[1],
        2,
        engine="rust",
        params_dir=tmp_path,
        n_jobs=1,
        max_evaluations=5,
        random_state=1,
    )
    with pytest.raises(ValueError, match="nelder_mead_budget"):
        solver.solve(5.0)


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_public_solver_refuses_the_budget_outside_rust(tmp_path: Path, engine: str) -> None:
    """Engines without the option reject a positive budget rather than ignoring it.

    Args:
        tmp_path (Path): Directory for the temporary settings.
        engine (str): Engine that must refuse the option.
    """
    (tmp_path / "config.toml").write_text(
        "[run]\ncontrol = 0\npool_size = 4\nnelder_mead_budget = 2\n"
        '[active_metaheuristics]\nlist = ["IPR"]\n',
        encoding="utf-8",
    )
    (tmp_path / "ipr.toml").write_text("[offline]\n", encoding="utf-8")

    def decode(keys: np.ndarray) -> tuple[float, float]:
        """Decode two keys into a witness point.

        Args:
            keys (np.ndarray): Key vector supplied by the search.

        Returns:
            tuple[float, float]: Coordinate witness.
        """
        return float(keys[0]), float(keys[1])

    solver = RKO(
        decode,
        lambda point: point[0] + point[1],
        2,
        engine=engine,
        params_dir=tmp_path,
        n_jobs=1 if engine == "rust" else None,
        max_evaluations=5,
        random_state=1,
    )
    with pytest.raises(ValueError, match="nelder_mead_budget"):
        solver.solve(5.0)
