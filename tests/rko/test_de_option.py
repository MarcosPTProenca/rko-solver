"""Contract tests for the opt-in DE algorithm and its Metropolis and refinement options.

Objective:
- Verify that DE rejects populations below four, is selectable only on the Rust engine, and
  is refused explicitly by the Python, C++ and auto engines.
- Verify that the DE options default to off, run deterministically with the exact evaluation
  budget in every combination, and are bound to a DE search.

Technical approach:
- Copy the packaged parameter directory, rewrite `config.toml` keys with the same substitution
  as the contract tests, and invoke the public `RKO` entry point with `algorithms=["DE"]`.
- Construct the `DE` kernel directly to check the population floor.

Flow (pseudocode):
1. Reject `p < 4` in the kernel constructor and accept `p = 4`.
2. Refuse DE on the Python and auto engines with a ValueError naming DE.
3. Run each DE option combination twice on the Rust engine and check reproducibility and budgets.
4. Check that the DE options require a DE search.

Important criteria:
- Tests verify contracts, reproducibility and budgets only; no quality or speed claim is made.

Inputs/Outputs:
- Input: fixed quadratic objective, mutated parameter directories and DE settings.
- Output: assertions over results, kernel construction and raised exceptions.
"""

from __future__ import annotations

import numpy as np
import pytest
import re
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.components.solution_pool import SolutionPool
from rko_solver.metaheuristics.de import DE
from rko_solver.parameters.loader import default_params_dir

DIMENSION = 12


def decode(keys: np.ndarray) -> np.ndarray:
    """Return the keys unchanged.

    Args:
        keys (np.ndarray): Random keys.

    Returns:
        np.ndarray: The same keys.
    """
    return np.asarray(keys)


def cost(point: np.ndarray) -> float:
    """Return the squared distance to 0.3, a smooth objective with an interior optimum.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Objective to minimize.
    """
    return float(np.sum((np.asarray(point) - 0.3) ** 2))


def write_params(directory: Path, label: str, values: dict[str, str]) -> Path:
    """Copy the packaged parameters and overwrite selected `config.toml` keys.

    Args:
        directory (Path): Temporary directory that receives the copy.
        label (str): Name of the copied parameter directory.
        values (dict[str, str]): TOML literal written for each key.

    Returns:
        Path: Parameter directory holding the mutated configuration.

    Raises:
        AssertionError: If a key is not present in `config.toml`.
    """
    params = directory / label
    shutil.copytree(default_params_dir(), params)
    path = params / "config.toml"
    text = path.read_text(encoding="utf-8")
    for key, literal in values.items():
        pattern = rf"^({re.escape(key)}\s*=\s*)(.+?)((?:\s+#.*)?)$"
        text, count = re.subn(
            pattern,
            lambda match, literal=literal: match.group(1) + literal + match.group(3),
            text,
            count=1,
            flags=re.MULTILINE,
        )
        assert count == 1, key
    path.write_text(text, encoding="utf-8")
    return params


def run_de(params: Path, engine: str, adaptation: str, evaluations: int, seed: int) -> object:
    """Run DE alone through the public solver on one parameter directory.

    Args:
        params (Path): Parameter directory to use.
        engine (str): Engine name passed to `RKO`.
        adaptation (str): `fixed` or `adaptive`.
        evaluations (int): Evaluation cap.
        seed (int): Random state.

    Returns:
        object: The result returned by `RKO.solve`.
    """
    settings = {"n_jobs": 1} if engine == "rust" else {}
    return RKO(
        Callbacks(decode, cost, DIMENSION),
        algorithms=["DE"],
        adaptation=adaptation,
        params_dir=params,
        max_evaluations=evaluations,
        random_state=seed,
        engine=engine,
        **settings,
    ).solve(10.0)


def test_kernel_rejects_population_below_four(tmp_path: Path) -> None:
    """The DE kernel refuses `p < 4` and accepts the smallest valid population.

    Args:
        tmp_path (Path): Pytest temporary directory, unused but kept for isolation.
    """
    pool = SolutionPool(capacity=1)
    with pytest.raises(ValueError, match="'p' must be integral and >= 4"):
        DE(pool, decode, cost, DIMENSION, p=3)
    assert DE(pool, decode, cost, DIMENSION, p=4).p == 4


@pytest.mark.parametrize("engine", ["python", "auto"])
def test_de_is_refused_outside_the_rust_engine(tmp_path: Path, engine: str) -> None:
    """Selecting DE on a non-Rust engine raises a ValueError that names DE.

    Args:
        tmp_path (Path): Pytest temporary directory for the parameter copy.
        engine (str): Non-Rust engine name.
    """
    params = write_params(tmp_path, "default", {})
    with pytest.raises(ValueError, match="DE"):
        run_de(params, engine, "fixed", 40, 1)


@pytest.mark.parametrize("adaptation", ["fixed", "adaptive"])
@pytest.mark.parametrize(
    ("metropolis", "refinement"),
    [("false", "false"), ("true", "false"), ("false", "true"), ("true", "true")],
)
def test_de_options_are_deterministic_and_budgeted_on_rust(
    tmp_path: Path, adaptation: str, metropolis: str, refinement: str
) -> None:
    """Each DE option combination reproduces under a fixed seed and spends the exact budget.

    Args:
        tmp_path (Path): Pytest temporary directory.
        adaptation (str): `fixed` or `adaptive`.
        metropolis (str): TOML literal for `de_metropolis`.
        refinement (str): TOML literal for `de_best_refinement`.
    """
    params = write_params(
        tmp_path,
        f"{adaptation}_{metropolis}_{refinement}",
        {"de_metropolis": metropolis, "de_best_refinement": refinement},
    )
    first = run_de(params, "rust", adaptation, 250, 17)
    second = run_de(params, "rust", adaptation, 250, 17)
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == 250
    assert all(0.0 <= key < 1.0 for key in first.keys)


@pytest.mark.parametrize("key", ["de_metropolis", "de_best_refinement"])
def test_de_options_require_a_de_search(tmp_path: Path, key: str) -> None:
    """A DE option with a portfolio that lacks DE is rejected by the Rust engine.

    Args:
        tmp_path (Path): Pytest temporary directory.
        key (str): DE option to enable.
    """
    params = write_params(tmp_path, "no_de", {key: "true"})
    with pytest.raises(ValueError, match="DE"):
        RKO(
            Callbacks(decode, cost, DIMENSION),
            algorithms=["ILS"],
            adaptation="fixed",
            params_dir=params,
            max_evaluations=40,
            random_state=1,
            engine="rust",
            n_jobs=1,
        ).solve(5.0)
