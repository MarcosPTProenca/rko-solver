"""Contract tests for the opt-in RKO 3.0 IPR path-relinking strategies.

Objective:
- Verify that `ipr_strategy` defaults to `legacy`, so the default and explicit legacy runs are
  identical under a fixed seed on the Rust engine.
- Verify that every non-legacy strategy runs deterministically with the exact evaluation budget,
  and that unknown names, non-IPR portfolios and non-Rust engines are rejected explicitly.

Technical approach:
- Copy the packaged parameter directory, mutate `config.toml`, and invoke the public `RKO`
  entry point, the `parse_run_config` parser and the low-level `rko_solver._native.run` boundary.
- Use a Knapsack instance through the native boundary and a squared-distance objective through
  the public solver.

Flow (pseudocode):
1. Compare unmodified defaults with an explicit `legacy` strategy on a fixed seed.
2. Run every non-legacy strategy twice; check determinism, budget and decoding.
3. Reject unknown names in the native flags tuple and in `config.toml`.
4. Reject non-IPR portfolios and non-Rust engines before any search starts.

Important criteria:
- Tests verify contracts, reproducibility and budgets only; no quality or speed claim is made.

Inputs/Outputs:
- Input: fixed Knapsack and quadratic problems, mutated parameter directories and flags tuples.
- Output: assertions over results, parsed `RunConfig` fields and raised exceptions.
"""

from __future__ import annotations

import numpy as np
import pytest
import re
import shutil
import tomllib
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.parameters.loader import default_params_dir

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(30)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(30)]
CAPACITY = 320
STRATEGIES = [
    "one_way",
    "back_and_forth",
    "mixed",
    "grapr",
    "truncated",
    "external",
    "online",
]
DEFAULT_FLAGS = (
    False,
    False,
    "current",
    "keep",
    False,
    "classic",
    0,
    False,
    "exhaustive",
    "dense",
    0.02,
    "reject",
    False,
    "strict",
    1,
    False,
    "legacy",
    "unit",
    False,
    False,
    False,
    "legacy",
    "",
    False,
    False,
    "fixed",
    0,
    True,
    False,
    "non_elite",
    "random",
    "nelder_mead",
    "nelder_mead",
    "nelder_mead",
    False,
    0.005,
    0.20,
    False,
    False,
    False,
    1.0,
)


def decode(keys: np.ndarray) -> np.ndarray:
    """Return random keys unchanged.

    Args:
        keys (np.ndarray): Random keys.

    Returns:
        np.ndarray: The same keys.
    """
    return np.asarray(keys)


def cost(point: np.ndarray) -> float:
    """Return squared distance to 0.3 for deterministic public-solver tests.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Non-negative objective value.
    """
    return float(np.sum((np.asarray(point) - 0.3) ** 2))


def write_params(tmp_path: Path, name: str, overrides: dict[str, str]) -> Path:
    """Copy packaged parameter files and overwrite selected keys in `config.toml`.

    Args:
        tmp_path (Path): Pytest temporary directory.
        name (str): Subdirectory name for this parameter copy.
        overrides (dict[str, str]): Mapping of `config.toml` key to TOML literal.

    Returns:
        Path: Path to the mutated parameter directory.
    """
    params = tmp_path / name
    shutil.copytree(default_params_dir(), params)
    path = params / "config.toml"
    text = path.read_text(encoding="utf-8")
    for key, literal in overrides.items():
        pattern = rf"^({re.escape(key)}\s*=\s*)(.+?)((?:\s+#.*)?)$"
        text, count = re.subn(
            pattern,
            lambda match, lit=literal: match.group(1) + lit + match.group(3),
            text,
            count=1,
            flags=re.MULTILINE,
        )
        assert count == 1, key
    path.write_text(text, encoding="utf-8")
    return params


def run_native_ipr(flags: tuple | None, seed: int = 9) -> dict:
    """Run one IPR search directly through `rko_solver._native.run`.

    Args:
        flags (tuple | None): Positional flags tuple or None.
        seed (int): Base random seed.

    Returns:
        dict: Native result dictionary.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    spec = ("IPR", [], [], False)
    return native.run(
        problem,
        [spec],
        30.0,
        seed,
        8,
        1,
        0,
        1,
        flags,
        "rust",
        max_evaluations=300,
        initial_keys=None,
    )


def test_default_and_explicit_legacy_are_identical(tmp_path: Path) -> None:
    """The unmodified packaged strategy and an explicit `legacy` run the same search.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    params = write_params(tmp_path, "explicit", {"ipr_strategy": '"legacy"'})

    def run(directory: Path) -> object:
        return RKO(
            Callbacks(decode, cost, 12),
            algorithms=["IPR"],
            adaptation="fixed",
            params_dir=directory,
            max_evaluations=250,
            random_state=23,
            engine="rust",
            n_jobs=1,
        ).solve(10.0)

    default = run(default_params_dir())
    explicit = run(params)
    assert default.cost == explicit.cost
    assert default.keys == explicit.keys
    assert default.searches[0].n_evaluations == explicit.searches[0].n_evaluations


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_each_strategy_is_deterministic_and_budgeted(tmp_path: Path, strategy: str) -> None:
    """Each opt-in strategy runs deterministically and spends the exact evaluation cap.

    Args:
        tmp_path (Path): Pytest temporary directory.
        strategy (str): Strategy name written to `ipr_strategy`.
    """
    params = write_params(tmp_path, "case", {"ipr_strategy": f'"{strategy}"'})

    def run_once() -> object:
        return RKO(
            Callbacks(decode, cost, 12),
            algorithms=["IPR"],
            adaptation="fixed",
            params_dir=params,
            max_evaluations=250,
            random_state=17,
            engine="rust",
            n_jobs=1,
        ).solve(10.0)

    first = run_once()
    second = run_once()
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == 250
    assert all(0.0 <= key < 1.0 for key in first.keys)


def test_native_flags_tuple_accepts_legacy_and_rejects_unknown_names() -> None:
    """Position 41 accepts `legacy` and raises ValueError for an unknown strategy name."""
    legacy_short = run_native_ipr((False, False), seed=9)
    explicit_41 = run_native_ipr(DEFAULT_FLAGS + ("legacy",), seed=9)
    assert legacy_short["cost"] == explicit_41["cost"]
    with pytest.raises(ValueError, match="ipr_strategy"):
        run_native_ipr(DEFAULT_FLAGS + ("bogus",), seed=9)


def test_unknown_strategy_name_is_rejected_by_the_parser(tmp_path: Path) -> None:
    """The configuration parser rejects a strategy outside the documented vocabulary.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    params = write_params(tmp_path, "bogus", {"ipr_strategy": '"bogus"'})
    text = (params / "config.toml").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="ipr_strategy"):
        parse_run_config(tomllib.loads(text))


def test_non_ipr_portfolio_rejects_a_non_legacy_strategy(tmp_path: Path) -> None:
    """A non-legacy strategy without an IPR search is refused before solving.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    params = write_params(tmp_path, "no_ipr", {"ipr_strategy": '"mixed"'})
    with pytest.raises(Exception, match="IPR path strategy"):
        RKO(
            Callbacks(decode, cost, 12),
            algorithms=["BRKGA"],
            adaptation="fixed",
            params_dir=params,
            max_evaluations=20,
            random_state=1,
            engine="rust",
            n_jobs=1,
        ).solve(5.0)


@pytest.mark.parametrize("engine", ["python", "auto"])
def test_non_rust_engines_reject_the_experimental_strategy(tmp_path: Path, engine: str) -> None:
    """Python and auto engines refuse a non-legacy IPR strategy before solving.

    Args:
        tmp_path (Path): Pytest temporary directory.
        engine (str): Non-Rust engine name.
    """
    params = write_params(tmp_path, f"{engine}_ipr", {"ipr_strategy": '"online"'})
    with pytest.raises(ValueError, match=r"ipr_strategy.*only.*rust"):
        RKO(
            Callbacks(decode, cost, 8),
            algorithms=["IPR"],
            adaptation="fixed",
            params_dir=params,
            max_evaluations=20,
            random_state=1,
            engine=engine,
        ).solve(5.0)
