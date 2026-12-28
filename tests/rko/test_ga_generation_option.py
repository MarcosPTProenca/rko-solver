"""Contract tests for the opt-in `ga_generation` setting of the genetic algorithm.

Objective:
- Verify that `v3` reaches the Rust engine through the public configuration and flags position 44,
  that shorter flags tuples keep `legacy`, and that unsupported uses are rejected.

Technical approach:
- Run GA offline with zero crossover: `legacy` cannot leave its initial population through
  variation, while `v3` mutates every offspring and therefore visits different keys.
- Drive the native boundary directly with flags tuples of 44 and 45 elements.

Flow (pseudocode):
1. Compare the omitted position with an explicit `legacy` value.
2. Observe the effect of `v3` on the evaluated keys.
3. Reject unknown names, the C++ engine and a portfolio without GA.

Important criteria:
- Contract tests only; no quality or speed claim.

Inputs/Outputs:
- Input: a fixed quadratic callback problem and mutated parameter directories.
- Output: pytest assertions.
"""

from __future__ import annotations

import numpy as np
import pytest
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.parameters.loader import default_params_dir

native = pytest.importorskip("rko_solver._native")

DEFAULT_FLAGS_44: tuple[object, ...] = (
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
    "legacy",
    False,
    False,
)


def run_ga(flags: tuple[object, ...]) -> list[list[float]]:
    """Run one offline GA without crossover and record every evaluated key vector.

    Args:
        flags (tuple[object, ...]): Positional native run flags.

    Returns:
        list[list[float]]: Evaluated key vectors in order.
    """
    seen: list[list[float]] = []

    def decode(keys: np.ndarray) -> np.ndarray:
        """Record and return the keys.

        Args:
            keys (np.ndarray): Random keys.

        Returns:
            np.ndarray: The same keys.
        """
        seen.append(np.asarray(keys).tolist())
        return np.asarray(keys)

    def cost(point: np.ndarray) -> float:
        """Return the squared distance to 0.3.

        Args:
            point (np.ndarray): Decoded keys.

        Returns:
            float: Non-negative objective value.
        """
        return float(np.sum((np.asarray(point) - 0.3) ** 2))

    native.run(
        native.CallbackProblem(decode, cost, 6),
        [("GA", [6.0, 0.0, 1.0], [], False)],
        30.0,
        7,
        8,
        1,
        0,
        1,
        flags,
        "rust",
        max_evaluations=200,
    )
    return seen


def test_short_tuple_keeps_legacy_and_position_44_selects_v3() -> None:
    """A 44-element tuple equals explicit `legacy`; `v3` at position 44 changes the search."""
    short = run_ga(DEFAULT_FLAGS_44)
    assert short == run_ga((*DEFAULT_FLAGS_44, "legacy"))
    assert short != run_ga((*DEFAULT_FLAGS_44, "v3"))


def test_native_unknown_generation_name_is_rejected() -> None:
    """An unknown name at position 44 raises ValueError."""
    with pytest.raises(ValueError, match="ga_generation"):
        run_ga((*DEFAULT_FLAGS_44, "v2"))


@pytest.mark.parametrize(
    ("literal", "engine", "algorithm", "message"),
    [
        ('"v3"', "cpp", "GA", "ga_generation"),
        ('"v3"', "rust", "SA", "requires a GA search"),
        ('"v2"', "rust", "GA", "ga_generation"),
    ],
)
def test_unsupported_public_uses_are_rejected(
    tmp_path: Path, literal: str, engine: str, algorithm: str, message: str
) -> None:
    """The public solver refuses other engines, portfolios without GA and unknown names.

    Args:
        tmp_path (Path): Pytest temporary directory.
        literal (str): TOML literal for `ga_generation`.
        engine (str): Engine name.
        algorithm (str): Only algorithm of the portfolio.
        message (str): Expected error fragment.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    path = params / "config.toml"
    text = path.read_text(encoding="utf-8")
    assert 'ga_generation = "legacy"' in text
    path.write_text(
        text.replace('ga_generation = "legacy"', f"ga_generation = {literal}"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=message):
        RKO(
            Callbacks(lambda keys: keys, lambda point: 0.0, 4),
            algorithms=[algorithm],
            adaptation="fixed",
            max_evaluations=20,
            engine=engine,
            params_dir=params,
        ).solve(5.0)
