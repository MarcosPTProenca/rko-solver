"""Contract tests for the opt-in restart-cycle option `restart_fraction`.

Objective:
- Verify that `restart_fraction = 1.0` (default) reproduces the legacy single cycle bit-identically
  under a fixed seed, and that a fraction below one runs restart cycles that keep the verified
  incumbent, the invocation deadline and the exact per-search evaluation budget.
- Verify that the option is rejected on the Python engine and for out-of-domain values, and that
  the native flags tuple accepts it at its forty-first position.

Technical approach:
- Copy the packaged parameter directory, mutate `config.toml`, and invoke the public `RKO`
  entry point and the low-level `rko_solver._native.run` boundary.
- Recompute every returned cost with the objective callable to verify the incumbent.

Flow (pseudocode):
1. Compare unmodified defaults with explicit `restart_fraction = 1.0` on a fixed seed.
2. Run a budget-limited restart fraction, which must match the single cycle exactly.
3. Run a multi-cycle fraction without a budget and verify the incumbent and the deadline.
4. Reject invalid values, the Python engine, and multi-cycle runs with pool credit.

Important criteria:
- Tests verify contracts, reproducibility, budgets and verified incumbents only; no quality or
  speed claim is made.

Inputs/Outputs:
- Input: a fixed Knapsack instance, mutated parameter directories and flags tuples.
- Output: assertions over results, incumbents, evaluation counts and raised exceptions.
"""

from __future__ import annotations

import numpy as np
import pytest
import re
import shutil
import time
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.parameters.loader import default_params_dir

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(30)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(30)]
CAPACITY = 320
BRKGA_STATES = [
    [float(p), pe, pm, rhoe]
    for p in (10, 24, 40)
    for pe in (0.15, 0.25)
    for pm in (0.10, 0.15)
    for rhoe in (0.65, 0.75)
]
BRKGA_OFFLINE = [20.0, 0.20, 0.10, 0.70]
LEGACY_FLAGS_40 = (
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
    """Return the squared distance to 0.3 used as the verifying objective.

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


def run_native_brkga(flags: tuple, seed: int = 7) -> dict:
    """Run one adaptive BRKGA search directly through `rko_solver._native.run`.

    Args:
        flags (tuple): Positional flags tuple.
        seed (int): Base random seed.

    Returns:
        dict: Native result dictionary.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    spec = ("BRKGA", BRKGA_OFFLINE, BRKGA_STATES, True)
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
        max_evaluations=250,
        initial_keys=None,
    )


@pytest.mark.parametrize("adaptation", ["fixed", "adaptive"])
def test_explicit_full_fraction_matches_unmodified_packaged_config(
    tmp_path: Path, adaptation: str
) -> None:
    """An explicit `restart_fraction = 1.0` produces the exact same seeded run as the defaults.

    Args:
        tmp_path (Path): Pytest temporary directory.
        adaptation (str): `fixed` or `adaptive`.
    """
    explicit = write_params(tmp_path, f"explicit_{adaptation}", {"restart_fraction": "1.0"})
    baseline = RKO(
        Callbacks(decode, cost, 12),
        algorithms=["BRKGA"],
        adaptation=adaptation,
        max_evaluations=200,
        random_state=13,
        engine="rust",
        n_jobs=1,
    ).solve(10.0)
    configured = RKO(
        Callbacks(decode, cost, 12),
        algorithms=["BRKGA"],
        adaptation=adaptation,
        params_dir=explicit,
        max_evaluations=200,
        random_state=13,
        engine="rust",
        n_jobs=1,
    ).solve(10.0)
    assert baseline.cost == configured.cost
    assert baseline.keys == configured.keys
    assert baseline.searches[0].n_evaluations == configured.searches[0].n_evaluations


def test_budget_ending_the_first_cycle_matches_the_single_cycle_run(tmp_path: Path) -> None:
    """A fraction below one whose evaluation budget ends the first cycle equals the legacy run.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    restart = write_params(tmp_path, "restart", {"restart_fraction": "0.5"})

    def run(params: Path | None) -> object:
        return RKO(
            Callbacks(decode, cost, 12),
            algorithms=["BRKGA"],
            adaptation="fixed",
            params_dir=params,
            max_evaluations=250,
            random_state=17,
            engine="rust",
            n_jobs=1,
        ).solve(30.0)

    single = run(None)
    restarted = run(restart)
    assert single.cost == restarted.cost
    assert single.keys == restarted.keys
    assert restarted.searches[0].n_evaluations == 250


def test_multi_cycle_run_keeps_the_verified_incumbent_and_the_deadline(tmp_path: Path) -> None:
    """Several restart cycles finish within the time limit and return a verified incumbent.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    params = write_params(tmp_path, "cycles", {"restart_fraction": "0.25"})
    started = time.perf_counter()
    result = RKO(
        Callbacks(decode, cost, 12),
        algorithms=["BRKGA", "ILS"],
        adaptation="fixed",
        params_dir=params,
        random_state=19,
        engine="rust",
        n_jobs=1,
    ).solve(1.0)
    assert time.perf_counter() - started < 6.0
    assert cost(np.asarray(result.keys)) == result.cost
    assert all(0.0 <= key < 1.0 for key in result.keys)


@pytest.mark.parametrize("literal", ["0.0", "-0.5", "1.5", "0.0005"])
def test_out_of_domain_fractions_are_rejected(tmp_path: Path, literal: str) -> None:
    """Fractions outside `(0, 1]` or yielding more than 1000 cycles raise `ValueError`.

    Args:
        tmp_path (Path): Pytest temporary directory.
        literal (str): TOML literal of the fraction.
    """
    params = write_params(tmp_path, "bad", {"restart_fraction": literal})
    with pytest.raises(ValueError, match="restart_fraction"):
        RKO(
            Callbacks(decode, cost, 12),
            algorithms=["BRKGA"],
            params_dir=params,
            max_evaluations=50,
            engine="rust",
            n_jobs=1,
        ).solve(1.0)


def test_python_engine_refuses_a_non_default_fraction(tmp_path: Path) -> None:
    """The Python engine rejects a non-default restart fraction with a `ValueError`.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    params = write_params(tmp_path, "python", {"restart_fraction": "0.5"})
    with pytest.raises(ValueError, match="restart_fraction"):
        RKO(
            Callbacks(decode, cost, 12),
            algorithms=["BRKGA"],
            params_dir=params,
            max_evaluations=50,
            engine="python",
            n_jobs=1,
        ).solve(1.0)


def test_native_tuple_accepts_the_forty_first_position() -> None:
    """A 41-element flags tuple with the legacy fraction equals the 40-element tuple.

    The forty-first position holds `restart_fraction`; a value of `1.0` must give the exact
    run of a shorter tuple, and a fraction below one with pool credit must be refused.
    """
    legacy = run_native_brkga(LEGACY_FLAGS_40, seed=9)
    explicit = run_native_brkga(LEGACY_FLAGS_40 + (1.0,), seed=9)
    assert legacy["cost"] == explicit["cost"]
    assert legacy["keys"] == explicit["keys"]
    credit_flags = LEGACY_FLAGS_40[:28] + (True,) + LEGACY_FLAGS_40[29:] + (0.5,)
    with pytest.raises(ValueError, match="restart cycles"):
        run_native_brkga(credit_flags, seed=9)
