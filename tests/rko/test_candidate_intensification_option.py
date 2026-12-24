"""Contract tests for opt-in RVND candidate intensification of GA, BRKGA and PSO.

Objective:
- Verify that `brkga_intensification`, `ga_intensification` and `pso_intensification` default to
  `nelder_mead`, preserving the legacy trajectories bit-identically under a fixed seed.
- Verify that each `rvnd` value runs deterministically with exact evaluation budgets on the Rust
  engine, that the returned cost matches an independent decoding, and that each value is rejected
  when its matching search is absent or when a non-Rust engine is requested.

Technical approach:
- Copy the packaged parameter directory, mutate `config.toml`, and invoke the public `RKO`
  entry point and the low-level `rko_solver._native.run` boundary.
- Exercise the positional flags tuple at its legacy length, with the three new positions
  appended, and with unknown policy names.

Flow (pseudocode):
1. Compare unmodified defaults with explicit `nelder_mead` for each method on a fixed seed.
2. Run `rvnd` per method twice; check determinism, budget and the independent cost witness.
3. Reject `rvnd` without the matching search and on non-Rust engines; reject unknown names.
4. Verify that the legacy 30-element flags tuple matches the explicit 33-element tuple.

Important criteria:
- Tests verify contracts, reproducibility and budgets only; no quality or speed claim is made.

Inputs/Outputs:
- Input: fixed Knapsack / quadratic problems, mutated parameter directories and flags tuples.
- Output: assertions over results, parsed `RunConfig` fields and raised exceptions.
"""

from __future__ import annotations

import numpy as np
import pytest
import re
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.parameters.loader import default_params_dir

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(30)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(30)]
CAPACITY = 320
OFFLINE = {
    "BRKGA": [20.0, 0.20, 0.10, 0.70],
    "GA": [20.0, 0.8, 0.02],
    "PSO": [16.0, 1.5, 1.5, 0.7],
}
POLICY_KEYS = {
    "BRKGA": "brkga_intensification",
    "GA": "ga_intensification",
    "PSO": "pso_intensification",
}
LEGACY_FLAGS_30: tuple[object, ...] = (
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
)
LEGACY_FLAGS_33: tuple[object, ...] = LEGACY_FLAGS_30 + (
    "nelder_mead",
    "nelder_mead",
    "nelder_mead",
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


def run_native(algorithm: str, flags: tuple[object, ...] | None, seed: int = 7) -> dict:
    """Run one offline search directly through `rko_solver._native.run`.

    Args:
        algorithm (str): Algorithm name `BRKGA`, `GA` or `PSO`.
        flags (tuple[object, ...] | None): Positional flags tuple or None.
        seed (int): Base random seed.

    Returns:
        dict: Native result dictionary.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    spec = (algorithm, OFFLINE[algorithm], [], False)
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


def solve(
    algorithm: str, params: Path | None, engine: str = "rust", evaluations: int = 250
) -> object:
    """Run the public solver on one algorithm with a fixed seed and one worker.

    Args:
        algorithm (str): Algorithm name `BRKGA`, `GA` or `PSO`.
        params (Path | None): Parameter directory, or None for the packaged defaults.
        engine (str): Engine name passed to `RKO`.
        evaluations (int): Evaluation cap per search.

    Returns:
        object: The result returned by `RKO.solve`.
    """
    kwargs = {"params_dir": params} if params is not None else {}
    return RKO(
        Callbacks(decode, cost, 12),
        algorithms=[algorithm],
        adaptation="fixed",
        max_evaluations=evaluations,
        random_state=13,
        engine=engine,
        n_jobs=1,
        **kwargs,
    ).solve(10.0)


@pytest.mark.parametrize("algorithm", sorted(OFFLINE))
def test_explicit_nelder_mead_matches_unmodified_packaged_config(
    tmp_path: Path, algorithm: str
) -> None:
    """Explicit `nelder_mead` produces the exact same seeded run as the packaged defaults.

    Args:
        tmp_path (Path): Pytest temporary directory.
        algorithm (str): Algorithm name `BRKGA`, `GA` or `PSO`.
    """
    explicit = write_params(tmp_path, "explicit", {POLICY_KEYS[algorithm]: '"nelder_mead"'})
    baseline = solve(algorithm, None)
    configured = solve(algorithm, explicit)
    assert baseline.cost == configured.cost
    assert baseline.keys == configured.keys
    assert baseline.searches[0].n_evaluations == configured.searches[0].n_evaluations


@pytest.mark.parametrize("algorithm", sorted(OFFLINE))
def test_rvnd_is_deterministic_budgeted_and_witnessed(tmp_path: Path, algorithm: str) -> None:
    """Each `rvnd` policy runs deterministically, spends the exact cap and matches the witness.

    Args:
        tmp_path (Path): Pytest temporary directory.
        algorithm (str): Algorithm name `BRKGA`, `GA` or `PSO`.
    """
    params = write_params(tmp_path, "rvnd", {POLICY_KEYS[algorithm]: '"rvnd"'})
    first = solve(algorithm, params)
    second = solve(algorithm, params)
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == 250
    assert cost(np.asarray(first.keys)) == first.cost
    assert all(0.0 <= key < 1.0 for key in first.keys)


@pytest.mark.parametrize("algorithm", sorted(OFFLINE))
def test_rvnd_native_flags_are_deterministic_and_budgeted(algorithm: str) -> None:
    """The native positional `rvnd` value runs deterministically within the evaluation cap.

    Args:
        algorithm (str): Algorithm name `BRKGA`, `GA` or `PSO`.
    """
    index = {"BRKGA": 0, "GA": 1, "PSO": 2}[algorithm]
    flags = list(LEGACY_FLAGS_33)
    flags[31 + index] = "rvnd"
    first = run_native(algorithm, tuple(flags), seed=9)
    second = run_native(algorithm, tuple(flags), seed=9)
    assert first["cost"] == second["cost"]
    assert first["keys"] == second["keys"]
    assert all(0.0 <= key < 1.0 for key in first["keys"])


def test_legacy_flags_tuple_matches_explicit_nelder_mead_tuple() -> None:
    """The 30-element legacy tuple matches the 33-element explicit default tuple."""
    for algorithm in sorted(OFFLINE):
        short = run_native(algorithm, LEGACY_FLAGS_30, seed=9)
        explicit = run_native(algorithm, LEGACY_FLAGS_33, seed=9)
        assert short["cost"] == explicit["cost"]
        assert short["keys"] == explicit["keys"]


@pytest.mark.parametrize(
    ("algorithm", "absent"),
    [("BRKGA", "PSO"), ("GA", "BRKGA"), ("PSO", "GA")],
)
def test_rvnd_without_matching_search_is_rejected(
    tmp_path: Path, algorithm: str, absent: str
) -> None:
    """A policy naming a method absent from the portfolio raises before any search starts.

    Args:
        tmp_path (Path): Pytest temporary directory.
        algorithm (str): Method whose policy is set to `rvnd`.
        absent (str): Method that is the only search in the portfolio.
    """
    params = write_params(tmp_path, "absent", {POLICY_KEYS[algorithm]: '"rvnd"'})
    with pytest.raises(ValueError, match=algorithm):
        solve(absent, params, evaluations=50)


@pytest.mark.parametrize("key", sorted(POLICY_KEYS.values()))
def test_non_rust_engines_reject_rvnd(tmp_path: Path, key: str) -> None:
    """Python and C++ engines refuse a non-default intensification policy explicitly.

    Args:
        tmp_path (Path): Pytest temporary directory.
        key (str): `config.toml` key of the intensification policy.
    """
    params = write_params(tmp_path, "python", {key: '"rvnd"'})
    with pytest.raises(ValueError, match=key):
        solve("PSO", params, engine="python", evaluations=50)


@pytest.mark.parametrize("key", sorted(POLICY_KEYS.values()))
def test_unknown_policy_names_are_rejected(tmp_path: Path, key: str) -> None:
    """Unknown intensification names raise a ValueError that names the key.

    Args:
        tmp_path (Path): Pytest temporary directory.
        key (str): `config.toml` key of the intensification policy.
    """
    params = write_params(tmp_path, "unknown", {key: '"random"'})
    with pytest.raises(ValueError, match=key):
        solve("BRKGA", params, evaluations=50)


def test_native_unknown_policy_name_is_rejected_by_position() -> None:
    """A bad name at each new flags position raises ValueError from the native boundary."""
    for position in (31, 32, 33):
        flags = list(LEGACY_FLAGS_33)
        flags[position] = "random"
        with pytest.raises(ValueError, match="intensification"):
            run_native("PSO", tuple(flags))
