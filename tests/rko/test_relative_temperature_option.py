"""Contract and system tests for opt-in RKO 3.0 relative-temperature acceptance in SA and GRASP.

Objective:
- Verify that `relative_temperature` defaults to `False`, preserving legacy SA and GRASP
  trajectories when omitted or explicitly set to `false`.
- Verify that `relative_temperature = true` runs through the public `RKO` entry point on the
  Rust engine for both SA and GRASP, with independent decoding/objective verification, exact
  global and nested evaluation budgets, and seeded single-worker reproducibility.
- Verify that non-boolean values, portfolios without SA/GRASP and non-Rust engines are
  explicitly rejected.

Technical approach:
- Copy the packaged parameter directory and mutate `config.toml` for each scenario.
- Run `RKO` with `Callbacks` and `engine="rust"` on a smooth objective for SA and GRASP.
- Exercise invalid values and unsupported combinations through `parse_run_config` and `RKO`.

Flow (pseudocode):
1. Compare unmodified defaults with explicit `relative_temperature = false` for SA and GRASP.
2. Run SA and GRASP with `relative_temperature = true` and verify objectives, budgets and
   seeded reproducibility.
3. Verify rejections for non-boolean values, non-SA/GRASP portfolios and non-Rust engines.

Important criteria:
- Tests verify contracts, budgets and determinism only; no speed or quality claim is made.

Inputs/Outputs:
- Input: mutated parameter directories and deterministic seeds.
- Output: `RKO` results, parsed `RunConfig` values or `ValueError` rejections.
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

pytest.importorskip("rko_solver._native")

DEFAULT_CONFIG = default_params_dir() / "config.toml"


def decode(keys: np.ndarray) -> np.ndarray:
    """Return the keys unchanged.

    Args:
        keys (np.ndarray): Random keys.

    Returns:
        np.ndarray: The same keys.
    """
    return np.asarray(keys, dtype=np.float64)


def cost(point: np.ndarray) -> float:
    """Return the squared distance to 0.45.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Objective value to minimize.
    """
    return float(np.sum((np.asarray(point, dtype=np.float64) - 0.45) ** 2))


def write_params(tmp_path: Path, name: str, updates: dict[str, str]) -> Path:
    """Copy packaged parameters and apply literal replacements to `config.toml`.

    Args:
        tmp_path (Path): Base temporary directory.
        name (str): Subdirectory name.
        updates (dict[str, str]): Mapping from `[run]` key to TOML literal.

    Returns:
        Path: Mutated parameter directory.
    """
    params = tmp_path / name
    shutil.copytree(default_params_dir(), params)
    path = params / "config.toml"
    text = path.read_text(encoding="utf-8")
    for key, literal in updates.items():
        pattern = rf"^({re.escape(key)}\s*=\s*)(.+?)((?:\s+#.*)?)$"
        text, count = re.subn(
            pattern,
            lambda match, replacement=literal: match.group(1) + replacement + match.group(3),
            text,
            count=1,
            flags=re.MULTILINE,
        )
        assert count == 1, key
    path.write_text(text, encoding="utf-8")
    return params


def solve_algo(
    params: Path, algorithm: str, *, max_evaluations: int = 100, seed: int = 13
) -> object:
    """Run one deterministic SA or GRASP search through the public `RKO` API.

    Args:
        params (Path): Parameter directory.
        algorithm (str): Algorithm name (`SA` or `GRASP`).
        max_evaluations (int): Exact per-search evaluation cap.
        seed (int): Seed for reproducibility.

    Returns:
        object: Result returned by `RKO.solve`.
    """
    return RKO(
        Callbacks(decode, cost, 8),
        algorithms=[algorithm],
        params_dir=params,
        adaptation="fixed",
        max_evaluations=max_evaluations,
        random_state=seed,
        engine="rust",
        n_jobs=1,
    ).solve(10.0)


@pytest.mark.parametrize("algorithm", ["SA", "GRASP"])
def test_default_preserves_legacy_trajectories(tmp_path: Path, algorithm: str) -> None:
    """Explicit `relative_temperature = false` matches unmodified packaged defaults.

    Args:
        tmp_path (Path): Pytest temporary directory.
        algorithm (str): `SA` or `GRASP`.
    """
    explicit = write_params(
        tmp_path,
        f"explicit_false_{algorithm.lower()}",
        {"relative_temperature": "false"},
    )
    baseline = solve_algo(default_params_dir(), algorithm)
    with_explicit = solve_algo(explicit, algorithm)
    assert baseline.cost == with_explicit.cost
    assert list(baseline.keys) == list(with_explicit.keys)
    assert baseline.searches[0].n_evaluations == 100


@pytest.mark.parametrize("algorithm", ["SA", "GRASP"])
def test_relative_temperature_runs_deterministically_with_exact_budgets(
    tmp_path: Path, algorithm: str
) -> None:
    """Opt-in relative temperature reproduces identically and satisfies objective/budget contracts.

    Args:
        tmp_path (Path): Pytest temporary directory.
        algorithm (str): `SA` or `GRASP`.
    """
    params = write_params(
        tmp_path,
        f"rel_on_{algorithm.lower()}",
        {"relative_temperature": "true", "nelder_mead_budget": "10"},
    )
    first = solve_algo(params, algorithm, max_evaluations=100, seed=21)
    second = solve_algo(params, algorithm, max_evaluations=100, seed=21)
    assert first.cost == second.cost
    assert list(first.keys) == list(second.keys)
    assert first.searches[0].n_evaluations == 100
    assert first.searches[0].stop_reason == "max_evaluations"
    keys = np.asarray(first.keys, dtype=np.float64)
    assert np.all(np.isfinite(keys))
    assert np.all((keys >= 0.0) & (keys < 1.0))
    assert abs(cost(decode(keys)) - first.cost) < 1e-12


def test_invalid_values_and_unsupported_combinations_are_rejected(tmp_path: Path) -> None:
    """Non-boolean values, portfolios without SA/GRASP and non-Rust engines fail explicitly."""
    base = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    bad = {**base, "run": {**base["run"], "relative_temperature": "yes"}}
    with pytest.raises(ValueError, match="relative_temperature"):
        parse_run_config(bad)

    params = write_params(tmp_path, "rel_only", {"relative_temperature": "true"})
    with pytest.raises(ValueError, match="SA or GRASP"):
        RKO(
            Callbacks(decode, cost, 8),
            algorithms=["ILS"],
            params_dir=params,
            adaptation="fixed",
            max_evaluations=20,
            random_state=1,
            engine="rust",
            n_jobs=1,
        ).solve(5.0)

    with pytest.raises(ValueError, match="engine='rust'"):
        RKO(
            Callbacks(decode, cost, 8),
            algorithms=["SA"],
            params_dir=params,
            adaptation="fixed",
            max_evaluations=20,
            random_state=1,
            engine="python",
            execution="sequential",
        ).solve(5.0)
