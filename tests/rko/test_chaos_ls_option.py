"""Contract and system tests for the opt-in RKO 3.0 chaotic local search neighborhood.

Objective:
- Verify that `chaos_local_search` defaults to `False`, preserving legacy RVND trajectories.
- Verify that `chaos_local_search = true` runs through the public `RKO` entry point on the
  Rust engine with independent objective verification, exact global/nested evaluation budgets
  and seeded single-worker reproducibility.
- Verify that non-boolean values and non-Rust engines are explicitly rejected.

Technical approach:
- Copy the packaged parameter directory and mutate `config.toml` for each test case.
- Run `RKO` with `Callbacks` and `engine="rust"` on a deterministic smooth objective.
- Exercise invalid TOML values and non-Rust engines through `parse_run_config` and `RKO`.

Flow (pseudocode):
1. Compare unmodified defaults with explicit `chaos_local_search = false`.
2. Run `chaos_local_search = true` with nested `nelder_mead_budget` and `max_evaluations`.
3. Verify independent objective evaluation, key bounds and seeded single-worker determinism.
4. Verify rejections for non-boolean values and non-Rust engines.

Important criteria:
- Tests verify contracts, budgets and reproducibility only; no speed or quality claim is made.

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
    """Return the squared distance to 0.4.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Objective value to minimize.
    """
    return float(np.sum((np.asarray(point, dtype=np.float64) - 0.4) ** 2))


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


def solve_ils(params: Path, *, max_evaluations: int = 120, seed: int = 9) -> object:
    """Run one deterministic ILS search through the public `RKO` API.

    Args:
        params (Path): Parameter directory.
        max_evaluations (int): Exact per-search evaluation cap.
        seed (int): Seed for reproducibility.

    Returns:
        object: Result returned by `RKO.solve`.
    """
    return RKO(
        Callbacks(decode, cost, 8),
        algorithms=["ILS"],
        params_dir=params,
        adaptation="fixed",
        max_evaluations=max_evaluations,
        random_state=seed,
        engine="rust",
        n_jobs=1,
    ).solve(10.0)


def test_default_preserves_legacy_rvnd_trajectory(tmp_path: Path) -> None:
    """Explicit `chaos_local_search = false` matches the unmodified packaged defaults."""
    explicit = write_params(tmp_path, "explicit_false", {"chaos_local_search": "false"})
    baseline = solve_ils(default_params_dir())
    with_explicit = solve_ils(explicit)
    assert baseline.cost == with_explicit.cost
    assert list(baseline.keys) == list(with_explicit.keys)
    assert baseline.searches[0].n_evaluations == 120


def test_chaos_local_search_runs_deterministically_with_exact_budgets(tmp_path: Path) -> None:
    """Opt-in chaotic local search reproduces identically and verifies objective and budgets."""
    params = write_params(
        tmp_path,
        "chaos_on",
        {"chaos_local_search": "true", "nelder_mead_budget": "10"},
    )
    first = solve_ils(params, max_evaluations=120, seed=19)
    second = solve_ils(params, max_evaluations=120, seed=19)
    assert first.cost == second.cost
    assert list(first.keys) == list(second.keys)
    assert first.searches[0].n_evaluations == 120
    assert first.searches[0].stop_reason == "max_evaluations"
    keys = np.asarray(first.keys, dtype=np.float64)
    assert np.all(np.isfinite(keys))
    assert np.all((keys >= 0.0) & (keys < 1.0))
    assert abs(cost(decode(keys)) - first.cost) < 1e-12


def test_invalid_values_and_non_rust_engine_are_rejected(tmp_path: Path) -> None:
    """Non-boolean `chaos_local_search` and non-Rust engines are refused explicitly."""
    base = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    bad = {**base, "run": {**base["run"], "chaos_local_search": "yes"}}
    with pytest.raises(ValueError, match="chaos_local_search"):
        parse_run_config(bad)

    params = write_params(tmp_path, "chaos_python", {"chaos_local_search": "true"})
    with pytest.raises(ValueError, match="engine='rust'"):
        RKO(
            Callbacks(decode, cost, 8),
            algorithms=["ILS"],
            params_dir=params,
            adaptation="fixed",
            max_evaluations=20,
            random_state=1,
            engine="python",
            execution="sequential",
        ).solve(5.0)
