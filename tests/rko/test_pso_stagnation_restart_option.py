"""Contract and system tests for opt-in PSO stagnation-triggered partial swarm restart.

Objective:
- Verify that `pso_stagnation_restart` defaults to `False` and leaves the legacy PSO trajectory
  bit-for-bit unchanged under a fixed seed when omitted or explicitly `false`.
- Verify that `pso_stagnation_restart = true` works end-to-end through the public `RKO` entry
  point on the Rust engine, including forced stagnation on a flat objective, small swarms,
  independent objective verification, exact evaluation budgets, and seeded reproducibility.
- Verify that unsupported configurations (non-booleans, non-PSO portfolios, non-Rust engines)
  are explicitly rejected rather than falling back silently.

Technical approach:
- Copy the packaged parameter directory and mutate `config.toml` for each scenario.
- Run `RKO` with `Callbacks` and `engine="rust"` on both a smooth interior objective and a
  constant-plateau objective that guarantees repeated stagnation restarts.
- Exercise invalid values and incompatible combinations through `parse_run_config` and
  `RKO(..., engine=...)`.

Flow (pseudocode):
1. Verify omitted defaults match explicit `pso_stagnation_restart = false`.
2. Run `pso_stagnation_restart = true` on smooth and constant-plateau objectives (including
   small swarms and combined with symmetric/reflected motion) and verify parity, exact budgets
   and seeded determinism.
3. Verify rejections for non-boolean values, non-PSO portfolios and `python`/`auto` engines.

Important criteria:
- Tests verify contracts, budgets and determinism only; no quality or speed claim is made.

Inputs/Outputs:
- Input: mutated `config.toml` directories, fixed seeds and callback objectives.
- Output: `RKO` results, parsed `RunConfig` values or `ValueError` rejections.
"""

from __future__ import annotations

import numpy as np
import pytest
import re
import shutil
import tomllib
from collections.abc import Callable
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


def smooth_cost(point: np.ndarray) -> float:
    """Return the squared distance to 0.35.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Objective value to minimize.
    """
    return float(np.sum((np.asarray(point, dtype=np.float64) - 0.35) ** 2))


def plateau_cost(point: np.ndarray) -> float:
    """Return a constant objective to force consecutive non-improving generations.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Constant finite objective value.
    """
    _ = point
    return 7.5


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


def solve_pso(
    params: Path,
    *,
    objective: Callable[[np.ndarray], float] = smooth_cost,
    max_evaluations: int = 120,
    seed: int = 11,
    p_size: int | None = None,
) -> object:
    """Run one deterministic PSO search through the public `RKO` API.

    Args:
        params (Path): Parameter directory.
        objective (Callable[[np.ndarray], float]): Objective function to minimize.
        max_evaluations (int): Exact per-search evaluation cap.
        seed (int): Seed for reproducibility.
        p_size (int | None): Optional fixed swarm size override.

    Returns:
        object: Result returned by `RKO.solve`.
    """
    hyperparameters = {"PSO": {"p_size": p_size}} if p_size is not None else None
    return RKO(
        Callbacks(decode, objective, 8),
        algorithms=["PSO"],
        params_dir=params,
        adaptation="fixed",
        hyperparameters=hyperparameters,
        max_evaluations=max_evaluations,
        random_state=seed,
        engine="rust",
        n_jobs=1,
    ).solve(10.0)


def test_defaults_preserve_legacy_pso_trajectory(tmp_path: Path) -> None:
    """Explicit `pso_stagnation_restart = false` matches the unmodified packaged configuration."""
    explicit = write_params(tmp_path, "explicit", {"pso_stagnation_restart": "false"})
    baseline = solve_pso(default_params_dir(), max_evaluations=100, seed=13)
    with_explicit = solve_pso(explicit, max_evaluations=100, seed=13)
    assert baseline.cost == with_explicit.cost
    assert list(baseline.keys) == list(with_explicit.keys)
    assert baseline.searches[0].n_evaluations == 100


@pytest.mark.parametrize("p_size", [1, 2, 6])
def test_stagnation_restart_handles_forced_plateau_and_small_swarms(
    tmp_path: Path, p_size: int
) -> None:
    """Forced stagnation across small swarms reproduces identically with exact evaluation counts.

    Args:
        tmp_path (Path): Pytest temporary directory.
        p_size (int): Swarm size exercised.
    """
    params = write_params(
        tmp_path,
        f"plateau_{p_size}",
        {"pso_stagnation_restart": "true", "nelder_mead_budget": "4"},
    )
    first = solve_pso(params, objective=plateau_cost, max_evaluations=160, seed=19, p_size=p_size)
    second = solve_pso(params, objective=plateau_cost, max_evaluations=160, seed=19, p_size=p_size)
    assert first.cost == 7.5
    assert first.cost == second.cost
    assert list(first.keys) == list(second.keys)
    assert first.searches[0].n_evaluations == 160
    assert first.searches[0].stop_reason == "max_evaluations"
    keys = np.asarray(first.keys, dtype=np.float64)
    assert np.all(np.isfinite(keys))
    assert np.all((keys >= 0.0) & (keys < 1.0))


def test_stagnation_restart_with_v3_motion_verifies_objective_and_determinism(
    tmp_path: Path,
) -> None:
    """Combining stagnation restart with symmetric/reflected motion is deterministic and valid."""
    params = write_params(
        tmp_path,
        "combined",
        {
            "boundary": '"reflect"',
            "pso_velocity_init": '"symmetric"',
            "pso_reflect_velocity": "true",
            "pso_stagnation_restart": "true",
            "nelder_mead_budget": "6",
        },
    )
    first = solve_pso(params, objective=smooth_cost, max_evaluations=180, seed=23, p_size=5)
    second = solve_pso(params, objective=smooth_cost, max_evaluations=180, seed=23, p_size=5)
    assert first.cost == second.cost
    assert list(first.keys) == list(second.keys)
    assert first.searches[0].n_evaluations == 180
    assert first.searches[0].stop_reason == "max_evaluations"
    keys = np.asarray(first.keys, dtype=np.float64)
    assert np.all(np.isfinite(keys))
    assert np.all((keys >= 0.0) & (keys < 1.0))
    assert abs(smooth_cost(decode(keys)) - first.cost) < 1e-12


def test_invalid_config_non_pso_and_non_rust_engines_are_rejected(tmp_path: Path) -> None:
    """Non-booleans, non-PSO portfolios, and `python`/`auto` engines raise ValueError."""
    base = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    bad_type = {**base, "run": {**base["run"], "pso_stagnation_restart": 1}}
    with pytest.raises(ValueError, match="pso_stagnation_restart"):
        parse_run_config(bad_type)

    params = write_params(tmp_path, "enabled", {"pso_stagnation_restart": "true"})
    with pytest.raises(ValueError, match="PSO"):
        RKO(
            Callbacks(decode, smooth_cost, 8),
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
            Callbacks(decode, smooth_cost, 8),
            algorithms=["PSO"],
            params_dir=params,
            adaptation="fixed",
            max_evaluations=20,
            random_state=1,
            engine="python",
            execution="sequential",
        ).solve(5.0)

    with pytest.raises(ValueError, match="engine='rust'"):
        RKO(
            Callbacks(decode, smooth_cost, 8),
            algorithms=["PSO"],
            params_dir=params,
            adaptation="fixed",
            max_evaluations=20,
            random_state=1,
            engine="auto",
        ).solve(5.0)
