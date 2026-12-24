"""System tests for opt-in interval-gated Nelder-Mead information exchange (#246).

Objective:
- Verify the public `RKO` entry point, TOML configuration parsing, validation, seeded
  single-worker reproducibility, independent objective verification, nested `nelder_mead_budget`,
  legacy default invariance, and non-Rust engine rejection for `nm_exchange_gating`, `tau_min_nm`,
  and `tau_max_nm`.

Technical approach:
- Copy the packaged parameter directory into a temporary workspace and patch `[run]` values.
- Exercise `RKO` through `Callbacks` with exact `max_evaluations` caps and single-worker seeds.

Flow (pseudocode):
1. Verify default TOML values leave gating disabled and match legacy trajectories.
2. Run gated `RKO` solves with nested `nelder_mead_budget` and check exact budgets, independent
   objective verification and seeded reproducibility.
3. Verify invalid bounds, ordering, disabled-custom-threshold, incapable portfolio and non-Rust
   engine configurations are explicitly rejected.

Important criteria:
- Tests verify contracts and determinism only; no speed or quality claim is made.

Inputs/Outputs:
- Input: temporary `params_dir` copies and deterministic quadratic callbacks.
- Output: pytest pass/fail assertions.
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


def decode(keys: np.ndarray) -> np.ndarray:
    """Return keys unchanged as a NumPy vector.

    Args:
        keys (np.ndarray): Random-key vector.

    Returns:
        np.ndarray: Decoded point.
    """
    return np.asarray(keys, dtype=float)


def objective(point: np.ndarray) -> float:
    """Compute squared Euclidean distance to 0.3.

    Args:
        point (np.ndarray): Decoded vector.

    Returns:
        float: Non-negative finite objective.
    """
    diff = np.asarray(point, dtype=float) - 0.3
    return float(np.dot(diff, diff))


def write_params(tmp_path: Path, name: str, overrides: dict[str, str]) -> Path:
    """Copy packaged TOML files and apply line-level overrides in ``config.toml``.

    Args:
        tmp_path (Path): Temporary test root.
        name (str): Subdirectory name.
        overrides (dict[str, str]): Mapping from ``[run]`` key to TOML literal string.

    Returns:
        Path: Path to the mutated parameter directory.
    """
    dest = tmp_path / name
    shutil.copytree(default_params_dir(), dest)
    config_path = dest / "config.toml"
    text = config_path.read_text(encoding="utf-8")
    for key, literal in overrides.items():
        text, count = re.subn(
            rf"(?m)^{re.escape(key)}\s*=.*$",
            f"{key} = {literal}",
            text,
            count=1,
        )
        assert count == 1, f"missing key {key} in packaged config.toml"
    config_path.write_text(text, encoding="utf-8")
    return dest


def test_default_disabled_matches_legacy_and_gated_is_reproducible(tmp_path: Path) -> None:
    """Disabled gating preserves legacy results; enabled gating is reproducible and verified.

    Args:
        tmp_path (Path): Temporary test directory.
    """
    explicit_off = write_params(
        tmp_path,
        "explicit_off",
        {"nm_exchange_gating": "false", "tau_min_nm": "0.005", "tau_max_nm": "0.20"},
    )
    problem = Callbacks(decode, objective, 6)
    legacy = RKO(
        problem,
        algorithms=["SA", "ILS"],
        adaptation="fixed",
        engine="rust",
        n_jobs=1,
        random_state=19,
        max_evaluations=80,
    ).solve(30.0)
    explicit = RKO(
        problem,
        algorithms=["SA", "ILS"],
        adaptation="fixed",
        params_dir=explicit_off,
        engine="rust",
        n_jobs=1,
        random_state=19,
        max_evaluations=80,
    ).solve(30.0)
    assert legacy.cost == explicit.cost
    assert list(legacy.keys) == list(explicit.keys)

    gated_dir = write_params(
        tmp_path,
        "gated",
        {
            "nm_exchange_gating": "true",
            "tau_min_nm": "0.05",
            "tau_max_nm": "0.25",
            "nelder_mead_budget": "10",
            "rvnd_nelder_mead": "false",
        },
    )
    first = RKO(
        problem,
        algorithms=["SA", "ILS"],
        adaptation="fixed",
        params_dir=gated_dir,
        engine="rust",
        n_jobs=1,
        random_state=19,
        max_evaluations=100,
    ).solve(30.0)
    second = RKO(
        problem,
        algorithms=["SA", "ILS"],
        adaptation="fixed",
        params_dir=gated_dir,
        engine="rust",
        n_jobs=1,
        random_state=19,
        max_evaluations=100,
    ).solve(30.0)
    assert first.cost == second.cost
    assert list(first.keys) == list(second.keys)
    assert all(search.n_evaluations == 100 for search in first.searches)
    recomputed = objective(decode(np.asarray(first.keys)))
    assert abs(recomputed - first.cost) < 1e-12


def test_validation_rejects_bad_thresholds_incapable_portfolio_and_python_engine(
    tmp_path: Path,
) -> None:
    """Invalid thresholds, MultiStart-only portfolios and Python engine raise ValueError.

    Args:
        tmp_path (Path): Temporary test directory.
    """
    base = tomllib.loads((default_params_dir() / "config.toml").read_text(encoding="utf-8"))
    assert base["run"]["nm_exchange_gating"] is False
    assert base["run"]["tau_min_nm"] == 0.005
    assert base["run"]["tau_max_nm"] == 0.20

    bad_runs = [
        {"nm_exchange_gating": "yes"},
        {"nm_exchange_gating": True, "tau_min_nm": -0.01},
        {"nm_exchange_gating": True, "tau_max_nm": 1.5},
        {"nm_exchange_gating": True, "tau_min_nm": 0.30, "tau_max_nm": 0.20},
        {"nm_exchange_gating": False, "tau_min_nm": 0.01},
        {"nm_exchange_gating": False, "tau_max_nm": 0.15},
    ]
    for patch in bad_runs:
        mutated = {**base, "run": {**base["run"], **patch}}
        with pytest.raises(ValueError):
            parse_run_config(mutated)

    gated_dir = write_params(tmp_path, "gated_only_ms", {"nm_exchange_gating": "true"})
    problem = Callbacks(decode, objective, 6)
    with pytest.raises(ValueError, match="Nelder-Mead exchange"):
        RKO(
            problem,
            algorithms=["MultiStart"],
            adaptation="fixed",
            params_dir=gated_dir,
            engine="rust",
            n_jobs=1,
            random_state=7,
            max_evaluations=40,
        ).solve(30.0)

    with pytest.raises(ValueError, match="nm_exchange_gating"):
        RKO(
            problem,
            algorithms=["SA"],
            adaptation="fixed",
            params_dir=gated_dir,
            engine="python",
            execution="sequential",
            random_state=7,
            max_evaluations=40,
        ).solve(30.0)
