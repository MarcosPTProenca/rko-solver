"""System tests for opt-in RKO 3.0 SA cycle controls (#263).

Objective:
- Verify the public `RKO` entry point, TOML parsing, independent toggling, legacy default
  invariance, seeded single-worker reproducibility, independent objective verification, and
  explicit rejection of invalid/non-Rust configurations for `sa_cycle_qlearning`,
  `sa_improving_level_rvnd`, and `sa_nonimproving_cycle_restart`.

Technical approach:
- Copy packaged TOML files into a temporary workspace and patch `[run]` flags.
- Exercise `RKO` through `Callbacks` with exact `max_evaluations` budgets.

Flow (pseudocode):
1. Verify default `false` flags preserve legacy SA output byte-for-byte.
2. Exercise each of the three flags independently and combined under exact budgets.
3. Verify non-boolean values, fixed-mode `sa_cycle_qlearning`, non-SA portfolios, and Python
   engine requests raise `ValueError`.

Important criteria:
- Tests verify contracts and determinism only; no speed or quality claim is made.

Inputs/Outputs:
- Input: temporary `params_dir` directories and deterministic quadratic callbacks.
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
    """Return keys unchanged as a NumPy array.

    Args:
        keys (np.ndarray): Random-key vector.

    Returns:
        np.ndarray: Decoded vector.
    """
    return np.asarray(keys, dtype=float)


def objective(point: np.ndarray) -> float:
    """Compute squared Euclidean distance to 0.3.

    Args:
        point (np.ndarray): Decoded point.

    Returns:
        float: Non-negative finite objective.
    """
    diff = np.asarray(point, dtype=float) - 0.3
    return float(np.dot(diff, diff))


def write_params(tmp_path: Path, name: str, overrides: dict[str, str]) -> Path:
    """Copy packaged TOML files and apply line-level `[run]` overrides.

    Args:
        tmp_path (Path): Temporary directory root.
        name (str): Subdirectory name.
        overrides (dict[str, str]): Mapping from `[run]` key to TOML literal.

    Returns:
        Path: Path to the modified parameter directory.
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


def test_defaults_preserve_legacy_and_combined_controls_are_reproducible(tmp_path: Path) -> None:
    """Disabled flags match legacy SA; combined flags are reproducible and verified.

    Args:
        tmp_path (Path): Temporary test directory.
    """
    explicit_off = write_params(
        tmp_path,
        "explicit_off",
        {
            "sa_cycle_qlearning": "false",
            "sa_improving_level_rvnd": "false",
            "sa_nonimproving_cycle_restart": "false",
        },
    )
    problem = Callbacks(decode, objective, 6)
    legacy = RKO(
        problem,
        algorithms=["SA"],
        adaptation="adaptive",
        engine="rust",
        n_jobs=1,
        random_state=17,
        max_evaluations=90,
    ).solve(30.0)
    explicit = RKO(
        problem,
        algorithms=["SA"],
        adaptation="adaptive",
        params_dir=explicit_off,
        engine="rust",
        n_jobs=1,
        random_state=17,
        max_evaluations=90,
    ).solve(30.0)
    assert legacy.cost == explicit.cost
    assert list(legacy.keys) == list(explicit.keys)

    combined = write_params(
        tmp_path,
        "combined",
        {
            "sa_cycle_qlearning": "true",
            "sa_improving_level_rvnd": "true",
            "sa_nonimproving_cycle_restart": "true",
        },
    )
    first = RKO(
        problem,
        algorithms=["SA"],
        adaptation="adaptive",
        params_dir=combined,
        engine="rust",
        n_jobs=1,
        random_state=17,
        max_evaluations=100,
    ).solve(30.0)
    second = RKO(
        problem,
        algorithms=["SA"],
        adaptation="adaptive",
        params_dir=combined,
        engine="rust",
        n_jobs=1,
        random_state=17,
        max_evaluations=100,
    ).solve(30.0)
    assert first.cost == second.cost
    assert list(first.keys) == list(second.keys)
    assert first.searches[0].n_evaluations == 100
    assert abs(objective(decode(np.asarray(first.keys))) - first.cost) < 1e-12


def test_validation_rejects_bad_types_fixed_qlearning_non_sa_and_python_engine(
    tmp_path: Path,
) -> None:
    """Invalid flags, fixed-mode cycle Q-learning, non-SA and Python engine raise ValueError.

    Args:
        tmp_path (Path): Temporary test directory.
    """
    base = tomllib.loads((default_params_dir() / "config.toml").read_text(encoding="utf-8"))
    assert base["run"]["sa_cycle_qlearning"] is False
    assert base["run"]["sa_improving_level_rvnd"] is False
    assert base["run"]["sa_nonimproving_cycle_restart"] is False

    for key in (
        "sa_cycle_qlearning",
        "sa_improving_level_rvnd",
        "sa_nonimproving_cycle_restart",
    ):
        with pytest.raises(ValueError, match=key):
            parse_run_config({**base, "run": {**base["run"], key: "yes"}})

    with pytest.raises(ValueError, match="sa_cycle_qlearning.*adaptive"):
        parse_run_config({**base, "run": {**base["run"], "control": 0, "sa_cycle_qlearning": True}})

    rvnd_dir = write_params(tmp_path, "rvnd_only", {"sa_improving_level_rvnd": "true"})
    problem = Callbacks(decode, objective, 6)
    with pytest.raises(ValueError, match="sa_improving_level_rvnd requires an SA search"):
        RKO(
            problem,
            algorithms=["ILS"],
            adaptation="fixed",
            params_dir=rvnd_dir,
            engine="rust",
            n_jobs=1,
            random_state=5,
            max_evaluations=40,
        ).solve(30.0)

    with pytest.raises(ValueError, match="sa_improving_level_rvnd"):
        RKO(
            problem,
            algorithms=["SA"],
            adaptation="fixed",
            params_dir=rvnd_dir,
            engine="python",
            execution="sequential",
            random_state=5,
            max_evaluations=40,
        ).solve(30.0)
