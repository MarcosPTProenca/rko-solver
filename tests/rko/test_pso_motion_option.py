"""Contract and system tests for opt-in PSO symmetric velocities and reflected motion.

Objective:
- Verify that `pso_velocity_init` defaults to `unit` and `pso_reflect_velocity` defaults to
  `False`, keeping the legacy PSO trajectory unchanged when omitted or set to defaults.
- Verify that `pso_velocity_init = "symmetric"` and `pso_reflect_velocity = true` work
  independently and together through the public `RKO` entry point on the Rust engine, with
  independent objective verification, exact evaluation budgets and seeded reproducibility.
- Verify that unsupported configurations and non-Rust engines are explicitly rejected.

Technical approach:
- Copy the packaged parameter directory and mutate `config.toml` for each scenario.
- Run `RKO` with `Callbacks` and `engine="rust"` on a smooth interior objective, verifying the
  returned keys and cost independently.
- Exercise invalid values and incompatible combinations through both `parse_run_config` and
  `RKO(..., engine=...)`.

Flow (pseudocode):
1. Verify omitted defaults match explicit `unit` + `reject` + `false`.
2. Run the 2x2 combinations of velocity initialization and reflected motion on `engine="rust"`.
3. Verify independent decoding/objective parity, exact global/nested budgets and determinism.
4. Verify rejections for bad names, bad types, `pso_reflect_velocity` without `reflect`,
   non-PSO portfolios and non-Rust engines.

Important criteria:
- Tests verify contracts, budgets and determinism only; no quality or speed claim is made.

Inputs/Outputs:
- Input: mutated `config.toml` directories and fixed seeds.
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
    """Return the squared distance to 0.35.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Objective value to minimize.
    """
    return float(np.sum((np.asarray(point, dtype=np.float64) - 0.35) ** 2))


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


def solve_pso(params: Path, *, max_evaluations: int = 80, seed: int = 11) -> object:
    """Run one deterministic PSO search through the public `RKO` API.

    Args:
        params (Path): Parameter directory.
        max_evaluations (int): Exact per-search evaluation cap.
        seed (int): Seed for reproducibility.

    Returns:
        object: Result returned by `RKO.solve`.
    """
    return RKO(
        Callbacks(decode, cost, 10),
        algorithms=["PSO"],
        params_dir=params,
        adaptation="fixed",
        max_evaluations=max_evaluations,
        random_state=seed,
        engine="rust",
        n_jobs=1,
    ).solve(10.0)


def test_defaults_preserve_legacy_pso_trajectory(tmp_path: Path) -> None:
    """Explicit default settings match the unmodified packaged configuration."""
    explicit = write_params(
        tmp_path,
        "explicit",
        {
            "boundary": '"reject"',
            "pso_velocity_init": '"unit"',
            "pso_reflect_velocity": "false",
        },
    )
    baseline = solve_pso(default_params_dir())
    with_explicit = solve_pso(explicit)
    assert baseline.cost == with_explicit.cost
    assert list(baseline.keys) == list(with_explicit.keys)
    assert baseline.searches[0].n_evaluations == 80


@pytest.mark.parametrize(
    ("name", "updates"),
    [
        ("sym_reject", {"boundary": '"reject"', "pso_velocity_init": '"symmetric"'}),
        ("unit_reflect", {"boundary": '"reflect"', "pso_velocity_init": '"unit"'}),
        (
            "unit_reflect_flip",
            {
                "boundary": '"reflect"',
                "pso_velocity_init": '"unit"',
                "pso_reflect_velocity": "true",
            },
        ),
        (
            "sym_reflect_flip",
            {
                "boundary": '"reflect"',
                "pso_velocity_init": '"symmetric"',
                "pso_reflect_velocity": "true",
                "nelder_mead_budget": "10",
            },
        ),
    ],
)
def test_motion_combinations_verify_objective_budgets_and_reproducibility(
    tmp_path: Path, name: str, updates: dict[str, str]
) -> None:
    """Each opt-in combination reproduces identically and satisfies objective and budget invariants.

    Args:
        tmp_path (Path): Pytest temporary directory.
        name (str): Case identifier.
        updates (dict[str, str]): TOML mutations for the case.
    """
    params = write_params(tmp_path, name, updates)
    first = solve_pso(params, max_evaluations=80, seed=17)
    second = solve_pso(params, max_evaluations=80, seed=17)
    assert first.cost == second.cost
    assert list(first.keys) == list(second.keys)
    assert first.searches[0].n_evaluations == 80
    assert first.searches[0].stop_reason == "max_evaluations"
    keys = np.asarray(first.keys, dtype=np.float64)
    assert np.all(np.isfinite(keys))
    assert np.all((keys >= 0.0) & (keys < 1.0))
    assert abs(cost(decode(keys)) - first.cost) < 1e-12


def test_invalid_config_values_and_non_pso_portfolios_are_rejected(tmp_path: Path) -> None:
    """Unknown names, non-booleans, reflect_velocity without reflect and non-PSO runs fail."""
    base = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    bad_init = {**base, "run": {**base["run"], "pso_velocity_init": "gaussian"}}
    with pytest.raises(ValueError, match="pso_velocity_init"):
        parse_run_config(bad_init)

    bad_flip_type = {**base, "run": {**base["run"], "pso_reflect_velocity": 1}}
    with pytest.raises(ValueError, match="pso_reflect_velocity"):
        parse_run_config(bad_flip_type)

    flip_without_reflect = {
        **base,
        "run": {**base["run"], "boundary": "reject", "pso_reflect_velocity": True},
    }
    with pytest.raises(ValueError, match="boundary"):
        parse_run_config(flip_without_reflect)

    params = write_params(tmp_path, "sym_only", {"pso_velocity_init": '"symmetric"'})
    with pytest.raises(ValueError, match="PSO"):
        RKO(
            Callbacks(decode, cost, 10),
            algorithms=["ILS"],
            params_dir=params,
            adaptation="fixed",
            max_evaluations=20,
            random_state=1,
            engine="rust",
            n_jobs=1,
        ).solve(5.0)

    params_flip = write_params(
        tmp_path,
        "flip_python",
        {"boundary": '"reflect"', "pso_reflect_velocity": "true"},
    )
    with pytest.raises(ValueError, match="engine='rust'"):
        RKO(
            Callbacks(decode, cost, 10),
            algorithms=["PSO"],
            params_dir=params_flip,
            adaptation="fixed",
            max_evaluations=20,
            random_state=1,
            engine="python",
            execution="sequential",
        ).solve(5.0)
