"""Contract and system tests for opt-in randomized, sweep-bounded RVND orchestration.

Objective:
- Verify that `rvnd_order`, `rvnd_max_sweeps`, and `rvnd_nelder_mead` preserve legacy
  fixed-order RVND trajectories under their defaults.
- Verify that each ablation axis and the full RKO 3.0 RVND combination (`random`, `20`,
  `rvnd_nelder_mead = false`, `chaos_local_search = true`) run deterministically on the Rust
  engine with exact evaluation budgets and independently verified objectives.
- Verify that invalid values and non-Rust engines (`python`, `auto`) are explicitly rejected.

Technical approach:
- Copy the packaged parameter directory and mutate `config.toml` for each test case.
- Run `RKO` with `Callbacks` and `engine="rust"` on a deterministic smooth objective.
- Exercise invalid TOML values through `parse_run_config` and engine rejections through `RKO`.

Flow (pseudocode):
1. Compare unmodified defaults with explicit default RVND settings under a fixed seed.
2. Run each ablation axis independently and in full RKO 3.0 combination; verify determinism,
   key bounds, objective consistency and exact evaluation budget.
3. Verify explicit `ValueError` rejections for invalid values and non-Rust engines.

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


def solve_ils(params: Path, *, max_evaluations: int = 120, seed: int = 13) -> object:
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


def test_defaults_preserve_legacy_rvnd_trajectory(tmp_path: Path) -> None:
    """Explicit default RVND settings match unmodified packaged defaults bit for bit."""
    explicit = write_params(
        tmp_path,
        "explicit_defaults",
        {
            "rvnd_order": '"fixed"',
            "rvnd_max_sweeps": "0",
            "rvnd_nelder_mead": "true",
        },
    )
    baseline = solve_ils(default_params_dir())
    with_explicit = solve_ils(explicit)
    assert baseline.cost == with_explicit.cost
    assert list(baseline.keys) == list(with_explicit.keys)
    assert baseline.searches[0].n_evaluations == 120


@pytest.mark.parametrize(
    ("name", "updates"),
    [
        ("random_only", {"rvnd_order": '"random"'}),
        ("cap_only", {"rvnd_max_sweeps": "5"}),
        ("no_nm_only", {"rvnd_nelder_mead": "false"}),
        (
            "full_v3_rvnd",
            {
                "rvnd_order": '"random"',
                "rvnd_max_sweeps": "20",
                "rvnd_nelder_mead": "false",
                "chaos_local_search": "true",
            },
        ),
    ],
)
def test_rvnd_ablation_axes_are_deterministic_and_verified(
    tmp_path: Path, name: str, updates: dict[str, str]
) -> None:
    """Each RVND ablation axis and their v3 combination run deterministically under budgets."""
    params = write_params(tmp_path, name, updates)
    first = solve_ils(params, max_evaluations=120, seed=29)
    second = solve_ils(params, max_evaluations=120, seed=29)
    assert first.cost == second.cost
    assert list(first.keys) == list(second.keys)
    assert first.searches[0].n_evaluations == 120
    assert first.searches[0].stop_reason == "max_evaluations"
    keys = np.asarray(first.keys, dtype=np.float64)
    assert np.all(np.isfinite(keys))
    assert np.all((keys >= 0.0) & (keys < 1.0))
    assert abs(cost(decode(keys)) - first.cost) < 1e-12


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rvnd_order", "shuffled"),
        ("rvnd_order", 1),
        ("rvnd_max_sweeps", -1),
        ("rvnd_max_sweeps", True),
        ("rvnd_max_sweeps", 10_001),
        ("rvnd_max_sweeps", "20"),
        ("rvnd_nelder_mead", "false"),
        ("rvnd_nelder_mead", 0),
    ],
)
def test_invalid_rvnd_settings_are_rejected(key: str, value: object) -> None:
    """Invalid RVND settings raise ValueError during configuration parsing."""
    base = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    bad = {**base, "run": {**base["run"], key: value}}
    with pytest.raises(ValueError, match=key):
        parse_run_config(bad)


@pytest.mark.parametrize("engine", ["python", "auto"])
@pytest.mark.parametrize(
    ("key", "literal"),
    [
        ("rvnd_order", '"random"'),
        ("rvnd_max_sweeps", "20"),
        ("rvnd_nelder_mead", "false"),
    ],
)
def test_non_rust_engines_reject_rvnd_options(
    tmp_path: Path, engine: str, key: str, literal: str
) -> None:
    """Python and auto engines refuse non-default RVND orchestration options explicitly."""
    params = write_params(tmp_path, f"{engine}_{key}", {key: literal})
    extra = {"execution": "sequential"} if engine == "python" else {}
    with pytest.raises(ValueError, match=key):
        RKO(
            Callbacks(decode, cost, 8),
            algorithms=["ILS"],
            params_dir=params,
            adaptation="fixed",
            max_evaluations=20,
            random_state=1,
            engine=engine,
            **extra,
        ).solve(5.0)
