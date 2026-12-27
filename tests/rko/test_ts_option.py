"""Contract tests for the opt-in Adaptive Tabu Search (TS) selection.

Objective:
- Verify that TS is selectable by name on the Rust engine only, supports both fixed and
  adaptive Q-learning modes, runs deterministically with exact evaluation budgets, and is
  absent from the packaged default portfolio.
- Verify explicit rejection of unsupported combinations: Python, C++ and auto engines, and
  out-of-domain offline or online parameters.

Technical approach:
- Invoke the public `RKO` entry point on a small continuous objective with an interior optimum.
- Copy the packaged parameter directory and mutate `ts.toml` for invalid-value cases.
- Construct the Python holder class directly to check its constructor domain and refusal to run.

Flow (pseudocode):
1. Check the packaged default portfolio excludes `TS`.
2. Reject non-Rust engines before any search starts.
3. Run the Rust engine twice in fixed and adaptive modes; check determinism, budget and witness.
4. Exercise small dimensions (`n=1, 2`) and offline hyperparameter overrides.
5. Reject out-of-domain offline and online values from copied parameter directories.

Important criteria:
- Tests verify the acceptance contract and invariants only; no quality or speed claim is made.

Inputs/Outputs:
- Input: decode/cost callbacks, parameter directories with mutated `ts.toml`.
- Output: assertions on results, budgets, parsed configuration and raised ValueError messages.
"""

from __future__ import annotations

import numpy as np
import pytest
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.metaheuristics.ts import TS
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.parameters.loader import default_params_dir
from rko_solver.parameters.loader import load_config

DIMENSION = 12


def decode(keys: np.ndarray) -> np.ndarray:
    """Return the keys as an array, without transformation.

    Args:
        keys (np.ndarray): Random keys.

    Returns:
        np.ndarray: The keys as an array.
    """
    return np.array(keys)


def cost(point: np.ndarray) -> float:
    """Return the squared distance to 0.3, a smooth objective with an interior optimum.

    Args:
        point (np.ndarray): Decoded keys.

    Returns:
        float: Objective to minimize.
    """
    return float(np.square(np.asarray(point) - 0.3).sum())


def solve_with(
    params_dir: Path | None = None,
    dimension: int = DIMENSION,
    **options: object,
) -> object:
    """Run the public solver on the TS selection with the given options.

    Args:
        params_dir (Path | None): Optional parameter directory.
        dimension (int): Number of random keys.
        **options (object): Extra keyword arguments forwarded to `RKO`.

    Returns:
        object: The solver result.
    """
    settings: dict[str, object] = {
        "algorithms": ["TS"],
        "adaptation": "fixed",
        "max_evaluations": 250,
        "random_state": 17,
        "engine": "rust",
        "n_jobs": 1,
    }
    settings.update(options)
    if settings["engine"] != "rust":
        settings.pop("n_jobs")
    if params_dir is not None:
        settings["params_dir"] = params_dir
    return RKO(Callbacks(decode, cost, dimension), **settings).solve(10.0)


def copy_params(
    tmp_path: Path,
    offline_overrides: dict[str, str] | None = None,
    online_overrides: dict[str, str] | None = None,
) -> Path:
    """Write a parameter directory whose `ts.toml` carries the given literal overrides.

    Args:
        tmp_path (Path): Temporary directory that receives the copy.
        offline_overrides (dict[str, str] | None): Offline key to TOML literal overrides.
        online_overrides (dict[str, str] | None): Online key to TOML literal overrides.

    Returns:
        Path: Parameter directory holding the rewritten `ts.toml`.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    offline = {
        "max_no_improvement": "1000",
        "tabu_tenure": "20",
        "neighborhood_size": "0.50",
        "beta_min": "0.05",
        "beta_max": "0.25",
    } | (offline_overrides or {})
    online = {
        "max_no_improvement": "[500, 1000]",
        "tabu_tenure": "[10, 20]",
        "neighborhood_size": "[0.70, 0.80, 0.90]",
        "beta_min": "[0.05]",
        "beta_max": "[0.25]",
    } | (online_overrides or {})
    off_body = "".join(f"{key} = {literal}\n" for key, literal in offline.items())
    on_body = "".join(f"{key} = {literal}\n" for key, literal in online.items())
    (params / "ts.toml").write_text(f"[offline]\n{off_body}\n[online]\n{on_body}", encoding="utf-8")
    return params


def test_default_portfolio_excludes_ts() -> None:
    """The packaged default portfolio never selects TS; it is opt-in only."""
    config = parse_run_config(load_config())
    assert "TS" not in config.active_metaheuristics


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_non_rust_engines_reject_ts(engine: str) -> None:
    """TS raises a ValueError naming the supported engine for every other engine.

    Args:
        engine (str): Requested engine that must refuse TS.
    """
    with pytest.raises(ValueError, match="TS"):
        solve_with(engine=engine)


@pytest.mark.parametrize("adaptation", ["fixed", "adaptive"])
def test_rust_runs_are_deterministic_and_exactly_budgeted(adaptation: str) -> None:
    """Two seeded single-worker runs agree, spend the exact cap and witness the incumbent.

    Args:
        adaptation (str): Either `fixed` (offline) or `adaptive` (Q-learning).
    """
    first = solve_with(adaptation=adaptation)
    second = solve_with(adaptation=adaptation)
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].algorithm == "TS"
    assert first.searches[0].n_evaluations == 250
    assert cost(decode(np.asarray(first.keys))) == pytest.approx(first.cost)
    assert all(0.0 <= key < 1.0 for key in first.keys)


@pytest.mark.parametrize("dimension", [1, 2])
def test_small_dimensions_smoke_fixture(dimension: int) -> None:
    """Bounded-work smoke fixture runs cleanly for `n = 1` and `n = 2`.

    Args:
        dimension (int): Small key dimension to exercise edge cases.
    """
    result = solve_with(
        dimension=dimension,
        max_evaluations=60,
        hyperparameters={
            "TS": {
                "max_no_improvement": 3,
                "tabu_tenure": 2,
                "neighborhood_size": 0.5,
                "beta_min": 0.05,
                "beta_max": 0.25,
            }
        },
    )
    assert len(result.keys) == dimension
    assert result.searches[0].n_evaluations == 60
    assert cost(decode(np.asarray(result.keys))) == pytest.approx(result.cost)
    assert all(0.0 <= key < 1.0 for key in result.keys)


@pytest.mark.parametrize(
    "offline_overrides",
    [
        {"max_no_improvement": "0"},
        {"max_no_improvement": "2.5"},
        {"tabu_tenure": "-1"},
        {"tabu_tenure": "1.5"},
        {"neighborhood_size": "0.0"},
        {"neighborhood_size": "-0.5"},
        {"beta_min": "0.4", "beta_max": "0.1"},
        {"beta_min": "-0.1"},
        {"beta_max": "1.2"},
    ],
    ids=[
        "zero_stagnation",
        "fractional_stagnation",
        "negative_tenure",
        "fractional_tenure",
        "zero_neighborhood",
        "negative_neighborhood",
        "min_above_max",
        "negative_beta_min",
        "beta_max_above_one",
    ],
)
def test_out_of_domain_offline_values_are_rejected(
    tmp_path: Path, offline_overrides: dict[str, str]
) -> None:
    """Invalid offline TS values raise a ValueError before any search runs.

    Args:
        tmp_path (Path): Pytest temporary directory.
        offline_overrides (dict[str, str]): Offline key to invalid TOML literal replacements.
    """
    params = copy_params(tmp_path, offline_overrides=offline_overrides)
    with pytest.raises(ValueError, match="TS"):
        solve_with(params_dir=params, adaptation="fixed")


def test_out_of_domain_online_grid_is_rejected(tmp_path: Path) -> None:
    """Invalid online TS grid values raise a ValueError before any search runs.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    params = copy_params(tmp_path, online_overrides={"neighborhood_size": "[0.0]"})
    with pytest.raises(ValueError, match="TS"):
        solve_with(params_dir=params, adaptation="adaptive")


def test_holder_validates_domain_and_refuses_python_execution() -> None:
    """The Python holder accepts valid scalars, rejects invalid ones and refuses to solve."""
    holder = TS(
        None,
        decode,
        cost,
        DIMENSION,
        max_no_improvement=50,
        tabu_tenure=0,
        neighborhood_size=0.5,
        beta_min=0.05,
        beta_max=0.25,
    )
    assert (holder.max_no_improvement, holder.tabu_tenure) == (50, 0)
    with pytest.raises(ValueError, match="engine='rust'"):
        holder.solve(1.0)
    with pytest.raises(ValueError):
        TS(None, decode, cost, DIMENSION, unknown_param=1)
    with pytest.raises(ValueError):
        TS(None, decode, cost, DIMENSION, beta_min=0.5, beta_max=0.1)
