"""Contract tests for the opt-in Continuous Ant Colony Optimization (ACOR) selection.

Objective:
- Verify that ACOR is selectable by name on the Rust engine only, runs deterministically in
  both fixed and adaptive Q-learning modes with exact evaluation caps, and is absent from the
  default portfolio.
- Verify explicit rejection of unsupported engines (`python`, `cpp`, `auto`) and out-of-domain
  parameters (`k`, `m`, `q`, `xi`) via TOML, hyperparameters and direct class construction.

Technical approach:
- Invoke the public `RKO` entry point on a continuous quadratic objective with an interior
  optimum and on very small dimensions (`n = 1, 2`).
- Copy the packaged parameter directory and mutate `acor.toml` for invalid-value cases.
- Construct the Python `ACOR` holder directly to verify validation and refusal to run.

Flow (pseudocode):
1. Check the packaged default portfolio excludes `ACOR`.
2. Reject non-Rust engines before any search starts.
3. Run the Rust engine in fixed and adaptive modes; check determinism, budget and witness.
4. Check custom hyperparameters, small dimensions, and out-of-domain parameter rejections.

Important criteria:
- Tests verify the acceptance contract and invariants only; no quality or speed claim is made.

Inputs/Outputs:
- Input: decode/cost callbacks, parameter directories with mutated `acor.toml`.
- Output: assertions on results, budgets, witnesses and raised ValueError messages.
"""

from __future__ import annotations

import numpy as np
import pytest
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.metaheuristics.acor import ACOR
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.parameters.loader import default_params_dir
from rko_solver.parameters.loader import load_config

DIMENSION = 10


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
    """Run the public solver on the ACOR selection with the given options.

    Args:
        params_dir (Path | None): Optional parameter directory.
        dimension (int): Number of random keys.
        **options (object): Extra keyword arguments forwarded to `RKO`.

    Returns:
        object: The solver result.
    """
    settings: dict[str, object] = {
        "algorithms": ["ACOR"],
        "adaptation": "fixed",
        "max_evaluations": 120,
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
    """Write a parameter directory whose `acor.toml` carries the given literal overrides.

    Args:
        tmp_path (Path): Temporary directory that receives the copy.
        offline_overrides (dict[str, str] | None): Offline key to TOML literal overrides.
        online_overrides (dict[str, str] | None): Online key to TOML literal overrides.

    Returns:
        Path: Parameter directory holding the rewritten `acor.toml`.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    offline = {"k": "10", "m": "2", "q": "0.05", "xi": "0.85"} | (offline_overrides or {})
    online = {
        "k": "[6.0, 10.0]",
        "m": "[2.0, 3.0]",
        "q": "[0.01, 0.1]",
        "xi": "[0.80, 0.85]",
    } | (online_overrides or {})
    offline_body = "".join(f"{key} = {literal}\n" for key, literal in offline.items())
    online_body = "".join(f"{key} = {literal}\n" for key, literal in online.items())
    (params / "acor.toml").write_text(
        f"[offline]\n{offline_body}\n[online]\n{online_body}",
        encoding="utf-8",
    )
    return params


def test_default_portfolio_excludes_acor() -> None:
    """The packaged default portfolio never selects ACOR; it is opt-in only."""
    config = parse_run_config(load_config())
    assert "ACOR" not in config.active_metaheuristics


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_non_rust_engines_reject_acor(engine: str) -> None:
    """ACOR raises a ValueError naming the algorithm for every non-Rust engine.

    Args:
        engine (str): Requested engine that must refuse ACOR.
    """
    with pytest.raises(ValueError, match="ACOR"):
        solve_with(engine=engine)


@pytest.mark.parametrize("adaptation", ["fixed", "adaptive"])
def test_rust_runs_are_deterministic_and_exactly_budgeted(adaptation: str) -> None:
    """Seeded single-worker runs agree, spend the exact cap and witness the incumbent.

    Args:
        adaptation (str): Control mode under test (`fixed` or `adaptive`).
    """
    first = solve_with(adaptation=adaptation)
    second = solve_with(adaptation=adaptation)
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == 120
    assert cost(decode(np.asarray(first.keys))) == pytest.approx(first.cost)
    assert all(0.0 <= key < 1.0 for key in first.keys)


@pytest.mark.parametrize("dimension", [1, 2])
def test_small_dimension_smoke_runs_with_custom_hyperparameters(dimension: int) -> None:
    """Bounded-work smoke runs on tiny dimensions honor exact budgets and custom parameters.

    Args:
        dimension (int): Random-key dimension (1 or 2).
    """
    result = solve_with(
        dimension=dimension,
        max_evaluations=30,
        hyperparameters={"ACOR": {"k": 4, "m": 2, "q": 0.1, "xi": 0.85}},
    )
    assert result.searches[0].n_evaluations == 30
    assert len(result.keys) == dimension
    assert cost(decode(np.asarray(result.keys))) == pytest.approx(result.cost)
    assert all(0.0 <= key < 1.0 for key in result.keys)


@pytest.mark.parametrize(
    "offline_overrides",
    [
        {"k": "1"},
        {"k": "0"},
        {"m": "0"},
        {"q": "0.0"},
        {"q": "-0.1"},
        {"xi": "0.0"},
        {"xi": "-0.5"},
    ],
    ids=["k_one", "k_zero", "m_zero", "q_zero", "q_negative", "xi_zero", "xi_negative"],
)
def test_out_of_domain_offline_values_are_rejected(
    tmp_path: Path, offline_overrides: dict[str, str]
) -> None:
    """Invalid offline ACOR values raise a ValueError before any search runs.

    Args:
        tmp_path (Path): Pytest temporary directory.
        offline_overrides (dict[str, str]): Offline key to invalid TOML literal replacements.
    """
    params = copy_params(tmp_path, offline_overrides=offline_overrides)
    with pytest.raises(ValueError, match="ACOR"):
        solve_with(params_dir=params)


def test_out_of_domain_online_values_are_rejected(tmp_path: Path) -> None:
    """Invalid online ACOR grid entries raise a ValueError in adaptive mode.

    Args:
        tmp_path (Path): Pytest temporary directory.
    """
    params = copy_params(tmp_path, online_overrides={"k": "[1.0, 4.0]"})
    with pytest.raises(ValueError, match="ACOR"):
        solve_with(params_dir=params, adaptation="adaptive")


def test_holder_validates_domain_and_refuses_python_execution() -> None:
    """The Python holder accepts valid settings, rejects invalid ones and refuses to solve."""
    holder = ACOR(None, decode, cost, DIMENSION, k=10, m=2, q=0.05, xi=0.85)
    assert (holder.k, holder.m, holder.q, holder.xi) == (10, 2, 0.05, 0.85)
    with pytest.raises(ValueError, match="engine='rust'"):
        holder.solve(1.0)
    with pytest.raises(ValueError, match="unknown"):
        ACOR(None, decode, cost, DIMENSION, bogus=1.0)
    with pytest.raises(ValueError):
        ACOR(None, decode, cost, DIMENSION, k=1)
    with pytest.raises(ValueError):
        ACOR(None, decode, cost, DIMENSION, m=0)
    with pytest.raises(ValueError):
        ACOR(None, decode, cost, DIMENSION, q=0.0)
    with pytest.raises(ValueError):
        ACOR(None, decode, cost, DIMENSION, xi=-1.0)
