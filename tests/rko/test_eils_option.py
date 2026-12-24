"""Contract tests for the opt-in Enhanced Iterated Local Search (E-ILS) selection.

Objective:
- Verify that E-ILS is selectable by name on the Rust engine only, runs deterministically with
  the exact evaluation cap, and is absent from the default portfolio.
- Verify explicit rejection of unsupported combinations: Python, C++ and auto engines, online
  (Q-learning) control, and out-of-domain offline parameters.

Technical approach:
- Invoke the public `RKO` entry point on a small continuous objective with an interior optimum.
- Copy the packaged parameter directory and overwrite `eils.toml` for invalid-value cases.
- Construct the Python holder class directly to check its constructor domain and refusal to run.

Flow (pseudocode):
1. Check the packaged default portfolio excludes `EILS`.
2. Reject non-Rust engines and online control before any search starts.
3. Run the Rust engine twice with a fixed seed; check determinism, budget and the witness.
4. Reject out-of-domain offline values from the copied parameter directory.

Important criteria:
- Tests verify the acceptance contract and invariants only; no quality or speed claim is made.

Inputs/Outputs:
- Input: decode/cost callbacks, parameter directories with mutated `eils.toml`.
- Output: assertions on results, budgets, parsed configuration and raised ValueError messages.
"""

from __future__ import annotations

import numpy as np
import pytest
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.metaheuristics.eils import EILS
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


def solve_with(params_dir: Path | None = None, **options: object) -> object:
    """Run the public solver on the E-ILS selection with the given options.

    Args:
        params_dir (Path | None): Optional parameter directory.
        **options (object): Extra keyword arguments forwarded to `RKO`.

    Returns:
        object: The solver result.
    """
    settings: dict[str, object] = {
        "algorithms": ["EILS"],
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
    return RKO(Callbacks(decode, cost, DIMENSION), **settings).solve(10.0)


def copy_params(tmp_path: Path, literal_by_key: dict[str, str]) -> Path:
    """Write a parameter directory whose `eils.toml` carries the given offline literals.

    Args:
        tmp_path (Path): Temporary directory that receives the copy.
        literal_by_key (dict[str, str]): Offline key to TOML literal overrides.

    Returns:
        Path: Parameter directory holding the rewritten `eils.toml`.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    values = {"beta_min": "0.10", "beta_max": "0.40", "nmax": "3"} | literal_by_key
    body = "".join(f"{key} = {literal}\n" for key, literal in values.items())
    (params / "eils.toml").write_text(f"[offline]\n{body}\n[online]\n", encoding="utf-8")
    return params


def test_default_portfolio_excludes_eils() -> None:
    """The packaged default portfolio never selects E-ILS; it is opt-in only."""
    config = parse_run_config(load_config())
    assert "EILS" not in config.active_metaheuristics


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_non_rust_engines_reject_eils(engine: str) -> None:
    """E-ILS raises a ValueError naming the supported engine for every other engine.

    Args:
        engine (str): Requested engine that must refuse E-ILS.
    """
    with pytest.raises(ValueError, match="EILS"):
        solve_with(engine=engine)


def test_online_control_is_rejected_explicitly() -> None:
    """Adaptive (Q-learning) control is refused rather than silently run offline."""
    with pytest.raises(ValueError, match="offline"):
        solve_with(adaptation="adaptive")


def test_rust_runs_are_deterministic_and_exactly_budgeted() -> None:
    """Two seeded single-worker runs agree, spend the exact cap and witness the incumbent."""
    first = solve_with()
    second = solve_with()
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == 250
    assert cost(np.asarray(first.keys)) == pytest.approx(first.cost)
    assert all(0.0 <= key < 1.0 for key in first.keys)


@pytest.mark.parametrize(
    "literal_by_key",
    [
        {"beta_min": "0.5", "beta_max": "0.1"},
        {"beta_min": "-0.1"},
        {"beta_max": "1.5"},
        {"nmax": "0"},
        {"nmax": "2.5"},
    ],
    ids=["min_above_max", "negative_min", "max_above_one", "zero_nmax", "fractional_nmax"],
)
def test_out_of_domain_offline_values_are_rejected(
    tmp_path: Path, literal_by_key: dict[str, str]
) -> None:
    """Invalid offline E-ILS values raise a ValueError before any search runs.

    Args:
        tmp_path (Path): Pytest temporary directory.
        literal_by_key (dict[str, str]): Offline key to invalid TOML literal replacements.
    """
    params = copy_params(tmp_path, literal_by_key)
    with pytest.raises(ValueError, match="EILS"):
        solve_with(params_dir=params)


def test_holder_validates_domain_and_refuses_python_execution() -> None:
    """The Python holder accepts a valid domain, rejects bad scalars and refuses to solve."""
    holder = EILS(None, decode, cost, DIMENSION, beta_min=0.1, beta_max=0.4, nmax=3.0)
    assert (holder.beta_min, holder.beta_max, holder.nmax) == (0.1, 0.4, 3.0)
    with pytest.raises(ValueError, match="engine='rust'"):
        holder.solve(1.0)
    with pytest.raises(ValueError):
        EILS(None, decode, cost, DIMENSION, beta_min=0.5, beta_max=0.1, nmax=3.0)
    with pytest.raises(ValueError):
        EILS(None, decode, cost, DIMENSION, beta_min=0.1, beta_max=0.4, nmax=0.5)
