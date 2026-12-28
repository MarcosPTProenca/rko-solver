"""Contract tests for the opt-in sparse edge-histogram EDA selection.

Objective:
- Verify that EDA is selectable by name on the Rust engine only, runs deterministically with
  exact evaluation budgets in both offline and adaptive modes, and is absent from the default
  portfolio.
- Verify independent decoding/objective witness, explicit pool_injection off vs on, bounded-work
  smoke execution, and explicit rejection of unsupported engines and invalid parameters.

Technical approach:
- Invoke the public `RKO` entry point on a deterministic order-based objective (permutation
  sorting distance) and a bounded-work smoke fixture.
- Copy the packaged parameter directory and mutate `eda.toml` for invalid-value and
  `pool_injection` cases.
- Construct the Python holder class directly to check its constructor domain and refusal to run.

Flow (pseudocode):
1. Verify the packaged default portfolio excludes `EDA`.
2. Reject non-Rust engines before any search starts.
3. Run offline and adaptive Rust searches twice with a fixed seed; verify determinism, exact
   budget and independent decoding/objective witness.
4. Verify explicit `pool_injection` parameter override and out-of-domain parameter rejection.
5. Verify the Python holder validates domains and refuses direct execution.

Important criteria:
- Tests verify correctness, contracts and invariants only; no quality or speed claim is made.

Inputs/Outputs:
- Input: decode/cost callbacks, parameter directories with mutated `eda.toml`.
- Output: assertions on results, budgets, witnesses and raised ValueError messages.
"""

from __future__ import annotations

import numpy as np
import pytest
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver.metaheuristics.eda import EDA
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.parameters.loader import default_params_dir
from rko_solver.parameters.loader import load_config

DIMENSION = 10


def decode_permutation(keys: np.ndarray) -> list[int]:
    """Decode random keys into an ascending-order index permutation.

    Args:
        keys (np.ndarray): Random keys in [0, 1).

    Returns:
        list[int]: Permutation of indices 0..n-1 sorted by ascending key value.
    """
    return [int(index) for index in np.argsort(np.asarray(keys), kind="mergesort")]


def cost_order_distance(permutation: list[int]) -> float:
    """Evaluate total absolute displacement from the reversed target permutation.

    Args:
        permutation (list[int]): Decoded index permutation.

    Returns:
        float: Nonnegative order-based objective to minimize.
    """
    n = len(permutation)
    return float(sum(abs(value - (n - 1 - pos)) for pos, value in enumerate(permutation)))


def solve_with(params_dir: Path | None = None, **options: object) -> object:
    """Run the public solver on the EDA selection with the given options.

    Args:
        params_dir (Path | None): Optional parameter directory.
        **options (object): Extra keyword arguments forwarded to `RKO`.

    Returns:
        object: The solver result.
    """
    settings: dict[str, object] = {
        "algorithms": ["EDA"],
        "adaptation": "fixed",
        "max_evaluations": 200,
        "random_state": 23,
        "engine": "rust",
        "n_jobs": 1,
    }
    settings.update(options)
    if settings["engine"] != "rust":
        settings.pop("n_jobs")
    if params_dir is not None:
        settings["params_dir"] = params_dir
    return RKO(Callbacks(decode_permutation, cost_order_distance, DIMENSION), **settings).solve(
        10.0
    )


def copy_params(
    tmp_path: Path,
    offline_overrides: dict[str, str] | None = None,
    online_overrides: dict[str, str] | None = None,
) -> Path:
    """Write a parameter directory whose `eda.toml` carries the given literal overrides.

    Args:
        tmp_path (Path): Temporary directory that receives the copy.
        offline_overrides (dict[str, str] | None): Offline key to TOML literal overrides.
        online_overrides (dict[str, str] | None): Online key to TOML literal overrides.

    Returns:
        Path: Parameter directory holding the rewritten `eda.toml`.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    offline = {
        "p": "16",
        "cut": "0.35",
        "alpha": "0.20",
        "epsilon": "0.10",
        "pool_injection": "0",
    } | (offline_overrides or {})
    online = {
        "p": "[12.0, 18.0]",
        "cut": "[0.20, 0.35, 0.50]",
        "alpha": "[0.15, 0.30]",
        "epsilon": "[0.05, 0.20]",
    } | (online_overrides or {})
    off_body = "".join(f"{key} = {literal}\n" for key, literal in offline.items())
    on_body = "".join(f"{key} = {literal}\n" for key, literal in online.items())
    (params / "eda.toml").write_text(
        f"[offline]\n{off_body}\n[online]\n{on_body}",
        encoding="utf-8",
    )
    return params


def test_default_portfolio_excludes_eda() -> None:
    """The packaged default portfolio never selects EDA; it is opt-in only."""
    config = parse_run_config(load_config())
    assert "EDA" not in config.active_metaheuristics


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_non_rust_engines_reject_eda(engine: str) -> None:
    """EDA raises a ValueError naming the supported engine for every other engine.

    Args:
        engine (str): Requested engine that must refuse EDA.
    """
    with pytest.raises(ValueError, match="EDA"):
        solve_with(engine=engine)


@pytest.mark.parametrize("adaptation", ["fixed", "adaptive"])
def test_rust_runs_are_deterministic_exactly_budgeted_and_witnessed(
    tmp_path: Path, adaptation: str
) -> None:
    """Two seeded runs agree, spend the exact cap and match independent decoding/cost.

    Args:
        tmp_path (Path): Pytest temporary directory.
        adaptation (str): Fixed or adaptive Q-learning mode.
    """
    params = copy_params(tmp_path)
    first = solve_with(params_dir=params, adaptation=adaptation)
    second = solve_with(params_dir=params, adaptation=adaptation)
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == 200
    decoded = decode_permutation(np.asarray(first.keys))
    assert sorted(decoded) == list(range(DIMENSION))
    assert cost_order_distance(decoded) == pytest.approx(first.cost)
    assert all(0.0 <= key < 1.0 for key in first.keys)


def test_explicit_pool_injection_override_runs_and_is_reproducible() -> None:
    """Enabling explicit pool_injection via hyperparameters runs cleanly and reproducibly."""
    first = solve_with(
        max_evaluations=160,
        hyperparameters={"EDA": {"p": 12, "pool_injection": 4}},
    )
    second = solve_with(
        max_evaluations=160,
        hyperparameters={"EDA": {"p": 12, "pool_injection": 4}},
    )
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == 160
    assert cost_order_distance(decode_permutation(np.asarray(first.keys))) == pytest.approx(
        first.cost
    )


@pytest.mark.parametrize(
    "offline_overrides",
    [
        {"p": "5"},
        {"cut": "0.0"},
        {"cut": "1.2"},
        {"alpha": "0.0"},
        {"alpha": "1.0"},
        {"epsilon": "-0.05"},
        {"pool_injection": "-1"},
        {"pool_injection": "2.5"},
    ],
    ids=[
        "p_below_six",
        "zero_cut",
        "cut_above_one",
        "zero_alpha",
        "unit_alpha",
        "negative_epsilon",
        "negative_pool_injection",
        "fractional_pool_injection",
    ],
)
def test_out_of_domain_offline_values_are_rejected(
    tmp_path: Path, offline_overrides: dict[str, str]
) -> None:
    """Invalid offline EDA values raise a ValueError before any search runs.

    Args:
        tmp_path (Path): Pytest temporary directory.
        offline_overrides (dict[str, str]): Offline key to invalid TOML literal overrides.
    """
    params = copy_params(tmp_path, offline_overrides=offline_overrides)
    with pytest.raises(ValueError, match="EDA"):
        solve_with(params_dir=params)


def test_holder_validates_domain_and_refuses_python_execution() -> None:
    """The Python holder accepts a valid domain, rejects bad scalars and refuses to solve."""
    holder = EDA(
        None,
        decode_permutation,
        cost_order_distance,
        DIMENSION,
        p=12,
        cut=0.35,
        alpha=0.20,
        epsilon=0.10,
        pool_injection=4.0,
    )
    assert (holder.p, holder.cut, holder.alpha, holder.epsilon, holder.pool_injection) == (
        12,
        0.35,
        0.20,
        0.10,
        4.0,
    )
    with pytest.raises(ValueError, match="engine='rust'"):
        holder.solve(1.0)
    with pytest.raises(ValueError):
        EDA(None, decode_permutation, cost_order_distance, DIMENSION, p=5)
    with pytest.raises(ValueError):
        EDA(None, decode_permutation, cost_order_distance, DIMENSION, unknown_param=1.0)
