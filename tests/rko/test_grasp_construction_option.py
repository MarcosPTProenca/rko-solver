"""Contract tests for the opt-in RKO 3.0 GRASP RCL construction policy.

Objective:
- Verify that `grasp_construction` defaults to `legacy`, accepts `legacy` and `v3_rcl`,
  and rejects any other value before a search starts.
- Verify that `v3_rcl` runs through the public `RKO` entry point and the native boundary
  (both fixed and adaptive), honors the exact evaluation budget, preserves independent
  objective witnessing and single-worker seeded reproducibility, and is refused outside Rust.

Technical approach:
- Exercise the native `run` entry point on a 50-item Knapsack with one GRASP search,
  checking shorter flag tuples against explicit `"legacy"` and verifying `"v3_rcl"`.
- Exercise `RKO(..., engine="rust", params_dir=...)` end to end with an independent decoder
  and objective, then verify refusal on `engine="python"` and `engine="auto"`.

Flow (pseudocode):
1. Verify shorter flags tuples reproduce explicit `"legacy"` GRASP runs.
2. Verify `"v3_rcl"` respects exact evaluation budgets and reproduces per seed.
3. Reject unknown policy names at the native boundary and in the TOML parser.
4. Exercise the public `RKO` solver on Rust and verify refusal on Python and auto.

Important criteria:
- Tests verify contracts, budgets and independent witnesses only; they make no speed or
  solution-quality claim.
- Shorter flags tuples (7 and 9 elements) keep the `"legacy"` default.

Inputs/Outputs:
- Input: fixed Knapsack and callback problems, flag tuples and TOML settings.
- Output: native result dictionaries, public `RKOResult` objects or configuration errors.
"""

from __future__ import annotations

import numpy as np
import pytest
import shutil
import tomllib
from pathlib import Path
from rko_solver import RKO
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.orchestration.types import RunConfig
from rko_solver.parameters.loader import default_params_dir

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(50)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(50)]
CAPACITY = 600
MAX_EVALUATIONS = 800
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "src/rko_solver/parameters/config.toml"

BASE_FLAGS = (
    False,
    False,
    "current",
    "keep",
    False,
    "classic",
    0,
    False,
    "exhaustive",
    "dense",
    0.02,
    "reject",
    False,
    "strict",
    1,
    False,
)


def run_grasp(flags: tuple, seed: int = 9) -> dict:
    """Run one GRASP search on the 50-item Knapsack with the given native flags tuple.

    Args:
        flags (tuple): Native run flags; the tenth element is the GRASP construction policy.
        seed (int): Seed of the single search.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the GRASP construction policy name.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("GRASP", [0.125, 0.015625], [], False)],
        30.0,
        seed,
        8,
        1,
        0,
        1,
        flags,
        "rust",
        max_evaluations=MAX_EVALUATIONS,
        initial_keys=None,
    )


def test_unknown_grasp_construction_is_rejected_before_any_search() -> None:
    """A GRASP construction name outside legacy and v3_rcl raises ValueError."""
    with pytest.raises(ValueError, match="unknown GRASP construction policy"):
        run_grasp((*BASE_FLAGS, "greedy"))


def test_v3_rcl_runs_to_budget_and_reproduces_under_fixed_seed() -> None:
    """The v3_rcl construction respects the exact budget and reproduces per seed."""
    first = run_grasp((*BASE_FLAGS, "v3_rcl"), seed=15)
    second = run_grasp((*BASE_FLAGS, "v3_rcl"), seed=15)
    assert first["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert first["cost"] == second["cost"]
    assert first["keys"] == second["keys"]


def test_shorter_flags_tuples_keep_the_legacy_default() -> None:
    """Seven- and nine-element flags tuples match an explicit legacy policy."""
    legacy_seven = run_grasp((False, False, "current", "keep", False, "classic", 0))
    legacy_nine = run_grasp(BASE_FLAGS)
    explicit = run_grasp((*BASE_FLAGS, "legacy"))
    assert legacy_seven["cost"] == explicit["cost"]
    assert legacy_nine["cost"] == explicit["cost"]
    assert legacy_nine["keys"] == explicit["keys"]


def parsed_run_config(policy: object) -> RunConfig:
    """Parse packaged defaults with one `grasp_construction` value substituted.

    Args:
        policy (object): Value written to `run.grasp_construction`.

    Returns:
        RunConfig: Parsed run configuration from the orchestration layer.

    Raises:
        ValueError: When the orchestration parser rejects the value.
    """
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["run"]["grasp_construction"] = policy
    return parse_run_config(cfg)


def test_packaged_default_is_legacy() -> None:
    """Packaged settings keep the legacy GRASP construction policy."""
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["run"]["grasp_construction"] == "legacy"
    assert parsed_run_config("legacy").grasp_construction == "legacy"


def test_toml_accepts_v3_rcl() -> None:
    """The `v3_rcl` policy passes the orchestration parser unchanged."""
    assert parsed_run_config("v3_rcl").grasp_construction == "v3_rcl"


@pytest.mark.parametrize("policy", ["greedy", "V3_RCL", "", 1])
def test_toml_rejects_other_values(policy: object) -> None:
    """Values outside `legacy` and `v3_rcl` raise ValueError.

    Args:
        policy (object): Rejected value for `run.grasp_construction`.
    """
    with pytest.raises(ValueError, match="grasp_construction"):
        parsed_run_config(policy)


def decode(keys: np.ndarray) -> tuple[float, ...]:
    """Return the key vector as a decoded tuple witness.

    Args:
        keys (np.ndarray): Key vector supplied by the search.

    Returns:
        tuple[float, ...]: Coordinates of the key vector.
    """
    return tuple(float(key) for key in keys)


def objective(point: tuple[float, ...]) -> float:
    """Score the decoded coordinates with a deterministic separable quadratic cost.

    Args:
        point (tuple[float, ...]): Coordinate witness.

    Returns:
        float: Non-negative objective value to minimize.
    """
    return sum((value - 0.35) ** 2 for value in point)


@pytest.mark.parametrize("adaptation", ["fixed", "adaptive"])
def test_public_solver_runs_v3_rcl_with_witness(tmp_path: Path, adaptation: str) -> None:
    """The public Rust solver runs v3_rcl with exact budget and witnessed cost.

    Args:
        tmp_path (Path): Directory for temporary settings.
        adaptation (str): `fixed` or `adaptive` control mode.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    (params / "config.toml").write_text(
        '[run]\ncontrol = 0\npool_size = 4\ngrasp_construction = "v3_rcl"\n'
        '[active_metaheuristics]\nlist = ["GRASP"]\n',
        encoding="utf-8",
    )
    first = RKO(
        decode,
        objective,
        4,
        engine="rust",
        adaptation=adaptation,
        n_jobs=1,
        params_dir=params,
        max_evaluations=100,
        random_state=5,
    ).solve(30.0)
    second = RKO(
        decode,
        objective,
        4,
        engine="rust",
        adaptation=adaptation,
        n_jobs=1,
        params_dir=params,
        max_evaluations=100,
        random_state=5,
    ).solve(30.0)
    assert first.searches[0].n_evaluations == 100
    assert first.cost == pytest.approx(objective(decode(np.asarray(first.keys))))
    assert first.cost == second.cost
    assert first.keys == second.keys


@pytest.mark.parametrize("engine", ["python", "auto"])
def test_public_solver_refuses_v3_rcl_outside_rust(tmp_path: Path, engine: str) -> None:
    """The public solver rejects `v3_rcl` unless the Rust engine is selected.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (str): Non-Rust engine name expected to refuse the option.
    """
    (tmp_path / "config.toml").write_text(
        '[run]\ncontrol = 0\npool_size = 4\ngrasp_construction = "v3_rcl"\n'
        '[active_metaheuristics]\nlist = ["GRASP"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="grasp_construction.*only.*rust"):
        RKO(
            decode,
            objective,
            2,
            engine=engine,
            params_dir=tmp_path,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)
