"""Contract tests for the opt-in ILS stagnation acceptance policy.

Objective:
- Verify that `ils_acceptance` defaults to `strict`, accepts `strict` and
  `stagnation_restart`, and rejects any other value before a search starts.
- Verify that `stagnation_restart` runs through the public `RKO` entry point and the
  native boundary, honors the exact evaluation budget, preserves independent objective
  witnessing and single-worker seeded reproducibility, and is refused outside the Rust engine.

Technical approach:
- Call the compiled `run` on a 60-item Knapsack with one ILS search, varying only the tenth
  element of the native `flags` tuple, and verify shorter tuples keep `strict`.
- Exercise `RKO(..., engine="rust", params_dir=...)` end to end with an independent decoder
  and objective, then verify refusal on `engine="python"` and `engine="auto"`.

Flow (pseudocode):
1. Run ILS with `strict`, legacy shorter tuples, and `stagnation_restart` to a fixed budget.
2. Repeat `stagnation_restart` with the same seed and compare costs and keys.
3. Reject unknown policy names at the native boundary and in the TOML parser.
4. Exercise the public `RKO` solver on Rust and verify refusal on Python and auto.

Important criteria:
- Tests verify contracts, budgets and independent witnesses only; they make no speed or
  solution-quality claim.
- Shorter flags tuples (7 and 9 elements) keep the `strict` default.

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

PROFITS = [10 + (index * 37) % 91 for index in range(60)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(60)]
CAPACITY = 700
MAX_EVALUATIONS = 1200
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "src/rko_solver/parameters/config.toml"

STRICT = (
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
)
STAGNATION = (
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
    "stagnation_restart",
)


def run_ils(flags: tuple, seed: int = 7) -> dict:
    """Run one ILS search on the 60-item Knapsack with the given native flags tuple.

    Args:
        flags (tuple): Native run flags; the tenth element is the ILS acceptance policy.
        seed (int): Seed of the single search.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the ILS acceptance policy name.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("ILS", [0.10, 0.25], [], False)],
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


def test_unknown_ils_acceptance_is_rejected_before_any_search() -> None:
    """An ILS acceptance name outside strict and stagnation_restart raises ValueError."""
    bad = (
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
        "walk",
    )
    with pytest.raises(ValueError, match="unknown ILS acceptance policy"):
        run_ils(bad)


def test_stagnation_restart_runs_to_budget_and_reproduces_under_fixed_seed() -> None:
    """Stagnation restart respects the exact evaluation budget and reproduces per seed."""
    first = run_ils(STAGNATION, seed=13)
    second = run_ils(STAGNATION, seed=13)
    assert first["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert first["cost"] == second["cost"]
    assert first["keys"] == second["keys"]


def test_shorter_flags_tuples_keep_the_strict_default() -> None:
    """Seven- and nine-element flags tuples match an explicit strict policy."""
    legacy_seven = run_ils((False, False, "current", "keep", False, "classic", 0))
    legacy_nine = run_ils(
        (False, False, "current", "keep", False, "classic", 0, False, "exhaustive")
    )
    explicit = run_ils(STRICT)
    assert legacy_seven["cost"] == explicit["cost"]
    assert legacy_nine["cost"] == explicit["cost"]
    assert legacy_nine["keys"] == explicit["keys"]


def parsed_run_config(policy: object) -> RunConfig:
    """Parse the packaged defaults with one `ils_acceptance` value substituted.

    Args:
        policy (object): Value written to `run.ils_acceptance`.

    Returns:
        RunConfig: Parsed run configuration from the orchestration layer.

    Raises:
        ValueError: When the orchestration parser rejects the value.
    """
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["run"]["ils_acceptance"] = policy
    return parse_run_config(cfg)


def test_packaged_default_is_strict() -> None:
    """The packaged settings keep the legacy strict ILS acceptance policy."""
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["run"]["ils_acceptance"] == "strict"
    assert parsed_run_config("strict").ils_acceptance == "strict"


def test_toml_accepts_stagnation_restart() -> None:
    """The `stagnation_restart` policy passes the orchestration parser unchanged."""
    assert parsed_run_config("stagnation_restart").ils_acceptance == "stagnation_restart"


@pytest.mark.parametrize("policy", ["random_walk", "Strict", "", 10])
def test_toml_rejects_other_values(policy: object) -> None:
    """Values outside `strict` and `stagnation_restart` raise ValueError.

    Args:
        policy (object): Rejected value for `run.ils_acceptance`.
    """
    with pytest.raises(ValueError, match="ils_acceptance"):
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


def test_public_solver_runs_stagnation_restart_with_witness(tmp_path: Path) -> None:
    """The public Rust solver runs stagnation_restart with exact budget and witnessed cost.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    (params / "config.toml").write_text(
        '[run]\ncontrol = 0\npool_size = 4\nils_acceptance = "stagnation_restart"\n'
        '[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )
    first = RKO(
        decode,
        objective,
        4,
        engine="rust",
        n_jobs=1,
        params_dir=params,
        max_evaluations=120,
        random_state=5,
    ).solve(30.0)
    second = RKO(
        decode,
        objective,
        4,
        engine="rust",
        n_jobs=1,
        params_dir=params,
        max_evaluations=120,
        random_state=5,
    ).solve(30.0)
    assert first.searches[0].n_evaluations == 120
    assert first.cost == pytest.approx(objective(decode(np.asarray(first.keys))))
    assert first.cost == second.cost
    assert first.keys == second.keys


@pytest.mark.parametrize("engine", ["python", "auto"])
def test_public_solver_refuses_stagnation_restart_outside_rust(tmp_path: Path, engine: str) -> None:
    """The public solver rejects `stagnation_restart` unless the Rust engine is selected.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (str): Non-Rust engine name expected to refuse the option.
    """
    (tmp_path / "config.toml").write_text(
        '[run]\ncontrol = 0\npool_size = 4\nils_acceptance = "stagnation_restart"\n'
        '[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ils_acceptance.*only.*rust"):
        RKO(
            decode,
            objective,
            2,
            engine=engine,
            params_dir=tmp_path,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)
