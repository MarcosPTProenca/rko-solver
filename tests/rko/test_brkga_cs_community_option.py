"""Contract tests for the opt-in RKO 3.0 BRKGA-CS community rule.

Objective:
- Verify that `brkga_cs_community` defaults to `legacy`, accepts `legacy` and `v3`, and rejects
  any other value before a search starts.
- Verify that `v3` runs through the public `RKO` entry point and the native boundary, honors the
  exact evaluation budget, preserves independent objective witnessing and single-worker seeded
  reproducibility, and is refused outside Rust or without a BRKGA_CS search.

Technical approach:
- Exercise the native `run` entry point on a 50-item Knapsack with one BRKGA-CS search, checking
  that the shorter flags tuple matches an explicit `"legacy"` run and that `"v3"` respects budgets.
- Exercise `RKO(..., engine="rust", params_dir=...)` end to end with an independent decoder and
  objective, then verify refusal on `engine="python"` and `engine="auto"`.

Flow (pseudocode):
1. Verify shorter flags tuples reproduce explicit `"legacy"` BRKGA-CS runs.
2. Verify `"v3"` respects exact evaluation budgets and reproduces per seed.
3. Reject unknown rule names at the native boundary and in the TOML parser.
4. Exercise the public `RKO` solver on Rust and verify refusal on Python and auto.

Important criteria:
- Tests verify contracts, budgets and independent witnesses only; they make no speed or
  solution-quality claim.
- The `v3` rule is refused when the portfolio does not contain BRKGA_CS.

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
BRKGA_CS_OFFLINE = [30.0, 0.2, 0.1, 0.7, 0.6]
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


FLAGS_BEFORE_COMMUNITY = (*BASE_FLAGS, "legacy", "unit", False, False, False)


def run_brkga_cs(flags: tuple, seed: int = 9, specs: list | None = None) -> dict:
    """Run one BRKGA-CS search on the 50-item Knapsack with the given native flags tuple.

    Args:
        flags (tuple): Native run flags; the twentieth element is the community rule.
        seed (int): Seed of the single search.
        specs (list | None): Algorithm specifications; defaults to one BRKGA-CS search.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the community rule name or its portfolio.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    if specs is None:
        specs = [("BRKGA_CS", BRKGA_CS_OFFLINE, [], False)]
    return native.run(
        problem,
        specs,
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


def test_unknown_community_rule_is_rejected_before_any_search() -> None:
    """A community rule outside legacy and v3 raises ValueError."""
    with pytest.raises(ValueError, match="unknown BRKGA-CS community rule"):
        run_brkga_cs((*FLAGS_BEFORE_COMMUNITY, "v2"))


def test_v3_runs_to_budget_and_reproduces_under_fixed_seed() -> None:
    """The v3 rule respects the exact budget and reproduces per seed."""
    first = run_brkga_cs((*FLAGS_BEFORE_COMMUNITY, "v3"), seed=15)
    second = run_brkga_cs((*FLAGS_BEFORE_COMMUNITY, "v3"), seed=15)
    assert first["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert first["cost"] == second["cost"]
    assert first["keys"] == second["keys"]


def test_shorter_flags_tuples_keep_the_legacy_default() -> None:
    """Shorter flags tuples match an explicit legacy community rule."""
    legacy_short = run_brkga_cs(BASE_FLAGS)
    explicit = run_brkga_cs((*FLAGS_BEFORE_COMMUNITY, "legacy"))
    assert legacy_short["cost"] == explicit["cost"]
    assert legacy_short["keys"] == explicit["keys"]


def test_v3_without_brkga_cs_is_refused_by_the_native_layer() -> None:
    """The v3 rule raises ValueError when the portfolio contains no BRKGA_CS search."""
    grasp = [("GRASP", [0.125, 0.015625], [], False)]
    with pytest.raises(ValueError, match="BRKGA_CS"):
        run_brkga_cs((*FLAGS_BEFORE_COMMUNITY, "v3"), specs=grasp)


def parsed_run_config(rule: object) -> RunConfig:
    """Parse packaged defaults with one `brkga_cs_community` value substituted.

    Args:
        rule (object): Value written to `run.brkga_cs_community`.

    Returns:
        RunConfig: Parsed run configuration from the orchestration layer.

    Raises:
        ValueError: When the orchestration parser rejects the value.
    """
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["run"]["brkga_cs_community"] = rule
    return parse_run_config(cfg)


def test_packaged_default_is_legacy() -> None:
    """Packaged settings keep the legacy BRKGA-CS community rule."""
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["run"]["brkga_cs_community"] == "legacy"
    assert parsed_run_config("legacy").brkga_cs_community == "legacy"


def test_toml_accepts_v3() -> None:
    """The `v3` rule passes the orchestration parser unchanged."""
    assert parsed_run_config("v3").brkga_cs_community == "v3"


@pytest.mark.parametrize("rule", ["v2", "V3", "", 1])
def test_toml_rejects_other_values(rule: object) -> None:
    """Values outside `legacy` and `v3` raise ValueError.

    Args:
        rule (object): Rejected value for `run.brkga_cs_community`.
    """
    with pytest.raises(ValueError, match="brkga_cs_community"):
        parsed_run_config(rule)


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


def write_params(directory: Path, rule: str, algorithms: str) -> Path:
    """Copy the packaged parameters and select one community rule and portfolio.

    Args:
        directory (Path): Temporary directory that receives the parameter copy.
        rule (str): Value of `run.brkga_cs_community`.
        algorithms (str): TOML list literal of active metaheuristics.

    Returns:
        Path: Parameter directory holding the configuration.
    """
    params = directory / "params"
    shutil.copytree(default_params_dir(), params)
    (params / "config.toml").write_text(
        f'[run]\ncontrol = 0\npool_size = 4\nbrkga_cs_community = "{rule}"\n'
        f"[active_metaheuristics]\nlist = {algorithms}\n",
        encoding="utf-8",
    )
    return params


@pytest.mark.parametrize("adaptation", ["fixed", "adaptive"])
def test_public_solver_runs_v3_with_witness(tmp_path: Path, adaptation: str) -> None:
    """The public Rust solver runs v3 with exact budget and witnessed cost.

    Args:
        tmp_path (Path): Directory for temporary settings.
        adaptation (str): `fixed` or `adaptive` control mode.
    """
    params = write_params(tmp_path, "v3", '["BRKGA_CS"]')
    solve_kwargs = dict(
        engine="rust",
        adaptation=adaptation,
        n_jobs=1,
        params_dir=params,
        max_evaluations=100,
        random_state=5,
    )
    first = RKO(decode, objective, 4, **solve_kwargs).solve(30.0)
    second = RKO(decode, objective, 4, **solve_kwargs).solve(30.0)
    assert first.searches[0].n_evaluations == 100
    assert first.cost == pytest.approx(objective(decode(np.asarray(first.keys))))
    assert first.cost == second.cost
    assert first.keys == second.keys


@pytest.mark.parametrize("engine", ["python", "auto"])
def test_public_solver_refuses_v3_outside_rust(tmp_path: Path, engine: str) -> None:
    """The public solver rejects the v3 rule unless the Rust engine is selected.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (str): Non-Rust engine name expected to refuse the option.
    """
    params = write_params(tmp_path, "v3", '["BRKGA_CS"]')
    with pytest.raises(ValueError, match="brkga_cs_community.*only.*rust"):
        RKO(
            decode,
            objective,
            2,
            engine=engine,
            params_dir=params,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)
