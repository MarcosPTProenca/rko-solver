"""Contract tests for the opt-in RKO 3.0 VNS initialization and plateau options.

Objective:
- Verify that `vns_init_starts` defaults to `1` (valid 1..=100) and `vns_plateau_acceptance`
  defaults to `False`, and that invalid values are rejected before a search starts.
- Verify that both options can be selected independently through the public `RKO` entry point
  and native `flags` tuple, honor exact evaluation budgets, preserve independent objective
  witnesses and single-worker seeded reproducibility, and are refused outside the Rust engine.

Technical approach:
- Exercise the native `run` entry point on a 50-item Knapsack with one VNS search, checking
  shorter flag tuples against explicit defaults and verifying independent option combinations.
- Exercise `RKO(..., engine="rust", params_dir=...)` end to end with an independent decoder
  and objective, then verify refusal on `engine="python"` and `engine="auto"`.

Flow (pseudocode):
1. Verify shorter flags tuples reproduce explicit default VNS runs.
2. Verify independent combinations of `vns_init_starts = 10` and `vns_plateau_acceptance = True`.
3. Reject out-of-range or wrong-typed settings at native and TOML boundaries.
4. Exercise the public `RKO` solver on Rust and verify refusal on Python and auto.

Important criteria:
- Tests verify contracts, budgets and independent witnesses only; they make no speed or
  solution-quality claim.
- Shorter flags tuples (7 and 9 elements) keep `(1, False)` defaults.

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
MAX_EVALUATIONS = 1000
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
)


def run_vns(flags: tuple, seed: int = 9, max_evaluations: int = MAX_EVALUATIONS) -> dict:
    """Run one VNS search on the 50-item Knapsack with the given native flags tuple.

    Args:
        flags (tuple): Native run flags; positions 9 and 10 hold VNS start count and plateau flag.
        seed (int): Seed of the single search.
        max_evaluations (int): Per-search evaluation budget.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects `vns_init_starts`.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("VNS", [4.0, 0.1], [], False)],
        30.0,
        seed,
        8,
        1,
        0,
        1,
        flags,
        "rust",
        max_evaluations=max_evaluations,
        initial_keys=None,
    )


def test_shorter_flags_tuples_keep_legacy_vns_defaults() -> None:
    """Nine-element flags match explicit `(1, False)` VNS defaults."""
    legacy = run_vns(BASE_FLAGS)
    explicit = run_vns((*BASE_FLAGS, 1, False))
    assert legacy["cost"] == explicit["cost"]
    assert legacy["keys"] == explicit["keys"]


@pytest.mark.parametrize(("starts", "plateau"), [(10, False), (1, True), (10, True)])
def test_vns_options_reproduce_and_respect_budget(starts: int, plateau: bool) -> None:
    """Independent VNS option combinations respect the budget and reproduce per seed.

    Args:
        starts (int): Number of initial random vectors.
        plateau (bool): Whether equal-cost plateau traversal is enabled.
    """
    flags = (*BASE_FLAGS, starts, plateau)
    first = run_vns(flags, seed=17)
    second = run_vns(flags, seed=17)
    assert first["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert first["cost"] == second["cost"]
    assert first["keys"] == second["keys"]


def test_invalid_vns_init_starts_is_rejected_at_native_boundary() -> None:
    """Out-of-range `vns_init_starts` raises ValueError before searching."""
    with pytest.raises(ValueError, match="vns_init_starts"):
        run_vns((*BASE_FLAGS, 0, False))
    with pytest.raises(ValueError, match="vns_init_starts"):
        run_vns((*BASE_FLAGS, 101, False))


def parsed_run_config(overrides: dict[str, object]) -> RunConfig:
    """Parse packaged defaults with selected `[run]` keys replaced.

    Args:
        overrides (dict[str, object]): Key-value pairs applied to `[run]`.

    Returns:
        RunConfig: Parsed orchestration run configuration.

    Raises:
        ValueError: When the orchestration parser rejects any overridden value.
    """
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["run"].update(overrides)
    return parse_run_config(cfg)


def test_packaged_defaults_preserve_legacy_vns() -> None:
    """Packaged defaults keep `vns_init_starts = 1` and `vns_plateau_acceptance = False`."""
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["run"]["vns_init_starts"] == 1
    assert cfg["run"]["vns_plateau_acceptance"] is False
    parsed = parsed_run_config({})
    assert parsed.vns_init_starts == 1
    assert parsed.vns_plateau_acceptance is False


@pytest.mark.parametrize("starts", [0, -1, 101, True, "10", 1.5])
def test_toml_rejects_invalid_vns_init_starts(starts: object) -> None:
    """Invalid `vns_init_starts` values raise ValueError.

    Args:
        starts (object): Invalid value for `run.vns_init_starts`.
    """
    with pytest.raises(ValueError, match="vns_init_starts"):
        parsed_run_config({"vns_init_starts": starts})


@pytest.mark.parametrize("plateau", ["true", 1, 0, None])
def test_toml_rejects_non_bool_vns_plateau_acceptance(plateau: object) -> None:
    """Non-boolean `vns_plateau_acceptance` values raise ValueError.

    Args:
        plateau (object): Invalid value for `run.vns_plateau_acceptance`.
    """
    with pytest.raises(ValueError, match="vns_plateau_acceptance"):
        parsed_run_config({"vns_plateau_acceptance": plateau})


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


def test_public_solver_runs_vns_v3_options_with_witness(tmp_path: Path) -> None:
    """The public Rust solver runs VNS v3 options with exact budget and witnessed cost.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    (params / "config.toml").write_text(
        "[run]\ncontrol = 0\npool_size = 4\nvns_init_starts = 10\nvns_plateau_acceptance = true\n"
        '[active_metaheuristics]\nlist = ["VNS"]\n',
        encoding="utf-8",
    )
    first = RKO(
        decode,
        objective,
        4,
        engine="rust",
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
@pytest.mark.parametrize(
    ("setting", "pattern"),
    [
        ("vns_init_starts = 10", "vns_init_starts.*only.*rust"),
        ("vns_plateau_acceptance = true", "vns_plateau_acceptance.*only.*rust"),
    ],
)
def test_public_solver_refuses_vns_v3_options_outside_rust(
    tmp_path: Path, engine: str, setting: str, pattern: str
) -> None:
    """The public solver rejects non-default VNS v3 options outside the Rust engine.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (str): Non-Rust engine name expected to refuse the option.
        setting (str): TOML line enabling one VNS v3 option.
        pattern (str): Expected regex match in the ValueError message.
    """
    (tmp_path / "config.toml").write_text(
        f'[run]\ncontrol = 0\npool_size = 4\n{setting}\n[active_metaheuristics]\nlist = ["VNS"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=pattern):
        RKO(
            decode,
            objective,
            2,
            engine=engine,
            params_dir=tmp_path,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)
