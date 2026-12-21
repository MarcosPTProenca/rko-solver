"""Contract tests for the opt-in shaking move set of the native `run` entry point.

Objective:
- Verify that `shake_moves` defaults to the classic four moves, accepts `classic` and
  `rank_block:<keys>`, and rejects any other value before a search starts.
- Verify that the block option respects the per-search evaluation budget, rejects block sizes
  outside `2..=dimension` and is refused by the public solver outside the Rust engine.

Technical approach:
- Call the compiled `run` on a small Knapsack with one ILS search, varying only the flag.
- Parse TOML settings with the orchestration parser and run the public solver with a two-key
  fixture that uses the Python engine.

Flow (pseudocode):
1. Reject unknown move-set names at the native boundary.
2. Run ILS with classic and block shaking to the same evaluation budget.
3. Reject block sizes below 2 and above the dimension at the native boundary.
4. Accept or reject values in the TOML parser.
5. Refuse the block option in the public solver outside the Rust engine.

Important criteria:
- Tests check contracts and budgets only; they make no solution-quality or speed claim.

Inputs/Outputs:
- Input: fixed Knapsack and ILS specifications, and TOML settings.
- Output: native result dictionaries, parsed settings or configuration errors.
"""

from __future__ import annotations

import numpy as np
import pytest
import tomllib
from pathlib import Path
from rko_solver import RKO
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.orchestration.types import RunConfig

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 500
MAX_EVALUATIONS = 200
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "src/rko_solver/parameters/config.toml"


def run_ils(shake: str, max_evaluations: int = MAX_EVALUATIONS) -> dict:
    """Runs one ILS search on the Knapsack with the given shaking move set.

    Args:
        shake (str): Value of the sixth element of the native `flags` tuple.
        max_evaluations (int): Per-search evaluation cap.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the move-set name or block size.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("ILS", [0.1, 0.3], [], False)],
        30.0,
        5,
        8,
        1,
        0,
        1,
        (False, False, "current", "keep", False, shake),
        "rust",
        max_evaluations=max_evaluations,
        initial_keys=None,
    )


def test_unknown_move_set_is_rejected_before_any_search() -> None:
    """A move-set name outside classic and rank_block:<keys> raises ValueError."""
    with pytest.raises(ValueError, match="unknown shake moves"):
        run_ils("rank")


@pytest.mark.parametrize("shake", ["classic", "rank_block:4"])
def test_each_documented_move_set_runs_to_the_evaluation_budget(shake: str) -> None:
    """Every accepted move set completes its search and respects the per-search budget.

    Args:
        shake (str): Accepted move-set name.
    """
    result = run_ils(shake)
    assert result["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert isinstance(result["cost"], float)


@pytest.mark.parametrize("shake", ["rank_block:1", "rank_block:41"])
def test_block_size_outside_two_to_dimension_is_rejected(shake: str) -> None:
    """A block below two keys or above the 40-key dimension raises ValueError.

    Args:
        shake (str): Block-size name outside the valid range.
    """
    with pytest.raises(ValueError, match="rank_block requires from 2 to 40"):
        run_ils(shake)


def parsed_run_config(shake: object) -> RunConfig:
    """Parses the packaged defaults with one `shake_moves` value substituted.

    Args:
        shake (object): Value written to `run.shake_moves`.

    Returns:
        object: Parsed `RunConfig` from the orchestration layer.

    Raises:
        ValueError: When the orchestration parser rejects the value.
    """
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["run"]["shake_moves"] = shake
    return parse_run_config(cfg)


def test_packaged_default_is_classic() -> None:
    """The packaged settings keep the original four shaking moves."""
    assert tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))["run"]["shake_moves"] == (
        "classic"
    )
    assert parsed_run_config("classic").shake_moves == "classic"


def test_toml_accepts_block_size_names() -> None:
    """A `rank_block:<digits>` name passes the orchestration parser unchanged."""
    assert parsed_run_config("rank_block:4").shake_moves == "rank_block:4"


@pytest.mark.parametrize(
    "shake", ["fallback", "rank_block", "rank_block:", "rank_block:x", "rank_block:-1", 3]
)
def test_toml_rejects_other_values(shake: object) -> None:
    """Names that are not `classic` or `rank_block:<digits>` raise ValueError.

    Args:
        shake (object): Rejected value for `run.shake_moves`.
    """
    with pytest.raises(ValueError, match="shake_moves"):
        parsed_run_config(shake)


def decode(keys: np.ndarray) -> tuple[float, float]:
    """Decodes two keys into coordinates for the public-solver refusal fixture.

    Args:
        keys (np.ndarray): Key vector supplied by the search.

    Returns:
        tuple[float, float]: Coordinate witness.
    """
    return float(keys[0]), float(keys[1])


def objective(point: tuple[float, float]) -> float:
    """Scores the decoded coordinates of the refusal fixture.

    Args:
        point (tuple[float, float]): Coordinate witness.

    Returns:
        float: Linear cost to minimize.
    """
    return point[0] + 2.0 * point[1]


def test_public_solver_refuses_block_shaking_outside_rust(tmp_path: Path) -> None:
    """The public solver rejects `rank_block` unless the Rust engine is selected.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    (tmp_path / "config.toml").write_text(
        '[run]\ncontrol = 0\npool_size = 4\nshake_moves = "rank_block:2"\n'
        '[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shake_moves.*only.*rust"):
        RKO(
            decode,
            objective,
            2,
            engine="python",
            params_dir=tmp_path,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)
