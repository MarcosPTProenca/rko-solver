"""Contract tests for the opt-in sampled swap neighborhood.

Objective:
- Verify that `swap_neighborhood` defaults to the exhaustive pair enumeration, accepts
  `exhaustive` and `sampled`, and rejects any other value before a search starts.
- Verify that the sampled policy runs to the per-search evaluation budget, reproduces under a
  fixed seed with one worker, and is refused by the public solver outside the Rust engine.

Technical approach:
- Call the compiled `run` on a 120-item Knapsack with one ILS search, varying only the eighth
  element of the native `flags` tuple. At 120 keys the sampled cap `min(n(n-1)/2, 20n)` is below
  the full pair count, so the sampled branch is actually exercised.
- Parse TOML settings with the orchestration parser and run the public solver with the Python
  engine to check the refusal.

Flow (pseudocode):
1. Run ILS with the exhaustive and the sampled policy to the same evaluation budget.
2. Repeat the sampled run with the same seed and compare results.
3. Reject unknown policy names at the native boundary.
4. Accept or reject values in the TOML parser.
5. Refuse the sampled policy in the public solver outside the Rust engine.

Important criteria:
- Tests check contracts and budgets only; they make no solution-quality or speed claim.
- The default flags tuple of seven elements keeps the exhaustive behavior.

Inputs/Outputs:
- Input: fixed Knapsack and ILS specifications, flag tuples and TOML settings.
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

PROFITS = [10 + (index * 37) % 91 for index in range(120)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(120)]
CAPACITY = 800
MAX_EVALUATIONS = 3000
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "src/rko_solver/parameters/config.toml"


def run_ils(flags: tuple, seed: int = 5) -> dict:
    """Runs one ILS search on the 120-item Knapsack with the given native flags tuple.

    Args:
        flags (tuple): Native run flags; the eighth element is the swap neighborhood name.
        seed (int): Seed of the single search.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the swap neighborhood name.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("ILS", [0.1, 0.3], [], False)],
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


SAMPLED = (False, False, "current", "keep", False, "classic", 0, False, "sampled")
EXHAUSTIVE = (False, False, "current", "keep", False, "classic", 0, False, "exhaustive")


def test_unknown_swap_neighborhood_is_rejected_before_any_search() -> None:
    """A swap neighborhood name outside exhaustive and sampled raises ValueError."""
    with pytest.raises(ValueError, match="unknown swap neighborhood"):
        run_ils((False, False, "current", "keep", False, "classic", 0, False, "uniform"))


def test_sampled_policy_runs_to_the_evaluation_budget() -> None:
    """The sampled sweep completes its search and respects the per-search budget."""
    result = run_ils(SAMPLED)
    assert result["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert isinstance(result["cost"], float)


def test_sampled_policy_reproduces_under_a_fixed_seed() -> None:
    """Two sampled runs with the same seed and one worker return the same cost."""
    first = run_ils(SAMPLED, seed=11)
    second = run_ils(SAMPLED, seed=11)
    assert first["cost"] == second["cost"]
    assert first["reports"][0]["evaluations"] == second["reports"][0]["evaluations"]


def test_seven_element_flags_keep_the_exhaustive_default() -> None:
    """A seven-element flags tuple and an explicit exhaustive name give the same run."""
    legacy = run_ils((False, False, "current", "keep", False, "classic", 0))
    explicit = run_ils(EXHAUSTIVE)
    assert legacy["cost"] == explicit["cost"]
    assert legacy["reports"][0]["evaluations"] == explicit["reports"][0]["evaluations"]


def parsed_run_config(swap: object) -> RunConfig:
    """Parses the packaged defaults with one `swap_neighborhood` value substituted.

    Args:
        swap (object): Value written to `run.swap_neighborhood`.

    Returns:
        RunConfig: Parsed run configuration from the orchestration layer.

    Raises:
        ValueError: When the orchestration parser rejects the value.
    """
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["run"]["swap_neighborhood"] = swap
    return parse_run_config(cfg)


def test_packaged_default_is_exhaustive() -> None:
    """The packaged settings keep the legacy exhaustive swap sweep."""
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["run"]["swap_neighborhood"] == "exhaustive"
    assert parsed_run_config("exhaustive").swap_neighborhood == "exhaustive"


def test_toml_accepts_sampled() -> None:
    """The `sampled` name passes the orchestration parser unchanged."""
    assert parsed_run_config("sampled").swap_neighborhood == "sampled"


@pytest.mark.parametrize("swap", ["uniform", "Sampled", "", 1])
def test_toml_rejects_other_values(swap: object) -> None:
    """Names other than `exhaustive` and `sampled` raise ValueError.

    Args:
        swap (object): Rejected value for `run.swap_neighborhood`.
    """
    with pytest.raises(ValueError, match="swap_neighborhood"):
        parsed_run_config(swap)


def decode(keys: np.ndarray) -> tuple[float, ...]:
    """Returns the key vector as the decoded witness of the refusal fixture.

    Args:
        keys (np.ndarray): Key vector supplied by the search.

    Returns:
        tuple[float, ...]: Coordinates of the key vector.
    """
    return tuple(float(key) for key in keys)


def objective(point: tuple[float, ...]) -> float:
    """Scores the decoded coordinates of the refusal fixture.

    Args:
        point (tuple[float, ...]): Coordinate witness.

    Returns:
        float: Linear cost to minimize.
    """
    return point[0] + 2.0 * point[1]


def test_public_solver_refuses_sampled_swap_outside_rust(tmp_path: Path) -> None:
    """The public solver rejects `sampled` unless the Rust engine is selected.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    (tmp_path / "config.toml").write_text(
        '[run]\ncontrol = 0\npool_size = 4\nswap_neighborhood = "sampled"\n'
        '[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="swap_neighborhood.*only.*rust"):
        RKO(
            decode,
            objective,
            2,
            engine="python",
            params_dir=tmp_path,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)
