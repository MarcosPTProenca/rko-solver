"""Contract tests for the opt-in PSO boundary policy of the native `run` entry point.

Objective:
- Verify that `boundary` defaults to the legacy `reject` policy, that `reflect` is accepted
  only for a PSO portfolio on the Rust engine, and that unknown names are refused before a
  search starts.
- Verify that an omitted boundary flag and an explicit `reject` produce the same result.

Technical approach:
- Call the compiled `run` on a small Knapsack with one PSO search, varying only the flags tuple.
- Parse TOML settings with the orchestration parser and run the public solver with the Python
  engine to check the refusal of a non-default policy outside the Rust engine.

Flow (pseudocode):
1. Reject unknown policy names and wrong flags tuple sizes at the native boundary.
2. Compare an omitted flag with an explicit `reject` on the same seed.
3. Run `reflect` with PSO to the evaluation budget and reject it without PSO.
4. Accept or reject values in the TOML parser.
5. Refuse a non-default policy in the public solver outside the Rust engine.

Important criteria:
- Tests check contracts, budgets and reproducibility only; they make no solution-quality or
  speed claim.

Inputs/Outputs:
- Input: fixed Knapsack and PSO specifications, flags tuples and TOML settings.
- Output: native result dictionaries, parsed settings or configuration errors.
"""

from __future__ import annotations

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
PSO_SPEC = ("PSO", [20.0, 1.5, 1.5, 0.7], [], False)
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "src/rko_solver/parameters/config.toml"


def run_pso(flags: tuple | None, specs: list | None = None, seed: int = 5) -> dict:
    """Runs the native portfolio on the Knapsack with the given flags tuple.

    Args:
        flags (tuple | None): Positional run flags, or `None` to omit the argument.
        specs (list | None): Algorithm specifications; defaults to one PSO search.
        seed (int): Native random seed.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects a flag value.
        TypeError: When the native layer rejects the flags tuple shape.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        specs if specs is not None else [PSO_SPEC],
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


def test_omitted_flag_and_explicit_reject_give_the_same_result() -> None:
    """The default boundary keeps the legacy PSO trajectory for a fixed seed."""
    omitted = run_pso(None)
    explicit = run_pso(
        (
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
        )
    )
    assert omitted["cost"] == explicit["cost"]
    assert omitted["reports"][0]["evaluations"] == explicit["reports"][0]["evaluations"]


def test_reflect_runs_pso_to_the_evaluation_budget() -> None:
    """A reflected PSO search completes and respects the per-search evaluation cap."""
    result = run_pso(
        (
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
            "reflect",
        )
    )
    assert result["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert isinstance(result["cost"], float)


def test_reflect_is_reproducible_for_a_fixed_seed() -> None:
    """Two reflected runs with the same seed report the same cost and evaluation count."""
    flags = (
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
        "reflect",
    )
    first = run_pso(flags, seed=11)
    second = run_pso(flags, seed=11)
    assert first["cost"] == second["cost"]
    assert first["reports"][0]["evaluations"] == second["reports"][0]["evaluations"]


def test_unknown_boundary_name_is_rejected_before_any_search() -> None:
    """A boundary name other than `reject` or `reflect` raises ValueError."""
    with pytest.raises(ValueError, match="boundary"):
        run_pso(
            (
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
                "clamp",
            )
        )


def test_reflect_without_a_pso_search_is_refused() -> None:
    """Reflection needs a PSO search, so an ILS-only portfolio raises ValueError."""
    ils = [("ILS", [0.1, 0.3], [], False)]
    with pytest.raises(ValueError, match="boundary reflect requires a PSO search"):
        run_pso(
            (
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
                "reflect",
            ),
            specs=ils,
        )


def test_flags_tuple_longer_than_forty_five_is_rejected() -> None:
    """A forty-six-element flags tuple raises TypeError at the native boundary."""
    with pytest.raises(TypeError, match="2 to 45 elements"):
        run_pso(
            (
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
                "legacy",
                "unit",
                False,
                False,
                False,
                "legacy",
                "",
                False,
                False,
                "fixed",
                0,
                True,
                False,
                "non_elite",
                "random",
                "nelder_mead",
                "nelder_mead",
                "nelder_mead",
                False,
                0.005,
                0.20,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                "legacy",
            )
        )


def parsed_run_config(boundary: object) -> RunConfig:
    """Parses the packaged defaults with one `boundary` value substituted.

    Args:
        boundary (object): Value written to `run.boundary`.

    Returns:
        RunConfig: Parsed run configuration from the orchestration layer.

    Raises:
        ValueError: When the orchestration parser rejects the value.
    """
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["run"]["boundary"] = boundary
    return parse_run_config(cfg)


def test_packaged_default_is_reject() -> None:
    """The packaged settings keep the legacy `reject` boundary."""
    assert tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))["run"]["boundary"] == (
        "reject"
    )
    assert parsed_run_config("reject").boundary == "reject"


def test_toml_accepts_reflect() -> None:
    """The `reflect` name passes the orchestration parser unchanged."""
    assert parsed_run_config("reflect").boundary == "reflect"


@pytest.mark.parametrize("boundary", ["clamp", "", "Reflect", 1])
def test_toml_rejects_other_values(boundary: object) -> None:
    """Names other than `reject` and `reflect` raise ValueError.

    Args:
        boundary (object): Rejected value for `run.boundary`.
    """
    with pytest.raises(ValueError, match="'run.boundary'"):
        parsed_run_config(boundary)


def test_public_solver_refuses_reflect_outside_rust(tmp_path: Path) -> None:
    """The public solver rejects `reflect` unless the Rust engine is selected.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    (tmp_path / "config.toml").write_text(
        '[run]\ncontrol = 0\npool_size = 4\nboundary = "reflect"\n'
        '[active_metaheuristics]\nlist = ["PSO"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="boundary.*only.*rust"):
        RKO(
            decode,
            objective,
            2,
            engine="python",
            params_dir=tmp_path,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)


def decode(keys: object) -> tuple[float, float]:
    """Decodes two keys into coordinates for the public-solver refusal fixture.

    Args:
        keys (object): Key vector supplied by the search.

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
