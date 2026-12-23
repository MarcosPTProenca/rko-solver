"""Contract tests for the opt-in elite-pool improvement credit.

Objective:
- Verify that `pool_credit` defaults to `false`, accepts only booleans in the TOML parser,
  and is refused by every engine other than Rust before a search starts.
- Verify that the native boundary returns a `pool_credit` report only when the twenty-ninth
  flags element is true, that the report reconstructs the final incumbent from its
  trajectory, and that enabling the option does not change a seeded single-worker run.

Technical approach:
- Run the native `run` entry point on a 50-item Knapsack with two duplicate GRASP workers and
  one worker thread, so the publication order is deterministic.
- Parse packaged and substituted TOML settings through `parse_run_config`.
- Exercise `RKO(..., engine=...)` end to end and check refusal on non-Rust engines.

Flow (pseudocode):
1. Check the packaged default and the boolean-only TOML validation.
2. Run the native boundary with and without the twenty-ninth flags element.
3. Reconstruct the incumbent from the trajectory and compare it with the reported final best.
4. Refuse the option on Python and auto, and run it on Rust through the public solver.

Important criteria:
- Tests verify bookkeeping and contracts only; they make no causal, speed or quality claim.
- Shorter flags tuples (seventeen elements) keep the disabled default.

Inputs/Outputs:
- Input: fixed Knapsack problems, native flag tuples and TOML settings.
- Output: native result dictionaries, public results or configuration errors.
"""

from __future__ import annotations

import json
import numpy as np
import pytest
import shutil
import tomllib
from pathlib import Path
from rko_solver import RKO
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.parameters.loader import default_params_dir

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(50)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(50)]
CAPACITY = 600
MAX_EVALUATIONS = 400
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "src/rko_solver/parameters/config.toml"
GRASP = ("GRASP", [0.125, 0.015625], [], False)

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
)


def run_duplicate_grasp(flags: tuple, seed: int = 21) -> dict:
    """Run two duplicate GRASP workers on one thread with the given native flags.

    Args:
        flags (tuple): Native run flags; the seventeenth element is the GRASP policy and the
            twenty-ninth enables the pool credit when present.
        seed (int): Base seed of the portfolio.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects a flag value.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [GRASP, GRASP],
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


def test_packaged_default_is_disabled() -> None:
    """Packaged settings keep pool credit disabled and parse to `False`."""
    cfg = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["run"]["pool_credit"] is False
    assert parse_run_config(cfg).pool_credit is False


def test_toml_accepts_true() -> None:
    """The boolean `true` passes the orchestration parser unchanged."""
    text = DEFAULT_CONFIG.read_text(encoding="utf-8").replace(
        "pool_credit = false", "pool_credit = true"
    )
    assert parse_run_config(tomllib.loads(text)).pool_credit is True


@pytest.mark.parametrize("value", ["1", '"yes"'])
def test_toml_rejects_non_boolean_values(value: str) -> None:
    """Non-boolean `pool_credit` values raise ValueError in the TOML parser.

    Args:
        value (str): TOML literal written to `run.pool_credit`.
    """
    text = DEFAULT_CONFIG.read_text(encoding="utf-8").replace(
        "pool_credit = false", f"pool_credit = {value}"
    )
    with pytest.raises(ValueError, match="pool_credit"):
        parse_run_config(tomllib.loads(text))


def test_disabled_flags_return_no_report_and_keep_the_run() -> None:
    """Seventeen-element tuples return no report and match explicit `False`."""
    seventeen = run_duplicate_grasp(BASE_FLAGS[:17])
    base = run_duplicate_grasp(BASE_FLAGS)
    explicit = run_duplicate_grasp((*BASE_FLAGS, False))
    assert "pool_credit" not in seventeen
    assert "pool_credit" not in base
    assert "pool_credit" not in explicit
    assert seventeen["keys"] == explicit["keys"]
    assert seventeen["cost"] == explicit["cost"]


def test_enabled_credit_reconstructs_the_reported_incumbent() -> None:
    """The trajectory chains from the initial incumbent to the reported final best."""
    result = run_duplicate_grasp((*BASE_FLAGS, True))
    credit = result["pool_credit"]
    assert [row["worker"] for row in credit["workers"]] == [0, 1]
    assert credit["initial_best"] is not None
    assert credit["final_best"] is not None
    assert credit["final_best"] >= result["cost"] - 1e-9
    total_gain = sum(row["gain"] for row in credit["workers"])
    assert total_gain == pytest.approx(credit["initial_best"] - credit["final_best"], abs=1e-9)
    incumbent = credit["initial_best"]
    for worker, evaluations, elapsed, prior_best, new_best in credit["trajectory"]:
        assert worker in (0, 1)
        assert evaluations >= 1
        assert elapsed >= 0.0
        assert prior_best == pytest.approx(incumbent)
        assert new_best < prior_best
        incumbent = new_best
    assert incumbent == pytest.approx(credit["final_best"])
    if total_gain > 1e-12:
        assert sum(row["share"] for row in credit["workers"]) == pytest.approx(1.0)


def test_enabled_credit_does_not_change_a_seeded_single_worker_run() -> None:
    """A seeded single-thread run returns the same keys and cost with credit on or off."""
    plain = run_duplicate_grasp(BASE_FLAGS, seed=8)
    credited = run_duplicate_grasp((*BASE_FLAGS, True), seed=8)
    assert plain["keys"] == credited["keys"]
    assert plain["cost"] == credited["cost"]
    assert [report["evaluations"] for report in plain["reports"]] == [
        report["evaluations"] for report in credited["reports"]
    ]


@pytest.mark.parametrize("engine", ["python", "auto", "cpp"])
def test_public_solver_refuses_pool_credit_outside_rust(tmp_path: Path, engine: str) -> None:
    """The public solver rejects `pool_credit = true` unless the Rust engine is selected.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (str): Non-Rust engine name expected to refuse the option.
    """
    (tmp_path / "config.toml").write_text(
        "[run]\ncontrol = 0\npool_size = 4\npool_credit = true\n"
        '[active_metaheuristics]\nlist = ["GRASP"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pool_credit.*only.*rust"):
        RKO(
            _decode,
            _objective,
            2,
            engine=engine,
            params_dir=tmp_path,
            max_evaluations=9,
            random_state=3,
        ).solve(30.0)


def test_public_solver_runs_pool_credit_on_rust(tmp_path: Path) -> None:
    """The public Rust solver accepts `pool_credit = true` and honors the exact budget.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params)
    (params / "config.toml").write_text(
        "[run]\ncontrol = 0\npool_size = 4\npool_credit = true\n"
        '[active_metaheuristics]\nlist = ["GRASP"]\n',
        encoding="utf-8",
    )
    result = RKO(
        _decode,
        _objective,
        4,
        engine="rust",
        n_jobs=1,
        params_dir=params,
        max_evaluations=100,
        random_state=5,
    ).solve(30.0)
    assert result.searches[0].n_evaluations == 100
    assert result.cost == pytest.approx(_objective(_decode(np.asarray(result.keys))))


def _decode(keys: np.ndarray) -> tuple[float, ...]:
    """Return the key vector as a decoded tuple witness.

    Args:
        keys (np.ndarray): Key vector supplied by the search.

    Returns:
        tuple[float, ...]: Coordinates of the key vector.
    """
    return tuple(float(key) for key in keys)


def _objective(point: tuple[float, ...]) -> float:
    """Score the decoded coordinates with a deterministic separable quadratic cost.

    Args:
        point (tuple[float, ...]): Coordinate witness.

    Returns:
        float: Non-negative objective value to minimize.
    """
    return sum((value - 0.35) ** 2 for value in point)


def _solve_public(
    tmp_path: Path,
    *,
    pool_credit: bool,
    algorithms: str,
    n_jobs: int,
    objective: object = None,
) -> object:
    """Run the public Rust solver with the option set in a copied parameter directory.

    Args:
        tmp_path (Path): Directory that receives the copied parameters.
        pool_credit (bool): Value written to `run.pool_credit`.
        algorithms (str): TOML list body of `active_metaheuristics`, e.g. `"GRASP:2"`.
        n_jobs (int): Native worker-thread cap; one gives sequential searches.
        objective (object): Objective callable; defaults to the quadratic witness.

    Returns:
        object: The public `RKOResult` of the run.
    """
    params = tmp_path / "params"
    shutil.copytree(default_params_dir(), params, dirs_exist_ok=True)
    literal = "true" if pool_credit else "false"
    (params / "config.toml").write_text(
        f"[run]\ncontrol = 0\npool_size = 4\npool_credit = {literal}\n"
        f'[active_metaheuristics]\nlist = ["{algorithms}"]\n',
        encoding="utf-8",
    )
    return RKO(
        _decode,
        objective or _objective,
        4,
        engine="rust",
        n_jobs=n_jobs,
        params_dir=params,
        max_evaluations=300,
        random_state=7,
    ).solve(30.0)


def test_public_result_names_workers_like_the_search_reports(tmp_path: Path) -> None:
    """`RKOResult.pool_credit` uses the same `NAME#K` identities as the search reports.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    result = _solve_public(tmp_path, pool_credit=True, algorithms="GRASP:2", n_jobs=1)
    credit = result.pool_credit
    assert credit is not None
    assert [row.worker for row in credit.workers] == ["GRASP#1", "GRASP#2"]
    assert [row.worker for row in credit.workers] == [search.worker for search in result.searches]
    assert all(row.algorithm == "GRASP" for row in credit.workers)
    assert {event.worker for event in credit.trajectory} <= {"GRASP#1", "GRASP#2"}


def test_public_result_has_no_credit_when_disabled(tmp_path: Path) -> None:
    """A run with `pool_credit = false` returns `pool_credit=None` on the public result.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    result = _solve_public(tmp_path, pool_credit=False, algorithms="GRASP:2", n_jobs=1)
    assert result.pool_credit is None


def test_public_credit_is_bookkeeping_consistent_with_the_result(tmp_path: Path) -> None:
    """Final best is the published minimum; the result cost may be lower; gains reconcile.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    result = _solve_public(tmp_path, pool_credit=True, algorithms="GRASP:2", n_jobs=1)
    credit = result.pool_credit
    assert credit is not None
    assert credit.final_best is not None and credit.initial_best is not None
    assert credit.final_best >= result.cost - 1e-9
    total_gain = sum(row.gain for row in credit.workers)
    assert total_gain == pytest.approx(credit.initial_best - credit.final_best, abs=1e-9)
    incumbent = credit.initial_best
    for event in credit.trajectory:
        assert event.prior_best == pytest.approx(incumbent)
        incumbent = event.new_best
    assert incumbent == pytest.approx(credit.final_best)


def test_public_trajectory_elapsed_is_run_relative_for_sequential_searches(
    tmp_path: Path,
) -> None:
    """With one worker thread, event times never decrease and the second search starts later.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    result = _solve_public(tmp_path, pool_credit=True, algorithms="GRASP:2", n_jobs=1)
    credit = result.pool_credit
    assert credit is not None
    elapsed = [event.elapsed_seconds for event in credit.trajectory]
    assert elapsed == sorted(elapsed)
    first_duration = result.searches[0].elapsed_seconds
    for event in credit.trajectory:
        if event.worker == "GRASP#2":
            assert event.elapsed_seconds >= first_duration - 1e-9


def test_public_credit_serializes_to_plain_json(tmp_path: Path) -> None:
    """`PoolCredit.to_dict` returns JSON-compatible data with the same rows.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    result = _solve_public(tmp_path, pool_credit=True, algorithms="GRASP:2", n_jobs=1)
    assert result.pool_credit is not None
    data = json.loads(json.dumps(result.pool_credit.to_dict(), allow_nan=False))
    assert [row["worker"] for row in data["workers"]] == ["GRASP#1", "GRASP#2"]
    assert data["final_best"] == pytest.approx(result.pool_credit.final_best)


class _ObjectiveBoom(Exception):
    """Marker raised by the failing objective in the cancellation test."""


def test_failing_objective_propagates_with_credit_enabled(tmp_path: Path) -> None:
    """A callback exception stops the public run unchanged while credit is enabled.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    calls = {"count": 0}

    def failing(point: tuple[float, ...]) -> float:
        """Raise after a few evaluations to exercise cancellation of the portfolio.

        Args:
            point (tuple[float, ...]): Decoded coordinates.

        Returns:
            float: Objective value, unless the call budget is exhausted.

        Raises:
            _ObjectiveBoom: After the fortieth call.
        """
        calls["count"] += 1
        if calls["count"] > 40:
            raise _ObjectiveBoom("objective failed")
        return _objective(point)

    with pytest.raises(_ObjectiveBoom):
        _solve_public(
            tmp_path,
            pool_credit=True,
            algorithms="GRASP:2",
            n_jobs=2,
            objective=failing,
        )
