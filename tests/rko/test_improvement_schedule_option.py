"""Contract tests for the opt-in improvement schedule of the native `run` entry point and config.

Objective:
- Verify that the improvement schedule is accepted only as the eighth run flag, is reproducible
  under one seeded worker and keeps the exact per-search evaluation budget.
- Verify that unsupported combinations (offline search, the progress schedule, non-Rust engines,
  non-boolean values) are rejected before any search starts, and that the default is disabled.

Technical approach:
- Call the compiled `run` directly on a fixed Knapsack with one adaptive ILS search over a small
  grid of online states, comparing the seven-element flags with the eight-element form.
- Parse run settings through `parse_run_config` and the public solver for refusal checks.

Flow (pseudocode):
1. Build a Knapsack problem and one adaptive ILS specification with grid states.
2. Run the schedule twice with one worker and check reproducibility and the budget.
3. Refuse offline specifications, the progress combination and invalid settings with ValueError.
4. Refuse the schedule for engines other than Rust through the public solver.

Important criteria:
- Only public behavior is checked; epsilon arithmetic is covered by the Rust unit tests.
- No quality or speed claim is made; scientific qualification is tracked in issue 279.

Inputs/Outputs:
- Input: fixed Knapsack instance, specifications, flags and configuration dictionaries.
- Output: native result dictionaries, parsed configurations or refusal errors.
"""

import pytest
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver.orchestration.configuration import parse_run_config

native = pytest.importorskip("rko_solver._native")
PARAMETERS_DIR = Path(__file__).resolve().parents[2] / "src" / "rko_solver" / "parameters"

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 400
MAX_EVALUATIONS = 400
ILS_OFFLINE = [0.10, 0.20]
ILS_STATES = [
    [beta_min, beta_max]
    for beta_min in (0.05, 0.10, 0.15, 0.20)
    for beta_max in (0.10, 0.20, 0.30)
    if beta_min <= beta_max
]


def run_ils(flags: tuple, adaptive: bool = True) -> dict:
    """Run one ILS search on the Knapsack with the given run flags.

    Args:
        flags (tuple): Native run flags, optionally including the improvement schedule.
        adaptive (bool): Whether the ILS specification selects parameters online.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the configuration.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    return native.run(
        problem,
        [("ILS", ILS_OFFLINE, ILS_STATES if adaptive else [], adaptive)],
        30.0,
        3,
        8,
        1,
        0,
        1,
        flags,
        "rust",
        max_evaluations=MAX_EVALUATIONS,
        initial_keys=None,
    )


def test_improvement_flag_run_is_reproducible_and_exactly_budgeted() -> None:
    """Two seeded single-worker runs match and spend exactly the configured evaluations."""
    flags = (False, False, "current", "keep", False, "classic", 0, True)
    first = run_ils(flags)
    second = run_ils(flags)
    assert first["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert first["cost"] == second["cost"]
    assert first["reports"][0]["evaluations"] == second["reports"][0]["evaluations"]


def test_seven_element_flags_keep_the_default_schedule() -> None:
    """The seven-element flags and the explicit false eighth flag give the same seeded run."""
    legacy = run_ils((False, False, "current", "keep", False, "classic", 0))
    explicit = run_ils((False, False, "current", "keep", False, "classic", 0, False))
    assert legacy["cost"] == explicit["cost"]
    assert legacy["reports"][0]["evaluations"] == explicit["reports"][0]["evaluations"]


def test_improvement_schedule_is_refused_without_an_adaptive_search() -> None:
    """An all-offline portfolio with the schedule raises ValueError before searching."""
    flags = (False, False, "current", "keep", False, "classic", 0, True)
    with pytest.raises(ValueError, match="improvement schedule requires"):
        run_ils(flags, adaptive=False)


def test_improvement_schedule_is_refused_with_the_progress_schedule() -> None:
    """The schedule and the progress schedule both own epsilon, so the pair is refused."""
    flags = (False, True, "current", "keep", False, "classic", 0, True)
    with pytest.raises(ValueError, match="improvement schedule.*progress_schedule"):
        run_ils(flags)


def test_oversized_flags_are_rejected() -> None:
    """Flags longer than the forty-five documented positions are rejected natively."""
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
    with pytest.raises(TypeError, match="2 to 45"):
        run_ils(flags)


@pytest.mark.parametrize("value", ["yes", 1])
def test_non_boolean_improvement_flag_is_rejected_at_the_native_boundary(value: object) -> None:
    """Only a real boolean eighth element is accepted as the improvement schedule flag.

    Args:
        value (object): Non-boolean value supplied as the eighth flag.
    """
    flags = (False, False, "current", "keep", False, "classic", 0, value)
    with pytest.raises(TypeError):
        run_ils(flags)


def test_config_default_is_disabled() -> None:
    """The bundled configuration leaves the improvement schedule disabled."""
    config = parse_run_config(
        {
            "run": {
                "control": 1,
                "pool_size": 10,
                "prefill_pool": False,
                "progress_schedule": False,
                "action_space": "unrestricted",
            },
            "active_metaheuristics": {"list": ["ILS"]},
        }
    )
    assert config.improvement_schedule is False


def test_config_rejects_improvement_schedule_without_adaptive_control() -> None:
    """Enabling the schedule with offline control is a configuration error."""
    raw = {
        "run": {
            "control": 0,
            "pool_size": 10,
            "prefill_pool": False,
            "progress_schedule": False,
            "action_space": "unrestricted",
            "improvement_schedule": True,
        },
        "active_metaheuristics": {"list": ["ILS"]},
    }
    with pytest.raises(ValueError, match="requires adaptive control"):
        parse_run_config(raw)


def test_config_rejects_improvement_schedule_with_progress_schedule() -> None:
    """The configuration refuses the pair rather than choosing one silently."""
    raw = {
        "run": {
            "control": 1,
            "pool_size": 10,
            "prefill_pool": False,
            "progress_schedule": True,
            "action_space": "unrestricted",
            "improvement_schedule": True,
        },
        "active_metaheuristics": {"list": ["ILS"]},
    }
    with pytest.raises(ValueError, match="improvement_schedule.*progress_schedule"):
        parse_run_config(raw)


def test_config_rejects_non_boolean_improvement_schedule() -> None:
    """A string value is rejected rather than coerced."""
    raw = {
        "run": {
            "control": 1,
            "pool_size": 10,
            "prefill_pool": False,
            "progress_schedule": False,
            "action_space": "unrestricted",
            "improvement_schedule": "true",
        },
        "active_metaheuristics": {"list": ["ILS"]},
    }
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_run_config(raw)


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_public_solver_refuses_improvement_schedule_outside_rust(
    tmp_path: Path, engine: str
) -> None:
    """Reject the experimental schedule for every engine other than Rust before solving.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (str): Requested engine without improvement schedule support.
    """
    (tmp_path / "config.toml").write_text(
        "[run]\ncontrol = 1\npool_size = 4\nimprovement_schedule = true\n"
        '[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )
    solver = RKO(
        lambda keys: keys,
        lambda point: float(sum(point)),
        2,
        engine=engine,
        params_dir=tmp_path,
        max_evaluations=9,
    )
    with pytest.raises(ValueError, match="improvement_schedule.*only.*rust"):
        solver.solve(1.0)


def test_public_solver_smoke_is_deterministic_and_evaluation_bounded(tmp_path: Path) -> None:
    """Solve a tiny instance through the public Rust solver twice and check the bounded outcome.

    One ILS search with one worker and a fixed seed is the deterministic configuration the solver
    documents; the evaluation bound ends the run without relying on the wall-clock limit.

    Args:
        tmp_path (Path): Directory for the temporary settings file.
    """
    (tmp_path / "config.toml").write_text(
        "[run]\ncontrol = 1\npool_size = 4\nimprovement_schedule = true\n"
        '[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )
    shutil.copy(PARAMETERS_DIR / "ils.toml", tmp_path / "ils.toml")

    def solve_once() -> object:
        solver = RKO(
            lambda keys: keys,
            lambda point: float(sum(point)),
            3,
            engine="rust",
            params_dir=tmp_path,
            max_evaluations=60,
            random_state=7,
        )
        return solver.solve(1.0)

    first = solve_once()
    second = solve_once()
    assert first.cost == second.cost
    assert first.keys == second.keys
    assert first.searches[0].n_evaluations == second.searches[0].n_evaluations
    assert first.searches[0].n_evaluations <= 60
