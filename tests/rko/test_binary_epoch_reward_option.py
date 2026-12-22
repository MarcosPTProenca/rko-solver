"""Contract tests for the opt-in binary epoch reward of the native `run` entry point and config.

Objective:
- Verify that the binary epoch reward is accepted only as a fifth run flag, is reproducible
  under one seeded worker and keeps the exact per-search evaluation budget.
- Verify that unsupported combinations (offline search, non-Rust engines, non-boolean values)
  are rejected before any search starts, and that the default remains the magnitude reward.

Technical approach:
- Call the compiled `run` directly on a fixed Knapsack with one adaptive ILS search over a small
  grid of online states, comparing the legacy four-element flags with the five-element form.
- Parse run settings through `parse_run_config` and the public solver for refusal checks.

Flow (pseudocode):
1. Build a Knapsack problem and one adaptive ILS specification with grid states.
2. Run the binary flag twice with one worker and check reproducibility and the budget.
3. Refuse offline specifications and invalid settings with ValueError.
4. Refuse the flag for engines other than Rust through the public solver.

Important criteria:
- Only public behavior is checked; reward arithmetic is covered by the Rust unit tests.
- No quality or speed claim is made; scientific qualification is tracked in issue 279.

Inputs/Outputs:
- Input: fixed Knapsack instance, specifications, flags and configuration dictionaries.
- Output: native result dictionaries, parsed configurations or ValueError refusals.
"""

import pytest
import shutil
from pathlib import Path
from rko_solver import RKO
from rko_solver.components.adaptive_control.q_learning import QLearningController
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.parameters.loader import default_params_dir

native = pytest.importorskip("rko_solver._native")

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
        flags (tuple): Native run flags, optionally including the binary reward.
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


def test_binary_flag_run_is_reproducible_and_exactly_budgeted() -> None:
    """Two seeded single-worker runs match and spend exactly the configured evaluations."""
    flags = (False, True, "current", "keep", True)
    first = run_ils(flags)
    second = run_ils(flags)
    assert first["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert first["cost"] == second["cost"]
    assert first["reports"][0]["evaluations"] == second["reports"][0]["evaluations"]


def test_legacy_flag_shapes_are_still_accepted_with_the_magnitude_reward() -> None:
    """The four-element flags and the explicit false flag give the same seeded run."""
    legacy = run_ils((False, True, "current", "keep"))
    explicit = run_ils((False, True, "current", "keep", False))
    assert legacy["cost"] == explicit["cost"]
    assert legacy["reports"][0]["evaluations"] == explicit["reports"][0]["evaluations"]


def test_binary_reward_is_refused_without_an_adaptive_search() -> None:
    """An all-offline portfolio with the binary reward raises ValueError before searching."""
    with pytest.raises(ValueError, match="binary epoch reward requires"):
        run_ils((False, True, "current", "keep", True), adaptive=False)


@pytest.mark.parametrize("value", ["yes", 1])
def test_non_boolean_binary_flag_is_rejected_at_the_native_boundary(value: object) -> None:
    """Only a real boolean fifth element is accepted as the binary reward flag."""
    with pytest.raises(TypeError):
        run_ils((False, True, "current", "keep", value))


def test_config_default_is_the_magnitude_reward() -> None:
    """The bundled configuration leaves the binary reward disabled."""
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
    assert config.binary_epoch_reward is False


def test_config_rejects_binary_reward_without_adaptive_control() -> None:
    """Enabling the binary reward with offline control is a configuration error."""
    raw = {
        "run": {
            "control": 0,
            "pool_size": 10,
            "prefill_pool": False,
            "progress_schedule": False,
            "action_space": "unrestricted",
            "binary_epoch_reward": True,
        },
        "active_metaheuristics": {"list": ["ILS"]},
    }
    with pytest.raises(ValueError, match="requires adaptive control"):
        parse_run_config(raw)


def test_config_rejects_non_boolean_binary_reward() -> None:
    """A string value is rejected rather than coerced."""
    raw = {
        "run": {
            "control": 1,
            "pool_size": 10,
            "prefill_pool": False,
            "progress_schedule": False,
            "action_space": "unrestricted",
            "binary_epoch_reward": "true",
        },
        "active_metaheuristics": {"list": ["ILS"]},
    }
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_run_config(raw)


def write_binary_settings(directory: Path) -> None:
    """Write a configuration that enables the binary reward with one adaptive ILS search.

    Args:
        directory (Path): Directory that receives the packaged parameters and `config.toml`.
    """
    shutil.copytree(default_params_dir(), directory, dirs_exist_ok=True)
    shutil.copytree(default_params_dir(), directory, dirs_exist_ok=True)
    (directory / "config.toml").write_text(
        "[run]\ncontrol = 1\npool_size = 4\nbinary_epoch_reward = true\n"
        '[active_metaheuristics]\nlist = ["ILS"]\n',
        encoding="utf-8",
    )


@pytest.mark.parametrize("engine", ["cpp", "auto"])
def test_public_solver_refuses_binary_reward_outside_rust(tmp_path: Path, engine: str) -> None:
    """Reject the experimental reward for the engines that cannot implement it, before solving.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (str): Requested engine without binary reward support.
    """
    write_binary_settings(tmp_path)
    solver = RKO(
        lambda keys: keys,
        lambda point: float(sum(point)),
        2,
        engine=engine,
        params_dir=tmp_path,
        max_evaluations=9,
    )
    with pytest.raises(ValueError, match="binary_epoch_reward.*only.*rust"):
        solver.solve(1.0)


def test_public_solver_accepts_binary_reward_on_the_python_engine(tmp_path: Path) -> None:
    """The Python engine runs the binary reward and spends the configured evaluations.

    Args:
        tmp_path (Path): Directory for temporary settings.
    """
    write_binary_settings(tmp_path)
    solver = RKO(
        lambda keys: keys,
        lambda point: float(sum(point)),
        2,
        engine="python",
        execution="sequential",
        params_dir=tmp_path,
        max_evaluations=9,
        random_state=1,
    )
    assert solver.solve(1.0).n_evaluations == 9


def test_python_engine_feeds_the_binary_rule_to_the_controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flag set on the run reaches the controller and selects the binary rule.

    Args:
        tmp_path (Path): Directory for temporary settings.
        monkeypatch (pytest.MonkeyPatch): Fixture that wraps the binary rule with a counter.
    """
    calls: list[tuple[float, float]] = []
    original = QLearningController.binary_reward

    def counting(previous_best: float, candidate: float) -> float:
        """Record one binary reward call and delegate to the original rule.

        Args:
            previous_best (float): Incumbent objective before the transition.
            candidate (float): Objective produced by the transition.

        Returns:
            float: Binary reward from the original rule.
        """
        calls.append((previous_best, candidate))
        return original(previous_best, candidate)

    monkeypatch.setattr(QLearningController, "binary_reward", staticmethod(counting))
    write_binary_settings(tmp_path)
    RKO(
        lambda keys: keys,
        lambda point: float(sum(point)),
        2,
        engine="python",
        execution="sequential",
        params_dir=tmp_path,
        max_evaluations=300,
        random_state=1,
    ).solve(1.0)
    assert calls
