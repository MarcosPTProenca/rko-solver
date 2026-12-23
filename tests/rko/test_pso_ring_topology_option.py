"""Contract tests for the opt-in ring-topology PSO option of the native `run` entry point.

Objective:
- Verify that the ring topology is accepted only as the thirteenth run flag, is reproducible
  under one seeded worker and keeps the exact per-search evaluation budget.
- Verify that a non-boolean value is rejected at the native boundary, that a portfolio without PSO
  is refused, that non-Rust engines refuse the option, and that the default remains global best.

Technical approach:
- Call the compiled `run` directly on a fixed Knapsack with one PSO search, comparing the
  twelve-element legacy flags with the thirteen-element form.
- Parse run settings through `parse_run_config` and the public solver for refusal checks.

Flow (pseudocode):
1. Build a Knapsack problem and one offline PSO specification.
2. Run the ring flag twice with one worker and check reproducibility and the budget.
3. Check the default equivalence and the refusal of non-boolean and PSO-free portfolios.
4. Refuse the flag for engines other than Rust through the public solver.

Important criteria:
- Only public behavior is checked; neighbourhood arithmetic is covered by the Rust tests.
- No quality or speed claim is made; scientific qualification is tracked in issue 279.

Inputs/Outputs:
- Input: fixed Knapsack instance, specifications, flags and configuration dictionaries.
- Output: native result dictionaries, parsed configurations or ValueError and TypeError refusals.
"""

import pytest
from pathlib import Path
from rko_solver import RKO
from rko_solver.orchestration.configuration import parse_run_config

native = pytest.importorskip("rko_solver._native")

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 400
MAX_EVALUATIONS = 400
PSO_OFFLINE = [12.0, 2.0, 2.0, 0.7]
LEGACY_FLAGS = (
    False,
    True,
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


def run_search(flags: tuple, algorithm: str = "PSO") -> dict:
    """Run one offline search on the Knapsack with the given run flags.

    Args:
        flags (tuple): Native run flags, optionally including the ring topology flag.
        algorithm (str): Canonical algorithm name of the single specification.

    Returns:
        dict: Native result dictionary.

    Raises:
        ValueError: When the native layer rejects the configuration.
    """
    problem = native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)
    offline = PSO_OFFLINE if algorithm == "PSO" else [0.10, 0.20]
    return native.run(
        problem,
        [(algorithm, offline, [], False)],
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


def test_ring_flag_run_is_reproducible_and_exactly_budgeted() -> None:
    """Two seeded single-worker ring runs match and spend exactly the configured evaluations."""
    flags = LEGACY_FLAGS + (True,)
    first = run_search(flags)
    second = run_search(flags)
    assert first["reports"][0]["evaluations"] == MAX_EVALUATIONS
    assert first["cost"] == second["cost"]
    assert first["reports"][0]["evaluations"] == second["reports"][0]["evaluations"]


def test_legacy_flag_shapes_keep_the_global_best_default() -> None:
    """The twelve-element flags and the explicit false flag give the same seeded run."""
    legacy = run_search(LEGACY_FLAGS)
    explicit = run_search(LEGACY_FLAGS + (False,))
    assert legacy["cost"] == explicit["cost"]
    assert legacy["reports"][0]["evaluations"] == explicit["reports"][0]["evaluations"]


def test_ring_flag_is_refused_without_a_pso_search() -> None:
    """A portfolio without PSO with the ring topology raises ValueError before searching."""
    with pytest.raises(ValueError, match="ring PSO topology"):
        run_search(LEGACY_FLAGS + (True,), algorithm="ILS")


@pytest.mark.parametrize("value", ["yes", 1])
def test_non_boolean_ring_flag_is_rejected_at_the_native_boundary(value: object) -> None:
    """Only a real boolean thirteenth element is accepted as the ring topology flag."""
    with pytest.raises(TypeError):
        run_search(LEGACY_FLAGS + (value,))


def test_config_default_is_the_global_best_topology() -> None:
    """The bundled configuration leaves the ring topology disabled."""
    config = parse_run_config(
        {
            "run": {
                "control": 1,
                "pool_size": 10,
                "prefill_pool": False,
                "progress_schedule": False,
                "action_space": "unrestricted",
            },
            "active_metaheuristics": {"list": ["PSO"]},
        }
    )
    assert config.pso_ring_topology is False


def test_config_rejects_non_boolean_ring_topology() -> None:
    """A string value is rejected rather than coerced."""
    raw = {
        "run": {
            "control": 0,
            "pool_size": 10,
            "prefill_pool": False,
            "progress_schedule": False,
            "action_space": "unrestricted",
            "pso_ring_topology": "true",
        },
        "active_metaheuristics": {"list": ["PSO"]},
    }
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_run_config(raw)


@pytest.mark.parametrize("engine", ["python", "cpp", "auto"])
def test_public_solver_refuses_ring_topology_outside_rust(tmp_path: Path, engine: str) -> None:
    """Reject the experimental ring topology for every engine other than Rust before solving.

    Args:
        tmp_path (Path): Directory for temporary settings.
        engine (str): Requested engine without ring topology support.
    """
    (tmp_path / "config.toml").write_text(
        "[run]\ncontrol = 0\npool_size = 4\npso_ring_topology = true\n"
        '[active_metaheuristics]\nlist = ["PSO"]\n',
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
    with pytest.raises(ValueError, match="pso_ring_topology.*only.*rust"):
        solver.solve(1.0)
