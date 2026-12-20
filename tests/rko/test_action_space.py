"""Tests for the opt-in `action_space` option of the Q-learning graph.

Objective:
- Verify that `run.action_space` is parsed and validated, that `adjacent` is rejected outside
  the Rust engine and adaptive control, and that the Rust specification carries the grid.

Technical approach:
- Parse run configurations with each value and with the key omitted.
- Build the native specifications of a small adaptive run and inspect their grid axes.
- Check that the packaged configuration keeps the unrestricted default.

Flow (pseudocode):
1. Parse the key; reject unknown values and adjacency under fixed control.
2. Build specifications for both policies and compare states and axes.
3. Reject adjacency for the Python and C++ engines before any search starts.

Important criteria:
- The default is `unrestricted`, which keeps the legacy links and five-element specs with no axes.
- `adjacent` specs carry sorted distinct axes and only feasible states on that grid.

Inputs/Outputs:
- Input: run configuration dictionaries and a small adaptive problem.
- Output: assertions over parsed values, specifications and raised errors.
"""

from __future__ import annotations

import pytest
from rko_solver.engines.rust.runner import NativeRunner
from rko_solver.orchestration.configuration import parse_run_config
from rko_solver.orchestration.types import RunConfig
from rko_solver.parameters.loader import load_config


def parse(action_space: object, control: int = 1) -> str:
    """Parse a run configuration carrying `action_space`.

    Args:
        action_space (object): Raw TOML value, or the string `absent` to omit the key.
        control (int): Raw `run.control` value.

    Returns:
        str: Parsed policy name.
    """
    run: dict[str, object] = {"control": control, "pool_size": 5, "progress_schedule": False}
    run["prefill_pool"] = False
    if action_space != "absent":
        run["action_space"] = action_space
    cfg = {"run": run, "active_metaheuristics": {"list": ["SA"]}}
    return parse_run_config(cfg).action_space


def test_action_space_defaults_to_unrestricted() -> None:
    """Default the key to the legacy unrestricted policy."""
    assert parse("absent") == "unrestricted"
    assert parse("unrestricted") == "unrestricted"
    assert parse("adjacent") == "adjacent"
    assert parse_run_config(load_config(None)).action_space == "unrestricted"


@pytest.mark.parametrize("value", ["grid", "ADJACENT", 1, None])
def test_action_space_rejects_unknown_values(value: object) -> None:
    """Reject values other than the two supported policies.

    Args:
        value (object): Invalid raw TOML value.
    """
    with pytest.raises(ValueError, match="action_space"):
        parse(value)


def test_adjacent_requires_adaptive_control() -> None:
    """Refuse the adjacent policy under fixed (offline) control instead of ignoring it."""
    with pytest.raises(ValueError, match="requires adaptive control"):
        parse("adjacent", control=0)
    assert parse("unrestricted", control=0) == "unrestricted"


def _axes_config(action_space: str) -> RunConfig:
    """Build a run configuration for the adjacency tests.

    Args:
        action_space (str): Policy name to record.

    Returns:
        RunConfig: Adaptive run with one metaheuristic.
    """
    return RunConfig(
        control=1,
        pool_size=5,
        active_metaheuristics=("ILS",),
        action_space=action_space,
    )


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_adjacent_is_refused_outside_the_rust_engine(engine: str) -> None:
    """Reject the adjacent policy for engines that do not implement it.

    Args:
        engine (str): Engine name without adjacency support.
    """
    with pytest.raises(ValueError, match="supported only by engine='rust'"):
        NativeRunner(_axes_config("adjacent"), 3, None, None, engine=engine)


def test_unrestricted_specs_have_no_axes_and_adjacent_specs_carry_sorted_axes() -> None:
    """Emit sorted distinct grid axes only for the adjacent policy."""
    unrestricted = NativeRunner(_axes_config("unrestricted"), 3, None, None).specs()[0]
    assert unrestricted[0][4] is None
    adjacent = NativeRunner(_axes_config("adjacent"), 3, None, None).specs()[0]
    name, offline, states, adaptive, axes = adjacent[0]
    assert name == "ILS" and adaptive is True
    assert axes is not None and states
    for axis in axes:
        assert axis == sorted(set(axis))
    assert all(len(state) == len(axes) for state in states)
    assert all(state[i] in axes[i] for state in states for i in range(len(axes)))
    assert len(offline) >= 1
