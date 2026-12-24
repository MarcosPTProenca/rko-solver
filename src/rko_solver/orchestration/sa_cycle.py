"""Validation of opt-in RKO 3.0 Simulated Annealing cycle controls.

Objective:
- Parse and validate `sa_cycle_qlearning`, `sa_improving_level_rvnd`, and
  `sa_nonimproving_cycle_restart` from `[run]`.

Technical approach:
- Keep boolean validation and the adaptive-control precondition for `sa_cycle_qlearning`
  in one cohesive helper class so `configuration.py` stays compact.

Flow (pseudocode):
1. Validate all three keys as booleans (default `False`).
2. Reject `sa_cycle_qlearning = true` when `control != 1`.

Important criteria:
- All three controls default to `False` and can be toggled independently.

Inputs/Outputs:
- Input: parsed `[run]` configuration mapping and validated control mode.
- Output: `(sa_cycle_qlearning, sa_improving_level_rvnd, sa_nonimproving_cycle_restart)`.
"""

from __future__ import annotations

from typing import TypedDict


class SaCycleSettings(TypedDict):
    """Typed keyword arguments for `RunConfig` SA cycle fields.

    Responsibilities:
    - Provide typed unpacking of SA cycle flags into `RunConfig`.

    Attributes:
        sa_cycle_qlearning (bool): Cycle-level Q-learning flag.
        sa_improving_level_rvnd (bool): Improving-level RVND flag.
        sa_nonimproving_cycle_restart (bool): Non-improving cycle restart flag.
    """

    sa_cycle_qlearning: bool
    sa_improving_level_rvnd: bool
    sa_nonimproving_cycle_restart: bool


class SaCycleConfig:
    """Validate opt-in RKO 3.0 SA cycle settings from ``[run]``.

    Responsibilities:
    - Validate boolean types for the three SA cycle controls.
    - Enforce adaptive control when ``sa_cycle_qlearning`` is enabled.

    Attributes:
        KEYS (frozenset[str]): Supported `[run]` keys owned by this configuration group.
    """

    KEYS: frozenset[str] = frozenset(
        {
            "sa_cycle_qlearning",
            "sa_improving_level_rvnd",
            "sa_nonimproving_cycle_restart",
        }
    )

    @classmethod
    def settings(cls, run_section: dict[str, object], control: int) -> SaCycleSettings:
        """Validate the three SA cycle flags and adaptive-control requirement.

        Args:
            run_section (dict[str, object]): Parsed ``[run]`` settings.
            control (int): Validated control mode (`0` fixed or `1` adaptive).

        Returns:
            SaCycleSettings: Typed keyword mapping for `RunConfig`.

        Raises:
            ValueError: If any flag is not a boolean or `sa_cycle_qlearning` is enabled with
                non-adaptive control.
        """
        cycle_ql = cls._bool(run_section, "sa_cycle_qlearning")
        if cycle_ql and control != 1:
            raise ValueError("'run.sa_cycle_qlearning = true' requires adaptive control.")
        return {
            "sa_cycle_qlearning": cycle_ql,
            "sa_improving_level_rvnd": cls._bool(run_section, "sa_improving_level_rvnd"),
            "sa_nonimproving_cycle_restart": cls._bool(
                run_section, "sa_nonimproving_cycle_restart"
            ),
        }

    @staticmethod
    def _bool(run_section: dict[str, object], key: str) -> bool:
        """Validate one optional boolean `[run]` setting defaulting to `False`.

        Args:
            run_section (dict[str, object]): Parsed ``[run]`` settings.
            key (str): Setting key name.

        Returns:
            bool: Validated boolean value.

        Raises:
            ValueError: If the setting is present and not a boolean.
        """
        value = run_section.get(key, False)
        if type(value) is not bool:
            raise ValueError(f"'run.{key}' must be a boolean.")
        return value
