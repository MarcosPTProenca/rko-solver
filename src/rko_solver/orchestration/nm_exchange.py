"""Validation of interval-gated Nelder-Mead exchange settings.

Objective:
- Parse and validate `nm_exchange_gating`, `tau_min_nm`, and `tau_max_nm` from `[run]`.

Technical approach:
- Keep bounds, ordering, and gating preconditions in one cohesive helper class so
  `configuration.py` stays compact and reuses the same contract as `rko_core::nm_exchange`.

Flow (pseudocode):
1. Validate `nm_exchange_gating` as a boolean.
2. Validate `tau_min_nm` and `tau_max_nm` as finite floats in `[0, 1]`.
3. Enforce `tau_min_nm <= tau_max_nm` and reject custom thresholds when disabled.

Important criteria:
- Defaults (`False`, `0.005`, `0.20`) preserve legacy ungated Nelder-Mead behavior.

Inputs/Outputs:
- Input: parsed `[run]` configuration mapping.
- Output: validated `(nm_exchange_gating, tau_min_nm, tau_max_nm)` tuple.
"""

from __future__ import annotations

import math
from typing import TypedDict


class NmExchangeSettings(TypedDict):
    """Typed keyword arguments for `RunConfig` NM exchange fields.

    Responsibilities:
    - Preserve exact field types when unpacking into `RunConfig`.

    Attributes:
        nm_exchange_gating (bool): Whether interval-gated NM exchange is active.
        tau_min_nm (float): Minimum normalized progress interval after improvement.
        tau_max_nm (float): Maximum normalized progress interval during stagnation.
    """

    nm_exchange_gating: bool
    tau_min_nm: float
    tau_max_nm: float


class NmExchangeConfig:
    """Validate interval-gated Nelder-Mead exchange settings from ``[run]``.

    Responsibilities:
    - Declare supported TOML keys and default thresholds.
    - Validate types, `[0, 1]` bounds, ordering, and gating preconditions.

    Attributes:
        DEFAULT_TAU_MIN (float): Default minimum progress interval after improvement (`0.005`).
        DEFAULT_TAU_MAX (float): Default maximum progress interval during stagnation (`0.20`).
        KEYS (frozenset[str]): Supported `[run]` keys owned by this configuration group.
    """

    DEFAULT_TAU_MIN: float = 0.005
    DEFAULT_TAU_MAX: float = 0.20
    KEYS: frozenset[str] = frozenset({"nm_exchange_gating", "tau_min_nm", "tau_max_nm"})

    @classmethod
    def parse(cls, run_section: dict[str, object]) -> tuple[bool, float, float]:
        """Validate ``nm_exchange_gating``, ``tau_min_nm`` and ``tau_max_nm``.

        Args:
            run_section (dict[str, object]): Parsed ``[run]`` settings.

        Returns:
            tuple[bool, float, float]: Validated ``(enabled, tau_min, tau_max)``.

        Raises:
            ValueError: If types, bounds, ordering, or gating preconditions are violated.
        """
        enabled = run_section.get("nm_exchange_gating", False)
        if type(enabled) is not bool:
            raise ValueError("'run.nm_exchange_gating' must be a boolean.")
        tau_min = cls._unit_fraction(run_section, "tau_min_nm", cls.DEFAULT_TAU_MIN)
        tau_max = cls._unit_fraction(run_section, "tau_max_nm", cls.DEFAULT_TAU_MAX)
        if tau_min > tau_max:
            raise ValueError("'run.tau_min_nm' must be less than or equal to 'run.tau_max_nm'.")
        has_custom = (tau_min, tau_max) != (cls.DEFAULT_TAU_MIN, cls.DEFAULT_TAU_MAX)
        if not enabled and has_custom:
            raise ValueError(
                "'run.tau_min_nm' and 'run.tau_max_nm' require 'run.nm_exchange_gating = true'."
            )
        return enabled, tau_min, tau_max

    @classmethod
    def settings(cls, run_section: dict[str, object]) -> NmExchangeSettings:
        """Return validated keyword arguments for ``RunConfig``.

        Args:
            run_section (dict[str, object]): Parsed ``[run]`` settings.

        Returns:
            NmExchangeSettings: Typed mapping for ``RunConfig``.
        """
        enabled, tau_min, tau_max = cls.parse(run_section)
        return {
            "nm_exchange_gating": enabled,
            "tau_min_nm": tau_min,
            "tau_max_nm": tau_max,
        }

    @staticmethod
    def _unit_fraction(run_section: dict[str, object], key: str, default: float) -> float:
        """Validate a finite numeric setting in ``[0, 1]``.

        Args:
            run_section (dict[str, object]): Parsed ``[run]`` settings.
            key (str): Setting key name.
            default (float): Value returned when the key is omitted.

        Returns:
            float: Validated finite float in ``[0, 1]``.

        Raises:
            ValueError: If the value is a boolean, non-numeric, non-finite, or outside ``[0, 1]``.
        """
        raw = run_section.get(key, default)
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise ValueError(f"'run.{key}' must be a finite number within [0, 1].")
        value = float(raw)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"'run.{key}' must be a finite number within [0, 1].")
        return value
