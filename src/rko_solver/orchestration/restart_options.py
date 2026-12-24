"""Validation of the opt-in restart-cycle fraction of ``[run]``.

Objective:
- Validate `restart_fraction`, the share of the time limit given to each restart cycle, and keep
  the legacy single cycle (`1.0`) when the key is absent.

Technical approach:
- The value must be a real number in `(0, 1]`, and `ceil(1 / fraction)` cycles must not exceed
  the 1000-cycle bound that the Rust engine also enforces.
- Support is restricted to the Rust engine and the cross-setting rules (Q-table export and pool
  credit with several cycles) belong to the engine validation, so one validator owns each rule.

Flow (pseudocode):
1. Read `run.restart_fraction`, defaulting to `1.0`.
2. Reject non-numeric, non-finite, out-of-range or too-fine values.
3. Return the fraction as a float.

Important criteria:
- An absent key keeps the legacy single cycle exactly.

Inputs/Outputs:
- Input: the parsed `[run]` table as a mapping.
- Output: the validated fraction as a float.
"""

from __future__ import annotations

import math
from typing import Final


class RestartOptions:
    """Validate the restart-cycle fraction setting.

    Responsibilities:
    - Default the fraction to the legacy single cycle and reject out-of-domain values.

    Attributes:
        KEY (str): TOML key naming the restart fraction.
        KEYS (frozenset[str]): The single TOML key of this option.
        MAX_CYCLES (int): Largest number of restart cycles a fraction may produce.
    """

    KEY: Final[str] = "restart_fraction"
    KEYS: Final[frozenset[str]] = frozenset({KEY})
    MAX_CYCLES: Final[int] = 1000

    @staticmethod
    def fraction(run_section: dict[str, object]) -> float:
        """Return the validated restart fraction, `1.0` when the key is absent.

        Args:
            run_section (dict[str, object]): Parsed `[run]` table.

        Returns:
            float: Restart fraction within `(0, 1]` producing at most `MAX_CYCLES` cycles.

        Raises:
            ValueError: If the value is not a finite real number within `(0, 1]` or yields more
                than `MAX_CYCLES` restart cycles.
        """
        value = run_section.get(RestartOptions.KEY, 1.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("'run.restart_fraction' must be a number within (0, 1].")
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError("'run.restart_fraction' must be a number within (0, 1].")
        if math.ceil(1.0 / value - 1e-9) > RestartOptions.MAX_CYCLES:
            raise ValueError("'run.restart_fraction' must yield at most 1000 restart cycles.")
        return float(value)
