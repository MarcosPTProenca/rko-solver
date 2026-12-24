"""Validation of the opt-in BRKGA adaptive population-growth policy of ``[run]``.

Objective:
- Validate `brkga_population_growth`, the policy that fills new chromosomes when adaptive BRKGA
  grows its population, and keep the legacy `random` default when the key is absent.

Technical approach:
- The value must be one of `random` or `offspring`; `offspring` requires adaptive control because
  it draws new chromosomes from the evolving population.
- The Rust engine applies the policy; cross-setting rules that need the portfolio belong to it.

Flow (pseudocode):
1. Read `run.brkga_population_growth`, defaulting to `random`.
2. Reject values outside `random` and `offspring`.
3. Reject `offspring` when the control mode is not adaptive.
4. Return the validated policy name.

Important criteria:
- An absent key keeps the legacy `random` policy exactly.

Inputs/Outputs:
- Input: the parsed `[run]` table and the validated control mode.
- Output: the validated policy name as a string.
"""

from __future__ import annotations

from typing import Final


class BrkgaGrowthOptions:
    """Validate the BRKGA population-growth policy setting.

    Responsibilities:
    - Default the policy to the legacy `random` fill and reject unknown or unsupported values.

    Attributes:
        KEY (str): TOML key naming the growth policy.
        CHOICES (tuple[str, ...]): Accepted policy names.
    """

    KEY: Final[str] = "brkga_population_growth"
    CHOICES: Final[tuple[str, ...]] = ("random", "offspring")

    @staticmethod
    def policy(run_section: dict[str, object], control: int) -> str:
        """Return the validated growth policy, `random` when the key is absent.

        Args:
            run_section (dict[str, object]): Parsed `[run]` table.
            control (int): Validated control mode, 0 offline or 1 adaptive.

        Returns:
            str: Validated growth policy, `random` or `offspring`.

        Raises:
            ValueError: If the value is not a known policy, or `offspring` is requested without
                adaptive control.
        """
        value = run_section.get(BrkgaGrowthOptions.KEY, "random")
        if not isinstance(value, str) or value not in BrkgaGrowthOptions.CHOICES:
            quoted = [f"'{item}'" for item in BrkgaGrowthOptions.CHOICES]
            expected = ", ".join(quoted[:-1]) + f" or {quoted[-1]}"
            raise ValueError(f"'run.{BrkgaGrowthOptions.KEY}' must be {expected}.")
        if value == "offspring" and control != 1:
            raise ValueError(
                "'run.brkga_population_growth = \"offspring\"' requires adaptive control."
            )
        return value
