"""Validation of the per-method candidate intensification settings of ``[run]``.

Objective:
- Validate the three opt-in settings that choose the per-generation refinement of BRKGA, GA and
  PSO, keeping the legacy Nelder-Mead refinement when they are absent.

Technical approach:
- `brkga_intensification`, `ga_intensification` and `pso_intensification` each accept
  `nelder_mead` (legacy default) or `rvnd`; any other value is rejected with a configuration error.
- Each setting is independent of the others and of the search portfolio; the Rust engine checks
  that the matching search is present, so a single validator owns the portfolio rule.

Flow (pseudocode):
1. For each of the three keys, read the value from `[run]`, defaulting to `nelder_mead`.
2. Reject any value that is not `nelder_mead` or `rvnd`.
3. Return the validated mapping as `RunConfig` keyword arguments.

Important criteria:
- Absent keys keep the legacy behaviour exactly.
- Support is restricted to the Rust engine; that check belongs to the engine preparation.

Inputs/Outputs:
- Input: the parsed `[run]` table as a mapping.
- Output: a mapping from each intensification key to its validated policy name.
"""

from __future__ import annotations

from typing import Final


class CandidateIntensificationOptions:
    """Validate the BRKGA, GA and PSO intensification policy names.

    Responsibilities:
    - Default every method to `nelder_mead` and accept only `nelder_mead` or `rvnd`.

    Attributes:
        CHOICES (tuple[str, ...]): Accepted policy names.
        KEYS (frozenset[str]): TOML keys of the three per-method settings.
    """

    CHOICES: Final[tuple[str, ...]] = ("nelder_mead", "rvnd")
    KEYS: Final[frozenset[str]] = frozenset(
        {"brkga_intensification", "ga_intensification", "pso_intensification"}
    )

    @staticmethod
    def settings(run_section: dict[str, object]) -> dict[str, str]:
        """Return the three validated intensification policies as `RunConfig` keyword arguments.

        Args:
            run_section (dict[str, object]): Parsed `[run]` table.

        Returns:
            dict[str, str]: Mapping of each intensification key to `nelder_mead` or `rvnd`.

        Raises:
            ValueError: If a setting is present but is not `nelder_mead` or `rvnd`.
        """
        policies: dict[str, str] = {}
        for key in sorted(CandidateIntensificationOptions.KEYS):
            value = run_section.get(key, "nelder_mead")
            if not isinstance(value, str) or value not in CandidateIntensificationOptions.CHOICES:
                expected = " or ".join(
                    f"'{choice}'" for choice in CandidateIntensificationOptions.CHOICES
                )
                raise ValueError(f"'run.{key}' must be {expected}.")
            policies[key] = value
        return policies
