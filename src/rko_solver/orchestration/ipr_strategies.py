"""Vocabulary of the experimental IPR path-relinking strategies.

Objective:
- Name every value accepted by `[run] ipr_strategy` so the configuration parser and its tests share
  one definition that matches the Rust `IprStrategy` parser.

Technical approach:
- A single ordered tuple; the first entry is the legacy default, which keeps the original search.
- Non-legacy entries select RKO 3.0 path shapes or the online choice and are validated by the Rust
  engine against an `IPR` search.

Flow (pseudocode):
1. Declare the accepted names in documentation order.
2. Consumers validate a configured value against the tuple before building the native flags.

Important criteria:
- The tuple order is fixed; `legacy` must stay first.

Inputs/Outputs:
- Input: none.
- Output: `IPR_STRATEGIES`, a tuple of strategy names.
"""

from typing import Final

IPR_STRATEGIES: tuple[str, ...] = (
    "legacy",
    "one_way",
    "back_and_forth",
    "mixed",
    "grapr",
    "truncated",
    "external",
    "online",
)


class IprStrategyOptions:
    """Validate the IPR path-relinking strategy setting.

    Responsibilities:
    - Default the strategy to the legacy path and reject names outside the documented vocabulary.

    Attributes:
        KEY (str): TOML key naming the strategy.
        KEYS (frozenset[str]): The single TOML key of this option.
    """

    KEY: Final[str] = "ipr_strategy"
    KEYS: Final[frozenset[str]] = frozenset({KEY})

    @staticmethod
    def strategy(run_section: dict[str, object]) -> str:
        """Return the validated IPR strategy, `legacy` when the key is absent.

        Args:
            run_section (dict[str, object]): Parsed `[run]` table.

        Returns:
            str: One of the names in `IPR_STRATEGIES`.

        Raises:
            ValueError: If the value is not a name in `IPR_STRATEGIES`.
        """
        value = run_section.get(IprStrategyOptions.KEY, "legacy")
        if isinstance(value, str) and value in IPR_STRATEGIES:
            return value
        quoted = [f"'{item}'" for item in IPR_STRATEGIES]
        expected = ", ".join(quoted[:-1]) + f" or {quoted[-1]}"
        raise ValueError(f"'run.{IprStrategyOptions.KEY}' must be {expected}.")
