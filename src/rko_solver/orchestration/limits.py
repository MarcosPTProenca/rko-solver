"""Upper bounds on durations, evaluation counts and allocation sizes.

Objective:
- Reject settings that no machine can satisfy, or that would exhaust memory or panic a native
  engine, before any engine starts, with the same message on every engine.

Technical approach:
- Four named bounds: seconds (one year, which also keeps float seconds convertible to a
  native `Duration`), evaluations (the largest signed 64-bit integer), population-like sizes
  (one million) and population-times-dimension cells (one hundred million `float64` values,
  about 800 MB per population).
- Checks are pure functions of the supplied numbers, so offline values and every reachable
  online grid value can be validated without building an algorithm.

Flow (pseudocode):
1. `RKO.solve` validates `time_limit`, `auto_time` and `max_evaluations`.
2. The parameter validator checks each population-like value and its cells against the
   problem dimension, for offline values and for the largest value of each online axis.
3. The solver checks the shared pool the same way.

Important criteria:
- Bounds are generous: they exist to stop absurd or hostile values, not to restrict real runs.
- Boolean values are never accepted as numbers.

Inputs/Outputs:
- Input: a named number and, for allocations, the key dimension.
- Output: no return value, or a `ValueError` naming the setting and the bound.
"""

import math
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class SearchLimits:
    """Carry validated per-search evaluation, target-cost and stagnation limits.

    Responsibilities:
    - Keep stopping criteria together while they cross orchestration boundaries.
    - Reject invalid values before an algorithm starts.

    Attributes:
        max_evaluations (int | None): Maximum completed evaluations, or no cap.
        target_cost (float | None): Cost at which this search can stop successfully.
        patience (int | None): Consecutive completed evaluations without improvement.
    """

    max_evaluations: int | None = None
    target_cost: float | None = None
    patience: int | None = None

    def __post_init__(self) -> None:
        """Validate every configured stopping criterion.

        Raises:
            ValueError: If an evaluation cap, target cost or patience value is invalid.
        """
        RunLimits.evaluations(self.max_evaluations)
        RunLimits.target_cost(self.target_cost)
        RunLimits.patience(self.patience)

    def require_python_engine(self, engine: str) -> None:
        """Reject early-stop criteria for engines that do not implement them yet.

        Args:
            engine (str): Selected engine name.

        Raises:
            ValueError: If target cost or patience is configured for a non-Python engine.
        """
        if (self.target_cost is not None or self.patience is not None) and engine != "python":
            raise ValueError("'target_cost' and 'patience' currently require engine='python'.")


class RunLimits:
    """Validate durations, counts and allocation sizes against fixed upper bounds.

    Responsibilities:
    - Hold the bounds in one place shared by every engine.
    - Raise a setting-specific `ValueError` for values above them.

    Attributes:
        MAX_SECONDS (float): Largest accepted duration in seconds (one year).
        MAX_EVALUATIONS (int): Largest accepted evaluation limit.
        MAX_POPULATION (int): Largest accepted population, pool or swarm size.
        MAX_CELLS (int): Largest accepted `population * dimension` product.
    """

    MAX_SECONDS = 31_536_000.0
    MAX_EVALUATIONS = 2**63 - 1
    MAX_POPULATION = 1_000_000
    MAX_CELLS = 100_000_000
    POPULATION_KEYS = frozenset({"p", "size_pop", "p_size", "k", "m"})

    @classmethod
    def seconds(cls, name: str, value: object) -> None:
        """Require a positive, finite duration no longer than `MAX_SECONDS`.

        Args:
            name (str): Setting name used in the message.
            value (object): Candidate duration.

        Raises:
            ValueError: If the value is not a real number in `(0, MAX_SECONDS]`.
        """
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or not 0 < float(value) <= cls.MAX_SECONDS
        ):
            raise ValueError(
                f"'{name}' must be positive, finite and at most {cls.MAX_SECONDS:g} seconds."
            )

    @classmethod
    def target_cost(cls, value: object) -> None:
        """Require `None` or a finite real objective target.

        Args:
            value (object): Candidate `target_cost`, where `None` disables the criterion.

        Raises:
            ValueError: If the value is neither `None` nor a finite real number.
        """
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
        ):
            raise ValueError("'target_cost' must be a finite real number or None.")

    @classmethod
    def patience(cls, value: object) -> None:
        """Require `None` or a positive integer count of non-improving evaluations.

        Args:
            value (object): Candidate `patience`, where `None` disables the criterion.

        Raises:
            ValueError: If the value is neither `None` nor an integer of at least one.
        """
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("'patience' must be a positive integer or None.")

    @classmethod
    def evaluations(cls, value: object) -> None:
        """Require `None` or a positive integer evaluation limit within 64 bits.

        Args:
            value (object): Candidate `max_evaluations`, where `None` means no limit.

        Raises:
            ValueError: If the value is neither `None` nor an integer in
                `[1, MAX_EVALUATIONS]`.
        """
        if value is not None and (type(value) is not int or not 1 <= value <= cls.MAX_EVALUATIONS):
            raise ValueError(
                f"'max_evaluations' must be an integer from 1 to {cls.MAX_EVALUATIONS}, or None."
            )

    @classmethod
    def allocation(cls, name: str, size: float, dimension: int) -> None:
        """Bound a population-like size and the memory its key vectors need.

        Args:
            name (str): Setting name used in the message.
            size (float): Number of individuals, entries or particles.
            dimension (int): Number of random keys per individual.

        Raises:
            ValueError: If `size` exceeds `MAX_POPULATION` or `size * dimension` exceeds
                `MAX_CELLS`.
        """
        if size > cls.MAX_POPULATION:
            raise ValueError(f"'{name}' must be at most {cls.MAX_POPULATION}.")
        if size * dimension > cls.MAX_CELLS:
            raise ValueError(
                f"'{name}' times the key dimension ({dimension}) must be at most {cls.MAX_CELLS}."
            )
