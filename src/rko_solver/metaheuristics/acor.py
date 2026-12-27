"""Metaheuristic Continuous Ant Colony Optimization (ACOR) parameter holder.

Objective:
- Register the opt-in ACOR algorithm as a named, validated selection whose search runs only in
  the Rust engine, and refuse any attempt to execute it in Python.

Technical approach:
- Hold and validate the four ACOR parameters `k` (archive size, integer >= 2), `m` (ants per
  generation, integer >= 1), `q` (rank-weight decay, positive float) and `xi` (dispersion
  multiplier, positive float) in both offline (`control=0`) and Q-learning (`control=1`) modes
  through `ParameterValidator.check`.
- `solve` raises a ValueError because archive sampling, RVND and Q-learning run only in Rust.
- The class is opt-in only and is never selected by any default portfolio.

Flow (pseudocode):
1. Reject unknown keyword settings and store `(k, m, q, xi, control, parameters)`.
2. Run `ParameterValidator.check(self, "ACOR")` to validate offline values and online states.
3. On `solve`, raise ValueError naming `engine='rust'`.

Important criteria:
- Both offline and adaptive Q-learning modes are supported on `engine='rust'`.
- Unsupported execution is rejected explicitly, never silently replaced by another algorithm.
- Reference: docs/references.md, section continuous-ant-colony-optimization-acor.

Inputs/Outputs:
- Input: solution pool, decoder, cost, solution length, and ACOR offline/online settings.
- Output: configured holder; `solve` never returns and raises ValueError.
"""

from __future__ import annotations

from ..components.solution_pool import ElitePool
from ..components.validation import ParameterValidator
from .base import MetaheuristicBase
from collections.abc import Callable
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

if TYPE_CHECKING:
    import numpy as np
    from .base import LocalSearchOperator

_ALLOWED_SETTINGS = frozenset(
    {"k", "m", "q", "xi", "control", "parameters", "local_search_operator", "name"}
)
_DEFAULT_GRID: list[list[float]] = [
    [50.0, 75.0],
    [2.0, 3.0],
    [0.01, 0.1, 0.3],
    [0.80, 0.85],
]


class ACOR(MetaheuristicBase):
    """Continuous Ant Colony Optimization over random keys, executed only by the Rust engine.

    Responsibilities:
    - Hold and validate the ACOR archive size, ant count, rank-weight decay and dispersion scale.
    - Expose the validated attributes read by the Rust runner when snapshotting a portfolio.
    - Refuse Python-side execution with an explicit error.

    Attributes:
      decoder (Callable[[np.ndarray], Any]): Solution decoding function.
      cost (Callable[[Any], float]): Objective function over decoded solutions.
      tam_solution (int): Length of the random-key vector.
      k (int): Solution archive size, at least two.
      m (int): Number of ants constructed per generation, at least one.
      q (float): Positive Gaussian rank-weight decay parameter.
      xi (float): Positive coordinate dispersion multiplier.
      control (int): 0 = offline; 1 = online Q-Learning.
      parameters (list[list[float]]): Discrete Q-Learning grid ``[[k], [m], [q], [xi]]``.
    """

    def __init__(
        self,
        solution_pool: ElitePool,
        decoder: Callable[[np.ndarray], Any],
        cost: Callable[[Any], float],
        tam_solution: int,
        **settings: object,
    ) -> None:
        """Initialise the ACOR parameter carrier and validate its settings.

        Args:
          solution_pool (ElitePool): Shared pool; unused by this carrier.
          decoder (Callable[[np.ndarray], Any]): Function converting keys into a solution.
          cost (Callable[[Any], float]): Objective applied to a decoded solution.
          tam_solution (int): Length of the random-key vector.
          **settings (object): Keyword settings among `k` (archive size, >= 2, default 50),
            `m` (ants per generation, >= 1, default 2), `q` (positive decay, default 0.01),
            `xi` (positive dispersion scale, default 0.85), `control` (0 offline, 1 Q-Learning),
            `parameters` (grid ``[[k], [m], [q], [xi]]``), `local_search_operator` and `name`.

        Raises:
          ValueError: If a setting name is unknown, a parameter is out of domain, or an online
            state is invalid.
        """
        extra = set(settings) - _ALLOWED_SETTINGS
        if extra:
            raise ValueError(f"ACOR: unknown settings {sorted(extra)}.")
        self.tam_solution = tam_solution
        self.decoder = decoder
        self.cost = cost
        self.k = settings.get("k", 50)
        self.m = settings.get("m", 2)
        self.q = settings.get("q", 0.01)
        self.xi = settings.get("xi", 0.85)
        self.control = settings.get("control", 0)
        raw_grid = settings.get("parameters")
        self.parameters: list[list[float]] = (
            [list(axis) for axis in _DEFAULT_GRID]
            if raw_grid is None
            else cast(list[list[float]], raw_grid)
        )
        operator = cast("LocalSearchOperator | None", settings.get("local_search_operator"))
        super().__init__(
            solution_pool=solution_pool,
            name=str(settings.get("name", "ACOR")),
            local_search_operator=operator,
        )
        self._state_filter = ParameterValidator.check(self, "ACOR")

    @override
    def solve(self, limit_time: float) -> tuple[list[object], list[float], float]:
        """Refuse Python-side execution of ACOR.

        Args:
          limit_time (float): Search duration, unused because no Python search runs.

        Returns:
          tuple[list[object], list[float], float]: Never returned.

        Raises:
          ValueError: Always; ACOR runs only in the Rust engine.
        """
        raise ValueError(
            f"ACOR (k={self.k}, m={self.m}, q={self.q}, xi={self.xi}) "
            "is supported only by engine='rust'."
        )
