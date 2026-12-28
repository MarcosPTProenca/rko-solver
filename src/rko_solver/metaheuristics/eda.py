"""Sparse Edge-Histogram Estimation of Distribution Algorithm (EDA) parameter carrier.

Objective:
- Give the registry a validated `EDA` kernel whose `(p, cut, alpha, epsilon, pool_injection)`
  parameters and optional Q-learning grid the Rust engine reads when opt-in `EDA` is selected.

Technical approach:
- Store the offline values, explicit pool-injection elite count and Q-learning grid
  `[p, cut, alpha, epsilon]` in the shared kernel base, and validate them through
  `ParameterValidator` with the EDA population floor (`p >= 6`).
- The search itself runs only in the Rust engine (`engine='rust'`); this class has no
  Python search loop, so `solve` refuses to run explicitly.
- Reference: docs/references.md, section estimation-of-distribution-algorithm-eda

Flow (pseudocode):
1. Check for unknown setting names and bind scalar defaults and the online grid.
2. Validate the offline values, `pool_injection` and every reachable online state.
3. On `solve`, raise a ValueError naming the supported engine.

Important criteria:
- Population size must be an integer of at least six so the 40% elite set leaves offspring room.
- `pool_injection` defaults to `0` (disabled) so shared-pool reads are always explicit.
- Selecting EDA with any engine other than `rust` is rejected explicitly.

Inputs/Outputs:
- Input: solution pool, decoder, cost, solution size and EDA parameters.
- Output: a validated kernel object; `solve` raises ValueError.
"""

from __future__ import annotations

import numpy as np
from ..components.solution_pool import ElitePool
from ..components.validation import ParameterValidator
from .base import MetaheuristicBase
from collections.abc import Callable
from typing import Any
from typing import override

_SCALAR_DEFAULTS: dict[str, int | float] = {
    "p": 40,
    "cut": 0.35,
    "alpha": 0.20,
    "epsilon": 0.10,
    "pool_injection": 0.0,
    "control": 0,
}
_DEFAULT_GRID: list[list[float]] = [
    [30.0, 50.0],
    [0.20, 0.35, 0.50],
    [0.15, 0.30],
    [0.05, 0.20],
]
_ALLOWED_KEYS = frozenset(_SCALAR_DEFAULTS) | frozenset({"parameters", "name"})


class EDA(MetaheuristicBase):
    """Sparse edge-histogram EDA over random keys, executed only by the Rust engine.

    Responsibilities:
    - Hold and validate the EDA population size, cut ratio, learning rate, exploration weight,
      explicit pool-injection count and Q-learning grid.
    - Refuse Python-side execution so that EDA is never run by a non-Rust engine.

    Attributes:
        decoder (Callable[[np.ndarray], Any]): Solution decoding function.
        cost (Callable[[Any], float]): Objective function over decoded solutions.
        tam_solution (int): Length of the random-key vector.
        p (int): Population size, at least six.
        cut (float): Template cut ratio in (0, 1].
        alpha (float): Edge-histogram EMA learning rate in (0, 1).
        epsilon (float): Uniform exploration smoothing weight, nonnegative.
        pool_injection (float): Number of pool elites injected every third generation (0 = off).
        control (int): 0 = offline; 1 = online Q-Learning.
        parameters (list[list[float]]): Discrete Q-Learning grid
            ``[[p], [cut], [alpha], [epsilon]]``.
    """

    def __init__(
        self,
        solution_pool: ElitePool,
        decoder: Callable[[np.ndarray], Any],
        cost: Callable[[Any], float],
        tam_solution: int,
        **settings: int | float | str | list[list[float]] | None,
    ) -> None:
        """Initialise the EDA parameter carrier and validate its settings.

        Args:
            solution_pool (ElitePool): Shared pool; unused by this carrier.
            decoder (Callable[[np.ndarray], Any]): Function converting keys into a solution.
            cost (Callable[[Any], float]): Objective applied to a decoded solution.
            tam_solution (int): Length of the random-key vector.
            **settings (int | float | str | list[list[float]] | None):
                Keyword settings among `p` (default 40), `cut` (default 0.35),
                `alpha` (default 0.20), `epsilon` (default 0.10), `pool_injection` (default 0.0),
                `control` (0 offline, 1 Q-Learning), `parameters` (grid
                ``[[p], [cut], [alpha], [epsilon]]``) and `name`.

        Raises:
            ValueError: If a setting name is unknown, a scalar is out of domain, or an online
                state is invalid.
        """
        unknown = settings.keys() - _ALLOWED_KEYS
        if unknown:
            raise ValueError(f"EDA: unknown settings {sorted(unknown)}.")
        super().__init__(solution_pool=solution_pool, name=str(settings.get("name", "EDA")))
        self.decoder = decoder
        self.cost = cost
        self.tam_solution = tam_solution
        for key, default in _SCALAR_DEFAULTS.items():
            setattr(self, key, settings.get(key, default))
        grid = settings.get("parameters")
        self.parameters: list[list[float]] = (
            [list(axis) for axis in _DEFAULT_GRID]
            if grid is None
            else (grid if isinstance(grid, list) else [])
        )
        self._state_filter = ParameterValidator.check(self, "EDA")

    @override
    def solve(self, limit_time: float) -> tuple[list[object], list[float], float]:
        """Refuse Python execution of EDA.

        Args:
            limit_time (float): Maximum wall-clock time in seconds; unused.

        Returns:
            tuple[list[object], list[float], float]: Never returned.

        Raises:
            ValueError: Always, because EDA runs only on engine='rust'.
        """
        del limit_time
        raise ValueError("EDA is supported only by engine='rust'.")
