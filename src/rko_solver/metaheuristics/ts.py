"""Adaptive Tabu Search (TS) parameter carrier for the Rust search engine.

Objective:
- Give the registry a validated `TS` kernel whose `(max_no_improvement, tabu_tenure,
  neighborhood_size, beta_min, beta_max)` parameters the Rust engine reads when the opt-in
  `TS` algorithm is selected.

Technical approach:
- Store the offline scalars and the Q-learning grid `[max_no_improvement, tabu_tenure,
  neighborhood_size, beta_min, beta_max]` in the shared kernel base, and validate them through
  `ParameterValidator`.
- The search itself runs only in the Rust engine (`engine='rust'`); this class has no Python
  search loop, so `solve` refuses to run.
- Reference: docs/references.md, section adaptive-tabu-search-ts.

Flow (pseudocode):
1. Reject unknown keyword settings and apply TS defaults.
2. Validate the offline values and every reachable online state via `ParameterValidator`.
3. When `solve` is called in Python, raise a ValueError naming `engine='rust'`.

Important criteria:
- `max_no_improvement >= 1` integer, `tabu_tenure >= 0` integer, `neighborhood_size > 0`, and
  `0 <= beta_min <= beta_max <= 1`.
- Selecting TS with any engine other than `rust` is rejected explicitly.

Inputs/Outputs:
- Input: solution pool, decoder, cost, solution size and TS parameters.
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

_DEFAULTS: dict[str, Any] = {
    "max_no_improvement": 1000,
    "tabu_tenure": 20,
    "neighborhood_size": 0.50,
    "beta_min": 0.05,
    "beta_max": 0.25,
    "control": 0,
    "parameters": None,
    "local_search_operator": None,
    "name": "TS",
}

_DEFAULT_GRID: tuple[tuple[float, ...], ...] = (
    (500.0, 1000.0),
    (10.0, 20.0),
    (0.70, 0.80, 0.90),
    (0.05,),
    (0.25,),
)


class TS(MetaheuristicBase):
    """Adaptive Tabu Search over random keys, executed only by the Rust engine.

    Responsibilities:
    - Hold and validate the offline TS scalars and online Q-learning grid.
    - Refuse Python-side execution so that TS is never run by a non-Rust engine.

    Attributes:
      decoder (Callable[[np.ndarray], Any]): Solution decoding function.
      cost (Callable[[Any], float]): Objective function over decoded solutions.
      tam_solution (int): Length of the random-key vector.
      max_no_improvement (int): Stagnant iterations before shaking and tabu reset, >= 1.
      tabu_tenure (int): Iterations a changed key stays tabu before the `0.25 * n` cap, >= 0.
      neighborhood_size (float): Positive multiplier `nu` for `ceil(nu * n)` sampled neighbors.
      beta_min (float): Minimum shaking intensity in `[0, 1]`.
      beta_max (float): Maximum shaking intensity in `[beta_min, 1]`.
      control (int): 0 = offline; 1 = online Q-Learning.
      parameters (list[list[float]]): Discrete Q-Learning grid for the five TS axes.
    """

    def __init__(
        self,
        solution_pool: ElitePool,
        decoder: Callable[[np.ndarray], Any],
        cost: Callable[[Any], float],
        tam_solution: int,
        **settings: object,
    ) -> None:
        """Initialise the TS parameter carrier and validate its settings.

        Args:
          solution_pool (ElitePool): Shared pool; unused by this carrier.
          decoder (Callable[[np.ndarray], Any]): Function converting keys into a solution.
          cost (Callable[[Any], float]): Objective applied to a decoded solution.
          tam_solution (int): Length of the random-key vector.
          **settings (object): Keyword settings among `max_no_improvement` (default 1000),
            `tabu_tenure` (default 20), `neighborhood_size` (default 0.50), `beta_min`
            (default 0.05), `beta_max` (default 0.25), `control` (0 offline, 1 Q-Learning),
            `parameters` (5-axis grid), `local_search_operator` (unused hook) and `name`.

        Raises:
          ValueError: If a setting name is unknown, a scalar violates its domain, or an online
            state is invalid.
        """
        extra = set(settings) - set(_DEFAULTS)
        if extra:
            raise ValueError(f"TS: unknown settings {sorted(extra)}.")
        cfg = _DEFAULTS | settings
        super().__init__(
            solution_pool=solution_pool,
            name=str(cfg["name"]),
            local_search_operator=cfg["local_search_operator"],
        )
        self.tam_solution = tam_solution
        self.decoder = decoder
        self.cost = cost
        self.max_no_improvement = cfg["max_no_improvement"]
        self.tabu_tenure = cfg["tabu_tenure"]
        self.neighborhood_size = cfg["neighborhood_size"]
        self.beta_min = cfg["beta_min"]
        self.beta_max = cfg["beta_max"]
        self.control = cfg["control"]
        grid = cfg["parameters"]
        self.parameters: list[list[float]] = (
            [list(axis) for axis in _DEFAULT_GRID] if grid is None else grid
        )
        self._state_filter = ParameterValidator.check(self, "TS")

    @override
    def solve(self, limit_time: float) -> tuple[list[object], list[float], float]:
        """Refuse Python-side execution of TS.

        Args:
          limit_time (float): Search duration, unused because no Python search runs.

        Returns:
          tuple[list[object], list[float], float]: Never returned.

        Raises:
          ValueError: Always; TS runs only in the Rust engine.
        """
        raise ValueError(
            f"TS (max_no_improvement={self.max_no_improvement}, tabu_tenure={self.tabu_tenure}, "
            f"neighborhood_size={self.neighborhood_size}, beta_min={self.beta_min}, "
            f"beta_max={self.beta_max}) is supported only by engine='rust'."
        )
