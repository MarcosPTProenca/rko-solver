"""Differential Evolution (DE) parameter carrier for the Rust search engine.

Objective:
- Give the registry a validated `DE` kernel whose `(p, cr, f)` parameters the Rust
  engine reads when the opt-in `DE` algorithm is selected.

Technical approach:
- Store the offline values and the Q-learning grid `[p, cr, f]` in the shared kernel
  base, and validate them through `ParameterValidator` with the DE population floor.
- The search itself runs only in the Rust engine (`engine='rust'`); this class has no
  Python search loop, so `solve` refuses to run.
- Reference: docs/references.md, section differential-evolution-de

Flow (pseudocode):
1. Store the offline `p`, `cr`, `f` values and the online grid.
2. Validate the offline values and every reachable online state (`p >= 4`).
3. When the registry asks for a run, raise a ValueError naming the Rust-only engine.

Important criteria:
- Population size must be an integer of at least four so that DE/rand/1 and
  DE/current-to-best/1 have a target and three distinct donors.
- Selecting DE with any engine other than `rust` is rejected explicitly.

Inputs/Outputs:
- Input: solution pool, decoder, cost, solution size and DE parameters.
- Output: a validated kernel object; `solve` raises ValueError.
"""

from __future__ import annotations

import numpy as np
from ..components.solution_pool import ElitePool
from ..components.validation import ParameterValidator
from .base import LocalSearchOperator
from .base import MetaheuristicBase
from collections.abc import Callable
from typing import Any
from typing import cast
from typing import override

DESetting = int | float | str | list[list[float]] | LocalSearchOperator | None

_SETTING_KEYS = frozenset(
    {"p", "cr", "f", "control", "parameters", "local_search_operator", "name"}
)


class DE(MetaheuristicBase):
    """Differential Evolution over random keys, executed only by the Rust engine.

    Responsibilities:
    - Hold and validate the DE population size, crossover rate and differential weight.
    - Refuse Python-side execution so that DE is never run by a non-Rust engine.

    Attributes:
      decoder (Callable[[np.ndarray], Any]): Solution decoding function.
      cost (Callable[[Any], float]): Objective function over decoded solutions.
      tam_solution (int): Length of the random-key vector.
      p (int): Population size, at least four.
      cr (float): Binomial crossover probability in [0, 1].
      f (float): Positive differential weight.
      control (int): 0 = offline; 1 = online Q-Learning.
      parameters (list[list[float]]): Discrete Q-Learning grid ``[[p], [cr], [f]]``.
    """

    def __init__(
        self,
        solution_pool: ElitePool,
        decoder: Callable[[np.ndarray], Any],
        cost: Callable[[Any], float],
        tam_solution: int,
        **settings: DESetting,
    ) -> None:
        """Initialise the DE parameter carrier and validate its settings.

        Args:
          solution_pool (ElitePool): Shared pool; unused by this carrier.
          decoder (Callable[[np.ndarray], Any]): Function converting keys into a solution.
          cost (Callable[[Any], float]): Objective applied to a decoded solution.
          tam_solution (int): Length of the random-key vector.
          **settings (Any): Keyword settings among `p` (population size, at least four,
            default 20), `cr` (crossover probability, default 0.5), `f` (positive differential
            weight, default 0.6), `control` (0 offline, 1 Q-Learning), `parameters` (grid
            ``[[p values], [cr], [f]]``), `local_search_operator` (unused hook) and `name`.

        Raises:
          ValueError: If a setting name is unknown, a parameter, the population floor or an
            online state is invalid.
        """
        unknown = settings.keys() - _SETTING_KEYS
        if unknown:
            raise ValueError(f"DE: unknown settings {sorted(unknown)}.")
        super().__init__(
            solution_pool,
            str(settings.get("name", "DE")),
            local_search_operator=cast(
                LocalSearchOperator | None, settings.get("local_search_operator")
            ),
        )
        self.decoder = decoder
        self.cost = cost
        self.tam_solution = tam_solution
        self.p = settings.get("p", 20)
        self.cr = settings.get("cr", 0.5)
        self.f = settings.get("f", 0.6)
        self.control = settings.get("control", 0)
        parameters = cast(list[list[float]] | None, settings.get("parameters"))
        self.parameters: list[list[float]] = (
            parameters
            if parameters is not None
            else [
                [10.0, 20.0, 40.0],
                [0.3, 0.5, 0.7],
                [0.4, 0.6, 0.8],
            ]
        )
        self._state_filter = ParameterValidator.check(self, "DE")

    @override
    def solve(self, limit_time: float) -> tuple[list[object], list[float], float]:
        """Refuse Python-side execution of DE.

        Args:
          limit_time (float): Search duration, unused because no Python search runs.

        Returns:
          tuple[list[object], list[float], float]: Never returned.

        Raises:
          ValueError: Always; DE runs only in the Rust engine.
        """
        raise ValueError(
            f"DE (p={self.p}, cr={self.cr}, f={self.f}) is supported only by engine='rust'."
        )
