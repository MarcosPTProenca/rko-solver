"""Metaheuristic Enhanced Iterated Local Search (E-ILS) parameter holder.

Objective:
- Register the opt-in E-ILS as a named, validated algorithm selection whose search runs only in
  the Rust engine, and refuse any attempt to execute it in Python.

Technical approach:
- The constructor validates the offline vector `[beta_min, beta_max, nmax]` with the same domain
  as the native `values_ok` check: intensities in `[0, 1]` with `beta_min <= beta_max`, and an
  integer `nmax` of at least one.
- `solve` raises a ValueError because the level schedule and RVND run only in the native engine.
- The class is never selected by the default portfolio; it is reached only by an explicit
  `algorithms` entry on engine='rust'.

Flow (pseudocode):
1. Validate `beta_min`, `beta_max` and `nmax` in the constructor.
2. Store the offline values in the attributes read by the Rust runner, in axis order.
3. On `solve`, raise ValueError naming the supported engine.

Important criteria:
- Offline control only; no Q-learning grid is accepted.
- Unsupported execution is rejected explicitly, never silently replaced by another algorithm.
- Reference: docs/references.md, section enhanced-iterated-local-search-e-ils.

Inputs/Outputs:
- Input: solution pool, decoder, cost, solution length, and offline E-ILS scalars.
- Output: configured holder; `solve` never returns and raises ValueError.
"""

from __future__ import annotations

import math
import numpy as np
from ..components.solution_pool import ElitePool
from .base import MetaheuristicBase
from collections.abc import Callable
from typing import Any
from typing import override


class EILS(MetaheuristicBase):
    """Enhanced iterated local search selection validated for the Rust engine.

    Responsibilities:
    - Hold and validate the offline E-ILS parameters `beta_min`, `beta_max` and `nmax`.
    - Provide the attributes the Rust runner reads when it snapshots the portfolio.
    - Refuse Python execution with an explicit error.

    Attributes:
      decoder (Callable[[np.ndarray], Any]): Solution decoding function.
      cost (Callable[[Any], float]): Objective function over decoded solutions.
      tam_solution (int): Length of the random-key vector.
      beta_min (float): Intensity of the first perturbation level, in [0, 1].
      beta_max (float): Intensity of the last perturbation level, in [beta_min, 1].
      nmax (float): Consecutive non-improving iterations per level, an integer of at least one.
    """

    def __init__(
        self,
        solution_pool: ElitePool,
        decoder: Callable[[np.ndarray], Any],
        cost: Callable[[Any], float],
        tam_solution: int,
        **offline: float,
    ) -> None:
        """Validate the offline E-ILS scalars and store the algorithm inputs.

        Args:
          solution_pool (ElitePool): Shared pool for exchanging elite solutions.
          decoder (Callable[[np.ndarray], Any]): Function that converts keys into a solution.
          cost (Callable[[Any], float]): Objective function applied to a decoded solution.
          tam_solution (int): Length of the random-key vector.
          **offline (float): Keyword values `beta_min` (default 0.10), `beta_max` (default 0.40)
            and `nmax` (default 3); any other key is refused.

        Raises:
          ValueError: If an unknown key is given, an intensity is outside [0, 1], beta_min
            exceeds beta_max, or nmax is not an integer of at least one.
        """
        super().__init__(solution_pool=solution_pool, name="EILS")
        unknown = set(offline) - {"beta_min", "beta_max", "nmax"}
        if unknown:
            raise ValueError(f"EILS: unknown offline parameters {sorted(unknown)}.")
        beta_min = float(offline.get("beta_min", 0.10))
        beta_max = float(offline.get("beta_max", 0.40))
        nmax = float(offline.get("nmax", 3.0))
        unit = (0.0 <= beta_min <= 1.0) and (0.0 <= beta_max <= 1.0)
        if not unit or beta_min > beta_max:
            raise ValueError("EILS: require 0 <= beta_min <= beta_max <= 1.")
        if not math.isfinite(nmax) or nmax < 1.0 or nmax != math.floor(nmax):
            raise ValueError("EILS: nmax must be an integer of at least 1.")
        self.decoder = decoder
        self.cost = cost
        self.tam_solution = tam_solution
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.nmax = nmax

    @override
    def solve(self, limit_time: float) -> tuple[list[object], list[float], float]:
        """Refuse Python execution of E-ILS.

        Args:
          limit_time (float): Maximum wall-clock time in seconds; unused.

        Returns:
          tuple[list[object], list[float], float]: Never returned.

        Raises:
          ValueError: Always, because E-ILS runs only on engine='rust'.
        """
        raise ValueError("EILS is supported only by engine='rust'.")
