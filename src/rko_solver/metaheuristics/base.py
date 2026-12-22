"""Shared contracts and runtime support for RKO metaheuristics.

Objective:
- Define the base lifecycle and composable operator interfaces.

Technical approach:
- Use structural protocols for local-search and shaking callables.
- Store optional operator overrides while preserving algorithm defaults.
- Track elapsed time and cooperative cancellation through one shared base.

Flow (pseudocode):
1. Retain the shared pool and any supplied operator overrides.
2. Let each algorithm run its solve loop using the inherited timer helpers.
3. Return algorithm-specific results through the abstract solve contract.

Important criteria:
- Existing callers may omit optional operators and retain package defaults.
- Time limits are cooperative and checked by concrete algorithm loops.

Inputs/Outputs:
- Input: a pool writer, optional name, and optional operator callables.
- Output: an abstract algorithm base with timing and operator state.
"""

from __future__ import annotations

import numpy as np
import sys
import threading
import time
from ..components.solution_pool import ElitePool
from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import Protocol

if TYPE_CHECKING:
    from ..components.adaptive_control.q_learning import QLearningController
    from ..orchestration.types import SearchMetadata


class LocalSearchOperator(Protocol):
    """Describe a replaceable local-search strategy.

    Responsibilities:
    - Refine a random-key vector using the supplied problem callbacks.
    - Optionally use the shared elite pool as search context.
    """

    def __call__(
        self,
        keys: np.ndarray,
        decoder: Callable[[np.ndarray], Any],
        cost: Callable[[Any], float],
        *,
        pool: ElitePool | None,
    ) -> tuple[np.ndarray, float]:
        """Apply local search to a random-key vector.

        Args:
            keys (np.ndarray): Initial random-key vector.
            decoder (Callable[[np.ndarray], Any]): Problem decoder.
            cost (Callable[[Any], float]): Objective function.
            pool (ElitePool | None): Optional elite solutions.

        Returns:
            tuple[np.ndarray, float]: Refined keys and their objective value.
        """
        ...


class ShakingOperator(Protocol):
    """Describe a replaceable perturbation strategy.

    Responsibilities:
    - Perturb a random-key vector within an intensity interval.
    """

    def __call__(
        self,
        keys: np.ndarray,
        beta_min: float,
        beta_max: float,
    ) -> np.ndarray:
        """Perturb a random-key vector.

        Args:
            keys (np.ndarray): Input random-key vector.
            beta_min (float): Minimum perturbation intensity.
            beta_max (float): Maximum perturbation intensity.

        Returns:
            np.ndarray: Perturbed random-key vector.
        """
        ...


class MetaheuristicBase(ABC):
    """Provide shared lifecycle state and operator contracts for metaheuristics.

    Responsibilities:
    - Retain the shared elite pool, callbacks and optional operators.
    - Track timing, adaptive-control state and cooperative cancellation.
    - Define the abstract solve contract for concrete search algorithms.

    Attributes:
        solution_pool (ElitePool): Pool used by searches and local operators.
        decoder (Callable[[np.ndarray], Any]): Converts keys into a problem solution.
        cost (Callable[[Any], float]): Evaluates a decoded solution.
        tam_solution (int): Number of random keys in each candidate.
        parameters (list[list[float]]): Adaptive-control parameter grid.
        sigma (float): BRKGA path-relinking parameter when required.
        _state_filter (Callable[[list[float]], bool] | None): Adaptive-state feasibility rule.
    """

    decoder: Callable[[np.ndarray], Any]
    cost: Callable[[Any], float]
    tam_solution: int
    parameters: list[list[float]]
    sigma: float
    _state_filter: Callable[[list[float]], bool] | None

    def __init__(
        self,
        solution_pool: ElitePool,
        name: str = "",
        local_search_operator: LocalSearchOperator | None = None,
        shaking_operator: ShakingOperator | None = None,
    ) -> None:
        """Initialise the metaheuristic.

        Args:
          solution_pool (ElitePool): Pool used to exchange and inspect solutions.
          name (str): Log label; defaults to the class name.
          local_search_operator (LocalSearchOperator | None): Optional local-search implementation.
          shaking_operator (ShakingOperator | None): Optional perturbation implementation.

        Returns:
          None: Initializes shared pool, operator, and lifecycle state.
        """
        self.solution_pool = solution_pool
        self.name = name or self.__class__.__name__
        self.local_search_operator = local_search_operator
        self.shaking_operator = shaking_operator
        self._start_time: float | None = None
        self._cancelled: threading.Event | None = None
        self._search_metadata: SearchMetadata | None = None
        self._evaluation_share: Callable[[], float] | None = None
        self.schedule_config: Any = SimpleNamespace(
            progress_schedule=False, binary_epoch_reward=False
        )

    @abstractmethod
    def solve(self, limit_time: float) -> tuple[list[object], list[float], float]:
        """Run the metaheuristic for at most *limit_time* seconds.

        Subclasses must override this method with their search logic.
        Call :meth:`_start_timer` at the beginning and use
        :meth:`time_limit_reached` to check the stopping criterion inside
        the main loop. Whenever a new best solution is found, insert it into
        the shared pool via ``self.solution_pool.insert((cost, keys), self.name)``.

        Args:
          limit_time: Maximum wall-clock time (seconds) allowed for this run.

        Returns:
          A three-element tuple ``(extra, best_keys, best_cost)`` where:

          - ``extra``   – list of supplementary data produced during the run
                   (use an empty list when not needed),
          - ``best_keys`` – random-key vector (``list[float]``) of the best
                   solution found,
          - ``best_cost`` – objective value (``float``) of that solution.
        """

    def elapsed(self) -> float:
        """Return the number of seconds since :meth:`_start_timer` was called.

        Returns 0.0 if the timer has not been started yet.
        """
        if self._start_time is None:
            return 0.0
        return time.perf_counter() - self._start_time

    def progress(self, limit_time: float) -> float:
        """Return search progress as the larger of the time share and the evaluation share.

        Args:
            limit_time (float): Time horizon of this run in seconds.

        Returns:
            float: ``max(elapsed / limit_time, evaluations / max_evaluations)`` in [0, 1]; the
                evaluation share is 0 when no evaluation limit applies.
        """
        timed = self.elapsed() / limit_time if limit_time > 0 else 1.0
        counted = self._evaluation_share() if self._evaluation_share is not None else 0.0
        return min(max(timed, counted), 1.0)

    def schedule_parameters(
        self, ql: QLearningController, limit_time: float
    ) -> tuple[float, float, float, int, float, int]:
        """Advance the controller schedule from elapsed time and search progress.

        Args:
            ql (QLearningController): Active adaptive controller.
            limit_time (float): Time horizon of this run in seconds.

        Returns:
            tuple[float, float, float, int, float, int]: Epsilon, learning factor,
                discount factor, restart counter, epsilon ceiling and legacy window.
        """
        return ql.set_parameters(self.elapsed(), self.progress(limit_time))

    def _build_controller(
        self,
        parameters: list[list[float]],
        max_time: float,
        state_filter: Callable[[list[float]], bool] | None,
    ) -> QLearningController:
        """Create the adaptive controller and apply the run's schedule mode.

        Args:
            parameters (list[list[float]]): Discrete parameter grid for the states.
            max_time (float): Time horizon of this run in seconds.
            state_filter (Callable[[list[float]], bool] | None): Feasibility predicate.

        Returns:
            QLearningController: Controller carrying this run's ``progress_schedule``.
        """
        controller_type = sys.modules[type(self).__module__].QLearningController
        ql = controller_type(
            parameters,
            epsilon_max=1.0,
            epsilon_min=0.1,
            restart_epsilon=1,
            max_time=max_time,
            state_filter=state_filter,
        )
        ql.progress_schedule = self.schedule_config.progress_schedule
        ql.binary_epoch_reward = self.schedule_config.binary_epoch_reward
        return ql

    def time_limit_reached(self, limit_time: float) -> bool:
        """Return ``True`` when :meth:`elapsed` exceeds *limit_time*."""
        return (
            self._cancelled is not None and self._cancelled.is_set()
        ) or self.elapsed() >= limit_time

    def _start_timer(self) -> None:
        """Record the wall-clock start time.

        Call this once at the very beginning of :meth:`solve` so that
        :meth:`elapsed` and :meth:`time_limit_reached` work correctly.
        """
        self._start_time = time.perf_counter()

    def __repr__(self) -> str:
        """Return a concise debug representation for the metaheuristic."""
        return f"{self.__class__.__name__}(name={self.name!r})"
