"""Semantic validation for all registered metaheuristic configurations.

Objective:
- Reject invalid scalar settings and every invalid online parameter combination.

Technical approach:
- Validate constructor attributes using named algorithm axes and numeric domains.
- Check joint population, cooling and interval constraints before execution.
- Require at least one BRKGA mutant per generation so fresh uniform keys keep exploring.

Flow (pseudocode):
1. Validate common problem and control settings.
2. Validate offline parameter values and coupled constraints.
3. Validate every reachable Cartesian online state when adaptation is enabled.

Important criteria:
- Integral-valued floats are accepted for discrete online grids; fractions are not.
- Booleans and nonfinite values are not numeric hyperparameters.

Inputs/Outputs:
- Input: fully initialized algorithm object and canonical algorithm name.
- Output: no mutation, or a parameter-specific ValueError.
"""

from __future__ import annotations

import math
from ..orchestration.limits import RunLimits
from ..parameters.loader import _NAME_TO_FILE
from ..parameters.loader import _ONLINE_AXES
from collections.abc import Callable
from itertools import product
from numbers import Real
from typing import TYPE_CHECKING
from typing import cast

if TYPE_CHECKING:
    from ..metaheuristics.base import MetaheuristicBase


class ParameterValidator:
    """Validate algorithm domains independently of engines and execution modes.

    Responsibilities:
    - Apply the same checks to direct constructors and configured portfolios.
    - Reject online states before stochastic selection can activate them.

    Attributes:
        INTEGER_MINIMUMS (dict[str, int]): Lower bounds for discrete parameters.
        ALGORITHM_MINIMUMS (dict[str, dict[str, int]]): Stricter bounds of single algorithms.
        PROBABILITIES (set[str]): Inclusive unit-interval parameters.
        POSITIVE (set[str]): Strictly positive scalar parameters.
    """

    INTEGER_MINIMUMS = {
        "sa_max": 1,
        "k_max": 1,
        "p": 2,
        "size_pop": 3,
        "p_size": 1,
        "max_no_improvement": 1,
        "tabu_tenure": 0,
        "k": 2,
        "m": 1,
    }
    ALGORITHM_MINIMUMS: dict[str, dict[str, int]] = {
        "DE": {"p": 4},
        "EDA": {"p": 6, "pool_injection": 0},
    }
    EXTRA_OFFLINE: dict[str, tuple[str, ...]] = {
        "BRKGA_CS": ("sigma",),
        "EDA": ("pool_injection",),
    }
    PROBABILITIES = frozenset(
        {
            "cr",
            "pe",
            "pm",
            "rhoe",
            "prob_cros",
            "prob_mut",
            "beta_min",
            "beta_max",
            "alpha_grasp",
        }
    )
    POSITIVE = frozenset({"t0", "hs", "he", "sigma", "f", "neighborhood_size", "q", "xi"})
    _BOUNDS: tuple[tuple[frozenset[str], Callable[[float], bool], str], ...] = (
        (PROBABILITIES, lambda value: 0 <= value <= 1, "must be in [0, 1]."),
        (POSITIVE, lambda value: value > 0, "must be positive."),
        (
            frozenset({"alpha", "alpha_lns"}),
            lambda value: 0 < value < 1,
            "must be strictly between 0 and 1.",
        ),
        (frozenset({"cut"}), lambda value: 0 < value <= 1, "must be in (0, 1]."),
        (frozenset({"c1", "c2", "w", "epsilon"}), lambda value: value >= 0, "must be nonnegative."),
    )

    @classmethod
    def check(cls, algorithm: MetaheuristicBase, name: str) -> Callable[[list[float]], bool] | None:
        """Validate constructor attributes and reachable online configurations.

        Args:
            algorithm (object): Fully initialized registered algorithm.
            name (str): Canonical algorithm identifier.

        Returns:
            Callable | None: Online feasibility predicate, or None in offline mode.

        Raises:
            ValueError: If settings are invalid or no feasible online state exists.
        """
        dimension = algorithm.tam_solution
        if type(dimension) is not int or dimension <= 0:
            raise ValueError(f"{name}: tam_solution must be a positive integer.")
        if not callable(algorithm.decoder) or not callable(algorithm.cost):
            raise ValueError(f"{name}: decoder and cost must be callable.")
        control = getattr(algorithm, "control", 0)
        if type(control) is not int or control not in (0, 1):
            raise ValueError(f"{name}: control must be integer 0 or 1.")
        axes = _ONLINE_AXES[_NAME_TO_FILE[name]]
        offline_names = ("hs", "he") if name == "GRASP" else axes
        values = {key: getattr(algorithm, key) for key in offline_names}
        for extra in cls.EXTRA_OFFLINE.get(name, ()):
            values[extra] = getattr(algorithm, extra)
        for key in cls.INTEGER_MINIMUMS.keys() & values.keys():
            if type(values[key]) is not int:
                raise ValueError(f"{name}: offline '{key}' must be an integer.")
        cls._values(name, values)
        cls._allocation(name, values, dimension)
        if control == 1:
            grid = algorithm.parameters
            if (
                not isinstance(grid, list)
                or len(grid) != len(axes)
                or any(not isinstance(axis, list) or not axis for axis in grid)
            ):
                raise ValueError(f"{name}: parameters must contain nonempty axes {axes}.")
            for state in product(*grid):
                cls._values(name, values | dict(zip(axes, state, strict=True)), check_joint=False)
            cls._allocation(name, dict(zip(axes, map(max, grid), strict=True)), dimension)

            def feasible(state: list[float]) -> bool:
                """Check a joint state without changing its parameter meanings.

                Args:
                    state (list[float]): Candidate Q-learning parameter vector.

                Returns:
                    bool: Whether the entire state satisfies joint constraints.
                """
                try:
                    cls._values(name, values | dict(zip(axes, state, strict=True)))
                except ValueError:
                    return False
                return True

            if not any(feasible(list(state)) for state in product(*grid)):
                raise ValueError(f"{name}: online parameters contain no feasible states.")
            return feasible
        return None

    @staticmethod
    def _allocation(name: str, values: dict[str, object], dimension: int) -> None:
        """Bound the population-like values and the memory their key vectors need.

        Args:
            name (str): Canonical algorithm identifier.
            values (dict[str, object]): Named parameter values, possibly non-numeric.
            dimension (int): Number of random keys.

        Raises:
            ValueError: If a population-like value exceeds the allocation bounds.
        """
        for key in RunLimits.POPULATION_KEYS & values.keys():
            value = values[key]
            if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
                RunLimits.allocation(f"{name}.{key}", float(value), dimension)

    @classmethod
    def _values(
        cls,
        name: str,
        values: dict[str, object],
        *,
        check_joint: bool = True,
    ) -> None:
        """Check one offline or reachable online parameter state.

        Args:
            name (str): Canonical algorithm identifier.
            values (dict[str, object]): Named parameter values.
            check_joint (bool): Check coupled constraints as well as scalar domains.

        Raises:
            ValueError: If an individual or coupled constraint is violated.
        """
        numeric_values: dict[str, int | float] = {}
        minimums = cls.INTEGER_MINIMUMS | cls.ALGORITHM_MINIMUMS.get(name, {})
        for key, value in values.items():
            numeric_values[key] = cls._check_scalar(name, key, value, minimums)
        if check_joint:
            cls._check_joint(name, numeric_values)

    @classmethod
    def _check_joint(cls, name: str, numeric_values: dict[str, int | float]) -> None:
        """Check coupled parameter constraints across validated scalar values.

        Args:
            name (str): Canonical algorithm identifier.
            numeric_values (dict[str, int | float]): Validated scalar parameter map.

        Raises:
            ValueError: If a coupled ordering or population constraint is violated.
        """
        if "beta_max" in numeric_values and numeric_values["beta_min"] > numeric_values["beta_max"]:
            raise ValueError(f"{name}: beta_min must not exceed beta_max.")
        if "he" in numeric_values and numeric_values["he"] > numeric_values["hs"]:
            raise ValueError(f"{name}: he must not exceed hs.")
        if name in ("BRKGA", "BRKGA_CS"):
            cls._genetic_population(name, numeric_values)

    @staticmethod
    def _as_finite_number(name: str, key: str, value: object) -> int | float:
        """Require `value` to be a finite real number and not a boolean.

        Args:
            name (str): Canonical algorithm identifier.
            key (str): Parameter name.
            value (object): Candidate parameter value.

        Returns:
            int | float: Validated finite numeric value.

        Raises:
            ValueError: If `value` is a boolean, non-numeric or non-finite.
        """
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name}: '{key}' must be a finite number, not a boolean.")
        return cast(int | float, value)

    @classmethod
    def _check_scalar(
        cls,
        name: str,
        key: str,
        value: object,
        minimums: dict[str, int],
    ) -> int | float:
        """Validate one scalar parameter value against its numeric domain.

        Args:
            name (str): Canonical algorithm identifier.
            key (str): Parameter name.
            value (object): Candidate parameter value.
            minimums (dict[str, int]): Integer lower bounds by parameter name.

        Returns:
            int | float: Validated finite numeric value.

        Raises:
            ValueError: If the value is non-numeric, non-finite or outside its domain.
        """
        numeric_value = cls._as_finite_number(name, key, value)
        if key in minimums and (
            int(numeric_value) != numeric_value or numeric_value < minimums[key]
        ):
            raise ValueError(f"{name}: '{key}' must be integral and >= {minimums[key]}.")
        for keys, predicate, message in cls._BOUNDS:
            if key in keys and not predicate(float(numeric_value)):
                raise ValueError(f"{name}: '{key}' {message}")
        return numeric_value

    @staticmethod
    def _genetic_population(name: str, values: dict[str, int | float]) -> None:
        """Check the BRKGA population split into elite, mutants and crossover offspring.

        Args:
            name (str): `BRKGA` or `BRKGA_CS`.
            values (dict[str, object]): Named parameter values holding `p`, `pe` and `pm`.

        Raises:
            ValueError: If BRKGA has no mutant or no slot is left for crossover offspring.
        """
        population = int(values["p"])
        elite = max(1, int(population * values["pe"]))
        mutants = int(population * values["pm"]) if name == "BRKGA" else 0
        if name == "BRKGA" and mutants < 1:
            raise ValueError(f"{name}: p * pm must give at least one mutant per generation.")
        if elite + mutants >= population:
            raise ValueError(f"{name}: population must leave nonelite crossover offspring.")
