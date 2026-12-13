"""Lazy Numba JIT evaluators for the four Issue #208 PR 0 golden problem families.

Objective:
- Compile deterministic, GIL-free Numba `@njit` evaluators without capturing global dicts for
  each golden family (`facility_location`, `tsp`, `scheduling`, and `continuous_numeric`).

Technical approach:
- Import `numba` lazily inside builder functions so repository help/import checks succeed even
  when optional `numba` is absent.
- Freeze immutable NumPy input arrays with `setflags(write=False)` and use deterministic
  `np.argsort(keys, kind="mergesort")` tie-breaking matching the Python family oracles.

Flow (pseudocode):
1. Dispatch `fixture.family` via `build_numba_evaluator` to its family builder.
2. Freeze read-only NumPy instance buffers in closure scope (never mutable Python dicts).
3. Return a `@numba.njit` scalar callable `keys -> float`.

Important criteria:
- Scheduling overlap and precedence predicates live in `_compile_sched_predicates` so every
  function stays concise (`<= 80` lines, `CCN <= 7`).

Inputs/Outputs:
- Input: Any validated golden fixture from `general_ir_fixtures` or `general_ir_workloads`.
- Output: Compiled Numba scalar evaluator matching the independent oracle within `1e-12`.
"""

from __future__ import annotations

import numpy as np
from benchmarks.engines.general_ir_fixtures import FacilityLocationFixture
from benchmarks.engines.general_ir_fixtures import TspGoldenFixture
from benchmarks.engines.general_ir_workloads import ContinuousNumericFixture
from benchmarks.engines.general_ir_workloads import GoldenFixture
from benchmarks.engines.general_ir_workloads import SchedulingGoldenFixture
from collections.abc import Callable
from typing import Any


def _make_numba_facility(fixture: FacilityLocationFixture) -> Callable[[np.ndarray], float]:
    """Compile a Numba fixed-activation facility-location evaluator without global dicts.

    Args:
        fixture (FacilityLocationFixture): Validated facility-location fixture.

    Returns:
        Callable[[np.ndarray], float]: Compiled `@njit` scalar evaluator.
    """
    import numba

    arrays = fixture.reference.as_arrays()
    demands = arrays["demands"]
    capacities = arrays["capacities"]
    offsets = arrays["offsets"]
    targets = arrays["targets"]
    costs = arrays["resource_costs"]
    penalty = float(fixture.reference.infeasibility_penalty)

    @numba.njit
    def compiled(keys: np.ndarray) -> float:
        """Evaluate fixed-activation facility location deterministically in machine code.

        Args:
            keys (np.ndarray): Candidate key array.

        Returns:
            float: Penalized scalar score.
        """
        order = np.argsort(keys, kind="mergesort")
        remaining = capacities.copy()
        activated = np.zeros(capacities.shape[0], dtype=np.int8)
        objective = 0.0
        unassigned = 0
        for pos in range(keys.shape[0]):
            entity = order[pos]
            done = False
            for edge in range(offsets[entity], offsets[entity + 1]):
                target = targets[edge]
                if remaining[target] >= demands[entity]:
                    remaining[target] -= demands[entity]
                    if activated[target] == 0:
                        activated[target] = 1
                        objective += costs[target]
                    done = True
                    break
            if not done:
                unassigned += 1
        return objective + penalty * unassigned

    return compiled


def _make_numba_tsp(fixture: TspGoldenFixture) -> Callable[[np.ndarray], float]:
    """Compile a deterministic asymmetric TSP evaluator in Numba.

    Args:
        fixture (TspGoldenFixture): Validated TSP golden fixture.

    Returns:
        Callable[[np.ndarray], float]: Compiled `@njit` scalar evaluator.
    """
    import numba

    dist = np.asarray(fixture.distances, dtype=np.float64)
    dist.setflags(write=False)

    @numba.njit
    def compiled(keys: np.ndarray) -> float:
        """Evaluate closed tour length using deterministic mergesort tie-breaking.

        Args:
            keys (np.ndarray): Candidate key array.

        Returns:
            float: Total closed tour distance.
        """
        n = keys.shape[0]
        order = np.argsort(keys, kind="mergesort")
        total = 0.0
        for pos in range(n):
            nxt = pos + 1 if pos + 1 < n else 0
            total += dist[order[pos], order[nxt]]
        return total

    return compiled


def _compile_sched_predicates(
    demands: np.ndarray,
    slots: np.ndarray,
    conflicts: np.ndarray,
    precedences: np.ndarray,
) -> Callable[[int, int, np.ndarray, np.ndarray], bool]:
    """Compile Numba scheduling capacity, overlap, and precedence predicate.

    Args:
        demands (np.ndarray): Read-only entity demands.
        slots (np.ndarray): Read-only resource slot mapping.
        conflicts (np.ndarray): Read-only overlap conflict pairs.
        precedences (np.ndarray): Read-only directed precedence edges.

    Returns:
        Callable[[int, int, np.ndarray, np.ndarray], bool]: Compiled `fits` `@njit` callable.
    """
    import numba

    @numba.njit
    def conflicts_ok(act: int, slot: int, assigned: np.ndarray) -> bool:
        """Check overlap conflict pairs against already scheduled activities.

        Args:
            act (int): Candidate activity index.
            slot (int): Candidate resource slot.
            assigned (np.ndarray): Assigned resources per activity.

        Returns:
            bool: True when no assigned conflicting activity uses the same slot.
        """
        for idx in range(conflicts.shape[0]):
            a, b = conflicts[idx, 0], conflicts[idx, 1]
            if act != a and act != b:
                continue
            other = b if act == a else a
            if assigned[other] >= 0 and slots[assigned[other]] == slot:
                return False
        return True

    @numba.njit
    def prec_edge_ok(act: int, slot: int, pred: int, succ: int, assigned: np.ndarray) -> bool:
        """Verify one directed precedence pair against already assigned partner slot.

        Args:
            act (int): Candidate activity index.
            slot (int): Candidate resource slot.
            pred (int): Predecessor activity index.
            succ (int): Successor activity index.
            assigned (np.ndarray): Assigned resources per activity.

        Returns:
            bool: True when this edge allows placing `act` in `slot`.
        """
        if act == pred and assigned[succ] >= 0:
            return slot < slots[assigned[succ]]
        if act == succ and assigned[pred] >= 0:
            return slots[assigned[pred]] < slot
        return True

    @numba.njit
    def precedence_ok(act: int, slot: int, assigned: np.ndarray) -> bool:
        """Check directed precedence pairs against already scheduled activities.

        Args:
            act (int): Candidate activity index.
            slot (int): Candidate resource slot.
            assigned (np.ndarray): Assigned resources per activity.

        Returns:
            bool: True when slot ordering satisfies every active precedence edge.
        """
        for idx in range(precedences.shape[0]):
            if not prec_edge_ok(act, slot, precedences[idx, 0], precedences[idx, 1], assigned):
                return False
        return True

    @numba.njit
    def fits(act: int, res: int, remaining: np.ndarray, assigned: np.ndarray) -> bool:
        """Check capacity, overlap conflict, and precedence for one candidate resource.

        Args:
            act (int): Candidate activity index.
            res (int): Candidate resource index.
            remaining (np.ndarray): Remaining resource capacities.
            assigned (np.ndarray): Assigned resources per activity.

        Returns:
            bool: True when all scheduling predicates allow `act -> res`.
        """
        if remaining[res] < demands[act]:
            return False
        slot = slots[res]
        return conflicts_ok(act, slot, assigned) and precedence_ok(act, slot, assigned)

    return fits


def _make_numba_scheduling(fixture: SchedulingGoldenFixture) -> Callable[[np.ndarray], float]:
    """Compile a Numba reduced scheduling evaluator checking overlap and precedence.

    Args:
        fixture (SchedulingGoldenFixture): Validated scheduling fixture.

    Returns:
        Callable[[np.ndarray], float]: Compiled `@njit` scalar evaluator.
    """
    import numba

    demands = np.asarray(fixture.demands, dtype=np.int64)
    capacities = np.asarray(fixture.capacities, dtype=np.int64)
    slots = np.asarray(fixture.resource_slots, dtype=np.int64)
    costs = np.asarray(fixture.activation_costs, dtype=np.float64)
    offsets = np.asarray(fixture.eligibility_offsets, dtype=np.int64)
    targets = np.asarray(fixture.eligibility_targets, dtype=np.int64)
    conflicts = np.asarray(fixture.conflicts, dtype=np.int64)
    precedences = np.asarray(fixture.precedences, dtype=np.int64)
    for arr in (demands, capacities, slots, costs, offsets, targets, conflicts, precedences):
        arr.setflags(write=False)
    fits = _compile_sched_predicates(demands, slots, conflicts, precedences)
    penalty = float(fixture.infeasibility_penalty)

    @numba.njit
    def compiled(keys: np.ndarray) -> float:
        """Evaluate scheduling priority keys with fixed activation cost in machine code.

        Args:
            keys (np.ndarray): Candidate key array.

        Returns:
            float: Penalized scalar score.
        """
        order = np.argsort(keys, kind="mergesort")
        remaining = capacities.copy()
        assigned = np.full(keys.shape[0], -1, dtype=np.int64)
        activated = np.zeros(capacities.shape[0], dtype=np.int8)
        objective = 0.0
        unassigned = 0
        for pos in range(keys.shape[0]):
            act = order[pos]
            done = False
            for edge in range(offsets[act], offsets[act + 1]):
                res = targets[edge]
                if fits(act, res, remaining, assigned):
                    remaining[res] -= demands[act]
                    assigned[act] = res
                    if activated[res] == 0:
                        activated[res] = 1
                        objective += costs[res]
                    done = True
                    break
            if not done:
                unassigned += 1
        return objective + penalty * unassigned

    return compiled


def _make_numba_continuous(fixture: ContinuousNumericFixture) -> Callable[[np.ndarray], float]:
    """Compile a Numba continuous box-mapped quadratic evaluator with budget penalty.

    Args:
        fixture (ContinuousNumericFixture): Validated continuous fixture.

    Returns:
        Callable[[np.ndarray], float]: Compiled `@njit` scalar evaluator.
    """
    import numba

    lower = np.asarray(fixture.lower, dtype=np.float64)
    upper = np.asarray(fixture.upper, dtype=np.float64)
    targets = np.asarray(fixture.targets, dtype=np.float64)
    weights = np.asarray(fixture.weights, dtype=np.float64)
    for arr in (lower, upper, targets, weights):
        arr.setflags(write=False)
    budget = float(fixture.budget)
    penalty = float(fixture.penalty_weight)

    @numba.njit
    def compiled(keys: np.ndarray) -> float:
        """Evaluate affine box map, quadratic objective, and linear budget violation.

        Args:
            keys (np.ndarray): Unit-interval key vector.

        Returns:
            float: Penalized continuous objective value.
        """
        objective = 0.0
        coord_sum = 0.0
        for idx in range(keys.shape[0]):
            coord = lower[idx] + keys[idx] * (upper[idx] - lower[idx])
            coord_sum += coord
            diff = coord - targets[idx]
            objective += weights[idx] * diff * diff
        excess = coord_sum - budget if coord_sum > budget else 0.0
        return objective + penalty * excess

    return compiled


def build_numba_evaluator(fixture: GoldenFixture) -> Callable[[np.ndarray], float]:
    """Build and return the deterministic Numba evaluator for a golden family fixture.

    Args:
        fixture (GoldenFixture): Validated family fixture.

    Returns:
        Callable[[np.ndarray], float]: Compiled `@njit` scalar evaluator.

    Raises:
        ValueError: If `fixture.family` has no registered Numba builder.
    """
    builders: dict[str, Callable[[Any], Callable[[np.ndarray], float]]] = {
        "facility_location": _make_numba_facility,
        "tsp": _make_numba_tsp,
        "scheduling": _make_numba_scheduling,
        "continuous_numeric": _make_numba_continuous,
    }
    builder = builders.get(fixture.family)
    if builder is None:
        raise ValueError(f"Unsupported Numba fixture family: {fixture.family!r}.")
    return builder(fixture)
