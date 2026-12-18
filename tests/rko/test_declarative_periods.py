"""Tests for multi-period declarative horizons built from virtual resources.

Objective:
- Verify that per-entity period windows and per-period capacities behave as the `(k, r)`
  first-feasible rule specifies, and that the native solve agrees with an independent oracle.

Technical approach:
- Build expanded `DecoderData` through `PeriodHorizon`, compile through the existing `Decoder`
  `sort` -> `assign` -> `assignment_cost` chain, and evaluate native `CompiledProgram.decode`.
- Compare against `_PeriodReference`, which works directly in `(period, resource)` coordinates
  and never reads the virtual identifier encoding, so mapping errors cannot cancel out.

Flow (pseudocode):
1. Check the tie-break on a fixture where `(period, resource)` and `(resource, period)` differ.
2. Check window and CSR rejections with explicit `ValueError`.
3. Check per-period capacity, unassigned windows, and random native-vs-oracle parity.
4. Run one real `RKO(engine="rust")` search and decode its incumbent against the oracle.

Important criteria:
- Empty or out-of-range windows, duplicate resources, and bad CSR fail before compilation.
- The oracle uses a stable `(key, entity_id)` ordering, matching the native sort.

Inputs/Outputs:
- Input: small hand-built fixtures and seeded random instances.
- Output: pytest assertions over decoded assignments, feasibility, and objective components.
"""

from __future__ import annotations

import numpy as np
import pytest
from rko_solver import RKO
from rko_solver import Decoder
from rko_solver.declarative import UNASSIGNED
from rko_solver.declarative import PeriodHorizon


class _PeriodReference:
    """Independent first-feasible oracle over `(period, resource)` pairs.

    Responsibilities:
    - Order entities by ascending `(key, entity_id)` and assign each to the first admissible
      `(period, resource)` in lexicographic `(period, resource)` order with enough capacity.

    Attributes:
        capacities (list[list[int]]): Capacity indexed `[resource][period]`.
        costs (list[list[float]]): Cost indexed `[resource][period]`.
    """

    def __init__(self, capacities: list[list[int]], costs: list[list[float]]) -> None:
        """Store the per-resource, per-period tables.

        Args:
            capacities (list[list[int]]): Capacity indexed `[resource][period]`.
            costs (list[list[float]]): Cost indexed `[resource][period]`.
        """
        self.capacities = capacities
        self.costs = costs

    def assign(
        self,
        keys: list[float],
        demands: list[int],
        eligibility: list[list[int]],
        windows: list[tuple[int, int]],
    ) -> tuple[list[tuple[int, int] | None], float]:
        """Assign entities greedily and return the assignment and per-assignment cost.

        Args:
            keys (list[float]): Priority key per entity.
            demands (list[int]): Demand per entity.
            eligibility (list[list[int]]): Eligible physical resources per entity.
            windows (list[tuple[int, int]]): Inclusive `(start, end)` period window per entity.

        Returns:
            tuple[list[tuple[int, int] | None], float]: `(period, resource)` or `None` per entity,
                and the summed cost of assigned entities.
        """
        remaining = [list(row) for row in self.capacities]
        result: list[tuple[int, int] | None] = [None] * len(keys)
        total = 0.0
        for entity in sorted(range(len(keys)), key=lambda i: (keys[i], i)):
            start, end = windows[entity]
            for period in range(start, end + 1):
                chosen = None
                for resource in sorted(eligibility[entity]):
                    if remaining[resource][period] >= demands[entity]:
                        chosen = (period, resource)
                        break
                if chosen is not None:
                    remaining[chosen[1]][chosen[0]] -= demands[entity]
                    result[entity] = chosen
                    total += self.costs[chosen[1]][chosen[0]]
                    break
        return result, total


def _program(data: object, entities: int) -> object:
    """Compile the first-feasible assignment decoder over expanded period data.

    Args:
        data (object): Expanded `DecoderData` over virtual resources.
        entities (int): Number of entities, which is also the key dimension.

    Returns:
        object: Compiled native program.
    """
    dec = Decoder.define(key_layout={"priority": entities})
    order = dec.sort("entities", by=dec.keys("priority"))
    assignments = dec.assign(
        order,
        candidates="eligibility",
        policy="first_feasible",
        capacity="capacities",
        demand="demands",
    )
    dec.minimize(dec.assignment_cost(assignments, "costs"))
    return dec.compile(data, target="rust")


def _decode_periods(horizon: PeriodHorizon, decoded: object) -> list[tuple[int, int] | None]:
    """Convert a native decoded assignment into `(period, resource)` pairs.

    Args:
        horizon (PeriodHorizon): Horizon that owns the virtual identifier encoding.
        decoded (object): Native `DecodedAssignment` with an `assignments` tuple.

    Returns:
        list[tuple[int, int] | None]: `(period, resource)` or `None` per entity.
    """
    return list(horizon.decode(decoded.assignments))


def test_tie_break_is_period_major_not_resource_major() -> None:
    """Verify `(period, resource)` order is used when the two orders disagree."""
    horizon = PeriodHorizon.from_arrays(capacities=[[0, 1], [1, 1]], costs=[[1.0, 1.0], [2.0, 2.0]])
    data = horizon.expand(
        demands=[1],
        eligibility_offsets=[0, 2],
        eligibility_ids=[0, 1],
        window_start=[0],
        window_end=[1],
    )
    program = _program(data, 1)
    decoded = program.decode([0.5])
    assert _decode_periods(horizon, decoded) == [(0, 1)]
    assert _decode_periods(horizon, decoded) != [(1, 0)]
    reference, _ = _PeriodReference([[0, 1], [1, 1]], [[1.0, 1.0], [2.0, 2.0]]).assign(
        [0.5], [1], [[0, 1]], [(0, 1)]
    )
    assert reference == [(0, 1)]


def test_empty_window_is_rejected() -> None:
    """Verify an inverted window raises instead of silently dropping the entity."""
    horizon = PeriodHorizon.from_arrays(capacities=[[1, 1]], costs=[[1.0, 1.0]])
    with pytest.raises(ValueError, match="window"):
        horizon.expand(
            demands=[1],
            eligibility_offsets=[0, 1],
            eligibility_ids=[0],
            window_start=[1],
            window_end=[0],
        )


def test_window_outside_horizon_is_rejected() -> None:
    """Verify a window past the last period raises an explicit error."""
    horizon = PeriodHorizon.from_arrays(capacities=[[1, 1]], costs=[[1.0, 1.0]])
    with pytest.raises(ValueError, match="window"):
        horizon.expand(
            demands=[1],
            eligibility_offsets=[0, 1],
            eligibility_ids=[0],
            window_start=[0],
            window_end=[2],
        )


def test_duplicate_resource_in_row_is_rejected() -> None:
    """Verify a repeated resource inside one eligibility row raises."""
    horizon = PeriodHorizon.from_arrays(capacities=[[1]], costs=[[1.0]])
    with pytest.raises(ValueError, match="repeats"):
        horizon.expand(
            demands=[1],
            eligibility_offsets=[0, 2],
            eligibility_ids=[0, 0],
            window_start=[0],
            window_end=[0],
        )


def test_capacity_is_tracked_per_period() -> None:
    """Verify one resource serves two entities in different periods, not in the same period."""
    horizon = PeriodHorizon.from_arrays(capacities=[[1, 1]], costs=[[1.0, 1.0]])
    data = horizon.expand(
        demands=[1, 1],
        eligibility_offsets=[0, 1, 2],
        eligibility_ids=[0, 0],
        window_start=[0, 0],
        window_end=[0, 1],
    )
    decoded = _program(data, 2).decode([0.1, 0.2])
    assert _decode_periods(horizon, decoded) == [(0, 0), (1, 0)]
    assert decoded.feasible


def test_window_without_capacity_reports_unassigned() -> None:
    """Verify an entity whose window has no capacity is unassigned and infeasible."""
    horizon = PeriodHorizon.from_arrays(capacities=[[1, 0]], costs=[[1.0, 1.0]])
    data = horizon.expand(
        demands=[1],
        eligibility_offsets=[0, 1],
        eligibility_ids=[0],
        window_start=[1],
        window_end=[1],
    )
    decoded = _program(data, 1).decode([0.3])
    assert decoded.assignments == (UNASSIGNED,)
    assert decoded.feasible is False


@pytest.mark.parametrize("seed", [208, 209, 210])
def test_native_matches_oracle_on_random_horizons(seed: int) -> None:
    """Verify native decoding equals the independent oracle across random horizons and keys."""
    rng = np.random.default_rng(seed)
    resources, periods, entities = 3, 3, 8
    caps = rng.integers(0, 3, size=(resources, periods)).tolist()
    costs = rng.uniform(0.5, 5.0, size=(resources, periods)).tolist()
    horizon = PeriodHorizon.from_arrays(capacities=caps, costs=costs)
    demands = rng.integers(1, 3, size=entities).tolist()
    eligibility: list[list[int]] = []
    windows: list[tuple[int, int]] = []
    for _ in range(entities):
        count = int(rng.integers(1, resources + 1))
        eligibility.append(sorted(rng.choice(resources, size=count, replace=False).tolist()))
        start = int(rng.integers(0, periods))
        windows.append((start, int(rng.integers(start, periods))))
    offsets = [0]
    ids: list[int] = []
    for row in eligibility:
        ids.extend(row)
        offsets.append(len(ids))
    data = horizon.expand(
        demands=demands,
        eligibility_offsets=offsets,
        eligibility_ids=ids,
        window_start=[w[0] for w in windows],
        window_end=[w[1] for w in windows],
    )
    program = _program(data, entities)
    oracle = _PeriodReference(caps, costs)
    for _ in range(40):
        keys = rng.random(entities).tolist()
        decoded = program.decode(keys)
        expected, expected_cost = oracle.assign(keys, demands, eligibility, windows)
        assert _decode_periods(horizon, decoded) == expected
        assert decoded.per_assignment_cost == pytest.approx(expected_cost, rel=1e-9, abs=1e-9)
        assert decoded.feasible == all(item is not None for item in expected)


def test_rko_rust_solve_is_oracle_verified() -> None:
    """Verify an end-to-end native RKO incumbent decodes to the oracle assignment."""
    horizon = PeriodHorizon.from_arrays(
        capacities=[[1, 1, 1], [1, 0, 1]], costs=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    )
    data = horizon.expand(
        demands=[1, 1, 1],
        eligibility_offsets=[0, 2, 3, 4],
        eligibility_ids=[0, 1, 0, 1],
        window_start=[0, 1, 0],
        window_end=[2, 2, 1],
    )
    program = _program(data, 3)
    result = RKO(
        program,
        engine="rust",
        algorithms=["ILS"],
        random_state=208,
        max_evaluations=400,
    ).solve(5)
    assert result.engine == "rust"
    decoded = program.decode(result.keys)
    oracle = _PeriodReference([[1, 1, 1], [1, 0, 1]], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    expected, _ = oracle.assign(
        list(result.keys),
        [1, 1, 1],
        [[0, 1], [0], [1]],
        [(0, 2), (1, 2), (0, 1)],
    )
    assert _decode_periods(horizon, decoded) == expected


def test_malformed_horizon_and_csr_inputs_raise_value_error() -> None:
    """Verify every structural rejection path raises `ValueError` with a stable message."""
    with pytest.raises(ValueError, match="2-D"):
        PeriodHorizon.from_arrays(capacities=[1, 2], costs=[1.0, 2.0])
    with pytest.raises(ValueError, match="same"):
        PeriodHorizon.from_arrays(capacities=[[1, 1]], costs=[[1.0], [2.0]])
    horizon = PeriodHorizon.from_arrays(capacities=[[1, 1]], costs=[[1.0, 1.0]])
    with pytest.raises(ValueError, match="resource 5"):
        horizon.virtual_id(5, 0)
    with pytest.raises(ValueError, match="period 9"):
        horizon.virtual_id(0, 9)
    with pytest.raises(ValueError, match="virtual resource 99"):
        horizon.decode([99])
    base = {"demands": [1], "window_start": [0], "window_end": [0]}
    with pytest.raises(ValueError, match="start at 0"):
        horizon.expand(**base, eligibility_offsets=[1, 1], eligibility_ids=[0])
    with pytest.raises(ValueError, match="non-decreasing"):
        horizon.expand(
            demands=[1, 1],
            window_start=[0, 0],
            window_end=[0, 0],
            eligibility_offsets=[0, 2, 1, 2],
            eligibility_ids=[0, 0],
        )
    with pytest.raises(ValueError, match="one entry per entity"):
        horizon.expand(
            demands=[1],
            window_start=[0, 0],
            window_end=[0, 0],
            eligibility_offsets=[0, 1],
            eligibility_ids=[0],
        )
    with pytest.raises(ValueError, match="resource 5"):
        horizon.expand(**base, eligibility_offsets=[0, 1], eligibility_ids=[5])


def test_period_horizon_example_places_every_entity_within_its_window() -> None:
    """Run the shipped example and check each placement against its window and capacity."""
    from examples.period_horizon_decoder import run_example

    outcome = run_example(max_evaluations=100)
    placements = outcome["placements"]
    windows = [(0, 1), (1, 1), (0, 1)]
    assert outcome["engine"] == "rust" and outcome["feasible"] is True
    assert all(
        place is not None and low <= place[0] <= high
        for place, (low, high) in zip(placements, windows, strict=True)
    )
    assert len(set(placements)) == len(placements)
