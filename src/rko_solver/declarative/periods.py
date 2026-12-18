"""Multi-period horizons for declarative decoders through virtual resources.

Objective:
- Let an entity be allocated to one (period, resource) pair inside its own period window,
  using the existing `assign` operator without any change to the IR schema or the Rust core.

Technical approach:
- Each pair (resource r, period k) becomes one virtual resource with identifier `k * R + r`.
  Identifiers are period-major, so ascending identifier order equals lexicographic `(k, r)`
  order, which is the tie-break used by the first-feasible policy.
- Capacity and cost tables are stored as `(R, K)` matrices and flattened period-major.
- An entity's eligibility row is expanded to every `(r, k)` with `r` eligible and `k` inside
  the entity's inclusive window `[window_start, window_end]`, then sorted ascending.
- The expanded tables are validated by `DecoderData.from_arrays`, so every downstream
  compiler, native transfer, and digest path is reused unchanged.

Flow (pseudocode):
1. Validate capacities and costs as non-negative finite `(R, K)` matrices.
2. Validate each window as `0 <= start <= end < K`, rejecting empty windows explicitly.
3. Validate the base CSR and reject duplicate resources within one entity row.
4. For each entity, emit sorted `k * R + r` for every eligible `r` and every `k` in its window.
5. Flatten capacities and costs period-major and return a validated `DecoderData`.
6. Map an assigned virtual identifier back to `(period, resource)` on decode.

Important criteria:
- An empty or out-of-range window raises `ValueError`; it is never silently ignored.
- Entities with no expanded candidate remain unassigned, which the existing feasibility
  accounting reports.
- Precedence between entities is not represented here; it is out of scope for this module.

Inputs/Outputs:
- Input: `(R, K)` integer capacities and float costs, demands, a base eligibility CSR, and
  integer inclusive windows per entity.
- Output: a validated `DecoderData` over `R * K` virtual resources, and `(period, resource)`
  pairs for decoded assignments.
"""

from __future__ import annotations

import numpy as np
from .coerce import coerce_nonneg_float_array
from .coerce import coerce_nonneg_int_array
from .data import UNASSIGNED
from .data import DecoderData
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PeriodHorizon:
    """Immutable description of resources available across a finite number of periods.

    Responsibilities:
    - Validate per-period capacity and cost matrices.
    - Expand entity eligibility and windows into a single-level `DecoderData`.
    - Map virtual resource identifiers back to `(period, resource)` pairs.

    Attributes:
        resource_count (int): Number of physical resources `R`.
        period_count (int): Number of periods `K`.
        capacities (np.ndarray): Read-only `(R, K)` int64 capacity matrix.
        costs (np.ndarray): Read-only `(R, K)` float64 cost matrix.
    """

    resource_count: int
    period_count: int
    capacities: np.ndarray
    costs: np.ndarray

    @classmethod
    def from_arrays(
        cls,
        *,
        capacities: Sequence[Sequence[int]] | np.ndarray,
        costs: Sequence[Sequence[float]] | np.ndarray,
    ) -> PeriodHorizon:
        """Validate per-period capacity and cost matrices and freeze them.

        Args:
            capacities (Sequence[Sequence[int]] | np.ndarray): Non-negative integer capacities
                with shape `(R, K)`, indexed `[resource][period]`.
            costs (Sequence[Sequence[float]] | np.ndarray): Finite non-negative costs with the
                same shape as `capacities`.

        Returns:
            PeriodHorizon: Immutable horizon with read-only matrices.

        Raises:
            ValueError: If the matrices are not nonempty 2-D arrays of matching shape, or if a
                capacity is negative or a cost is non-finite or negative.
        """
        cap = coerce_nonneg_int_array(np.asarray(capacities).ravel(), "capacities", np.int64)
        cost = coerce_nonneg_float_array(np.asarray(costs).ravel(), "costs")
        cap_shape = np.shape(capacities)
        if len(cap_shape) != 2 or 0 in cap_shape:
            raise ValueError("'capacities' must be a nonempty 2-D array of shape (R, K).")
        if np.shape(costs) != cap_shape:
            raise ValueError("'costs' must have the same (R, K) shape as 'capacities'.")
        resources, periods = cap_shape
        cap_matrix = cap.reshape(resources, periods)
        cost_matrix = cost.reshape(resources, periods)
        cap_matrix.setflags(write=False)
        cost_matrix.setflags(write=False)
        return cls(
            resource_count=int(resources),
            period_count=int(periods),
            capacities=cap_matrix,
            costs=cost_matrix,
        )

    def virtual_id(self, resource: int, period: int) -> int:
        """Return the virtual resource identifier for one `(resource, period)` pair.

        Args:
            resource (int): Physical resource index in `[0, R)`.
            period (int): Period index in `[0, K)`.

        Returns:
            int: Identifier `period * R + resource` in `[0, R * K)`.

        Raises:
            ValueError: If either index is outside its range.
        """
        if not 0 <= resource < self.resource_count:
            raise ValueError(f"resource {resource} is outside [0, {self.resource_count}).")
        if not 0 <= period < self.period_count:
            raise ValueError(f"period {period} is outside [0, {self.period_count}).")
        return period * self.resource_count + resource

    def decode(self, assignments: Sequence[int]) -> tuple[tuple[int, int] | None, ...]:
        """Map virtual assignments to `(period, resource)` pairs.

        Args:
            assignments (Sequence[int]): Virtual resource identifier per entity, or
                `UNASSIGNED` (`-1`).

        Returns:
            tuple[tuple[int, int] | None, ...]: `(period, resource)` per entity, or `None` when
                the entity is unassigned.

        Raises:
            ValueError: If an identifier is outside `[0, R * K)` and is not `UNASSIGNED`.
        """
        total = self.resource_count * self.period_count
        decoded: list[tuple[int, int] | None] = []
        for value in assignments:
            if value == UNASSIGNED:
                decoded.append(None)
                continue
            if not 0 <= value < total:
                raise ValueError(f"virtual resource {value} is outside [0, {total}).")
            period, resource = divmod(int(value), self.resource_count)
            decoded.append((period, resource))
        return tuple(decoded)

    @staticmethod
    def _validate_csr(
        offsets: list[int], ids: list[int], starts: list[int], ends: list[int]
    ) -> int:
        """Validate CSR offsets and window array lengths.

        Args:
            offsets (list[int]): CSR offsets over physical resources.
            ids (list[int]): CSR physical resource indices.
            starts (list[int]): Inclusive first admissible period per entity.
            ends (list[int]): Inclusive last admissible period per entity.

        Returns:
            int: Number of entities.

        Raises:
            ValueError: If offsets are malformed or window arrays do not match the entity count.
        """
        entities = len(offsets) - 1
        if entities < 1 or offsets[0] != 0 or offsets[-1] != len(ids):
            raise ValueError("'eligibility_offsets' must start at 0 and end at len(ids).")
        if offsets != sorted(offsets):
            raise ValueError("'eligibility_offsets' must be non-decreasing.")
        if len(starts) != entities or len(ends) != entities:
            raise ValueError("window arrays must have one entry per entity.")
        return entities

    def _expand_row(
        self, entity: int, row: list[int], starts: list[int], ends: list[int]
    ) -> list[int]:
        """Expand one entity's eligible resources across its admissible periods.

        Args:
            entity (int): Entity index.
            row (list[int]): Physical resource indices eligible for the entity.
            starts (list[int]): Inclusive first admissible period per entity.
            ends (list[int]): Inclusive last admissible period per entity.

        Returns:
            list[int]: Ascending virtual resource identifiers.

        Raises:
            ValueError: If the window is empty or out of range, the row repeats a resource, or a
                resource index is out of range.
        """
        start, end = starts[entity], ends[entity]
        if not 0 <= start <= end < self.period_count:
            raise ValueError(
                f"entity {entity} window [{start}, {end}] must satisfy "
                f"0 <= start <= end < {self.period_count}."
            )
        if len(set(row)) != len(row):
            raise ValueError(f"entity {entity} repeats a resource in its eligibility row.")
        for resource in row:
            if not 0 <= resource < self.resource_count:
                raise ValueError(f"resource {resource} is outside [0, {self.resource_count}).")
        return sorted(
            self.virtual_id(resource, period)
            for resource in row
            for period in range(start, end + 1)
        )

    def expand(
        self,
        *,
        demands: Sequence[int] | np.ndarray,
        eligibility_offsets: Sequence[int] | np.ndarray,
        eligibility_ids: Sequence[int] | np.ndarray,
        window_start: Sequence[int] | np.ndarray,
        window_end: Sequence[int] | np.ndarray,
    ) -> DecoderData:
        """Expand entity eligibility and windows into a validated `DecoderData`.

        Args:
            demands (Sequence[int] | np.ndarray): Non-negative integer demand per entity.
            eligibility_offsets (Sequence[int] | np.ndarray): CSR offsets over physical
                resources, length entities + 1.
            eligibility_ids (Sequence[int] | np.ndarray): CSR physical resource indices.
            window_start (Sequence[int] | np.ndarray): Inclusive first admissible period per entity.
            window_end (Sequence[int] | np.ndarray): Inclusive last admissible period per entity.

        Returns:
            DecoderData: Single-level data over `R * K` virtual resources.

        Raises:
            ValueError: If the CSR is malformed, a resource index is out of range, a row repeats a
                resource, a window is empty or outside `[0, K)`, or the expanded tables fail the
                `DecoderData` validation.
        """
        offsets = coerce_nonneg_int_array(
            eligibility_offsets, "eligibility_offsets", np.int64
        ).tolist()
        ids = coerce_nonneg_int_array(eligibility_ids, "eligibility_ids", np.int64).tolist()
        starts = coerce_nonneg_int_array(window_start, "window_start", np.int64).tolist()
        ends = coerce_nonneg_int_array(window_end, "window_end", np.int64).tolist()
        entities = self._validate_csr(offsets, ids, starts, ends)
        expanded_offsets = [0]
        expanded_ids: list[int] = []
        for entity in range(entities):
            expanded_ids.extend(
                self._expand_row(entity, ids[offsets[entity] : offsets[entity + 1]], starts, ends)
            )
            expanded_offsets.append(len(expanded_ids))
        capacity_flat = np.ascontiguousarray(self.capacities.T).reshape(-1)
        cost_flat = np.ascontiguousarray(self.costs.T).reshape(-1)
        return DecoderData.from_arrays(
            demands=demands,
            capacities=capacity_flat,
            eligibility_offsets=expanded_offsets,
            eligibility_ids=expanded_ids,
            costs=cost_flat,
        )
