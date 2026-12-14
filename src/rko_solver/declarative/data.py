"""Immutable numeric data containers and domain validators for declarative decoders.

Objective:
- Store validated, read-only numeric arrays, CSR eligibility graphs, and optional Slice 2
  attribute, capacity, cost, relation, and interval tables shared across IR compilation and
  one-time native PyO3 transfer.

Technical approach:
- Reuse strict numeric coercers and table validators from `.tables`.
- Preserve exact Slice 0/1 `DecoderData.from_arrays()` signature and canonical SHA-256
  `digest()` when no Slice 2 extensions are attached, while supporting immutable `.with_*()`
  extension builders for IR v2.

Flow (pseudocode):
1. Coerce primary arrays (`demands`, `capacities`, `eligibility_*`, `costs`) in `from_arrays`.
2. Attach optional named attributes, capacities, costs, `RelationCsr`, or `IntervalTable`
   via `.with_*` methods returning new validated `DecoderData` containers.
3. Compute `digest()`, `slot_maps()`, and `to_native_dict()` for IR binding and PyO3 transfer.

Important criteria:
- Booleans (`bool`, `np.bool_`) are always rejected, never promoted to `0`/`1`.
- Reserved slot names (`capacities`, `costs`, `resource_costs`) cannot be shadowed.

Inputs/Outputs:
- Input: Python sequences, NumPy arrays, `RelationCsr`, and `IntervalTable` mappings.
- Output: Immutable `DecoderData` container and typed native transfer dictionary.
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
from .coerce import U32_LIMIT
from .coerce import coerce_nonneg_float_array
from .coerce import coerce_nonneg_int_array
from .coerce import merge_named_entries
from .coerce import validate_penalty
from .tables import IntervalTable
from .tables import RelationCsr
from .tables import coerce_interval_entry
from .tables import coerce_numeric_col
from .tables import coerce_relation_entry
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace

UNASSIGNED = -1
COST_PER_ASSIGNMENT = "per_assignment"
COST_FIXED_ACTIVATION = "fixed_activation"
COST_COMPOSITE = "composite"
VALID_COST_MODES = (COST_PER_ASSIGNMENT, COST_FIXED_ACTIVATION)
DEFAULT_INFEASIBILITY_PENALTY = 1000.0
validate_infeasibility_penalty = validate_penalty


@dataclass(frozen=True, slots=True)
class DecoderData:
    """Immutable numeric arrays, CSR eligibility graph, and typed v2 extension tables.

    Responsibilities:
    - Own read-only copies of demands, capacities, CSR eligibility, costs, and v2 tables.
    - Enforce structural and numerical invariants before Rust handoff.

    Attributes:
        demands (np.ndarray): Read-only 1-D `int64` demand array of length `entity_count`.
        capacities (np.ndarray): Read-only 1-D `int64` capacity array of length `resource_count`.
        eligibility_offsets (np.ndarray): Read-only 1-D `uint32` CSR row offsets.
        eligibility_ids (np.ndarray): Read-only 1-D `uint32` CSR candidate resource IDs.
        costs (np.ndarray): Read-only 1-D `float64` resource cost array.
        entity_attributes (tuple[tuple[str, np.ndarray], ...]): Named signed entity columns.
        resource_attributes (tuple[tuple[str, np.ndarray], ...]): Named signed resource columns.
        resource_capacities (tuple[tuple[str, np.ndarray], ...]): Extra non-negative capacities.
        resource_costs (tuple[tuple[str, np.ndarray], ...]): Extra non-negative finite costs.
        relations (tuple[tuple[str, RelationCsr], ...]): Named CSR compatibility/exclusion tables.
        resource_intervals (tuple[tuple[str, IntervalTable], ...]): Named interval tables.
    """

    demands: np.ndarray
    capacities: np.ndarray
    eligibility_offsets: np.ndarray
    eligibility_ids: np.ndarray
    costs: np.ndarray
    entity_attributes: tuple[tuple[str, np.ndarray], ...] = ()
    resource_attributes: tuple[tuple[str, np.ndarray], ...] = ()
    resource_capacities: tuple[tuple[str, np.ndarray], ...] = ()
    resource_costs: tuple[tuple[str, np.ndarray], ...] = ()
    relations: tuple[tuple[str, RelationCsr], ...] = ()
    resource_intervals: tuple[tuple[str, IntervalTable], ...] = ()

    @classmethod
    def from_arrays(
        cls,
        *,
        demands: Sequence[int] | np.ndarray,
        capacities: Sequence[int] | np.ndarray,
        eligibility_offsets: Sequence[int] | np.ndarray,
        eligibility_ids: Sequence[int] | np.ndarray,
        costs: Sequence[float] | np.ndarray,
    ) -> DecoderData:
        """Validate, copy, and freeze numeric arrays for declarative compilation.

        Args:
            demands (Sequence[int] | np.ndarray): Non-negative integer demand per entity.
            capacities (Sequence[int] | np.ndarray): Non-negative integer capacity per resource.
            eligibility_offsets (Sequence[int] | np.ndarray): CSR offsets of length entities + 1.
            eligibility_ids (Sequence[int] | np.ndarray): CSR candidate resource indices.
            costs (Sequence[float] | np.ndarray): Non-negative finite cost per resource.

        Returns:
            DecoderData: Immutable container holding read-only numeric buffers.

        Raises:
            ValueError: If any input array fails domain, dtype, shape, or CSR validation.
        """
        demands_arr = coerce_nonneg_int_array(demands, "demands", np.int64)
        capacities_arr = coerce_nonneg_int_array(capacities, "capacities", np.int64)
        if demands_arr.size == 0 or capacities_arr.size == 0:
            raise ValueError("'demands' and 'capacities' must both be nonempty.")
        if demands_arr.size >= U32_LIMIT or capacities_arr.size >= U32_LIMIT:
            raise ValueError("Entity and resource counts must be below 2^32 - 1.")
        offsets_arr = coerce_nonneg_int_array(
            eligibility_offsets, "eligibility_offsets", np.uint32, U32_LIMIT
        )
        ids_arr = coerce_nonneg_int_array(
            eligibility_ids, "eligibility_ids", np.uint32, int(capacities_arr.size)
        )
        costs_arr = coerce_nonneg_float_array(costs, "costs")
        instance = cls(
            demands=demands_arr,
            capacities=capacities_arr,
            eligibility_offsets=offsets_arr,
            eligibility_ids=ids_arr,
            costs=costs_arr,
        )
        instance.validate()
        return instance

    def _validated_replace(self, updated: DecoderData) -> DecoderData:
        """Validate and return a newly replaced `DecoderData` copy.

        Args:
            updated (DecoderData): Copy returned from `dataclasses.replace`.

        Returns:
            DecoderData: Validated immutable `DecoderData` copy.
        """
        updated.validate()
        return updated

    def with_entity_attributes(
        self, attributes: Mapping[str, Sequence[int] | np.ndarray]
    ) -> DecoderData:
        """Return a new `DecoderData` with signed integer entity attribute columns attached.

        Args:
            attributes (Mapping[str, Sequence[int] | np.ndarray]): Attribute columns per entity.

        Returns:
            DecoderData: Validated immutable copy containing the added entity attributes.
        """
        merged = merge_named_entries(
            self.entity_attributes,
            attributes,
            frozenset(),
            lambda val, name: coerce_numeric_col("signed", val, name),
        )
        return self._validated_replace(replace(self, entity_attributes=merged))

    def with_resource_attributes(
        self, attributes: Mapping[str, Sequence[int] | np.ndarray]
    ) -> DecoderData:
        """Return a new `DecoderData` with signed integer resource attribute columns attached.

        Args:
            attributes (Mapping[str, Sequence[int] | np.ndarray]): Attribute columns per resource.

        Returns:
            DecoderData: Validated immutable copy containing the added resource attributes.
        """
        merged = merge_named_entries(
            self.resource_attributes,
            attributes,
            frozenset(),
            lambda val, name: coerce_numeric_col("signed", val, name),
        )
        return self._validated_replace(replace(self, resource_attributes=merged))

    def with_resource_capacities(
        self, capacities: Mapping[str, Sequence[int] | np.ndarray]
    ) -> DecoderData:
        """Return a new `DecoderData` with additional non-negative resource capacity buffers.

        Args:
            capacities (Mapping[str, Sequence[int] | np.ndarray]): Named capacity buffers.

        Returns:
            DecoderData: Validated immutable copy containing the extra capacities.
        """
        merged = merge_named_entries(
            self.resource_capacities,
            capacities,
            frozenset({"capacities"}),
            lambda val, name: coerce_numeric_col("cap", val, name),
        )
        return self._validated_replace(replace(self, resource_capacities=merged))

    def with_resource_costs(self, costs: Mapping[str, Sequence[float] | np.ndarray]) -> DecoderData:
        """Return a new `DecoderData` with additional finite non-negative resource cost buffers.

        Args:
            costs (Mapping[str, Sequence[float] | np.ndarray]): Named cost buffers.

        Returns:
            DecoderData: Validated immutable copy containing the extra cost buffers.
        """
        merged = merge_named_entries(
            self.resource_costs,
            costs,
            frozenset({"costs", "resource_costs"}),
            lambda val, name: coerce_numeric_col("cost", val, name),
        )
        return self._validated_replace(replace(self, resource_costs=merged))

    def with_relations(self, relations: Mapping[str, RelationCsr]) -> DecoderData:
        """Return a new `DecoderData` with named CSR compatibility/exclusion relations.

        Args:
            relations (Mapping[str, RelationCsr]): Named `RelationCsr` tables.

        Returns:
            DecoderData: Validated immutable copy containing the attached relations.
        """
        merged = merge_named_entries(
            self.relations,
            relations,
            frozenset({"eligibility", "eligibility_csr"}),
            coerce_relation_entry,
        )
        return self._validated_replace(replace(self, relations=merged))

    def with_resource_intervals(self, intervals: Mapping[str, IntervalTable]) -> DecoderData:
        """Return a new `DecoderData` with named per-resource interval tables.

        Args:
            intervals (Mapping[str, IntervalTable]): Named `IntervalTable` objects.

        Returns:
            DecoderData: Validated immutable copy containing the attached interval tables.
        """
        merged = merge_named_entries(
            self.resource_intervals,
            intervals,
            frozenset(),
            coerce_interval_entry,
        )
        return self._validated_replace(replace(self, resource_intervals=merged))

    @property
    def entity_count(self) -> int:
        """Return the number of entities.

        Returns:
            int: Positive entity count matching `demands`.
        """
        return int(self.demands.size)

    @property
    def resource_count(self) -> int:
        """Return the number of resources.

        Returns:
            int: Positive resource count matching `capacities`.
        """
        return int(self.capacities.size)

    @property
    def has_extensions(self) -> bool:
        """Return true when any Slice 2 attribute, capacity, cost, relation, or interval exists.

        Returns:
            bool: True if any Slice 2 table is attached.
        """
        return any(
            (
                self.entity_attributes,
                self.resource_attributes,
                self.resource_capacities,
                self.resource_costs,
                self.relations,
                self.resource_intervals,
            )
        )

    def validate(self) -> None:
        """Validate dimensions, numeric domains, read-only flags, CSR, and v2 tables.

        Raises:
            ValueError: If any structural or numeric constraint is violated.
        """
        if self.demands.size == 0 or self.capacities.size == 0:
            raise ValueError("'demands' and 'capacities' must both be nonempty.")
        if self.costs.size != self.capacities.size:
            raise ValueError("'costs' length must equal 'capacities' length.")
        if self.eligibility_offsets.size != self.demands.size + 1:
            raise ValueError("'eligibility_offsets' length must equal len(demands) + 1.")
        self._validate_domains()
        self._validate_csr()
        self._validate_v2_tables()
        self._freeze_arrays()

    def _validate_domains(self) -> None:
        """Ensure primary arrays remain non-negative and costs remain finite.

        Raises:
            ValueError: If any primary array contains negative values or non-finite costs.
        """
        if bool(np.any(self.demands < 0)):
            raise ValueError("'demands' must be non-negative.")
        if bool(np.any(self.capacities < 0)):
            raise ValueError("'capacities' must be non-negative.")
        if not bool(np.all(np.isfinite(self.costs))) or bool(np.any(self.costs < 0.0)):
            raise ValueError("'costs' must contain finite non-negative values.")

    def _validate_csr(self) -> None:
        """Validate CSR endpoint indices, monotonicity, and target bounds.

        Raises:
            ValueError: If CSR offsets or targets fail structural invariants.
        """
        if int(self.eligibility_offsets[0]) != 0:
            raise ValueError("'eligibility_offsets[0]' must be 0.")
        if int(self.eligibility_offsets[-1]) != int(self.eligibility_ids.size):
            raise ValueError("'eligibility_offsets[-1]' must equal len(eligibility_ids).")
        if self.eligibility_offsets.size > 1 and bool(
            np.any(self.eligibility_offsets[1:] < self.eligibility_offsets[:-1])
        ):
            raise ValueError("'eligibility_offsets' must be non-decreasing.")
        if self.eligibility_ids.size > 0 and int(np.max(self.eligibility_ids)) >= int(
            self.capacities.size
        ):
            raise ValueError("'eligibility_ids' entries must index valid resources.")

    def _validate_v2_tables(self) -> None:
        """Validate lengths, bounds, and domain invariants on all Slice 2 extension tables.

        Raises:
            ValueError: If any Slice 2 table violates entity/resource lengths or domain invariants.
        """
        self._validate_attr_and_cap_tables()
        self._validate_cost_and_rel_tables()

    def _validate_attr_and_cap_tables(self) -> None:
        """Validate attribute columns and extra capacity buffers against counts.

        Raises:
            ValueError: If any attribute or capacity length or non-negativity check fails.
        """
        for name, col in self.entity_attributes:
            if col.size != self.entity_count:
                raise ValueError(f"Entity attribute '{name}' length must equal entity_count.")
        for name, col in self.resource_attributes:
            if col.size != self.resource_count:
                raise ValueError(f"Resource attribute '{name}' length must equal resource_count.")
        self._validate_extra_capacities()

    def _validate_extra_capacities(self) -> None:
        """Validate extra resource capacity lengths and non-negativity.

        Raises:
            ValueError: If any extra capacity buffer has wrong length or negative entries.
        """
        for name, cap in self.resource_capacities:
            if cap.size != self.resource_count or bool(np.any(cap < 0)):
                raise ValueError(f"Extra capacity '{name}' must match resource_count and be >= 0.")

    def _validate_cost_and_rel_tables(self) -> None:
        """Validate extra cost buffers, CSR relation tables, and interval tables.

        Raises:
            ValueError: If any cost buffer, relation table, or interval table is invalid.
        """
        for name, cost in self.resource_costs:
            if cost.size != self.resource_count:
                raise ValueError(f"Extra cost '{name}' length must match resource_count.")
            if not bool(np.all(np.isfinite(cost))) or bool(np.any(cost < 0.0)):
                raise ValueError(f"Extra cost '{name}' entries must be finite and >= 0.")
        for _, rel in self.relations:
            rel.validate(self.entity_count, self.resource_count)
        for _, table in self.resource_intervals:
            table.validate(self.resource_count)

    def _freeze_arrays(self) -> None:
        """Mark all owned buffers read-only if still writeable."""
        arrays: list[np.ndarray] = [
            self.demands,
            self.capacities,
            self.eligibility_offsets,
            self.eligibility_ids,
            self.costs,
        ]
        arrays.extend(col for _, col in self.entity_attributes)
        arrays.extend(col for _, col in self.resource_attributes)
        arrays.extend(cap for _, cap in self.resource_capacities)
        arrays.extend(cost for _, cost in self.resource_costs)
        for array in arrays:
            if array.flags.writeable:
                array.setflags(write=False)

    def slot_maps(self) -> dict[str, dict[str, int]]:
        """Build deterministic dense integer slot lookup maps for IR v2 lowering.

        Returns:
            dict[str, dict[str, int]]: Slot mappings keyed by table category.
        """
        caps = {"capacities": 0}
        caps.update({name: index + 1 for index, (name, _) in enumerate(self.resource_capacities)})
        costs = {"costs": 0, "resource_costs": 0}
        costs.update({name: index + 1 for index, (name, _) in enumerate(self.resource_costs)})
        return {
            "entity_attributes": {
                name: index for index, (name, _) in enumerate(self.entity_attributes)
            },
            "resource_attributes": {
                name: index for index, (name, _) in enumerate(self.resource_attributes)
            },
            "capacities": caps,
            "costs": costs,
            "relations": {name: index for index, (name, _) in enumerate(self.relations)},
            "intervals": {name: index for index, (name, _) in enumerate(self.resource_intervals)},
        }

    @staticmethod
    def _int_dict(entries: tuple[tuple[str, np.ndarray], ...]) -> dict[str, list[int]]:
        """Convert named 1-D integer tables into sorted JSON lists for digest hashing.

        Args:
            entries (tuple[tuple[str, np.ndarray], ...]): Named integer arrays.

        Returns:
            dict[str, list[int]]: Mapping of buffer names to integer lists.
        """
        return {name: [int(value) for value in arr.tolist()] for name, arr in entries}

    def _v2_digest_payload(self, capacity_violation_penalty: float | None) -> dict[str, object]:
        """Build JSON-serializable payload fields for Slice 2 extension tables.

        Args:
            capacity_violation_penalty (float | None): Optional overflow penalty.

        Returns:
            dict[str, object]: Extension digest fields.
        """
        return {
            "capacity_violation_penalty": float(capacity_violation_penalty or 0.0),
            "entity_attributes": self._int_dict(self.entity_attributes),
            "resource_attributes": self._int_dict(self.resource_attributes),
            "extra_capacities": self._int_dict(self.resource_capacities),
            "extra_costs": {
                name: [float(v) for v in arr.tolist()] for name, arr in self.resource_costs
            },
            "relations": {name: rel.to_digest_dict() for name, rel in self.relations},
            "resource_intervals": {
                name: table.to_digest_dict() for name, table in self.resource_intervals
            },
        }

    def _base_digest_payload(self, infeasibility_penalty: float) -> dict[str, object]:
        """Serialize core Slice 0/1 buffers into canonical JSON fields for hashing.

        Args:
            infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.

        Returns:
            dict[str, object]: Canonical Slice 0/1 payload mapping.
        """
        return {
            "entity_count": self.entity_count,
            "resource_count": self.resource_count,
            "demands": [int(v) for v in self.demands.tolist()],
            "capacities": [int(v) for v in self.capacities.tolist()],
            "eligibility_offsets": [int(v) for v in self.eligibility_offsets.tolist()],
            "eligibility_targets": [int(v) for v in self.eligibility_ids.tolist()],
            "resource_costs": [float(v) for v in self.costs.tolist()],
            "infeasibility_penalty": float(infeasibility_penalty),
        }

    def _attach_v2_digest(
        self, payload: dict[str, object], capacity_violation_penalty: float | None
    ) -> None:
        """Append Slice 2 extension digest fields only when extensions or overflow penalty apply.

        Args:
            payload (dict[str, object]): Base Slice 0/1 JSON payload dictionary updated in place.
            capacity_violation_penalty (float | None): Optional overflow penalty.
        """
        if self.has_extensions or capacity_violation_penalty is not None:
            payload.update(self._v2_digest_payload(capacity_violation_penalty))

    def digest(
        self,
        infeasibility_penalty: float = DEFAULT_INFEASIBILITY_PENALTY,
        capacity_violation_penalty: float | None = None,
    ) -> str:
        """Compute canonical SHA-256 hex digest matching Slice 0/1 and optional v2 extensions.

        Args:
            infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.
            capacity_violation_penalty (float | None): Optional penalty per unit overflow.

        Returns:
            str: Lowercase hexadecimal SHA-256 digest.
        """
        payload = self._base_digest_payload(infeasibility_penalty)
        self._attach_v2_digest(payload, capacity_violation_penalty)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _v2_native_payload(self, capacity_violation_penalty: float) -> dict[str, object]:
        """Build PyO3-transfer dictionary entries for Slice 2 extension buffers.

        Args:
            capacity_violation_penalty (float): Non-negative finite overflow penalty.

        Returns:
            dict[str, object]: Native buffer entries merged into `to_native_dict`.
        """
        return {
            "capacity_violation_penalty": float(capacity_violation_penalty),
            "entity_attributes": [arr for _, arr in self.entity_attributes],
            "resource_attributes": [arr for _, arr in self.resource_attributes],
            "extra_capacities": [arr for _, arr in self.resource_capacities],
            "extra_costs": [arr for _, arr in self.resource_costs],
            "relations": [rel.to_native_dict() for _, rel in self.relations],
            "intervals": [table.to_native_dict() for _, table in self.resource_intervals],
        }

    def to_native_dict(
        self,
        infeasibility_penalty: float,
        capacity_violation_penalty: float = 0.0,
    ) -> dict[str, object]:
        """Build the numeric buffer mapping transferred once to Rust via PyO3.

        Args:
            infeasibility_penalty (float): Non-negative finite infeasibility penalty.
            capacity_violation_penalty (float): Non-negative finite overflow penalty.

        Returns:
            dict[str, object]: Typed buffer dictionary matching `CompiledDecoderProblem`.
        """
        payload: dict[str, object] = {
            "entity_count": self.entity_count,
            "resource_count": self.resource_count,
            "demands": self.demands,
            "capacities": self.capacities,
            "eligibility_offsets": self.eligibility_offsets,
            "eligibility_targets": self.eligibility_ids,
            "resource_costs": self.costs,
            "infeasibility_penalty": float(infeasibility_penalty),
        }
        if self.has_extensions or capacity_violation_penalty != 0.0:
            payload.update(self._v2_native_payload(capacity_violation_penalty))
        return payload
