"""IR validation for version 1 and 2 declarative decoders.

Objective:
- Enforce structural, version-boundary, predicate, capacity-limit, DAG topological, and
  canonical digest invariants on `DecoderIR` prior to slot lowering.

Technical approach:
- Centralize validation checks inside `IRValidator` with bounded helper methods so every
  method keeps cyclomatic complexity <= 7.
- Preserve strict IR v1 backward compatibility while validating v2 filters, groups, splits,
  and composite cost specs.

Flow (pseudocode):
1. Check schema version, entity/resource counts, and contiguous `KeySliceSpec` layout.
2. Step sequentially through operations via `_DagTrace` checking inputs, buffers, and predicates.
3. Verify terminal `result_id` and canonical `DecoderData.digest(...)`.

Important criteria:
- Schema version 1 rejects v2 extensions, soft capacity, filter/group/split ops, and composite cost.
- `max_groups` and `max_splits` buffers are rejected if any resource cap is `< 1`.

Inputs/Outputs:
- Input: `DecoderIR` and bound `DecoderData`.
- Output: Validated terminal `ReduceCostOp`.
"""

from __future__ import annotations

import numpy as np
from . import ir as ir_mod
from .coerce import validate_penalty
from .data import COST_COMPOSITE
from .data import DecoderData
from .data import validate_infeasibility_penalty
from .predicate_lower import validate_predicate_atoms
from .predicates import CapacityFitsPredicate
from dataclasses import dataclass

_ELIGIBILITY_NAMES = ("eligibility", "eligibility_csr")
_PRIMARY_COSTS = ("costs", "resource_costs")


@dataclass(slots=True)
class _DagTrace:
    """Mutable DAG symbol table maintained while validating operations in order.

    Responsibilities:
    - Track produced operation symbol kinds, active order/assignment streams, and split usage.

    Attributes:
        produced (dict[str, str]): Mapping from operation ID to output type tag.
        last_order (str | None): Most recently produced `SortEntitiesOp` identifier.
        last_result (str | None): Most recently produced assignment, group, or split ID.
        has_splits (bool): True once `SplitByCapacityOp` has run upstream of reduction.
        final_reduce (ir_mod.ReduceCostOp | None): Terminal validated `ReduceCostOp`.
    """

    produced: dict[str, str]
    last_order: str | None = None
    last_result: str | None = None
    has_splits: bool = False
    final_reduce: ir_mod.ReduceCostOp | None = None


class IRValidator:
    """Validate `DecoderIR` invariants against `DecoderData` and lower to Rust plan dicts.

    Responsibilities:
    - Verify schema version boundaries, key-slice layout, operation DAG typing, and digests.
    - Lower validated IR nodes into dense slot dictionaries consumed by `decoder_parse.rs`.

    Attributes:
        ir (ir_mod.DecoderIR): IR plan being validated or lowered.
        data (DecoderData): Immutable instance data bound to `ir`.
        maps (dict[str, dict[str, int]]): Dense slot lookup tables from `data.slot_maps()`.
    """

    def __init__(self, ir: ir_mod.DecoderIR, data: DecoderData) -> None:
        """Bind validator state to `(ir, data)` after checking `data` is a `DecoderData`.

        Args:
            ir (ir_mod.DecoderIR): Intermediate representation document.
            data (DecoderData): Bound instance container.

        Raises:
            ValueError: If `data` is not a `DecoderData` instance.
        """
        if not isinstance(data, DecoderData):
            raise ValueError("'data' must be a DecoderData instance.")
        self.ir = ir
        self.data = data
        self.maps = data.slot_maps()

    def validate(self) -> ir_mod.ReduceCostOp:
        """Validate full IR header, key layout, operations, and canonical digest.

        Returns:
            ir_mod.ReduceCostOp: Terminal validated `ReduceCostOp`.

        Raises:
            ValueError: If any schema, layout, operation, predicate, or digest check fails.
        """
        if self.ir.schema_version not in ir_mod.SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported IR schema_version {self.ir.schema_version}; "
                f"expected one of {ir_mod.SUPPORTED_SCHEMA_VERSIONS}."
            )
        self.data.validate()
        if self.ir.schema_version == ir_mod.IR_SCHEMA_VERSION and self.data.has_extensions:
            raise ValueError("IR schema_version 1 cannot be used with Slice 2 extension tables.")
        self._validate_entity_sets()
        slice_map = self._validate_key_slices()
        return self._validate_operations(slice_map)

    def _validate_entity_sets(self) -> None:
        """Verify declared entity and resource set counts match `data`.

        Raises:
            ValueError: If `entities` mismatches, duplicates exist, or unknown sets are declared.
        """
        seen: dict[str, int] = {}
        for name, size in self.ir.entity_sets:
            if name in seen:
                raise ValueError(f"Duplicate entity set {name!r}.")
            seen[name] = size
        if seen.get("entities") != self.data.entity_count:
            raise ValueError(
                f"Entity set 'entities' count {seen.get('entities')} does not match "
                f"len(demands) ({self.data.entity_count})."
            )
        if "resources" in seen and seen["resources"] != self.data.resource_count:
            raise ValueError(
                f"Entity set 'resources' count {seen['resources']} does not match "
                f"len(capacities) ({self.data.resource_count})."
            )
        unknown = set(seen) - {"entities", "resources"}
        if unknown:
            raise ValueError(f"Unsupported entity sets {sorted(unknown)!r}.")

    def _validate_key_slices(self) -> dict[str, ir_mod.KeySliceSpec]:
        """Validate contiguous non-overlapping key slices summing to `key_dimension`.

        Returns:
            dict[str, ir_mod.KeySliceSpec]: Slice mapping keyed by slice name.

        Raises:
            ValueError: If key dimension or slice bounds are invalid.
        """
        if type(self.ir.key_dimension) is not int or self.ir.key_dimension <= 0:
            raise ValueError("'key_dimension' must be a positive integer.")
        if not self.ir.key_slices:
            raise ValueError("'key_slices' must not be empty.")
        mapping: dict[str, ir_mod.KeySliceSpec] = {}
        expected_offset = 0
        for item in self.ir.key_slices:
            expected_offset = self._check_slice_spec(item, expected_offset, mapping)
        if expected_offset != self.ir.key_dimension:
            raise ValueError(
                f"Key slices sum to {expected_offset}, "
                f"expected key_dimension {self.ir.key_dimension}."
            )
        return mapping

    @staticmethod
    def _check_slice_spec(
        item: ir_mod.KeySliceSpec,
        expected_offset: int,
        mapping: dict[str, ir_mod.KeySliceSpec],
    ) -> int:
        """Check one `KeySliceSpec` against expected offset and uniqueness.

        Args:
            item (ir_mod.KeySliceSpec): Candidate slice spec.
            expected_offset (int): Expected start offset.
            mapping (dict[str, ir_mod.KeySliceSpec]): Accumulated slice map.

        Returns:
            int: Next contiguous expected offset.

        Raises:
            ValueError: If slice name, offset, or length is invalid.
        """
        if not item.name or item.name in mapping:
            raise ValueError(f"Invalid or duplicate key slice name {item.name!r}.")
        if item.length <= 0 or item.offset != expected_offset:
            raise ValueError(
                f"Key slice {item.name!r} has invalid offset/length ({item.offset}, {item.length})."
            )
        mapping[item.name] = item
        return expected_offset + item.length

    def _validate_operations(
        self, slice_map: dict[str, ir_mod.KeySliceSpec]
    ) -> ir_mod.ReduceCostOp:
        """Validate operation sequence typing, final result reference, and digest.

        Args:
            slice_map (dict[str, ir_mod.KeySliceSpec]): Validated key-slice map.

        Returns:
            ir_mod.ReduceCostOp: Terminal validated reduction operation.

        Raises:
            ValueError: If DAG typing, result ID, or digest check fails.
        """
        if not self.ir.operations:
            raise ValueError("'operations' must not be empty.")
        trace = _DagTrace(produced={})
        for op in self.ir.operations:
            self._step_operation(op, slice_map, trace)
        if trace.final_reduce is None or self.ir.result_id != trace.final_reduce.id:
            raise ValueError(
                f"IR result_id {self.ir.result_id!r} must reference the final ReduceCostOp."
            )
        cap_penalty = (
            None
            if self.ir.schema_version == ir_mod.IR_SCHEMA_VERSION
            else trace.final_reduce.capacity_violation_penalty
        )
        expected = self.data.digest(trace.final_reduce.infeasibility_penalty, cap_penalty)
        if self.ir.instance_digest != expected:
            raise ValueError("IR instance_digest does not match bound DecoderData.")
        return trace.final_reduce

    def _step_operation(
        self,
        op: ir_mod.DecoderOperation,
        slice_map: dict[str, ir_mod.KeySliceSpec],
        trace: _DagTrace,
    ) -> None:
        """Dispatch single-operation DAG validation.

        Args:
            op (ir_mod.DecoderOperation): Current IR node.
            slice_map (dict[str, ir_mod.KeySliceSpec]): Validated key slices.
            trace (_DagTrace): Mutable symbol and producer state.

        Raises:
            ValueError: If operation ID duplicates or operation fails type checks.
        """
        if not op.id or op.id in trace.produced:
            raise ValueError(f"Operation id {op.id!r} must be nonempty and unique.")
        if isinstance(op, ir_mod.SortEntitiesOp):
            trace.last_order = self._check_sort(op, slice_map, trace.produced)
            return
        if isinstance(op, ir_mod.FilterCandidatesOp):
            self._check_filter(op, trace.produced)
            return
        self._step_tail_operation(op, trace)

    def _step_tail_operation(self, op: ir_mod.DecoderOperation, trace: _DagTrace) -> None:
        """Dispatch assignment, group, split, and reduction DAG validation.

        Args:
            op (ir_mod.DecoderOperation): Post-sort IR node.
            trace (_DagTrace): Mutable symbol and producer state.

        Raises:
            ValueError: If operation type is unknown or fails validation.
        """
        if isinstance(op, ir_mod.AssignFirstFeasibleOp):
            trace.last_result = self._check_assign(op, trace)
            return
        if isinstance(op, ir_mod.GroupCompatibleOp):
            trace.last_result = self._check_group(op, trace)
            return
        if isinstance(op, ir_mod.SplitByCapacityOp):
            trace.last_result = self._check_split(op, trace)
            trace.has_splits = True
            return
        if isinstance(op, ir_mod.ReduceCostOp):
            trace.final_reduce = self._check_reduce(op, trace)
            return
        raise ValueError(f"Unsupported IR operation {op!r}.")

    def _require_v2(self, feature: str) -> None:
        """Verify the IR schema version is 2 before allowing Slice 2 features.

        Args:
            feature (str): Human-readable Slice 2 feature name.

        Raises:
            ValueError: If `schema_version` is still 1.
        """
        if self.ir.schema_version == ir_mod.IR_SCHEMA_VERSION:
            raise ValueError(f"{feature} requires IR schema_version 2.")

    def _check_candidates_ref(self, candidates: str, produced: dict[str, str]) -> None:
        """Validate CSR candidates name against primary eligibility or upstream filters.

        Args:
            candidates (str): Buffer name or filter operation ID.
            produced (dict[str, str]): Symbol table of earlier operations.

        Raises:
            ValueError: If candidate reference is unknown or uses filters in IR v1.
        """
        if candidates in _ELIGIBILITY_NAMES:
            return
        if produced.get(candidates) == "candidates":
            self._require_v2("filtered candidate sets")
            return
        raise ValueError(f"Unknown candidates buffer {candidates!r}.")

    def _check_capacity_name(self, name: str, require_positive: bool = False) -> None:
        """Verify capacity buffer exists in `data` and optionally check every entry is `>= 1`.

        Args:
            name (str): Capacity buffer name.
            require_positive (bool): Require all elements `>= 1` (for `max_groups`/`max_splits`).

        Raises:
            ValueError: If capacity buffer is unknown or contains values `< 1`.
        """
        slot = self.maps["capacities"].get(name)
        if slot is None:
            raise ValueError(f"Unknown capacity buffer {name!r}.")
        if slot > 0:
            self._require_v2(f"extra capacity buffer {name!r}")
        if require_positive:
            arr = self.data.capacities if slot == 0 else self.data.resource_capacities[slot - 1][1]
            if bool(np.any(arr < 1)):
                raise ValueError(f"Capacity bound buffer {name!r} entries must all be >= 1.")

    def _check_sort(
        self,
        op: ir_mod.SortEntitiesOp,
        slice_map: dict[str, ir_mod.KeySliceSpec],
        produced: dict[str, str],
    ) -> str:
        """Validate `SortEntitiesOp` node and record `entity_order` output.

        Args:
            op (ir_mod.SortEntitiesOp): Sort operation node.
            slice_map (dict[str, ir_mod.KeySliceSpec]): Key slice lookup.
            produced (dict[str, str]): Output kind table.

        Returns:
            str: Output operation identifier.

        Raises:
            ValueError: If entity set or key slice is invalid.
        """
        if op.entity_set != "entities":
            raise ValueError(f"Unsupported entity_set {op.entity_set!r}; expected 'entities'.")
        if op.key_slice not in slice_map:
            raise ValueError(f"Unknown key_slice {op.key_slice!r}.")
        if slice_map[op.key_slice].length != self.data.entity_count:
            raise ValueError(
                f"Key slice {op.key_slice!r} length {slice_map[op.key_slice].length} "
                f"must equal entity count {self.data.entity_count}."
            )
        produced[op.id] = "entity_order"
        return op.id

    def _check_filter(self, op: ir_mod.FilterCandidatesOp, produced: dict[str, str]) -> None:
        """Validate `FilterCandidatesOp` inputs and filter-context predicates.

        Args:
            op (ir_mod.FilterCandidatesOp): Candidate-filtering operation node.
            produced (dict[str, str]): Output kind table.

        Raises:
            ValueError: If schema is v1, source is invalid, or predicates fail checks.
        """
        self._require_v2("filter_candidates")
        if op.entity_set != "entities":
            raise ValueError(f"Unsupported entity_set {op.entity_set!r}; expected 'entities'.")
        if op.source_id is not None and produced.get(op.source_id) != "candidates":
            raise ValueError(
                f"FilterCandidatesOp source {op.source_id!r} must reference an earlier filter."
            )
        if not op.predicates:
            raise ValueError("FilterCandidatesOp requires at least one predicate.")
        validate_predicate_atoms(op.predicates, self.data, "filter")
        produced[op.id] = "candidates"

    def _check_assign(self, op: ir_mod.AssignFirstFeasibleOp, trace: _DagTrace) -> str:
        """Validate `AssignFirstFeasibleOp` upstream order, policy, and buffers.

        Args:
            op (ir_mod.AssignFirstFeasibleOp): Assignment operation node.
            trace (_DagTrace): Active DAG trace state.

        Returns:
            str: Output operation identifier.

        Raises:
            ValueError: If order, policy, candidates, capacity, or demand fails checks.
        """
        if trace.produced.get(op.order_id) != "entity_order" or op.order_id != trace.last_order:
            raise ValueError(
                f"AssignFirstFeasibleOp requires active entity order, got {op.order_id!r}."
            )
        if op.policy not in ir_mod.VALID_ASSIGN_POLICIES:
            raise ValueError(f"Unsupported assignment policy {op.policy!r}.")
        if op.policy == ir_mod.POLICY_FIRST_FEASIBLE_SOFT_CAPACITY:
            self._require_v2("first_feasible_soft_capacity")
        self._check_candidates_ref(op.candidates, trace.produced)
        self._check_capacity_name(op.capacity)
        if op.demand != "demands":
            raise ValueError(f"Unsupported demand buffer {op.demand!r}; expected 'demands'.")
        trace.produced[op.id] = "assignments"
        return op.id

    def _check_group(self, op: ir_mod.GroupCompatibleOp, trace: _DagTrace) -> str:
        """Validate `GroupCompatibleOp` upstream order, capacities, and group predicates.

        Args:
            op (ir_mod.GroupCompatibleOp): Compatible-grouping operation node.
            trace (_DagTrace): Active DAG trace state.

        Returns:
            str: Output operation identifier.

        Raises:
            ValueError: If inputs, bounds, overflow flags, or predicates fail validation.
        """
        self._require_v2("group_compatible")
        if trace.produced.get(op.order_id) != "entity_order" or op.order_id != trace.last_order:
            raise ValueError(
                f"GroupCompatibleOp requires active entity order, got {op.order_id!r}."
            )
        self._check_candidates_ref(op.candidates, trace.produced)
        self._check_group_buffers(op)
        validate_predicate_atoms(op.predicates, self.data, "group")
        if op.allow_capacity_overflow and any(
            isinstance(atom, CapacityFitsPredicate) for atom in op.predicates
        ):
            raise ValueError(
                "allow_capacity_overflow=True contradicts an explicit capacity_fits predicate."
            )
        trace.produced[op.id] = "groups"
        return op.id

    def _check_group_buffers(self, op: ir_mod.GroupCompatibleOp) -> None:
        """Validate boolean overflow flag, capacity, demand, and `max_groups` buffers.

        Args:
            op (ir_mod.GroupCompatibleOp): Grouping operation node.

        Raises:
            ValueError: If overflow flag, demand name, capacity, or max_groups is invalid.
        """
        if type(op.allow_capacity_overflow) is not bool:
            raise ValueError("'allow_capacity_overflow' must be a boolean.")
        self._check_capacity_name(op.capacity)
        if op.demand != "demands":
            raise ValueError(f"Unsupported demand buffer {op.demand!r}; expected 'demands'.")
        if op.max_groups is not None:
            self._check_capacity_name(op.max_groups)

    def _check_split(self, op: ir_mod.SplitByCapacityOp, trace: _DagTrace) -> str:
        """Validate `SplitByCapacityOp` upstream groups, sub-capacity, and split bounds.

        Args:
            op (ir_mod.SplitByCapacityOp): Capacity-splitting operation node.
            trace (_DagTrace): Active DAG trace state.

        Returns:
            str: Output operation identifier.

        Raises:
            ValueError: If upstream stream is not active `groups` or capacity bounds fail.
        """
        self._require_v2("split_by_capacity")
        if trace.produced.get(op.groups_id) != "groups" or op.groups_id != trace.last_result:
            raise ValueError(
                f"SplitByCapacityOp requires active groups stream, got {op.groups_id!r}."
            )
        self._check_capacity_name(op.sub_capacity)
        if op.max_splits is not None:
            self._check_capacity_name(op.max_splits, require_positive=True)
        trace.produced[op.id] = "splits"
        return op.id

    def _check_cost_name(self, name: str | None) -> None:
        """Verify optional cost buffer name exists in `data.slot_maps()['costs']`.

        Args:
            name (str | None): Cost buffer name or None.

        Raises:
            ValueError: If non-None buffer is missing or used outside v2.
        """
        if name is None:
            return
        if name not in self.maps["costs"]:
            raise ValueError(f"Unknown costs buffer {name!r}.")
        if name not in _PRIMARY_COSTS:
            self._require_v2(f"extra cost buffer {name!r}")

    def _check_reduce(self, op: ir_mod.ReduceCostOp, trace: _DagTrace) -> ir_mod.ReduceCostOp:
        """Validate `ReduceCostOp` upstream stream, cost mode, and penalty fields.

        Args:
            op (ir_mod.ReduceCostOp): Cost-reduction operation node.
            trace (_DagTrace): Active DAG trace state.

        Returns:
            ir_mod.ReduceCostOp: Validated reduction node.

        Raises:
            ValueError: If upstream stream, cost mode, buffers, or penalties fail checks.
        """
        allowed_kinds = ("assignments", "groups", "splits")
        if (
            trace.produced.get(op.assignments_id) not in allowed_kinds
            or op.assignments_id != trace.last_result
        ):
            raise ValueError(
                "ReduceCostOp requires active assignments/groups/splits stream, "
                f"got {op.assignments_id!r}."
            )
        if op.cost_mode not in ir_mod.VALID_REDUCE_COST_MODES:
            raise ValueError(f"Unsupported cost_mode {op.cost_mode!r}.")
        validate_infeasibility_penalty(op.infeasibility_penalty)
        validate_penalty(op.capacity_violation_penalty, "capacity_violation_penalty")
        self._check_reduce_mode_details(op, trace)
        trace.produced[op.id] = "score"
        return op

    def _check_reduce_mode_details(self, op: ir_mod.ReduceCostOp, trace: _DagTrace) -> None:
        """Validate version rules and named cost buffers for `ReduceCostOp`.

        Args:
            op (ir_mod.ReduceCostOp): Cost-reduction operation node.
            trace (_DagTrace): Active DAG trace state.

        Raises:
            ValueError: If mode or buffers violate v1/v2 or split rules.
        """
        if (
            self.ir.schema_version == ir_mod.IR_SCHEMA_VERSION
            and op.capacity_violation_penalty != 0.0
        ):
            raise ValueError("capacity_violation_penalty requires IR schema_version 2.")
        if op.cost_mode == COST_COMPOSITE:
            self._check_composite_costs(op, trace.has_splits)
            return
        if op.costs not in _PRIMARY_COSTS:
            raise ValueError(
                f"Scalar cost_mode {op.cost_mode!r} supports only {_PRIMARY_COSTS}, "
                f"got {op.costs!r}; use CostSpec(mode='composite') for extra cost buffers."
            )

    def _check_composite_costs(self, op: ir_mod.ReduceCostOp, has_splits: bool) -> None:
        """Validate composite cost buffers against `data` and upstream splits.

        Args:
            op (ir_mod.ReduceCostOp): Composite `ReduceCostOp` node.
            has_splits (bool): True when an upstream `SplitByCapacityOp` exists.

        Raises:
            ValueError: If schema is v1, no buffer is set, splits are missing, or buffer missing.
        """
        self._require_v2("composite cost_mode")
        if not any((op.per_assignment_costs, op.activation_costs, op.split_activation_costs)):
            raise ValueError("Composite ReduceCostOp requires at least one cost buffer.")
        if op.split_activation_costs is not None and not has_splits:
            raise ValueError("split_activation costs require an upstream split_by_capacity.")
        for buf in (op.per_assignment_costs, op.activation_costs, op.split_activation_costs):
            self._check_cost_name(buf)


def validate_ir(ir: ir_mod.DecoderIR, data: DecoderData) -> ir_mod.ReduceCostOp:
    """Validate `ir` against `data` and return the final `ReduceCostOp` node.

    Args:
        ir (ir_mod.DecoderIR): IR document to validate.
        data (DecoderData): Immutable instance data bound to `ir`.

    Returns:
        ir_mod.ReduceCostOp: Terminal validated reduction node.

    Raises:
        ValueError: If any validation check fails.
    """
    return IRValidator(ir, data).validate()
