"""Typed intermediate representation and DAG validator for declarative decoders.

Objective:
- Represent versioned decoder plans (`IR_SCHEMA_VERSION = 1`), key-slice layouts, and typed
  operations before one-time lowering to Rust.

Technical approach:
- Validate schema version, entity-set cardinalities, contiguous non-overlapping key slices,
  topological operation typing, and bound instance digests inside `DecoderIR`.

Flow (pseudocode):
1. Construct `KeySliceSpec` and typed operation nodes (`SortEntitiesOp`,
   `AssignFirstFeasibleOp`, `ReduceCostOp`).
2. Validate `DecoderIR` against an immutable `DecoderData` instance.
3. Lower validated nodes into dense integer slots via `to_native_plan()`.

Important criteria:
- Unsupported schema versions, operations, policies, or cost modes fail explicitly with
  `ValueError`.
- No silent Python fallback or unvalidated slot references are permitted.

Inputs/Outputs:
- Input: `DecoderData` and typed IR v1 node descriptors.
- Output: Validated `DecoderIR`, inspectable JSON dict, and native slot plan dict.
"""

from __future__ import annotations

from .data import VALID_COST_MODES
from .data import DecoderData
from .data import validate_infeasibility_penalty
from dataclasses import dataclass

IR_SCHEMA_VERSION = 1
VALID_ASSIGN_POLICIES = ("first_feasible",)


@dataclass(frozen=True, slots=True)
class KeySliceSpec:
    """Named contiguous slice inside the chromosome random-key vector.

    Responsibilities:
    - Record slice name, zero-based offset, and positive coordinate length.

    Attributes:
        name (str): Symbolic key slice identifier.
        offset (int): Zero-based starting index in the chromosome.
        length (int): Positive number of random keys covered by this slice.
    """

    name: str
    offset: int
    length: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable mapping describing this key slice.

        Returns:
            dict[str, object]: Dictionary with `name`, `offset`, and `length`.
        """
        return {"name": self.name, "offset": self.offset, "length": self.length}


@dataclass(frozen=True, slots=True)
class SortEntitiesOp:
    """IR node sorting an entity set deterministically by `(key, entity_id)`.

    Responsibilities:
    - Bind an entity set and a named random-key slice to an output order identifier.

    Attributes:
        id (str): Unique symbolic output identifier produced by this operation.
        entity_set (str): Target entity set name (`entities`).
        key_slice (str): Key slice name supplying entity priority coordinates.
    """

    id: str
    entity_set: str
    key_slice: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable IR representation of this operation.

        Returns:
            dict[str, object]: Operation dictionary for schema version 1.
        """
        return {
            "id": self.id,
            "op": "sort_entities",
            "entity_set": self.entity_set,
            "key_slice": self.key_slice,
        }


@dataclass(frozen=True, slots=True)
class AssignFirstFeasibleOp:
    """IR node greedily assigning ordered entities to first-feasible CSR candidates.

    Responsibilities:
    - Connect an entity-order input with CSR eligibility, demand, and capacity buffers.

    Attributes:
        id (str): Unique symbolic output identifier produced by this operation.
        order_id (str): Upstream `SortEntitiesOp` identifier.
        candidates (str): CSR candidate eligibility buffer name.
        policy (str): Assignment policy (`first_feasible`).
        capacity (str): Resource capacity buffer name.
        demand (str): Entity demand buffer name.
    """

    id: str
    order_id: str
    candidates: str
    policy: str
    capacity: str
    demand: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable IR representation of this operation.

        Returns:
            dict[str, object]: Operation dictionary for schema version 1.
        """
        return {
            "id": self.id,
            "op": "assign_first_feasible",
            "order": self.order_id,
            "candidates": self.candidates,
            "policy": self.policy,
            "capacity": self.capacity,
            "demand": self.demand,
        }


@dataclass(frozen=True, slots=True)
class ReduceCostOp:
    """IR node reducing assignments to objective value and penalized search score.

    Responsibilities:
    - Specify cost buffer, cost semantics, and infeasibility penalty for final scoring.

    Attributes:
        id (str): Unique symbolic output identifier produced by this operation.
        assignments_id (str): Upstream `AssignFirstFeasibleOp` identifier.
        costs (str): Resource cost buffer name.
        cost_mode (str): Cost accumulation semantics (`per_assignment` or `fixed_activation`).
        infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.
    """

    id: str
    assignments_id: str
    costs: str
    cost_mode: str
    infeasibility_penalty: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable IR representation of this operation.

        Returns:
            dict[str, object]: Operation dictionary for schema version 1.
        """
        return {
            "id": self.id,
            "op": "reduce_cost",
            "assignments": self.assignments_id,
            "costs": self.costs,
            "cost_mode": self.cost_mode,
            "infeasibility_penalty": self.infeasibility_penalty,
        }


DecoderOperation = SortEntitiesOp | AssignFirstFeasibleOp | ReduceCostOp


@dataclass(slots=True)
class _DagTrace:
    """Mutable state used while validating a `DecoderIR` operation sequence.

    Responsibilities:
    - Track produced symbol kinds and active upstream order/assignment/reduction nodes.

    Attributes:
        produced (dict[str, str]): Symbol table mapping operation IDs to value kinds.
        last_order (str | None): Most recently validated `SortEntitiesOp` ID.
        last_assign (str | None): Most recently validated `AssignFirstFeasibleOp` ID.
        final_reduce (ReduceCostOp | None): Most recently validated `ReduceCostOp` node.
    """

    produced: dict[str, str]
    last_order: str | None = None
    last_assign: str | None = None
    final_reduce: ReduceCostOp | None = None


@dataclass(frozen=True, slots=True)
class DecoderIR:
    """Validated versioned intermediate representation of a declarative decoder.

    Responsibilities:
    - Hold immutable schema version, instance digest, key slices, operations, and result ID.
    - Enforce schema, domain, key-layout, and topological DAG invariants before execution.
    - Lower into dense slot-indexed dictionaries consumed once by Rust.

    Attributes:
        schema_version (int): IR schema version (pinned to `1`).
        instance_digest (str): SHA-256 hex digest of bound instance buffers.
        entity_sets (tuple[tuple[str, int], ...]): Declared entity/resource set sizes.
        key_slices (tuple[KeySliceSpec, ...]): Non-overlapping partition of `0..key_dimension`.
        operations (tuple[DecoderOperation, ...]): Deterministic topological IR DAG nodes.
        result_id (str): Final `ReduceCostOp` identifier returned by the decoder.
        key_dimension (int): Total length of the random-key chromosome.
    """

    schema_version: int
    instance_digest: str
    entity_sets: tuple[tuple[str, int], ...]
    key_slices: tuple[KeySliceSpec, ...]
    operations: tuple[DecoderOperation, ...]
    result_id: str
    key_dimension: int

    def validate(self, data: DecoderData) -> ReduceCostOp:
        """Validate schema version, entity sets, key slices, and operation DAG against `data`.

        Args:
            data (DecoderData): Immutable instance arrays bound to this IR.

        Returns:
            ReduceCostOp: Final reduction node referenced by `result_id`.

        Raises:
            ValueError: If any IR field, version, operation, or buffer reference is invalid.
        """
        if self.schema_version != IR_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported IR schema_version {self.schema_version}; "
                f"expected {IR_SCHEMA_VERSION}."
            )
        if not isinstance(data, DecoderData):
            raise ValueError("'data' must be a DecoderData instance.")
        data.validate()
        self._validate_entity_sets(data)
        slice_map = self._validate_key_slices()
        return self._validate_operations(data, slice_map)

    def _validate_entity_sets(self, data: DecoderData) -> None:
        """Verify declared entity and resource counts match `data`.

        Args:
            data (DecoderData): Bound instance data.

        Raises:
            ValueError: If `entity_sets` omits `entities`, duplicates keys, or mismatches `data`.
        """
        seen: dict[str, int] = {}
        for name, size in self.entity_sets:
            if name in seen:
                raise ValueError(f"Duplicate entity set {name!r}.")
            seen[name] = size
        if seen.get("entities") != data.entity_count:
            raise ValueError(
                f"Entity set 'entities' count {seen.get('entities')} does not match "
                f"len(demands) ({data.entity_count})."
            )
        if "resources" in seen and seen["resources"] != data.resource_count:
            raise ValueError(
                f"Entity set 'resources' count {seen['resources']} does not match "
                f"len(capacities) ({data.resource_count})."
            )
        unknown = set(seen) - {"entities", "resources"}
        if unknown:
            raise ValueError(f"Unsupported entity sets {sorted(unknown)!r} in IR v1.")

    def _validate_key_slices(self) -> dict[str, KeySliceSpec]:
        """Validate contiguous non-overlapping key slices summing to `key_dimension`.

        Returns:
            dict[str, KeySliceSpec]: Lookup from key slice name to specification.

        Raises:
            ValueError: If key slices are empty, duplicated, gapped, or wrong length.
        """
        if type(self.key_dimension) is not int or self.key_dimension <= 0:
            raise ValueError("'key_dimension' must be a positive integer.")
        if not self.key_slices:
            raise ValueError("'key_slices' must not be empty.")
        mapping: dict[str, KeySliceSpec] = {}
        expected_offset = 0
        for item in self.key_slices:
            expected_offset = self._check_slice_spec(item, expected_offset, mapping)
        if expected_offset != self.key_dimension:
            raise ValueError(
                f"Key slices sum to {expected_offset}, expected key_dimension {self.key_dimension}."
            )
        return mapping

    @staticmethod
    def _check_slice_spec(
        item: KeySliceSpec,
        expected_offset: int,
        mapping: dict[str, KeySliceSpec],
    ) -> int:
        """Validate one key slice specification and return the next expected offset.

        Args:
            item (KeySliceSpec): Candidate chromosome key slice.
            expected_offset (int): Expected starting offset for this slice.
            mapping (dict[str, KeySliceSpec]): Lookup updated with `item.name`.

        Returns:
            int: Next contiguous offset (`expected_offset + item.length`).

        Raises:
            ValueError: If name is empty/duplicate or offset/length are invalid.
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
        self, data: DecoderData, slice_map: dict[str, KeySliceSpec]
    ) -> ReduceCostOp:
        """Type-check topological DAG nodes and verify final `result_id`.

        Args:
            data (DecoderData): Bound instance data.
            slice_map (dict[str, KeySliceSpec]): Validated chromosome slice map.

        Returns:
            ReduceCostOp: Final reduction operation referenced by `result_id`.

        Raises:
            ValueError: If operations are empty, cyclic, mistyped, or unsupported.
        """
        if not self.operations:
            raise ValueError("'operations' must not be empty.")
        trace = _DagTrace(produced={})
        for op in self.operations:
            self._step_operation(op, data, slice_map, trace)
        if trace.final_reduce is None or self.result_id != trace.final_reduce.id:
            raise ValueError(
                f"IR result_id {self.result_id!r} must reference the final ReduceCostOp."
            )
        expected_digest = data.digest(trace.final_reduce.infeasibility_penalty)
        if self.instance_digest != expected_digest:
            raise ValueError("IR instance_digest does not match bound DecoderData.")
        return trace.final_reduce

    def _step_operation(
        self,
        op: DecoderOperation,
        data: DecoderData,
        slice_map: dict[str, KeySliceSpec],
        trace: _DagTrace,
    ) -> None:
        """Validate one operation node and update topological trace state.

        Args:
            op (DecoderOperation): Current IR operation node.
            data (DecoderData): Bound instance data.
            slice_map (dict[str, KeySliceSpec]): Validated chromosome slice map.
            trace (_DagTrace): Mutable symbol and producer tracking state.

        Raises:
            ValueError: If the operation ID, operands, or type are invalid.
        """
        if not op.id or op.id in trace.produced:
            raise ValueError(f"Operation id {op.id!r} must be nonempty and unique.")
        if isinstance(op, SortEntitiesOp):
            trace.last_order = self._check_sort(op, data, slice_map, trace.produced)
            return
        if isinstance(op, AssignFirstFeasibleOp):
            trace.last_assign = self._check_assign(op, trace.last_order, trace.produced)
            return
        if isinstance(op, ReduceCostOp):
            trace.final_reduce = self._check_reduce(op, trace.last_assign, trace.produced)
            return
        raise ValueError(f"Unsupported IR operation {op!r}.")

    @staticmethod
    def _check_sort(
        op: SortEntitiesOp,
        data: DecoderData,
        slice_map: dict[str, KeySliceSpec],
        produced: dict[str, str],
    ) -> str:
        """Validate one `SortEntitiesOp` node and record its produced slot type.

        Args:
            op (SortEntitiesOp): Sort operation node.
            data (DecoderData): Bound instance data.
            slice_map (dict[str, KeySliceSpec]): Validated key slice definitions.
            produced (dict[str, str]): Symbol table mapping operation IDs to kinds.

        Returns:
            str: Output identifier of the validated sort operation.

        Raises:
            ValueError: If entity set or key slice fails validation.
        """
        if op.entity_set != "entities":
            raise ValueError(f"Unsupported entity_set {op.entity_set!r}; expected 'entities'.")
        if op.key_slice not in slice_map:
            raise ValueError(f"Unknown key_slice {op.key_slice!r}.")
        if slice_map[op.key_slice].length != data.entity_count:
            raise ValueError(
                f"Key slice {op.key_slice!r} length {slice_map[op.key_slice].length} "
                f"must equal entity count {data.entity_count}."
            )
        produced[op.id] = "entity_order"
        return op.id

    @staticmethod
    def _check_assign(
        op: AssignFirstFeasibleOp,
        last_order: str | None,
        produced: dict[str, str],
    ) -> str:
        """Validate one `AssignFirstFeasibleOp` node and record its output type.

        Args:
            op (AssignFirstFeasibleOp): Assignment operation node.
            last_order (str | None): Most recently produced entity order ID.
            produced (dict[str, str]): Symbol table mapping operation IDs to kinds.

        Returns:
            str: Output identifier of the validated assignment operation.

        Raises:
            ValueError: If upstream order, policy, or buffer names are invalid.
        """
        if produced.get(op.order_id) != "entity_order" or op.order_id != last_order:
            raise ValueError(
                f"AssignFirstFeasibleOp requires active entity order, got {op.order_id!r}."
            )
        if op.policy not in VALID_ASSIGN_POLICIES:
            raise ValueError(f"Unsupported assignment policy {op.policy!r}.")
        if op.candidates not in ("eligibility", "eligibility_csr"):
            raise ValueError(f"Unknown candidates buffer {op.candidates!r}.")
        if op.capacity != "capacities" or op.demand != "demands":
            raise ValueError(
                f"Expected capacity='capacities' and demand='demands', got "
                f"({op.capacity!r}, {op.demand!r})."
            )
        produced[op.id] = "assignments"
        return op.id

    @staticmethod
    def _check_reduce(
        op: ReduceCostOp,
        last_assign: str | None,
        produced: dict[str, str],
    ) -> ReduceCostOp:
        """Validate one `ReduceCostOp` node and record its output type.

        Args:
            op (ReduceCostOp): Cost-reduction operation node.
            last_assign (str | None): Most recently produced assignments ID.
            produced (dict[str, str]): Symbol table mapping operation IDs to kinds.

        Returns:
            ReduceCostOp: Validated reduction operation node.

        Raises:
            ValueError: If upstream assignments, cost mode, or penalty fails validation.
        """
        if produced.get(op.assignments_id) != "assignments" or op.assignments_id != last_assign:
            raise ValueError(
                f"ReduceCostOp requires active assignments, got {op.assignments_id!r}."
            )
        if op.costs not in ("costs", "resource_costs"):
            raise ValueError(f"Unknown costs buffer {op.costs!r}.")
        if op.cost_mode not in VALID_COST_MODES:
            raise ValueError(f"Unsupported cost_mode {op.cost_mode!r}.")
        validate_infeasibility_penalty(op.infeasibility_penalty)
        produced[op.id] = "score"
        return op

    def to_dict(self) -> dict[str, object]:
        """Serialize the validated IR into a JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable IR v1 document.
        """
        return {
            "schema_version": self.schema_version,
            "instance_digest": self.instance_digest,
            "key_dimension": self.key_dimension,
            "entity_sets": dict(self.entity_sets),
            "key_slices": [item.to_dict() for item in self.key_slices],
            "operations": [op.to_dict() for op in self.operations],
            "result": self.result_id,
        }

    def to_native_plan(self, data: DecoderData) -> dict[str, object]:
        """Lower validated IR and `data` into dense integer slots for Rust compilation.

        Args:
            data (DecoderData): Bound immutable instance arrays.

        Returns:
            dict[str, object]: Native plan dictionary accepted by `CompiledDecoderProblem`.

        Raises:
            ValueError: If IR validation against `data` fails.
        """
        final_reduce = self.validate(data)
        slice_indices = {spec.name: index for index, spec in enumerate(self.key_slices)}
        op_slots = {op.id: index for index, op in enumerate(self.operations)}
        native_ops: list[dict[str, object]] = []
        for index, op in enumerate(self.operations):
            if isinstance(op, SortEntitiesOp):
                native_ops.append(
                    {
                        "op": "sort_entities",
                        "output": index,
                        "key_slice": slice_indices[op.key_slice],
                    }
                )
            elif isinstance(op, AssignFirstFeasibleOp):
                native_ops.append(
                    {"op": "assign_first_feasible", "output": index, "order": op_slots[op.order_id]}
                )
            else:
                native_ops.append(
                    {
                        "op": "reduce_cost",
                        "output": index,
                        "assignments": op_slots[op.assignments_id],
                        "cost_mode": op.cost_mode,
                    }
                )
        return {
            "schema_version": self.schema_version,
            "instance_digest": self.instance_digest,
            "key_dimension": self.key_dimension,
            "key_slices": [spec.to_dict() for spec in self.key_slices],
            "operations": native_ops,
            "result_slot": op_slots[final_reduce.id],
            "data": data.to_native_dict(final_reduce.infeasibility_penalty),
        }
