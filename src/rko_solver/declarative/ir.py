"""Typed intermediate representation nodes and versioned IR container.

Objective:
- Define immutable schema v1 and v2 IR operation nodes (`KeySliceSpec`, `SortEntitiesOp`,
  `FilterCandidatesOp`, `AssignFirstFeasibleOp`, `GroupCompatibleOp`, `SplitByCapacityOp`,
  `ReduceCostOp`) and `DecoderIR`.

Technical approach:
- Keep schema v1 positional dataclass constructors completely compatible with Slice 1 callers
  while extending IR with typed v2 predicate/group/split/composite-cost nodes.
- Delegate strict DAG validation and dense PyO3 lowering to `.ir_validate` to keep this file
  concise and focused on data model definitions.

Flow (pseudocode):
1. Construct `KeySliceSpec` and typed `DecoderOperation` nodes.
2. Bundle into `DecoderIR` with `schema_version` (`1` or `2`) and `instance_digest`.
3. Call `.validate(data)`, `.to_dict()`, or `.to_native_plan(data)`.

Important criteria:
- Unsupported versions, operations, policies, or invalid slot bindings fail via `.validate`.
- `ReduceCostOp.to_dict()` preserves exact Slice 1 JSON schema when `cost_mode != "composite"`.

Inputs/Outputs:
- Input: Typed operation dataclasses and bound `DecoderData`.
- Output: Validated `DecoderIR`, inspectable dicts, and native PyO3 plan dicts.
"""

from __future__ import annotations

from .data import COST_COMPOSITE
from .data import VALID_COST_MODES
from .data import DecoderData
from .predicates import AtomicPredicate
from dataclasses import dataclass

IR_SCHEMA_VERSION = 1
IR_SCHEMA_VERSION_V2 = 2
SUPPORTED_SCHEMA_VERSIONS = (IR_SCHEMA_VERSION, IR_SCHEMA_VERSION_V2)
POLICY_FIRST_FEASIBLE = "first_feasible"
POLICY_FIRST_FEASIBLE_SOFT_CAPACITY = "first_feasible_soft_capacity"
VALID_ASSIGN_POLICIES = (POLICY_FIRST_FEASIBLE, POLICY_FIRST_FEASIBLE_SOFT_CAPACITY)
VALID_REDUCE_COST_MODES = (*VALID_COST_MODES, COST_COMPOSITE)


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
            dict[str, object]: Inspectable operation dictionary.
        """
        return {
            "id": self.id,
            "op": "sort_entities",
            "entity_set": self.entity_set,
            "key_slice": self.key_slice,
        }


@dataclass(frozen=True, slots=True)
class FilterCandidatesOp:
    """IR v2 node filtering candidate CSR edges with typed native predicates.

    Responsibilities:
    - Compose zero or more atomic predicates over static eligibility or an upstream filter.

    Attributes:
        id (str): Unique symbolic output identifier produced by this operation.
        entity_set (str): Target entity set name (`entities`).
        predicates (tuple[AtomicPredicate, ...]): Flat atomic conjunction predicates.
        source_id (str | None): Optional upstream `FilterCandidatesOp` identifier.
    """

    id: str
    entity_set: str
    predicates: tuple[AtomicPredicate, ...]
    source_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable IR representation of this filter operation.

        Returns:
            dict[str, object]: Inspectable `filter_candidates` dictionary.
        """
        return {
            "id": self.id,
            "op": "filter_candidates",
            "entity_set": self.entity_set,
            "source": self.source_id,
            "predicates": [atom.to_dict() for atom in self.predicates],
        }


@dataclass(frozen=True, slots=True)
class AssignFirstFeasibleOp:
    """IR node greedily assigning ordered entities to first-feasible CSR candidates.

    Responsibilities:
    - Connect an entity-order input with eligibility or filtered CSR, demand, and capacity buffers.

    Attributes:
        id (str): Unique symbolic output identifier produced by this operation.
        order_id (str): Upstream `SortEntitiesOp` identifier.
        candidates (str): CSR eligibility name (`eligibility`, `eligibility_csr`) or filter ID.
        policy (str): Assignment policy (`first_feasible` or `first_feasible_soft_capacity`).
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
        """Return a JSON-serializable IR representation of this assignment operation.

        Returns:
            dict[str, object]: Inspectable `assign_first_feasible` dictionary.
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
class GroupCompatibleOp:
    """IR v2 node grouping ordered entities onto resources under predicates and capacity limits.

    Responsibilities:
    - Partition entities into compatible groups enforcing group capacity, optional active group
      caps, compatibility relations, attribute uniformity, and time-interval conflicts.

    Attributes:
        id (str): Unique symbolic output identifier produced by this operation.
        order_id (str): Upstream `SortEntitiesOp` identifier.
        candidates (str): CSR eligibility name or upstream `FilterCandidatesOp` identifier.
        capacity (str): Primary resource capacity buffer name.
        demand (str): Entity demand buffer name.
        predicates (tuple[AtomicPredicate, ...]): Dynamic group/conflict predicates.
        max_groups (str | None): Optional resource buffer capping opened groups per resource.
        allow_capacity_overflow (bool): Enable deterministic soft-capacity fallback pass.
    """

    id: str
    order_id: str
    candidates: str
    capacity: str
    demand: str
    predicates: tuple[AtomicPredicate, ...] = ()
    max_groups: str | None = None
    allow_capacity_overflow: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable IR representation of this grouping operation.

        Returns:
            dict[str, object]: Inspectable `group_compatible` dictionary.
        """
        return {
            "id": self.id,
            "op": "group_compatible",
            "order": self.order_id,
            "candidates": self.candidates,
            "capacity": self.capacity,
            "demand": self.demand,
            "max_groups": self.max_groups,
            "allow_capacity_overflow": self.allow_capacity_overflow,
            "predicates": [atom.to_dict() for atom in self.predicates],
        }


@dataclass(frozen=True, slots=True)
class SplitByCapacityOp:
    """IR v2 node partitioning active groups into capacity-bounded sub-groups.

    Responsibilities:
    - Split entities already assigned to parent groups into sub-groups bounded by `sub_capacity`
      and optional `max_splits`.

    Attributes:
        id (str): Unique symbolic output identifier produced by this operation.
        groups_id (str): Upstream `GroupCompatibleOp` identifier.
        sub_capacity (str): Resource buffer supplying sub-group capacity limits.
        max_splits (str | None): Optional resource buffer capping sub-groups per parent group.
    """

    id: str
    groups_id: str
    sub_capacity: str
    max_splits: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable IR representation of this capacity-split operation.

        Returns:
            dict[str, object]: Inspectable `split_by_capacity` dictionary.
        """
        return {
            "id": self.id,
            "op": "split_by_capacity",
            "groups": self.groups_id,
            "sub_capacity": self.sub_capacity,
            "max_splits": self.max_splits,
        }


@dataclass(frozen=True, slots=True)
class ReduceCostOp:
    """IR node reducing assignments, groups, or splits to separated objective and score.

    Responsibilities:
    - Specify cost buffers, accumulation semantics, and infeasibility/overflow penalties.

    Attributes:
        id (str): Unique symbolic output identifier produced by this operation.
        assignments_id (str): Upstream assignment, group, or split identifier.
        costs (str): Primary resource cost buffer name.
        cost_mode (str): Cost mode (`per_assignment`, `fixed_activation`, or `composite`).
        infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.
        per_assignment_costs (str | None): Optional per-assignment buffer in `composite` mode.
        activation_costs (str | None): Optional group/resource activation buffer in `composite`.
        split_activation_costs (str | None): Optional split activation buffer in `composite`.
        capacity_violation_penalty (float): Non-negative finite penalty per overflow unit.
    """

    id: str
    assignments_id: str
    costs: str
    cost_mode: str
    infeasibility_penalty: float
    per_assignment_costs: str | None = None
    activation_costs: str | None = None
    split_activation_costs: str | None = None
    capacity_violation_penalty: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable IR representation of this reduction operation.

        Returns:
            dict[str, object]: Inspectable `reduce_cost` dictionary.
        """
        payload: dict[str, object] = {
            "id": self.id,
            "op": "reduce_cost",
            "assignments": self.assignments_id,
            "costs": self.costs,
            "cost_mode": self.cost_mode,
            "infeasibility_penalty": self.infeasibility_penalty,
        }
        if self.cost_mode == COST_COMPOSITE or self.capacity_violation_penalty != 0.0:
            payload.update(
                {
                    "per_assignment_costs": self.per_assignment_costs,
                    "activation_costs": self.activation_costs,
                    "split_activation_costs": self.split_activation_costs,
                    "capacity_violation_penalty": self.capacity_violation_penalty,
                }
            )
        return payload


DecoderOperation = (
    SortEntitiesOp
    | FilterCandidatesOp
    | AssignFirstFeasibleOp
    | GroupCompatibleOp
    | SplitByCapacityOp
    | ReduceCostOp
)


@dataclass(frozen=True, slots=True)
class DecoderIR:
    """Versioned intermediate representation of a declarative decoder DAG.

    Responsibilities:
    - Hold immutable schema version, instance digest, key slices, operations, and result ID.
    - Expose validation, JSON serialization, and dense PyO3 lowering entrypoints.

    Attributes:
        schema_version (int): IR schema version (`1` or `2`).
        instance_digest (str): SHA-256 hex digest of bound instance buffers and penalties.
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
            ValueError: If any IR field, version, operation, predicate, or buffer fails checks.
        """
        from .ir_validate import validate_ir

        return validate_ir(self, data)

    def to_dict(self) -> dict[str, object]:
        """Serialize the IR into an inspectable JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable IR dictionary.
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
        """Validate and lower IR plus `data` into dense integer slots for Rust compilation.

        Args:
            data (DecoderData): Bound immutable instance arrays.

        Returns:
            dict[str, object]: Native plan dictionary accepted by `CompiledDecoderProblem`.

        Raises:
            ValueError: If IR validation against `data` fails.
        """
        from .ir_lower import lower_ir_to_native

        return lower_ir_to_native(self, data)
