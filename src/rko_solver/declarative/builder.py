"""Python declarative decoder builder and native compilation entrypoint.

Objective:
- Provide a fluent, typed Python DSL (`Decoder`) covering sorting, predicate candidate
  filtering, hard/soft first-feasible assignment, compatible grouping, capacity splitting, and
  separated composite cost reduction compiled natively to Rust.

Technical approach:
- Inherit typed static predicate factories from `PredicateBuilderMixin`.
- Bind operation references from `.specs` to a unique `Decoder` instance so invalid wiring
  fails eagerly at definition time, then lower validated IR into Rust via `compile()`.

Flow (pseudocode):
1. Declare contiguous chromosome slices via `Decoder.define(key_layout=...)`.
2. Chain `sort`, optional `filter_candidates`, `assign`/`group_compatible`, optional
   `split_by_capacity`, `assignment_cost`/`reduce_cost`, and `minimize`.
3. Call `build_ir(data)` or `compile(data, target='rust')`.

Important criteria:
- Unsupported targets, Python callables, mismatched handles, or invalid buffers raise
  `ValueError`.
- Native extension `rko_solver._native` is imported lazily inside `compile()`.

Inputs/Outputs:
- Input: Key layout specification, declarative ops/predicates, and immutable `DecoderData`.
- Output: Validated `DecoderIR` or `CompiledProgram` compatible with `RKO(..., engine='rust')`.
"""

from __future__ import annotations

from .data import COST_PER_ASSIGNMENT
from .data import DEFAULT_INFEASIBILITY_PENALTY
from .data import DecoderData
from .data import validate_infeasibility_penalty
from .data import validate_penalty
from .ir import IR_SCHEMA_VERSION
from .ir import IR_SCHEMA_VERSION_V2
from .ir import POLICY_FIRST_FEASIBLE
from .ir import VALID_ASSIGN_POLICIES
from .ir import VALID_REDUCE_COST_MODES
from .ir import AssignFirstFeasibleOp
from .ir import DecoderIR
from .ir import DecoderOperation
from .ir import FilterCandidatesOp
from .ir import GroupCompatibleOp
from .ir import KeySliceSpec
from .ir import ReduceCostOp
from .ir import SortEntitiesOp
from .ir import SplitByCapacityOp
from .predicates import Predicate
from .predicates import PredicateBuilderMixin
from .predicates import flatten_predicates
from .program import CompiledProgram
from .specs import AssignmentRef
from .specs import CandidateSetRef
from .specs import CostRef
from .specs import CostSpec
from .specs import GroupConfig
from .specs import GroupRef
from .specs import KeySliceRef
from .specs import OrderRef
from .specs import OwnedHandle
from .specs import SplitRef
from .specs import build_key_slices
from .specs import op_requires_v2
from .specs import validate_entity_sets_arg
from collections.abc import Mapping

VALID_TARGETS = ("rust",)
_ELIGIBILITY_NAMES = ("eligibility", "eligibility_csr")


class Decoder(PredicateBuilderMixin):
    """Fluent typed builder producing validated `DecoderIR` and native `CompiledProgram`s.

    Responsibilities:
    - Declare random-key layouts and record an acyclic pipeline of v1/v2 operations.
    - Reject cross-decoder handles, Python callbacks, and unsupported targets immediately.
    - Select schema v1 or v2 automatically, validate against `DecoderData`, and compile to Rust.

    Attributes:
        key_dimension (int): Total length of the random-key chromosome.
    """

    def __init__(
        self,
        slices: dict[str, KeySliceSpec],
        key_dimension: int,
        entity_sets: tuple[tuple[str, int], ...] | None,
    ) -> None:
        """Initialize an empty decoder pipeline with validated key slices.

        Args:
            slices (dict[str, KeySliceSpec]): Contiguous key slice lookup.
            key_dimension (int): Positive chromosome length.
            entity_sets (tuple[tuple[str, int], ...] | None): Optional fixed entity-set counts.
        """
        self._token = object()
        self._slices = slices
        self.key_dimension = key_dimension
        self._entity_sets = entity_sets
        self._operations: list[DecoderOperation] = []
        self._result_id: str | None = None
        self._cost_mode: str = COST_PER_ASSIGNMENT
        self._infeasibility_penalty: float = DEFAULT_INFEASIBILITY_PENALTY
        self._capacity_violation_penalty: float = 0.0

    @classmethod
    def define(
        cls,
        *,
        key_layout: Mapping[str, int],
        entity_sets: Mapping[str, int] | None = None,
    ) -> Decoder:
        """Create a new declarative decoder with an explicit contiguous key layout.

        Args:
            key_layout (Mapping[str, int]): Ordered mapping from key-slice names to lengths.
            entity_sets (Mapping[str, int] | None): Optional explicit entity/resource counts.

        Returns:
            Decoder: Fresh builder ready to record typed operations.

        Raises:
            ValueError: If `key_layout` or `entity_sets` fails structural validation.
        """
        slices, dimension = build_key_slices(key_layout)
        normalized_sets = validate_entity_sets_arg(entity_sets)
        return cls(slices=slices, key_dimension=dimension, entity_sets=normalized_sets)

    def _require_open(self) -> None:
        """Verify pipeline has not yet been closed by `minimize()`.

        Raises:
            ValueError: If `minimize()` was already called.
        """
        if self._result_id is not None:
            raise ValueError("Decoder objective is already finalized via minimize().")

    def _check_owned[T: OwnedHandle](self, handle: T, expected: type[T], message: str) -> str:
        """Verify `handle` matches `expected` and belongs to this `Decoder`.

        Args:
            handle (_OwnedHandle): Builder reference passed by caller.
            expected (type[_OwnedHandle]): Expected handle class.
            message (str): Descriptive error raised on mismatch.

        Returns:
            str: Operation identifier stored on `handle`.

        Raises:
            ValueError: If `handle` has wrong type or came from another `Decoder`.
        """
        if not isinstance(handle, expected) or handle.owner_token is not self._token:
            raise ValueError(message)
        return handle.op_id

    def _resolve_candidates(self, candidates: str | CandidateSetRef) -> str:
        """Resolve either a named primary CSR string or a `CandidateSetRef` handle.

        Args:
            candidates (str | CandidateSetRef): Eligibility buffer name or filtered handle.

        Returns:
            str: Canonical eligibility name or `FilterCandidatesOp` identifier.

        Raises:
            ValueError: If candidate buffer or filter handle is invalid.
        """
        if isinstance(candidates, CandidateSetRef):
            return self._check_owned(
                candidates,
                CandidateSetRef,
                "'candidates' must be a CandidateSetRef created by this Decoder.",
            )
        if isinstance(candidates, str) and candidates in _ELIGIBILITY_NAMES:
            return candidates
        raise ValueError(f"Unknown candidates buffer {candidates!r}.")

    def _append_op(self, op: DecoderOperation) -> str:
        """Append an operation node and return its generated identifier.

        Args:
            op (DecoderOperation): Constructed operation node with allocated `op.id`.

        Returns:
            str: Operation ID assigned to `op`.
        """
        self._operations.append(op)
        return op.id

    def keys(self, name: str) -> KeySliceRef:
        """Return a typed handle for a declared random-key slice.

        Args:
            name (str): Name present in `key_layout`.

        Returns:
            KeySliceRef: Typed reference bound to this decoder.

        Raises:
            ValueError: If `name` was not declared in `key_layout`.
        """
        if name not in self._slices:
            raise ValueError(f"Unknown key slice {name!r}.")
        return KeySliceRef(owner_token=self._token, spec=self._slices[name])

    def sort(self, entity_set: str, *, by: KeySliceRef) -> OrderRef:
        """Record a deterministic sort operation over `entity_set` ordered by `by`.

        Args:
            entity_set (str): Target entity set (`entities`).
            by (KeySliceRef): Random-key slice handle returned by `keys()`.

        Returns:
            OrderRef: Typed handle referencing the sorted entity permutation.

        Raises:
            ValueError: If finalized, `entity_set` is unsupported, or `by` is invalid.
        """
        self._require_open()
        if entity_set != "entities":
            raise ValueError(f"Unsupported entity_set {entity_set!r}; supports 'entities'.")
        if not isinstance(by, KeySliceRef) or by.owner_token is not self._token:
            raise ValueError("'by' must be a KeySliceRef created by this Decoder.")
        op_id = f"op_{len(self._operations)}"
        self._append_op(SortEntitiesOp(id=op_id, entity_set=entity_set, key_slice=by.spec.name))
        return OrderRef(owner_token=self._token, op_id=op_id)

    def filter_candidates(
        self,
        predicate: Predicate,
        *,
        candidates: str | CandidateSetRef = "eligibility",
        entity_set: str = "entities",
    ) -> CandidateSetRef:
        """Filter per-entity candidate resource lists natively using typed predicates.

        Args:
            predicate (Predicate): Static or dynamic predicate tree (must not be callable).
            candidates (str | CandidateSetRef): Primary eligibility CSR or prior filtered set.
            entity_set (str): Target entity set (`entities`).

        Returns:
            CandidateSetRef: Typed handle referencing the filtered CSR candidate sets.

        Raises:
            ValueError: If finalized, inputs mismatch, or `predicate` is invalid/callable.
        """
        self._require_open()
        if entity_set != "entities":
            raise ValueError(f"Unsupported entity_set {entity_set!r}; supports 'entities'.")
        if callable(predicate):
            raise ValueError("Python callbacks are not permitted; pass a typed Predicate node.")
        resolved = self._resolve_candidates(candidates)
        source_id = None if resolved in _ELIGIBILITY_NAMES else resolved
        atoms = flatten_predicates(predicate)
        op_id = f"op_{len(self._operations)}"
        self._append_op(
            FilterCandidatesOp(
                id=op_id,
                entity_set=entity_set,
                predicates=atoms,
                source_id=source_id,
            )
        )
        return CandidateSetRef(owner_token=self._token, op_id=op_id, entity_set=entity_set)

    def assign(
        self,
        order: OrderRef,
        *,
        candidates: str | CandidateSetRef = "eligibility",
        policy: str = POLICY_FIRST_FEASIBLE,
        capacity: str = "capacities",
        demand: str = "demands",
    ) -> AssignmentRef:
        """Record a greedy hard- or soft-capacity first-feasible entity-to-resource assignment.

        Args:
            order (OrderRef): Entity permutation handle from `sort()`.
            candidates (str | CandidateSetRef): Eligibility CSR name or `CandidateSetRef`.
            policy (str): `first_feasible` or `first_feasible_soft_capacity`.
            capacity (str): Capacity buffer name (`capacities` or extra capacity buffer).
            demand (str): Demand buffer name (`demands`).

        Returns:
            AssignmentRef: Typed handle referencing entity assignments.

        Raises:
            ValueError: If finalized, `order` is invalid, or policy/buffers fail checks.
        """
        self._require_open()
        order_id = self._check_owned(
            order, OrderRef, "'order' must be an OrderRef created by this Decoder."
        )
        if policy not in VALID_ASSIGN_POLICIES:
            raise ValueError(
                f"Unsupported assignment policy {policy!r}; supported: {VALID_ASSIGN_POLICIES}."
            )
        candidates_name = self._resolve_candidates(candidates)
        if not capacity.strip() or demand != "demands":
            raise ValueError("Expected nonempty capacity name and demand='demands'.")
        op_id = f"op_{len(self._operations)}"
        self._append_op(
            AssignFirstFeasibleOp(
                id=op_id,
                order_id=order_id,
                candidates=candidates_name,
                policy=policy,
                capacity=capacity,
                demand=demand,
            )
        )
        return AssignmentRef(owner_token=self._token, op_id=op_id)

    def group_compatible(
        self,
        order: OrderRef,
        *,
        candidates: str | CandidateSetRef = "eligibility",
        predicate: Predicate | None = None,
        config: GroupConfig | None = None,
    ) -> GroupRef:
        """Assign ordered entities to compatible groups on candidate resources.

        Args:
            order (OrderRef): Entity permutation handle from `sort()`.
            candidates (str | CandidateSetRef): Eligibility CSR name or filtered `CandidateSetRef`.
            predicate (Predicate | None): Optional group/conflict/exclusion predicate expression.
            config (GroupConfig | None): Optional capacity/group-cap/overflow settings.

        Returns:
            GroupRef: Typed handle referencing formed groups and member assignments.

        Raises:
            ValueError: If finalized, order/candidates invalid, or predicate is callable.
        """
        self._require_open()
        order_id = self._check_owned(
            order, OrderRef, "'order' must be an OrderRef created by this Decoder."
        )
        if callable(predicate):
            raise ValueError("Python callbacks are not permitted; pass a typed Predicate node.")
        cfg = config if config is not None else GroupConfig()
        if not cfg.capacity.strip() or cfg.demand != "demands":
            raise ValueError("GroupConfig requires nonempty capacity and demand='demands'.")
        candidates_name = self._resolve_candidates(candidates)
        atoms = flatten_predicates(predicate) if predicate is not None else ()
        op_id = f"op_{len(self._operations)}"
        self._append_op(
            GroupCompatibleOp(
                id=op_id,
                order_id=order_id,
                candidates=candidates_name,
                capacity=cfg.capacity,
                demand=cfg.demand,
                predicates=atoms,
                max_groups=cfg.max_groups,
                allow_capacity_overflow=cfg.allow_capacity_overflow,
            )
        )
        return GroupRef(owner_token=self._token, op_id=op_id, order_id=order_id)

    def split_by_capacity(
        self,
        groups: GroupRef,
        *,
        sub_capacity: str,
        max_splits: str | None = None,
    ) -> SplitRef:
        """Partition each active group into capacity-bounded sub-groups.

        Args:
            groups (GroupRef): Upstream group handle from `group_compatible()`.
            sub_capacity (str): Resource capacity buffer bounding each sub-group.
            max_splits (str | None): Optional resource buffer capping sub-groups per group.

        Returns:
            SplitRef: Typed handle referencing split assignments.

        Raises:
            ValueError: If finalized, `groups` is invalid, or `sub_capacity` is blank.
        """
        self._require_open()
        groups_id = self._check_owned(
            groups, GroupRef, "'groups' must be a GroupRef created by this Decoder."
        )
        if not isinstance(sub_capacity, str) or not sub_capacity.strip():
            raise ValueError("'sub_capacity' must be a nonempty buffer name.")
        op_id = f"op_{len(self._operations)}"
        self._append_op(
            SplitByCapacityOp(
                id=op_id,
                groups_id=groups_id,
                sub_capacity=sub_capacity,
                max_splits=max_splits,
            )
        )
        return SplitRef(owner_token=self._token, op_id=op_id, groups_id=groups_id)

    def assignment_cost(
        self,
        assignments: AssignmentRef | GroupRef | SplitRef,
        costs: str = "costs",
        *,
        mode: str = COST_PER_ASSIGNMENT,
        infeasibility_penalty: float = DEFAULT_INFEASIBILITY_PENALTY,
        capacity_violation_penalty: float = 0.0,
    ) -> CostRef:
        """Record an objective reduction node using a single scalar/fixed cost buffer.

        Args:
            assignments (AssignmentRef | GroupRef | SplitRef): Upstream assignment/group/split ref.
            costs (str): Resource cost buffer name (`costs` or `resource_costs`).
            mode (str): Cost mode (`per_assignment` or `fixed_activation`).
            infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.
            capacity_violation_penalty (float): Non-negative finite penalty per overflow unit.

        Returns:
            CostRef: Typed objective handle consumed by `minimize()`.

        Raises:
            ValueError: If finalized or inputs, cost mode, or penalties fail checks.
        """
        if costs not in ("costs", "resource_costs"):
            raise ValueError(
                f"Unknown costs buffer {costs!r}; "
                "use reduce_cost(..., CostSpec(mode='composite', ...)) for extra cost buffers."
            )
        return self.reduce_cost(
            assignments,
            CostSpec(
                mode=mode,
                costs=costs,
                infeasibility_penalty=infeasibility_penalty,
                capacity_violation_penalty=capacity_violation_penalty,
            ),
        )

    def reduce_cost(
        self,
        assignments: AssignmentRef | GroupRef | SplitRef,
        spec: CostSpec | None = None,
    ) -> CostRef:
        """Record a separated cost reduction (`per_assignment`, `fixed_activation`, or `composite`).

        Args:
            assignments (AssignmentRef | GroupRef | SplitRef): Upstream stream handle.
            spec (CostSpec | None): Objective/penalty configuration (`CostSpec()` when None).

        Returns:
            CostRef: Typed objective handle consumed by `minimize()`.

        Raises:
            ValueError: If finalized, handles mismatch, or cost specification is invalid.
        """
        self._require_open()
        if not isinstance(assignments, (AssignmentRef, GroupRef, SplitRef)) or (
            assignments.owner_token is not self._token
        ):
            raise ValueError(
                "'assignments' must be an AssignmentRef, GroupRef, or SplitRef created "
                "by this Decoder."
            )
        cfg = spec if spec is not None else CostSpec()
        if cfg.mode not in VALID_REDUCE_COST_MODES:
            raise ValueError(
                f"Unsupported cost mode {cfg.mode!r}; supported: {VALID_REDUCE_COST_MODES}."
            )
        inf_pen = validate_infeasibility_penalty(cfg.infeasibility_penalty)
        cap_pen = validate_penalty(cfg.capacity_violation_penalty, "capacity_violation_penalty")
        op_id = f"op_{len(self._operations)}"
        self._append_op(
            ReduceCostOp(
                id=op_id,
                assignments_id=assignments.op_id,
                costs=cfg.costs,
                cost_mode=cfg.mode,
                infeasibility_penalty=inf_pen,
                per_assignment_costs=cfg.per_assignment,
                activation_costs=cfg.activation,
                split_activation_costs=cfg.split_activation,
                capacity_violation_penalty=cap_pen,
            )
        )
        return CostRef(
            owner_token=self._token,
            op_id=op_id,
            cost_mode=cfg.mode,
            infeasibility_penalty=inf_pen,
            capacity_violation_penalty=cap_pen,
        )

    def minimize(self, objective: CostRef) -> Decoder:
        """Set the scalar minimization objective of this declarative decoder.

        Args:
            objective (CostRef): Objective handle returned by `assignment_cost` or `reduce_cost`.

        Returns:
            Decoder: Self for method chaining.

        Raises:
            ValueError: If already minimized or `objective` is invalid.
        """
        self._require_open()
        op_id = self._check_owned(
            objective, CostRef, "'objective' must be a CostRef created by this Decoder."
        )
        if not self._operations or self._operations[-1].id != op_id:
            raise ValueError("'objective' must reference the active cost reduction operation.")
        self._result_id = op_id
        self._cost_mode = objective.cost_mode
        self._infeasibility_penalty = objective.infeasibility_penalty
        self._capacity_violation_penalty = objective.capacity_violation_penalty
        return self

    def _select_schema_version(self, data: DecoderData) -> int:
        """Choose `IR_SCHEMA_VERSION` (1) for legacy pipelines or `2` for Slice 2 plans.

        Args:
            data (DecoderData): Bound immutable instance container.

        Returns:
            int: Schema version `1` or `2`.
        """
        if data.has_extensions or self._capacity_violation_penalty != 0.0:
            return IR_SCHEMA_VERSION_V2
        if any(op_requires_v2(op) for op in self._operations):
            return IR_SCHEMA_VERSION_V2
        return IR_SCHEMA_VERSION

    def build_ir(self, data: DecoderData) -> DecoderIR:
        """Bind `data`, validate the operation graph, and return an immutable `DecoderIR`.

        Args:
            data (DecoderData): Immutable instance numeric buffers.

        Returns:
            DecoderIR: Validated versioned IR document ready for inspection or compilation.

        Raises:
            ValueError: If `minimize()` was not called or validation against `data` fails.
        """
        if not isinstance(data, DecoderData):
            raise ValueError("'data' must be a DecoderData instance.")
        data.validate()
        if self._result_id is None:
            raise ValueError("Decoder requires minimize(...) before build_ir() or compile().")
        entity_sets = (
            self._entity_sets
            if self._entity_sets is not None
            else (("entities", data.entity_count), ("resources", data.resource_count))
        )
        version = self._select_schema_version(data)
        cap_penalty = None if version == IR_SCHEMA_VERSION else self._capacity_violation_penalty
        ir = DecoderIR(
            schema_version=version,
            instance_digest=data.digest(self._infeasibility_penalty, cap_penalty),
            entity_sets=entity_sets,
            key_slices=tuple(self._slices.values()),
            operations=tuple(self._operations),
            result_id=self._result_id,
            key_dimension=self.key_dimension,
        )
        ir.validate(data)
        return ir

    def compile(self, data: DecoderData, *, target: str = "rust") -> CompiledProgram:
        """Compile this decoder and `data` once into a lock-free native program.

        Args:
            data (DecoderData): Immutable instance numeric buffers.
            target (str): Execution target (`rust` only).

        Returns:
            CompiledProgram: Compiled problem compatible with `RKO(..., engine='rust')`.

        Raises:
            ValueError: If `target`, IR schema, or instance data is unsupported/invalid.
            RuntimeError: If the compiled `rko_solver._native` extension is unavailable.
        """
        if target not in VALID_TARGETS:
            raise ValueError(f"Unsupported compile target {target!r}; supported: {VALID_TARGETS}.")
        ir = self.build_ir(data)
        return CompiledProgram.compile_native(ir, data, target=target, cost_mode=self._cost_mode)
