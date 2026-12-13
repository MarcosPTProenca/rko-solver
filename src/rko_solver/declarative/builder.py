"""Python declarative decoder builder and native compilation entrypoint.

Objective:
- Provide a minimal, typed Python DSL (`Decoder`) that lowers assignment decoders through
  validated `DecoderIR` into a lock-free Rust `CompiledProgram` compatible with `RKO`.

Technical approach:
- Build typed operation references (`KeySliceRef`, `OrderRef`, `AssignmentRef`, `CostRef`)
  bound to a single `Decoder` instance so invalid wiring fails at definition time.
- Compile `DecoderIR` and immutable `DecoderData` into `rko_solver._native.CompiledDecoderProblem`
  once during `compile()`, without Python callbacks or GIL acquisition during search.

Flow (pseudocode):
1. Define key layout slices via `Decoder.define(key_layout=...)`.
2. Chain `sort`, `assign`, `assignment_cost`, and `minimize` into a typed DAG.
3. Validate against `DecoderData` in `build_ir()` and transfer buffers once in `compile()`.
4. Pass `CompiledProgram` directly to `RKO(program, engine="rust").solve(...)`.

Important criteria:
- Unsupported compilation targets, policies, cost modes, or buffer names raise `ValueError`.
- Native compilation loads `rko_solver._native` lazily during `compile()`, never at import time.

Inputs/Outputs:
- Input: Key layout specification, declarative operations, and immutable `DecoderData`.
- Output: Validated `DecoderIR` or `CompiledProgram` satisfying `NativeProblem`.
"""

from __future__ import annotations

from .data import COST_PER_ASSIGNMENT
from .data import DEFAULT_INFEASIBILITY_PENALTY
from .data import VALID_COST_MODES
from .data import DecoderData
from .data import validate_infeasibility_penalty
from .ir import IR_SCHEMA_VERSION
from .ir import VALID_ASSIGN_POLICIES
from .ir import AssignFirstFeasibleOp
from .ir import DecoderIR
from .ir import DecoderOperation
from .ir import KeySliceSpec
from .ir import ReduceCostOp
from .ir import SortEntitiesOp
from .program import CompiledProgram
from collections.abc import Mapping
from dataclasses import dataclass

VALID_TARGETS = ("rust",)


@dataclass(frozen=True, slots=True)
class KeySliceRef:
    """Typed handle referencing a named contiguous slice inside the chromosome.

    Responsibilities:
    - Bind a `KeySliceSpec` to its owning `Decoder` instance.

    Attributes:
        owner_token (object): Identity token of the owning `Decoder`.
        spec (KeySliceSpec): Contiguous chromosome slice specification.
    """

    owner_token: object
    spec: KeySliceSpec


@dataclass(frozen=True, slots=True)
class OrderRef:
    """Typed handle referencing an entity permutation produced by `Decoder.sort`.

    Responsibilities:
    - Bind an entity-order IR node ID to its owning `Decoder` instance.

    Attributes:
        owner_token (object): Identity token of the owning `Decoder`.
        op_id (str): Upstream `SortEntitiesOp` operation identifier.
    """

    owner_token: object
    op_id: str


@dataclass(frozen=True, slots=True)
class AssignmentRef:
    """Typed handle referencing entity-to-resource assignments produced by `Decoder.assign`.

    Responsibilities:
    - Bind an assignment IR node ID to its owning `Decoder` instance.

    Attributes:
        owner_token (object): Identity token of the owning `Decoder`.
        op_id (str): Upstream `AssignFirstFeasibleOp` operation identifier.
    """

    owner_token: object
    op_id: str


@dataclass(frozen=True, slots=True)
class CostRef:
    """Typed handle referencing a scalar cost node produced by `Decoder.assignment_cost`.

    Responsibilities:
    - Bind a cost-reduction IR node ID and cost semantics to its owning `Decoder`.

    Attributes:
        owner_token (object): Identity token of the owning `Decoder`.
        op_id (str): Upstream `ReduceCostOp` operation identifier.
        cost_mode (str): Cost accumulation semantics (`per_assignment` or `fixed_activation`).
        infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.
    """

    owner_token: object
    op_id: str
    cost_mode: str
    infeasibility_penalty: float


def _check_slice_entry(name: object, length: object) -> tuple[str, int]:
    """Validate one key-layout entry name and positive integer length.

    Args:
        name (object): Candidate slice name.
        length (object): Candidate slice length.

    Returns:
        tuple[str, int]: Validated slice name and positive length.

    Raises:
        ValueError: If `name` is blank or `length` is not a positive integer.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Key slice name must be a nonempty string, got {name!r}.")
    if type(length) is not int or length <= 0:
        raise ValueError(f"Key slice {name!r} length must be a positive integer.")
    return name, length


def _build_key_slices(key_layout: Mapping[str, int]) -> tuple[dict[str, KeySliceSpec], int]:
    """Validate a key-layout mapping and compute contiguous slice offsets.

    Args:
        key_layout (Mapping[str, int]): Mapping from slice names to positive lengths.

    Returns:
        tuple[dict[str, KeySliceSpec], int]: Slice lookup dictionary and total dimension.

    Raises:
        ValueError: If `key_layout` is empty or has invalid slice names or lengths.
    """
    if not isinstance(key_layout, Mapping) or not key_layout:
        raise ValueError("'key_layout' must be a nonempty mapping of slice names to lengths.")
    slices: dict[str, KeySliceSpec] = {}
    offset = 0
    for raw_name, raw_length in key_layout.items():
        name, length = _check_slice_entry(raw_name, raw_length)
        slices[name] = KeySliceSpec(name=name, offset=offset, length=length)
        offset += length
    return slices, offset


def _check_entity_set_entry(name: object, size: object) -> tuple[str, int]:
    """Validate one explicit entity-set name and positive integer cardinality.

    Args:
        name (object): Candidate entity-set name.
        size (object): Candidate entity-set size.

    Returns:
        tuple[str, int]: Validated entity-set name and positive size.

    Raises:
        ValueError: If `name` is unsupported or `size` is not a positive integer.
    """
    if name not in ("entities", "resources"):
        raise ValueError(f"Unsupported entity set {name!r}; IR v1 supports entities/resources.")
    if type(size) is not int or size <= 0:
        raise ValueError(f"Entity set {name!r} size must be a positive integer.")
    return str(name), size


def _validate_entity_sets_arg(
    entity_sets: Mapping[str, int] | None,
) -> tuple[tuple[str, int], ...] | None:
    """Validate optional explicit entity-set counts supplied to `Decoder.define`.

    Args:
        entity_sets (Mapping[str, int] | None): Optional mapping of set names to positive sizes.

    Returns:
        tuple[tuple[str, int], ...] | None: Normalized pairs, or None when inferred from data.

    Raises:
        ValueError: If `entity_sets` is invalid, omits `entities`, or names unsupported sets.
    """
    if entity_sets is None:
        return None
    if not isinstance(entity_sets, Mapping) or not entity_sets:
        raise ValueError("'entity_sets' must be None or a nonempty mapping.")
    normalized = [_check_entity_set_entry(name, size) for name, size in entity_sets.items()]
    if "entities" not in {name for name, _ in normalized}:
        raise ValueError("'entity_sets' must include 'entities'.")
    return tuple(normalized)


class Decoder:
    """Fluent typed builder producing validated `DecoderIR` and native `CompiledProgram`s.

    Responsibilities:
    - Declare random-key layouts and record a typed acyclic pipeline of decoder ops.
    - Reject cross-decoder handles, unsupported operations/policies, and missing minimization.
    - Lower validated IR and `DecoderData` into Rust once at `compile()` time.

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
        slices, dimension = _build_key_slices(key_layout)
        normalized_sets = _validate_entity_sets_arg(entity_sets)
        return cls(slices=slices, key_dimension=dimension, entity_sets=normalized_sets)

    def _require_open(self) -> None:
        """Ensure the decoder pipeline has not already been finalized by `minimize`.

        Raises:
            ValueError: If `minimize()` has already sealed the objective.
        """
        if self._result_id is not None:
            raise ValueError("Decoder objective is already finalized via minimize().")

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
            raise ValueError(f"Unsupported entity_set {entity_set!r}; IR v1 supports 'entities'.")
        if not isinstance(by, KeySliceRef) or by.owner_token is not self._token:
            raise ValueError("'by' must be a KeySliceRef created by this Decoder.")
        op_id = f"op_{len(self._operations)}"
        self._operations.append(
            SortEntitiesOp(id=op_id, entity_set=entity_set, key_slice=by.spec.name)
        )
        return OrderRef(owner_token=self._token, op_id=op_id)

    def assign(
        self,
        order: OrderRef,
        *,
        candidates: str = "eligibility",
        policy: str = "first_feasible",
        capacity: str = "capacities",
        demand: str = "demands",
    ) -> AssignmentRef:
        """Record a greedy capacity-checked assignment over CSR eligibility candidates.

        Args:
            order (OrderRef): Entity permutation handle from `sort()`.
            candidates (str): CSR eligibility buffer name (`eligibility` or `eligibility_csr`).
            policy (str): Assignment policy (`first_feasible`).
            capacity (str): Capacity buffer name (`capacities`).
            demand (str): Demand buffer name (`demands`).

        Returns:
            AssignmentRef: Typed handle referencing entity assignments.

        Raises:
            ValueError: If finalized, `order` is invalid, or policy/buffers are unsupported.
        """
        self._require_open()
        if not isinstance(order, OrderRef) or order.owner_token is not self._token:
            raise ValueError("'order' must be an OrderRef created by this Decoder.")
        if policy not in VALID_ASSIGN_POLICIES:
            raise ValueError(
                f"Unsupported assignment policy {policy!r}; supported: {VALID_ASSIGN_POLICIES}."
            )
        if candidates not in ("eligibility", "eligibility_csr"):
            raise ValueError(f"Unknown candidates buffer {candidates!r}.")
        if capacity != "capacities" or demand != "demands":
            raise ValueError("IR v1 requires capacity='capacities' and demand='demands'.")
        op_id = f"op_{len(self._operations)}"
        self._operations.append(
            AssignFirstFeasibleOp(
                id=op_id,
                order_id=order.op_id,
                candidates=candidates,
                policy=policy,
                capacity=capacity,
                demand=demand,
            )
        )
        return AssignmentRef(owner_token=self._token, op_id=op_id)

    def assignment_cost(
        self,
        assignments: AssignmentRef,
        costs: str = "costs",
        *,
        mode: str = COST_PER_ASSIGNMENT,
        infeasibility_penalty: float = DEFAULT_INFEASIBILITY_PENALTY,
    ) -> CostRef:
        """Record an objective reduction node over entity assignments.

        Args:
            assignments (AssignmentRef): Assignment handle from `assign()`.
            costs (str): Resource cost buffer name (`costs` or `resource_costs`).
            mode (str): Cost accumulation mode (`per_assignment` or `fixed_activation`).
            infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.

        Returns:
            CostRef: Typed objective handle consumed by `minimize()`.

        Raises:
            ValueError: If finalized or inputs, cost mode, or penalty fail validation.
        """
        self._require_open()
        if not isinstance(assignments, AssignmentRef) or assignments.owner_token is not self._token:
            raise ValueError("'assignments' must be an AssignmentRef created by this Decoder.")
        if costs not in ("costs", "resource_costs"):
            raise ValueError(f"Unknown costs buffer {costs!r}.")
        if mode not in VALID_COST_MODES:
            raise ValueError(f"Unsupported cost mode {mode!r}; supported: {VALID_COST_MODES}.")
        penalty = validate_infeasibility_penalty(infeasibility_penalty)
        op_id = f"op_{len(self._operations)}"
        self._operations.append(
            ReduceCostOp(
                id=op_id,
                assignments_id=assignments.op_id,
                costs=costs,
                cost_mode=mode,
                infeasibility_penalty=penalty,
            )
        )
        return CostRef(
            owner_token=self._token,
            op_id=op_id,
            cost_mode=mode,
            infeasibility_penalty=penalty,
        )

    def minimize(self, objective: CostRef) -> Decoder:
        """Set the scalar minimization objective of this declarative decoder.

        Args:
            objective (CostRef): Objective handle returned by `assignment_cost()`.

        Returns:
            Decoder: Self for optional method chaining.

        Raises:
            ValueError: If already minimized or `objective` is invalid.
        """
        self._require_open()
        if not isinstance(objective, CostRef) or objective.owner_token is not self._token:
            raise ValueError("'objective' must be a CostRef created by this Decoder.")
        if not self._operations or self._operations[-1].id != objective.op_id:
            raise ValueError("'objective' must reference the active cost reduction operation.")
        self._result_id = objective.op_id
        self._cost_mode = objective.cost_mode
        self._infeasibility_penalty = objective.infeasibility_penalty
        return self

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
        ir = DecoderIR(
            schema_version=IR_SCHEMA_VERSION,
            instance_digest=data.digest(self._infeasibility_penalty),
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
            target (str): Execution target (`rust` only in Slice 1).

        Returns:
            CompiledProgram: Compiled problem compatible with `RKO(..., engine='rust')`.

        Raises:
            ValueError: If `target`, IR schema, or instance data is unsupported/invalid.
            RuntimeError: If the compiled `rko_solver._native` extension is unavailable.
        """
        if target not in VALID_TARGETS:
            raise ValueError(
                f"Unsupported compile target {target!r}; Slice 1 supports only {VALID_TARGETS}."
            )
        ir = self.build_ir(data)
        plan = ir.to_native_plan(data)
        try:
            from .. import _native
        except ImportError as error:
            raise RuntimeError(
                "Compiling a declarative decoder for target='rust' requires the compiled "
                "rko_solver._native extension; install a native wheel or build with maturin."
            ) from error
        native_problem = _native.CompiledDecoderProblem(plan)
        return CompiledProgram(
            ir=ir,
            data=data,
            target=target,
            _native_problem=native_problem,
            _cost_mode=self._cost_mode,
        )
