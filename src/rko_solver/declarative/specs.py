"""Typed builder handle references, operator configuration specs, and layout checks.

Objective:
- Separate symbolic DAG reference handles (`KeySliceRef`, `OrderRef`, `CandidateSetRef`,
  `AssignmentRef`, `GroupRef`, `SplitRef`, `CostRef`), cohesive Slice 2 specs (`GroupConfig`,
  `CostSpec`), and key-layout/schema-selection helpers from `Decoder`.

Technical approach:
- Bind every handle with `owner_token` and `op_id` (or `spec`) so cross-decoder wiring fails
  immediately during Python construction.
- Centralize key-slice, entity-set, and IR schema version detection helpers here.

Flow (pseudocode):
1. `Decoder` methods return frozen handle references and accept `GroupConfig` / `CostSpec`.
2. `build_key_slices` and `validate_entity_sets_arg` validate `Decoder.define` arguments.
3. `op_requires_v2` determines whether an operation requires IR `schema_version = 2`.

Important criteria:
- Zero mutable state in specs; every field carries explicit type hints and docstrings.

Inputs/Outputs:
- Input: Key layout dicts, owner tokens, operation IDs, and configuration values.
- Output: Frozen handle refs, spec dataclasses, and validated schema helpers.
"""

from __future__ import annotations

from .data import COST_COMPOSITE
from .data import DEFAULT_INFEASIBILITY_PENALTY
from .data import VALID_COST_MODES
from .ir import POLICY_FIRST_FEASIBLE
from .ir import AssignFirstFeasibleOp
from .ir import DecoderOperation
from .ir import KeySliceSpec
from .ir import ReduceCostOp
from .ir import SortEntitiesOp
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


class OwnedHandle(Protocol):
    """Structural protocol satisfied by every `Decoder`-owned operation reference.

    Responsibilities:
    - Guarantee static access to `owner_token` and `op_id` without runtime attribute lookups.
    """

    @property
    def owner_token(self) -> object:
        """Return identity token of the owning `Decoder`."""

    @property
    def op_id(self) -> str:
        """Return operation node identifier."""


_ELIGIBILITY_NAMES = ("eligibility", "eligibility_csr")
_PRIMARY_COSTS = ("costs", "resource_costs")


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
class CandidateSetRef:
    """Typed handle referencing filtered CSR candidate sets per entity.

    Responsibilities:
    - Bind a `FilterCandidatesOp` ID to its owning `Decoder` instance.

    Attributes:
        owner_token (object): Identity token of the owning `Decoder`.
        op_id (str): Upstream `FilterCandidatesOp` operation identifier.
        entity_set (str): Filtered entity set name (`entities`).
    """

    owner_token: object
    op_id: str
    entity_set: str = "entities"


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
class GroupRef:
    """Typed handle referencing compatible entity groups from `Decoder.group_compatible`.

    Responsibilities:
    - Bind a `GroupCompatibleOp` ID to its owning `Decoder` instance.

    Attributes:
        owner_token (object): Identity token of the owning `Decoder`.
        op_id (str): Upstream `GroupCompatibleOp` operation identifier.
        order_id (str): Upstream `SortEntitiesOp` operation identifier.
    """

    owner_token: object
    op_id: str
    order_id: str


@dataclass(frozen=True, slots=True)
class SplitRef:
    """Typed handle referencing sub-groups from `Decoder.split_by_capacity`.

    Responsibilities:
    - Bind a `SplitByCapacityOp` ID to its owning `Decoder` instance.

    Attributes:
        owner_token (object): Identity token of the owning `Decoder`.
        op_id (str): Upstream `SplitByCapacityOp` operation identifier.
        groups_id (str): Upstream `GroupCompatibleOp` operation identifier.
    """

    owner_token: object
    op_id: str
    groups_id: str


@dataclass(frozen=True, slots=True)
class CostRef:
    """Typed handle referencing a scalar cost node from `assignment_cost` or `reduce_cost`.

    Responsibilities:
    - Bind a cost-reduction IR node ID and objective/penalty metadata to its owning `Decoder`.

    Attributes:
        owner_token (object): Identity token of the owning `Decoder`.
        op_id (str): Upstream `ReduceCostOp` operation identifier.
        cost_mode (str): Cost mode (`per_assignment`, `fixed_activation`, or `composite`).
        infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.
        capacity_violation_penalty (float): Non-negative finite penalty per overflow unit.
    """

    owner_token: object
    op_id: str
    cost_mode: str
    infeasibility_penalty: float
    capacity_violation_penalty: float = 0.0


@dataclass(frozen=True, slots=True)
class GroupConfig:
    """Configuration options for `Decoder.group_compatible`.

    Responsibilities:
    - Package primary group capacity buffer, max active groups buffer, overflow policy, and demand
      buffer into one cohesive parameter object.

    Attributes:
        capacity (str): Primary group capacity buffer name.
        max_groups (str | None): Optional resource buffer capping active groups per resource.
        allow_capacity_overflow (bool): Enable deterministic soft-capacity fallback pass.
        demand (str): Entity demand buffer name.
    """

    capacity: str = "capacities"
    max_groups: str | None = None
    allow_capacity_overflow: bool = False
    demand: str = "demands"


@dataclass(frozen=True, slots=True)
class CostSpec:
    """Separated objective and penalty specification for `Decoder.reduce_cost`.

    Responsibilities:
    - Separate per-assignment costs, group activation costs, and split activation costs without
      double-counting shared resources across members.
    - Parameterize infeasibility and capacity overflow search penalties.

    Attributes:
        mode (str): Cost mode (`per_assignment`, `fixed_activation`, or `composite`).
        costs (str): Default single-buffer cost name used when `mode` is not `composite`.
        per_assignment (str | None): Optional per-assigned-entity cost buffer in `composite` mode.
        activation (str | None): Optional once-per-group/resource activation buffer in `composite`.
        split_activation (str | None): Optional once-per-split activation buffer in `composite`.
        infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.
        capacity_violation_penalty (float): Non-negative finite penalty per overflow unit.
    """

    mode: str = COST_COMPOSITE
    costs: str = "costs"
    per_assignment: str | None = None
    activation: str | None = None
    split_activation: str | None = None
    infeasibility_penalty: float = DEFAULT_INFEASIBILITY_PENALTY
    capacity_violation_penalty: float = 0.0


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


def build_key_slices(key_layout: Mapping[str, int]) -> tuple[dict[str, KeySliceSpec], int]:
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
        raise ValueError(f"Unsupported entity set {name!r}; supports entities/resources.")
    if type(size) is not int or size <= 0:
        raise ValueError(f"Entity set {name!r} size must be a positive integer.")
    return str(name), size


def validate_entity_sets_arg(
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


def _assign_requires_v2(op: AssignFirstFeasibleOp) -> bool:
    """Return True when an `AssignFirstFeasibleOp` relies on Slice 2 extensions.

    Args:
        op (AssignFirstFeasibleOp): Assignment operation node.

    Returns:
        bool: Whether schema version 2 is required.
    """
    return (
        op.policy != POLICY_FIRST_FEASIBLE
        or op.capacity != "capacities"
        or op.candidates not in _ELIGIBILITY_NAMES
    )


def _reduce_requires_v2(op: ReduceCostOp) -> bool:
    """Return True when a `ReduceCostOp` relies on Slice 2 cost modes or penalties.

    Args:
        op (ReduceCostOp): Reduction operation node.

    Returns:
        bool: Whether schema version 2 is required.
    """
    return (
        op.cost_mode not in VALID_COST_MODES
        or op.costs not in _PRIMARY_COSTS
        or op.capacity_violation_penalty != 0.0
    )


def op_requires_v2(op: DecoderOperation) -> bool:
    """Return True when an individual IR operation requires IR schema version 2.

    Args:
        op (DecoderOperation): IR operation node.

    Returns:
        bool: Whether schema version `2` is required for `op`.
    """
    if isinstance(op, SortEntitiesOp):
        return False
    if isinstance(op, AssignFirstFeasibleOp):
        return _assign_requires_v2(op)
    if isinstance(op, ReduceCostOp):
        return _reduce_requires_v2(op)
    return True
