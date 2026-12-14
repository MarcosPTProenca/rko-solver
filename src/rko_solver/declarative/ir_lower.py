"""PyO3 slot lowering for validated schema version 1 and 2 declarative decoders.

Objective:
- Lower validated `DecoderIR` nodes and immutable `DecoderData` into dense integer-slotted
  dictionaries consumed once by `CompiledDecoderProblem` in Rust.

Technical approach:
- Validate first via `validate_ir`, then assign dense 0-based indices to key slices, operation
  outputs, capacities, costs, relations, and interval tables.
- Preserve exact compact Slice 1 dictionaries when `schema_version == 1`.

Flow (pseudocode):
1. Call `validate_ir(ir, data)` to obtain terminal `ReduceCostOp`.
2. Build dense key-slice and operation-slot lookup tables.
3. Lower each operation node and package with `data.to_native_dict(...)`.

Important criteria:
- Zero Python callbacks or unvalidated string keys leak into the native dict.
- Every lowering helper preserves bounded cyclomatic complexity `<= 7`.

Inputs/Outputs:
- Input: `DecoderIR` and bound `DecoderData`.
- Output: Dense slot-indexed plan dict accepted by `decoder_parse.rs`.
"""

from __future__ import annotations

from .data import COST_COMPOSITE
from .data import DecoderData
from .ir import IR_SCHEMA_VERSION
from .ir import POLICY_FIRST_FEASIBLE
from .ir import POLICY_FIRST_FEASIBLE_SOFT_CAPACITY
from .ir import AssignFirstFeasibleOp
from .ir import DecoderIR
from .ir import DecoderOperation
from .ir import FilterCandidatesOp
from .ir import GroupCompatibleOp
from .ir import ReduceCostOp
from .ir import SortEntitiesOp
from .ir import SplitByCapacityOp
from .ir_validate import validate_ir
from .predicate_lower import lower_predicate_atoms

_ELIGIBILITY_NAMES = ("eligibility", "eligibility_csr")


class IRLowerer:
    """Lower a validated `DecoderIR` + `DecoderData` pair into Rust PyO3 slot dicts.

    Responsibilities:
    - Translate symbolic operation/buffer identifiers into dense slot indices.
    - Emit compact schema v1 dicts or full schema v2 dicts according to `ir.schema_version`.

    Attributes:
        ir (DecoderIR): Validated IR document.
        data (DecoderData): Bound immutable instance buffers.
        maps (dict[str, dict[str, int]]): Dense slot lookup tables from `data.slot_maps()`.
    """

    def __init__(self, ir: DecoderIR, data: DecoderData) -> None:
        """Bind lowering state to `(ir, data)`.

        Args:
            ir (DecoderIR): IR document to lower.
            data (DecoderData): Immutable instance data bound to `ir`.
        """
        self.ir = ir
        self.data = data
        self.maps = data.slot_maps()

    def lower(self) -> dict[str, object]:
        """Validate IR and produce the PyO3 native plan dictionary.

        Returns:
            dict[str, object]: Native plan dictionary consumed by `CompiledDecoderProblem`.

        Raises:
            ValueError: If validation against `data` fails.
        """
        final_reduce = validate_ir(self.ir, self.data)
        slice_indices = {spec.name: index for index, spec in enumerate(self.ir.key_slices)}
        op_slots = {op.id: index for index, op in enumerate(self.ir.operations)}
        native_ops = [
            self._lower_op(index, op, slice_indices, op_slots)
            for index, op in enumerate(self.ir.operations)
        ]
        native_data = (
            self.data.to_native_dict(final_reduce.infeasibility_penalty)
            if self.ir.schema_version == IR_SCHEMA_VERSION
            else self.data.to_native_dict(
                final_reduce.infeasibility_penalty,
                final_reduce.capacity_violation_penalty,
            )
        )
        return {
            "schema_version": self.ir.schema_version,
            "instance_digest": self.ir.instance_digest,
            "key_dimension": self.ir.key_dimension,
            "key_slices": [spec.to_dict() for spec in self.ir.key_slices],
            "operations": native_ops,
            "result_slot": op_slots[final_reduce.id],
            "data": native_data,
        }

    def _lower_op(
        self,
        index: int,
        op: DecoderOperation,
        slice_indices: dict[str, int],
        op_slots: dict[str, int],
    ) -> dict[str, object]:
        """Lower sort, filter, or assignment ops, delegating stage ops to `_lower_stage_op`.

        Args:
            index (int): Dense output slot index of `op`.
            op (DecoderOperation): Validated operation node.
            slice_indices (dict[str, int]): Key-slice index map.
            op_slots (dict[str, int]): Upstream operation output slot map.

        Returns:
            dict[str, object]: Native operation dictionary matching `decoder_parse.rs`.
        """
        if isinstance(op, SortEntitiesOp):
            return {
                "op": "sort_entities",
                "output": index,
                "key_slice": slice_indices[op.key_slice],
            }
        if isinstance(op, FilterCandidatesOp):
            return {
                "op": "filter_candidates",
                "output": index,
                "source": op_slots[op.source_id] if op.source_id is not None else None,
                "predicates": lower_predicate_atoms(op.predicates, self.data),
            }
        if isinstance(op, AssignFirstFeasibleOp):
            return self._lower_assign_op(index, op, op_slots)
        return self._lower_stage_op(index, op, op_slots)

    def _lower_stage_op(
        self,
        index: int,
        op: DecoderOperation,
        op_slots: dict[str, int],
    ) -> dict[str, object]:
        """Lower group, split, or cost reduction operation nodes.

        Args:
            index (int): Dense output slot index of `op`.
            op (DecoderOperation): Group, split, or reduce operation node.
            op_slots (dict[str, int]): Upstream operation output slot map.

        Returns:
            dict[str, object]: Native operation dictionary matching `decoder_parse.rs`.
        """
        if isinstance(op, GroupCompatibleOp):
            return self._lower_group_op(index, op, op_slots)
        if isinstance(op, SplitByCapacityOp):
            return {
                "op": "split_by_capacity",
                "output": index,
                "groups": op_slots[op.groups_id],
                "sub_capacity_slot": self.maps["capacities"][op.sub_capacity],
                "max_splits_slot": (
                    self.maps["capacities"][op.max_splits] if op.max_splits is not None else None
                ),
            }
        assert isinstance(op, ReduceCostOp)
        return self._lower_reduce_op(index, op, op_slots)

    def _lower_candidates(self, candidates: str, op_slots: dict[str, int]) -> int | None:
        """Resolve CSR candidate buffer name into None (primary) or upstream filter slot.

        Args:
            candidates (str): CSR name (`eligibility`, `eligibility_csr`) or filter ID.
            op_slots (dict[str, int]): Upstream operation slot table.

        Returns:
            int | None: Filter operation slot or None for primary eligibility CSR.
        """
        return None if candidates in _ELIGIBILITY_NAMES else op_slots[candidates]

    def _lower_assign_op(
        self, index: int, op: AssignFirstFeasibleOp, op_slots: dict[str, int]
    ) -> dict[str, object]:
        """Lower `AssignFirstFeasibleOp`, preserving Slice 1 compact form for schema v1.

        Args:
            index (int): Output slot index.
            op (AssignFirstFeasibleOp): Assignment operation node.
            op_slots (dict[str, int]): Upstream operation slot table.

        Returns:
            dict[str, object]: Native assignment dictionary.
        """
        if self.ir.schema_version == IR_SCHEMA_VERSION:
            return {
                "op": "assign_first_feasible",
                "output": index,
                "order": op_slots[op.order_id],
            }
        return {
            "op": "assign_first_feasible",
            "output": index,
            "order": op_slots[op.order_id],
            "candidates": self._lower_candidates(op.candidates, op_slots),
            "capacity_slot": self.maps["capacities"][op.capacity],
            "policy": (
                POLICY_FIRST_FEASIBLE
                if op.policy == POLICY_FIRST_FEASIBLE
                else POLICY_FIRST_FEASIBLE_SOFT_CAPACITY
            ),
        }

    def _lower_group_op(
        self, index: int, op: GroupCompatibleOp, op_slots: dict[str, int]
    ) -> dict[str, object]:
        """Lower `GroupCompatibleOp` into dense slots and typed native predicates.

        Args:
            index (int): Output slot index.
            op (GroupCompatibleOp): Grouping operation node.
            op_slots (dict[str, int]): Upstream operation slot table.

        Returns:
            dict[str, object]: Native `group_compatible` dictionary.
        """
        return {
            "op": "group_compatible",
            "output": index,
            "order": op_slots[op.order_id],
            "candidates": self._lower_candidates(op.candidates, op_slots),
            "capacity_slot": self.maps["capacities"][op.capacity],
            "max_groups_slot": (
                self.maps["capacities"][op.max_groups] if op.max_groups is not None else None
            ),
            "allow_capacity_overflow": op.allow_capacity_overflow,
            "predicates": lower_predicate_atoms(op.predicates, self.data),
        }

    def _lower_reduce_op(
        self, index: int, op: ReduceCostOp, op_slots: dict[str, int]
    ) -> dict[str, object]:
        """Lower `ReduceCostOp` into native scalar or composite cost mode slots.

        Args:
            index (int): Output slot index.
            op (ReduceCostOp): Cost-reduction operation node.
            op_slots (dict[str, int]): Upstream operation slot table.

        Returns:
            dict[str, object]: Native `reduce_cost` dictionary.
        """
        payload: dict[str, object] = {
            "op": "reduce_cost",
            "output": index,
            "assignments": op_slots[op.assignments_id],
            "cost_mode": op.cost_mode,
        }
        if op.cost_mode == COST_COMPOSITE:
            costs = self.maps["costs"]
            payload.update(
                {
                    "per_assignment_slot": (
                        costs[op.per_assignment_costs] if op.per_assignment_costs else None
                    ),
                    "activation_slot": (
                        costs[op.activation_costs] if op.activation_costs else None
                    ),
                    "split_activation_slot": (
                        costs[op.split_activation_costs] if op.split_activation_costs else None
                    ),
                }
            )
        return payload


def lower_ir_to_native(ir: DecoderIR, data: DecoderData) -> dict[str, object]:
    """Validate and lower `ir` plus `data` into dense PyO3 native plan format.

    Args:
        ir (DecoderIR): IR document to validate and lower.
        data (DecoderData): Immutable instance data bound to `ir`.

    Returns:
        dict[str, object]: Dense slot-indexed plan dictionary accepted by `CompiledDecoderProblem`.

    Raises:
        ValueError: If any validation check fails.
    """
    return IRLowerer(ir, data).lower()
