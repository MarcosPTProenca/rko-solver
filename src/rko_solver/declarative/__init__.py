"""Public exports for the experimental Slice 1 and Slice 2 declarative decoder compiler.

Objective:
- Expose the typed Python builder, predicates, immutable table/data/IR containers, and
  compiled program handle without importing `_native` at module import time.

Technical approach:
- Re-export public symbols from `.data`, `.tables`, `.predicates`, `.ir`, `.specs`,
  `.builder`, and `.program`.

Flow (pseudocode):
1. Import public classes and constants from internal declarative modules.
2. Publish sorted `__all__`.

Important criteria:
- Importing `rko_solver.declarative` performs zero native extension loading.

Inputs/Outputs:
- Input: Internal declarative package symbols.
- Output: Public package-level declarative decoder API.
"""

from __future__ import annotations

from .builder import Decoder
from .data import COST_COMPOSITE
from .data import COST_FIXED_ACTIVATION
from .data import COST_PER_ASSIGNMENT
from .data import DEFAULT_INFEASIBILITY_PENALTY
from .data import UNASSIGNED
from .data import DecoderData
from .ir import IR_SCHEMA_VERSION
from .ir import IR_SCHEMA_VERSION_V2
from .ir import POLICY_FIRST_FEASIBLE
from .ir import POLICY_FIRST_FEASIBLE_SOFT_CAPACITY
from .ir import AssignFirstFeasibleOp
from .ir import DecoderIR
from .ir import FilterCandidatesOp
from .ir import GroupCompatibleOp
from .ir import KeySliceSpec
from .ir import ReduceCostOp
from .ir import SortEntitiesOp
from .ir import SplitByCapacityOp
from .periods import PeriodHorizon
from .predicates import AllOfPredicate
from .predicates import AttrEqPredicate
from .predicates import CapacityFitsPredicate
from .predicates import CompatiblePredicate
from .predicates import InSetPredicate
from .predicates import NoTimeConflictPredicate
from .predicates import SameAttrPredicate
from .program import CompiledProgram
from .program import DecodedAssignment
from .specs import AssignmentRef
from .specs import CandidateSetRef
from .specs import CostRef
from .specs import CostSpec
from .specs import GroupConfig
from .specs import GroupRef
from .specs import KeySliceRef
from .specs import OrderRef
from .specs import SplitRef
from .tables import RELATION_ENTITY_ENTITY
from .tables import RELATION_ENTITY_RESOURCE
from .tables import IntervalTable
from .tables import RelationCsr

__all__ = [
    "AllOfPredicate",
    "AssignFirstFeasibleOp",
    "AssignmentRef",
    "AttrEqPredicate",
    "COST_COMPOSITE",
    "COST_FIXED_ACTIVATION",
    "COST_PER_ASSIGNMENT",
    "CandidateSetRef",
    "CapacityFitsPredicate",
    "CompatiblePredicate",
    "CompiledProgram",
    "CostRef",
    "CostSpec",
    "DEFAULT_INFEASIBILITY_PENALTY",
    "DecodedAssignment",
    "Decoder",
    "DecoderData",
    "DecoderIR",
    "FilterCandidatesOp",
    "GroupCompatibleOp",
    "GroupConfig",
    "GroupRef",
    "IR_SCHEMA_VERSION",
    "IR_SCHEMA_VERSION_V2",
    "InSetPredicate",
    "IntervalTable",
    "KeySliceRef",
    "KeySliceSpec",
    "NoTimeConflictPredicate",
    "OrderRef",
    "POLICY_FIRST_FEASIBLE",
    "POLICY_FIRST_FEASIBLE_SOFT_CAPACITY",
    "PeriodHorizon",
    "RELATION_ENTITY_ENTITY",
    "RELATION_ENTITY_RESOURCE",
    "ReduceCostOp",
    "RelationCsr",
    "SameAttrPredicate",
    "SortEntitiesOp",
    "SplitByCapacityOp",
    "SplitRef",
    "UNASSIGNED",
]
