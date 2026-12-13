"""Public exports for the experimental Slice 1 declarative decoder compiler.

Objective:
- Expose the typed Python builder, immutable data/IR structures, and compiled program handle
  without importing the native extension at module import time.

Technical approach:
- Re-export data, IR, builder, and program symbols from `.data`, `.ir`, `.builder`, and `.program`.

Flow (pseudocode):
1. Import public classes and constants from internal declarative modules.
2. Publish `__all__`.

Important criteria:
- Importing `rko_solver.declarative` performs no native extension loading.

Inputs/Outputs:
- Input: Internal `.data`, `.ir`, `.builder`, and `.program` symbols.
- Output: Public package-level declarative decoder API.
"""

from __future__ import annotations

from .builder import AssignmentRef
from .builder import CostRef
from .builder import Decoder
from .builder import KeySliceRef
from .builder import OrderRef
from .data import COST_FIXED_ACTIVATION
from .data import COST_PER_ASSIGNMENT
from .data import DEFAULT_INFEASIBILITY_PENALTY
from .data import UNASSIGNED
from .data import DecoderData
from .ir import IR_SCHEMA_VERSION
from .ir import AssignFirstFeasibleOp
from .ir import DecoderIR
from .ir import KeySliceSpec
from .ir import ReduceCostOp
from .ir import SortEntitiesOp
from .program import CompiledProgram
from .program import DecodedAssignment

__all__ = [
    "AssignmentRef",
    "AssignFirstFeasibleOp",
    "COST_FIXED_ACTIVATION",
    "COST_PER_ASSIGNMENT",
    "CompiledProgram",
    "CostRef",
    "DEFAULT_INFEASIBILITY_PENALTY",
    "DecodedAssignment",
    "Decoder",
    "DecoderData",
    "DecoderIR",
    "IR_SCHEMA_VERSION",
    "KeySliceRef",
    "KeySliceSpec",
    "OrderRef",
    "ReduceCostOp",
    "SortEntitiesOp",
    "UNASSIGNED",
]
