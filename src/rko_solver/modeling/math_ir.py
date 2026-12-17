"""Public mathematical model interface.

Objective:
- Keep model declarations, builder, and serialized specifications importable together.

Technical approach:
- Re-export the modeling types from their implementation modules.

Flow (pseudocode):
1. Import the declaration and expression types.
2. Import the canonical model and its builder.
3. Expose their existing names from this module.

Important criteria:
- Keep existing import paths for model callers.

Inputs/Outputs:
- Input: Imports from the mathematical modeling interface.
- Output: The canonical modeling symbols.
"""

from ._math_builder import MathModel as MathModel
from ._math_declarations import IndexKey as IndexKey
from ._math_declarations import MathModelError as MathModelError
from ._math_declarations import ObjectiveSense as ObjectiveSense
from ._math_declarations import ParameterSpec as ParameterSpec
from ._math_declarations import VarDomain as VarDomain
from ._math_declarations import VarSpec as VarSpec
from ._math_expressions import LinearExpr as LinearExpr
from ._math_expressions import VarRef as VarRef
from ._math_model_ir import MATH_MODEL_IR_SCHEMA_VERSION as MATH_MODEL_IR_SCHEMA_VERSION
from ._math_model_ir import ConstraintSpec as ConstraintSpec
from ._math_model_ir import MathModelIR as MathModelIR
from ._math_model_ir import ObjectiveSpec as ObjectiveSpec
from ._math_model_ir import quad_endpoints as quad_endpoints
