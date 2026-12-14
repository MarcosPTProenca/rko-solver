"""Internal owned linear-model numerical representation and Mathematical Model IR.

Objective:
- Isolate generic model decoding and typed Mathematical Model IR compilation from
  optional frontend native runtimes.

Technical approach:
- Keep numerical records and compiled evaluation in `.linear`.
- Expose typed `MathModel`, versioned `MathModelIR`, independent `MathModelOracle`,
  and native `CompiledMathModel` built on top of `CompiledLinearModel`.

Flow (pseudocode):
1. Extract trusted frontend data or build a typed `MathModel`.
2. Compile a bounded owned snapshot (`CompiledLinearModel` or `CompiledMathModel`).
3. Decode keys and evaluate original objectives and constraint violations.

Important criteria:
- This numerical layer does not import optional modeling libraries or invoke external solvers.

Inputs/Outputs:
- Input: extracted linear model data or typed `MathModel` declarations.
- Output: immutable generic model evidence and native `Problem` handles.
"""

from .math_ir import MATH_MODEL_IR_SCHEMA_VERSION
from .math_ir import ConstraintSpec
from .math_ir import LinearExpr
from .math_ir import MathModel
from .math_ir import MathModelError
from .math_ir import MathModelIR
from .math_ir import ObjectiveSpec
from .math_ir import ParameterSpec
from .math_ir import VarRef
from .math_ir import VarSpec
from .math_oracle import MathModelOracle
from .math_oracle import MathOracleReport
from .math_program import CompiledMathModel
from .math_program import MathModelEvaluation

__all__ = [
    "CompiledMathModel",
    "ConstraintSpec",
    "LinearExpr",
    "MATH_MODEL_IR_SCHEMA_VERSION",
    "MathModel",
    "MathModelError",
    "MathModelEvaluation",
    "MathModelIR",
    "MathModelOracle",
    "MathOracleReport",
    "ObjectiveSpec",
    "ParameterSpec",
    "VarRef",
    "VarSpec",
]
