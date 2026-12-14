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

from .integration import CompiledSolveOutcome
from .integration import compile_problem
from .integration import solve_compiled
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
from .program_ir import PROGRAM_IR_SCHEMA_VERSION
from .program_ir import ArrayHandle
from .program_ir import BoolExpr
from .program_ir import CompiledDecoderProgram
from .program_ir import DecodedProgramResult
from .program_ir import DecoderProgramBuilder
from .program_ir import DecoderProgramIR
from .program_ir import F64Expr
from .program_ir import I64Expr
from .program_ir import ProgramIRValidationError
from .program_ir import PureFunctionHandle
from .program_ir import ScalarSlot
from .program_oracle import DecoderProgramOracle

__all__ = [
    "ArrayHandle",
    "BoolExpr",
    "CompiledDecoderProgram",
    "CompiledMathModel",
    "CompiledSolveOutcome",
    "ConstraintSpec",
    "DecodedProgramResult",
    "DecoderProgramBuilder",
    "DecoderProgramIR",
    "DecoderProgramOracle",
    "F64Expr",
    "I64Expr",
    "LinearExpr",
    "MATH_MODEL_IR_SCHEMA_VERSION",
    "MathModel",
    "MathModelError",
    "MathModelEvaluation",
    "MathModelIR",
    "MathModelOracle",
    "MathOracleReport",
    "ObjectiveSpec",
    "PROGRAM_IR_SCHEMA_VERSION",
    "ParameterSpec",
    "ProgramIRValidationError",
    "PureFunctionHandle",
    "ScalarSlot",
    "VarRef",
    "VarSpec",
    "compile_problem",
    "solve_compiled",
]
