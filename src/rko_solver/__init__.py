"""Public package interface for the RKO optimization library.

Objective:
- Expose stable package-level imports for the RKO orchestration entrypoints.

Technical approach:
- Mark `src/rko_solver` as a regular Python package for tooling compatibility.
- Export RKO and RKOResult as the primary class-based API.
- Export the problem definitions `Callbacks`, `Numba`, `NativeObjective` and `Blocks`;
  built-in problems live in the lazily loaded `problems` module.
- Expose optional post-solve assessment and bounded domain-check records.
- Preserve run as a compatibility adapter.

Flow (pseudocode):
1. Import the solver, result and compatibility adapter.
2. Expose stable symbols through __all__.

Important criteria:
- Keep package API minimal and explicit.

Inputs/Outputs:
- Input: internal module symbols.
- Output: package-level exports.
"""

from . import problems
from .assessment import SolutionAssessment
from .assessment import ValidationCheck
from .assessment import ValidationReport
from .assessment import assess_result
from .declarative import CompiledProgram
from .declarative import CostSpec
from .declarative import DecodedAssignment
from .declarative import Decoder
from .declarative import DecoderData
from .declarative import DecoderIR
from .declarative import GroupConfig
from .declarative import IntervalTable
from .declarative import RelationCsr
from .modeling import CompiledDecoderProgram
from .modeling import CompiledMathModel
from .modeling import CompiledSolveOutcome
from .modeling import DecodedProgramResult
from .modeling import DecoderProgramBuilder
from .modeling import DecoderProgramIR
from .modeling import DecoderProgramOracle
from .modeling import MathModel
from .modeling import MathModelError
from .modeling import MathModelEvaluation
from .modeling import MathModelIR
from .modeling import MathModelOracle
from .modeling import MathOracleReport
from .modeling import ProgramIRValidationError
from .modeling import compile_problem
from .modeling import solve_compiled
from .modeling.linear import RepairDiagnostic
from .modeling.results import ModelAssignment
from .modeling.results import ModelResult
from .modeling.results import ModelSolution
from .orchestration.engine import MIN_KEYS_CPP_IPR
from .orchestration.types import InitialKeysMetadata
from .orchestration.types import PoolInitializationMetadata
from .orchestration.types import SearchMetadata
from .problem import Blocks
from .problem import Callbacks
from .problem import NativeObjective
from .problem import Numba
from .rko_main import run
from .solver import RKO
from .solver import RKOResult
from .thread_limits import worker_thread_limit

__all__ = [
    "RKO",
    "Callbacks",
    "NativeObjective",
    "Numba",
    "Blocks",
    "CompiledDecoderProgram",
    "CompiledMathModel",
    "CompiledProgram",
    "CompiledSolveOutcome",
    "CostSpec",
    "DecodedAssignment",
    "DecodedProgramResult",
    "Decoder",
    "DecoderData",
    "DecoderIR",
    "DecoderProgramBuilder",
    "DecoderProgramIR",
    "DecoderProgramOracle",
    "GroupConfig",
    "IntervalTable",
    "MathModel",
    "MathModelError",
    "MathModelEvaluation",
    "MathModelIR",
    "MathModelOracle",
    "MathOracleReport",
    "ProgramIRValidationError",
    "RelationCsr",
    "problems",
    "RKOResult",
    "ModelAssignment",
    "ModelResult",
    "ModelSolution",
    "RepairDiagnostic",
    "SearchMetadata",
    "PoolInitializationMetadata",
    "InitialKeysMetadata",
    "MIN_KEYS_CPP_IPR",
    "run",
    "ValidationCheck",
    "ValidationReport",
    "SolutionAssessment",
    "assess_result",
    "compile_problem",
    "solve_compiled",
    "worker_thread_limit",
]
