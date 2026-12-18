"""Versioned dual-IR schemas, coverage matrix, and unsupported constructs for #208 PR 0.

Objective:
- Define immutable schema dataclasses separating Mathematical Model IR (`what` to optimize) from
  programmable Decoder Program IR (`how` to map random keys to phenotypes).
- Publish an inspectable capability matrix (`COVERAGE_MATRIX`) and explicit unsupported diagnostic
  codes (`UNSUPPORTED_CONSTRUCTS`).

Technical approach:
- Represent variables, affine/quadratic expressions, and constraints in `MathModelSpec`.
- Represent key layouts, static per-worker scratch buffers, acyclic pure functions, bounded loops,
  v1 assignment kernels, and fuel budgets in `DecoderProgramSpec`.

Flow (pseudocode):
1. Declare schema constants, valid enum sets, and `UNSUPPORTED_CONSTRUCTS`.
2. Define `IRValidationError`, `CoverageEntry`, and `COVERAGE_MATRIX`.
3. Define frozen dataclasses for `MathModelSpec` and `DecoderProgramSpec`.

Important criteria:
- Unsupported constructs carry explicit `UNSUPPORTED_*` codes; never drop constraints silently.
- Schema v1 (`sort_entities`, `assign_first_feasible`, `reduce_cost`) coexists cleanly inside v2.

Inputs/Outputs:
- Input: Declarative model and decoder fields supplied by fixtures or callers.
- Output: Immutable JSON-serializable IR specification structures.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from typing import Any

MATH_IR_SCHEMA_VERSION = 2
DECODER_IR_MIN_VERSION = 1
DECODER_IR_MAX_VERSION = 2
VALID_VAR_KINDS = frozenset({"binary", "integer", "continuous"})
VALID_OBJECTIVE_SENSES = frozenset({"min", "max"})
VALID_CONSTRAINT_SENSES = frozenset({"<=", ">=", "=="})
VALID_CONSTRAINT_KINDS = frozenset({"linear", "quadratic"})
VALID_SCRATCH_DTYPES = frozenset({"f64", "i64", "u32", "bool"})
VALID_SCALAR_TYPES = frozenset({"f64", "i64", "u32", "bool", "entity_id", "resource_id"})
VALID_COST_MODES = frozenset({"per_assignment", "fixed_activation"})
VALID_STMT_OPS = frozenset(
    {
        "let",
        "for_bounded",
        "while_bounded",
        "if_branch",
        "scratch_write",
        "call_pure",
        "sort_entities",
        "assign_first_feasible",
        "reduce_cost",
        "return_eval",
    }
)
BOUNDED_LOOP_OPS = frozenset({"for_bounded", "while_bounded"})

UNSUPPORTED_CONSTRUCTS: dict[str, str] = {
    "unbounded_while": "UNSUPPORTED_UNBOUNDED_LOOP",
    "while_unbounded": "UNSUPPORTED_UNBOUNDED_LOOP",
    "recursive_call": "UNSUPPORTED_RECURSION",
    "arbitrary_python_ast": "UNSUPPORTED_PYTHON_AST",
    "python_callback": "UNSUPPORTED_PYTHON_CALLBACK",
    "external_io": "UNSUPPORTED_EXTERNAL_IO",
    "dynamic_allocation": "UNSUPPORTED_DYNAMIC_ALLOCATION",
    "dynamic_alloc": "UNSUPPORTED_DYNAMIC_ALLOCATION",
    "silent_fallback": "UNSUPPORTED_SILENT_FALLBACK",
    "dropped_constraint": "UNSUPPORTED_DROPPED_CONSTRAINT",
    "general_minlp": "UNSUPPORTED_GENERAL_MINLP",
    "unbounded_variable": "UNSUPPORTED_UNBOUNDED_VARIABLE",
    "cpsat_global_constraint": "UNSUPPORTED_GLOBAL_CONSTRAINT",
    "stochastic_decoder_rng": "UNSUPPORTED_STOCHASTIC_DECODER",
    "rng_draw": "UNSUPPORTED_STOCHASTIC_DECODER",
    "non_finite_constant": "UNSUPPORTED_NON_FINITE",
}


class IRValidationError(ValueError):
    """Explicit compile-time validation error with a stable diagnostic code.

    Responsibilities:
    - Preserve machine-readable error code, offending construct, and human-readable detail.

    Attributes:
        code (str): Stable uppercase diagnostic identifier.
        construct (str): IR construct or field name that failed validation.
        detail (str): Objective description of the validation failure.
    """

    def __init__(self, code: str, construct: str, detail: str) -> None:
        """Initialize an explicit IR validation error.

        Args:
            code (str): Machine-readable diagnostic identifier.
            construct (str): Failing IR construct name.
            detail (str): Explanation of why the construct was rejected.
        """
        self.code = code
        self.construct = construct
        self.detail = detail
        super().__init__(f"[{code}] {construct}: {detail}")


@dataclass(frozen=True, slots=True)
class CoverageEntry:
    """Single row of the Issue #208 PR 0 capability and unsupported construct matrix.

    Responsibilities:
    - Record ownership, lifecycle status, and diagnostic code for one construct across layers.

    Attributes:
        layer (str): Layer (`math_ir`, `decoder_ir`, `escape_hatch`, or `verification`).
        construct (str): Language or runtime construct identifier.
        status (str): Current support status in PR 0.
        owner_issue (str): Governing GitHub issue reference.
        diagnostic_code (str): Stable error code when unsupported or guarded.
        notes (str): Scope boundary or compatibility note.
    """

    layer: str
    construct: str
    status: str
    owner_issue: str
    diagnostic_code: str
    notes: str

    def to_dict(self) -> dict[str, str]:
        """Serialize this matrix row to a JSON-compatible dictionary.

        Returns:
            dict[str, str]: Mapping containing all matrix entry fields.
        """
        return {
            "layer": self.layer,
            "construct": self.construct,
            "status": self.status,
            "owner_issue": self.owner_issue,
            "diagnostic_code": self.diagnostic_code,
            "notes": self.notes,
        }


COVERAGE_MATRIX: tuple[CoverageEntry, ...] = (
    CoverageEntry(
        layer="math_ir",
        construct="bounded_linear_vars_and_rows",
        status="supported_python_and_planned_pr1",
        owner_issue="#102/#158",
        diagnostic_code="NONE",
        notes="Reuse RKO.from_model extraction and LinearCompiler; native handoff in #158.",
    ),
    CoverageEntry(
        layer="math_ir",
        construct="bounded_quadratic_terms",
        status="supported_objective_pr8",
        owner_issue="#208",
        diagnostic_code="LOWERED_PR8_OBJECTIVE",
        notes="Objective terms lowered natively and oracle-verified; no quadratic rows.",
    ),
    CoverageEntry(
        layer="math_ir",
        construct="unbounded_vars_or_general_minlp",
        status="unsupported",
        owner_issue="#208",
        diagnostic_code="UNSUPPORTED_GENERAL_MINLP",
        notes="Open bounds, trig/transcendental nonlinearities, and CP-SAT globals rejected.",
    ),
    CoverageEntry(
        layer="decoder_ir",
        construct="sort_assign_reduce_v1",
        status="supported_rust_v1",
        owner_issue="#208",
        diagnostic_code="NONE",
        notes="Slice 1 CompiledDecoder handles sort_entities, assign_first_feasible, reduce_cost.",
    ),
    CoverageEntry(
        layer="decoder_ir",
        construct="bounded_loops_if_scratch_pure_fn_v2",
        status="spec_only_pr0_planned_pr2",
        owner_issue="#208",
        diagnostic_code="NOT_YET_LOWERED_PR2",
        notes="Validated in PR 0 spec; Rust IR v2 execution belongs to PR 2 / Slice 2.",
    ),
    CoverageEntry(
        layer="decoder_ir",
        construct="unbounded_loops_recursion_python_ast",
        status="unsupported",
        owner_issue="#208",
        diagnostic_code="UNSUPPORTED_PYTHON_AST",
        notes="Unbounded while, recursion, Python AST, IO, and heap alloc fail explicitly.",
    ),
    CoverageEntry(
        layer="escape_hatch",
        construct="numba_c_abi_or_rust_problem",
        status="supported_rust",
        owner_issue="#169/#170/#116",
        diagnostic_code="NONE",
        notes="Compiled extension preserves GIL-free execution and optional Incremental.",
    ),
    CoverageEntry(
        layer="verification",
        construct="independent_post_solve_oracle",
        status="required_all_slices",
        owner_issue="#102/#208",
        diagnostic_code="PARITY_MISMATCH",
        notes="Original model and phenotype checker verifies every returned incumbent.",
    ),
)


@dataclass(frozen=True, slots=True)
class VarSpec:
    """Typed variable declaration inside Mathematical Model IR.

    Responsibilities:
    - Declare variable identifier, discrete/continuous domain kind, and finite closed bounds.

    Attributes:
        name (str): Unique symbolic variable identifier.
        kind (str): Variable domain (`binary`, `integer`, or `continuous`).
        lower (float): Finite inclusive lower bound.
        upper (float): Finite inclusive upper bound.
    """

    name: str
    kind: str
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class LinearTerm:
    """Affine term `coeff * var` inside an objective or constraint expression.

    Responsibilities:
    - Pair a declared variable identifier with a finite real coefficient.

    Attributes:
        var (str): Declared `VarSpec.name` target.
        coeff (float): Finite scalar multiplier.
    """

    var: str
    coeff: float


@dataclass(frozen=True, slots=True)
class QuadTerm:
    """Quadratic term `coeff * var_a * var_b` inside an objective or quadratic row.

    Responsibilities:
    - Pair two declared variable identifiers with a finite real coefficient.

    Attributes:
        var_a (str): First declared `VarSpec.name` operand.
        var_b (str): Second declared `VarSpec.name` operand.
        coeff (float): Finite scalar multiplier.
    """

    var_a: str
    var_b: str
    coeff: float


@dataclass(frozen=True, slots=True)
class ConstraintSpec:
    """Typed equality or inequality constraint inside Mathematical Model IR.

    Responsibilities:
    - Store constraint name, relational sense, affine/quadratic terms, and finite RHS.

    Attributes:
        name (str): Unique constraint identifier.
        sense (str): Relational operator (`<=`, `>=`, or `==`).
        linear_terms (tuple[LinearTerm, ...]): Affine left-hand side terms.
        rhs (float): Finite right-hand side constant.
        quadratic_terms (tuple[QuadTerm, ...]): Optional quadratic terms.
        kind (str): Constraint class (`linear` or `quadratic`).
    """

    name: str
    sense: str
    linear_terms: tuple[LinearTerm, ...]
    rhs: float
    quadratic_terms: tuple[QuadTerm, ...] = ()
    kind: str = "linear"


@dataclass(frozen=True, slots=True)
class MathModelSpec:
    """Top-level Mathematical Model IR declaration (`what` to optimize).

    Responsibilities:
    - Hold typed variables, objective terms, constraints, and explicit unsupported markers.

    Attributes:
        schema_version (int): Mathematical IR schema revision (`2`).
        family (str): Problem family identifier.
        objective_sense (str): Optimization direction (`min` or `max`).
        variables (tuple[VarSpec, ...]): Non-empty declared decision variables.
        objective_terms (tuple[LinearTerm, ...]): Affine objective terms.
        objective_constant (float): Finite scalar objective offset.
        constraints (tuple[ConstraintSpec, ...]): Model constraints.
        objective_quad_terms (tuple[QuadTerm, ...]): Optional quadratic objective terms.
        unsupported_features (tuple[str, ...]): Explicit markers causing compile rejection.
    """

    schema_version: int
    family: str
    objective_sense: str
    variables: tuple[VarSpec, ...]
    objective_terms: tuple[LinearTerm, ...]
    objective_constant: float
    constraints: tuple[ConstraintSpec, ...]
    objective_quad_terms: tuple[QuadTerm, ...] = ()
    unsupported_features: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this mathematical specification to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Recursive dictionary representation of the model spec.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True)
class KeySliceDecl:
    """Named contiguous segment of the input random-key vector.

    Responsibilities:
    - Partition `[0, key_dimension)` without gaps or overlaps.

    Attributes:
        name (str): Symbolic key slice identifier.
        offset (int): Zero-based starting index.
        length (int): Positive number of random keys covered.
    """

    name: str
    offset: int
    length: int


@dataclass(frozen=True, slots=True)
class ScratchDecl:
    """Statically sized per-worker scratch buffer declaration.

    Responsibilities:
    - Declare fixed-capacity typed scratch arrays reusable across evaluations.

    Attributes:
        name (str): Unique scratch buffer name.
        dtype (str): Element type (`f64`, `i64`, `u32`, or `bool`).
        length (int): Positive static element capacity.
    """

    name: str
    dtype: str
    length: int


@dataclass(frozen=True, slots=True)
class PureFunctionDecl:
    """Pure, non-recursive user-defined helper callable inside Decoder Program IR.

    Responsibilities:
    - Declare parameter/return types, static callees, and worst-case step bound.

    Attributes:
        name (str): Unique function name.
        params (tuple[tuple[str, str], ...]): Pairs of `(param_name, scalar_type)`.
        return_type (str): Declared return scalar type.
        calls (tuple[str, ...]): Static callee names used for cycle detection.
        step_bound (int): Positive worst-case execution step budget per call.
    """

    name: str
    params: tuple[tuple[str, str], ...]
    return_type: str
    calls: tuple[str, ...]
    step_bound: int


@dataclass(frozen=True, slots=True)
class StmtDecl:
    """Typed statement or kernel invocation in a bounded Decoder Program IR.

    Responsibilities:
    - Represent control flow, bounded loops, scratch writes, pure calls, or v1 kernels.

    Attributes:
        op (str): Statement opcode from `VALID_STMT_OPS` (unsupported ops fail explicitly).
        max_steps (int | None): Positive iteration bound for loop opcodes.
        target (str | None): Target scratch buffer name for `scratch_write`.
        callee (str | None): Target function name for `call_pure`.
        cost_mode (str | None): Objective mode for `reduce_cost`.
        detail (str | None): Optional human-readable statement note.
    """

    op: str
    max_steps: int | None = None
    target: str | None = None
    callee: str | None = None
    cost_mode: str | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class DecoderProgramSpec:
    """Top-level Decoder Program IR declaration (`how` to map keys to phenotype).

    Responsibilities:
    - Declare key layout, fixed scratch buffers, pure functions, statements, and fuel bound.

    Attributes:
        schema_version (int): Decoder IR revision (`1` for v1 subset, `2` for programmable IR).
        family (str): Problem family identifier.
        key_dimension (int): Positive total random-key dimension.
        key_slices (tuple[KeySliceDecl, ...]): Contiguous partition of `[0, key_dimension)`.
        scratch_buffers (tuple[ScratchDecl, ...]): Fixed-size per-thread scratch declarations.
        functions (tuple[PureFunctionDecl, ...]): Acyclic pure helper functions.
        statements (tuple[StmtDecl, ...]): Ordered program statements ending in `return_eval`.
        max_fuel (int): Positive maximum evaluation step budget.
        target (str): Execution target (`rust` only; non-Rust rejects explicitly).
    """

    schema_version: int
    family: str
    key_dimension: int
    key_slices: tuple[KeySliceDecl, ...]
    scratch_buffers: tuple[ScratchDecl, ...]
    functions: tuple[PureFunctionDecl, ...]
    statements: tuple[StmtDecl, ...]
    max_fuel: int
    target: str = "rust"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this decoder specification to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Recursive dictionary representation of the decoder spec.
        """
        return asdict(self)
