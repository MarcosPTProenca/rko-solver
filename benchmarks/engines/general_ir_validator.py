"""Compile-time validator for Issue #208 PR 0 dual-IR specifications.

Objective:
- Enforce domains, bounds, key-slice partitions, statically sized scratch arrays, acyclic pure
  helper call graphs, bounded control flow, and explicit unsupported diagnostics before lowering.

Technical approach:
- Validate `MathModelSpec` variables, affine/quadratic expressions, and constraint senses/kinds.
- Validate `DecoderProgramSpec` headers, key layouts, scratch buffers, 3-color DFS call graphs,
  statement operands, and worst-case static step counts against `max_fuel`.
- Enforce boundary ownership metadata linking model, decoder, and independent verifier.

Flow (pseudocode):
1. Validate mathematical model schema, unsupported flags, variables, objective, and rows.
2. Validate decoder header (`schema_version`, `target="rust"`, positive `max_fuel`), key slices,
   scratch buffers, acyclic pure helper functions, and bounded statements ending in `return_eval`.
3. Confirm matching problem family across layers and return explicit ownership contract metadata.

Important criteria:
- Every validation method stays concise (`CCN <= 7`) and fails explicitly via `IRValidationError`.
- Non-Rust targets, recursion, unbounded loops, and unsupported constructs never fall back.

Inputs/Outputs:
- Input: `MathModelSpec` and/or `DecoderProgramSpec` instances.
- Output: Validated contracts or `IRValidationError` carrying `(code, construct, detail)`.
"""

from __future__ import annotations

import math
from benchmarks.engines.general_ir_spec import BOUNDED_LOOP_OPS
from benchmarks.engines.general_ir_spec import DECODER_IR_MAX_VERSION
from benchmarks.engines.general_ir_spec import DECODER_IR_MIN_VERSION
from benchmarks.engines.general_ir_spec import MATH_IR_SCHEMA_VERSION
from benchmarks.engines.general_ir_spec import UNSUPPORTED_CONSTRUCTS
from benchmarks.engines.general_ir_spec import VALID_CONSTRAINT_KINDS
from benchmarks.engines.general_ir_spec import VALID_CONSTRAINT_SENSES
from benchmarks.engines.general_ir_spec import VALID_COST_MODES
from benchmarks.engines.general_ir_spec import VALID_OBJECTIVE_SENSES
from benchmarks.engines.general_ir_spec import VALID_SCALAR_TYPES
from benchmarks.engines.general_ir_spec import VALID_SCRATCH_DTYPES
from benchmarks.engines.general_ir_spec import VALID_STMT_OPS
from benchmarks.engines.general_ir_spec import VALID_VAR_KINDS
from benchmarks.engines.general_ir_spec import ConstraintSpec
from benchmarks.engines.general_ir_spec import DecoderProgramSpec
from benchmarks.engines.general_ir_spec import IRValidationError
from benchmarks.engines.general_ir_spec import KeySliceDecl
from benchmarks.engines.general_ir_spec import LinearTerm
from benchmarks.engines.general_ir_spec import MathModelSpec
from benchmarks.engines.general_ir_spec import PureFunctionDecl
from benchmarks.engines.general_ir_spec import QuadTerm
from benchmarks.engines.general_ir_spec import ScratchDecl
from benchmarks.engines.general_ir_spec import StmtDecl
from benchmarks.engines.general_ir_spec import VarSpec


class GeneralIRValidator:
    """Strict compile-time validator for Mathematical Model and Decoder Program IRs.

    Responsibilities:
    - Validate domains, bounds, key partitions, acyclic call graphs, and termination budgets.
    - Reject unsupported constructs explicitly with `IRValidationError` codes.
    """

    @staticmethod
    def _require_finite(value: float, construct: str, detail: str) -> None:
        """Ensure a numeric constant is non-boolean and finite.

        Args:
            value (float): Numeric value to check.
            construct (str): Offending field or construct label.
            detail (str): Error context when check fails.

        Raises:
            IRValidationError: If `value` is a bool or not finite.
        """
        if isinstance(value, bool) or not math.isfinite(float(value)):
            raise IRValidationError("UNSUPPORTED_NON_FINITE", construct, detail)

    @staticmethod
    def _check_discrete_bounds(var: VarSpec) -> None:
        """Validate domain-specific integrality rules for binary and integer variables.

        Args:
            var (VarSpec): Variable declaration with validated finite bounds.

        Raises:
            IRValidationError: If binary or integer bounds violate integrality constraints.
        """
        if var.kind == "binary" and {var.lower, var.upper} - {0.0, 1.0}:
            raise IRValidationError(
                "INVALID_BINARY_BOUNDS", var.name, "binary bounds must lie in {0, 1}"
            )
        if var.kind == "integer" and (
            not float(var.lower).is_integer() or not float(var.upper).is_integer()
        ):
            raise IRValidationError(
                "INVALID_INTEGER_BOUNDS", var.name, "integer bounds must be whole numbers"
            )

    @classmethod
    def _validate_var_bounds(cls, var: VarSpec) -> None:
        """Check variable kind and closed finite domain bounds.

        Args:
            var (VarSpec): Variable declaration to check.

        Raises:
            IRValidationError: If domain kind or bounds violate finite closed rules.
        """
        if var.kind not in VALID_VAR_KINDS:
            raise IRValidationError(
                "UNSUPPORTED_VAR_KIND", var.name, f"unsupported kind {var.kind!r}"
            )
        cls._require_finite(var.lower, var.name, "lower bound must be finite")
        cls._require_finite(var.upper, var.name, "upper bound must be finite")
        if var.lower > var.upper:
            raise IRValidationError("INVALID_BOUNDS", var.name, "lower bound exceeds upper bound")
        cls._check_discrete_bounds(var)

    @classmethod
    def _validate_variables(cls, variables: tuple[VarSpec, ...]) -> set[str]:
        """Validate non-empty unique variables and return declared names.

        Args:
            variables (tuple[VarSpec, ...]): Declared variables.

        Returns:
            set[str]: Set of validated unique variable names.

        Raises:
            IRValidationError: If variable list is empty or contains duplicates/bad names.
        """
        if not variables:
            raise IRValidationError("EMPTY_VARIABLES", "variables", "must declare >= 1 variable")
        seen: set[str] = set()
        for var in variables:
            if not var.name or var.name in seen:
                raise IRValidationError(
                    "DUPLICATE_OR_EMPTY_VAR",
                    var.name or "<empty>",
                    "unique variable name required",
                )
            seen.add(var.name)
            cls._validate_var_bounds(var)
        return seen

    @classmethod
    def _validate_linear_terms(
        cls,
        terms: tuple[LinearTerm, ...],
        var_names: set[str],
        owner: str,
    ) -> None:
        """Check that linear terms reference declared variables with finite coefficients.

        Args:
            terms (tuple[LinearTerm, ...]): Affine terms to validate.
            var_names (set[str]): Valid declared variable identifiers.
            owner (str): Enclosing objective or constraint name.

        Raises:
            IRValidationError: If any variable is unknown or coefficient is non-finite.
        """
        for term in terms:
            if term.var not in var_names:
                raise IRValidationError("UNKNOWN_VARIABLE", owner, f"unknown variable {term.var!r}")
            cls._require_finite(term.coeff, owner, f"non-finite coeff on {term.var!r}")

    @classmethod
    def _validate_quad_terms(
        cls,
        terms: tuple[QuadTerm, ...],
        var_names: set[str],
        owner: str,
    ) -> None:
        """Check quadratic variable references and finite coefficients.

        Args:
            terms (tuple[QuadTerm, ...]): Quadratic terms to validate.
            var_names (set[str]): Valid declared variable identifiers.
            owner (str): Enclosing objective or constraint name.

        Raises:
            IRValidationError: If either operand is unknown or coefficient is non-finite.
        """
        for term in terms:
            if term.var_a not in var_names or term.var_b not in var_names:
                raise IRValidationError(
                    "UNKNOWN_VARIABLE",
                    owner,
                    f"unknown quadratic vars ({term.var_a!r}, {term.var_b!r})",
                )
            cls._require_finite(term.coeff, owner, "non-finite quadratic coefficient")

    @classmethod
    def _validate_constraints(
        cls,
        constraints: tuple[ConstraintSpec, ...],
        var_names: set[str],
    ) -> None:
        """Validate constraint uniqueness, sense, kind, terms, and finite RHS.

        Args:
            constraints (tuple[ConstraintSpec, ...]): Model constraints.
            var_names (set[str]): Valid variable identifiers.

        Raises:
            IRValidationError: If any constraint has an unsupported kind, sense, or term.
        """
        seen: set[str] = set()
        for row in constraints:
            if not row.name or row.name in seen:
                raise IRValidationError(
                    "DUPLICATE_CONSTRAINT",
                    row.name or "<empty>",
                    "unique constraint name required",
                )
            seen.add(row.name)
            if row.kind not in VALID_CONSTRAINT_KINDS:
                raise IRValidationError(
                    "UNSUPPORTED_CONSTRAINT", row.name, f"unsupported kind {row.kind!r}"
                )
            if row.sense not in VALID_CONSTRAINT_SENSES:
                raise IRValidationError(
                    "INVALID_SENSE", row.name, f"unsupported sense {row.sense!r}"
                )
            cls._require_finite(row.rhs, row.name, "constraint rhs must be finite")
            cls._validate_linear_terms(row.linear_terms, var_names, row.name)
            cls._validate_quad_terms(row.quadratic_terms, var_names, row.name)

    @classmethod
    def validate_math_model(cls, spec: MathModelSpec) -> None:
        """Validate a complete Mathematical Model IR specification.

        Args:
            spec (MathModelSpec): Mathematical model spec to validate.

        Raises:
            IRValidationError: If schema, unsupported markers, variables, or rows are invalid.
        """
        if spec.schema_version != MATH_IR_SCHEMA_VERSION:
            raise IRValidationError(
                "UNSUPPORTED_SCHEMA", "math_ir", f"expected schema {MATH_IR_SCHEMA_VERSION}"
            )
        if spec.unsupported_features:
            first = spec.unsupported_features[0]
            code = UNSUPPORTED_CONSTRUCTS.get(first, "UNSUPPORTED_MATH_FEATURE")
            raise IRValidationError(code, first, "construct is unsupported in MathModelSpec")
        if spec.objective_sense not in VALID_OBJECTIVE_SENSES:
            raise IRValidationError(
                "INVALID_OBJECTIVE_SENSE", spec.family, f"invalid sense {spec.objective_sense!r}"
            )
        cls._require_finite(
            spec.objective_constant, "objective_constant", "constant must be finite"
        )
        var_names = cls._validate_variables(spec.variables)
        cls._validate_linear_terms(spec.objective_terms, var_names, "objective")
        cls._validate_quad_terms(spec.objective_quad_terms, var_names, "objective")
        cls._validate_constraints(spec.constraints, var_names)

    @staticmethod
    def _check_slice_item(item: KeySliceDecl, seen: set[str], cursor: int) -> int:
        """Validate one key slice entry and advance the contiguous key offset cursor.

        Args:
            item (KeySliceDecl): Key slice descriptor.
            seen (set[str]): Previously seen slice names.
            cursor (int): Expected starting offset.

        Returns:
            int: Updated offset cursor after this slice.

        Raises:
            IRValidationError: If name is duplicated/empty, length non-positive, or gapped.
        """
        if not item.name or item.name in seen:
            raise IRValidationError(
                "INVALID_KEY_SLICE", item.name or "<empty>", "unique slice name required"
            )
        if item.length <= 0 or item.offset != cursor:
            raise IRValidationError(
                "INVALID_KEY_SLICE", item.name, "slices must be contiguous from 0"
            )
        seen.add(item.name)
        return cursor + item.length

    @classmethod
    def _validate_key_slices(cls, slices: tuple[KeySliceDecl, ...], key_dimension: int) -> None:
        """Ensure named key slices contiguously partition `[0, key_dimension)`.

        Args:
            slices (tuple[KeySliceDecl, ...]): Declared key slices.
            key_dimension (int): Total chromosome length.

        Raises:
            IRValidationError: If slices are empty, duplicate, non-positive, or gapped/overlapping.
        """
        if key_dimension <= 0 or not slices:
            raise IRValidationError(
                "INVALID_KEY_LAYOUT", "key_slices", "key_dimension and key_slices must be non-empty"
            )
        seen: set[str] = set()
        cursor = 0
        for item in sorted(slices, key=lambda s: s.offset):
            cursor = cls._check_slice_item(item, seen, cursor)
        if cursor != key_dimension:
            raise IRValidationError(
                "KEY_DIMENSION_MISMATCH", "key_dimension", "slice lengths must equal key_dimension"
            )

    @staticmethod
    def _validate_scratch(buffers: tuple[ScratchDecl, ...]) -> set[str]:
        """Validate fixed-capacity scratch declarations and return their unique names.

        Args:
            buffers (tuple[ScratchDecl, ...]): Static per-worker scratch buffers.

        Returns:
            set[str]: Declared scratch buffer names.

        Raises:
            IRValidationError: If a buffer has invalid dtype, duplicate name, or non-positive size.
        """
        names: set[str] = set()
        for buf in buffers:
            if not buf.name or buf.name in names:
                raise IRValidationError(
                    "DUPLICATE_SCRATCH", buf.name or "<empty>", "unique scratch name required"
                )
            if buf.dtype not in VALID_SCRATCH_DTYPES or buf.length <= 0:
                raise IRValidationError(
                    "INVALID_SCRATCH", buf.name, "invalid dtype or non-positive static capacity"
                )
            names.add(buf.name)
        return names

    @staticmethod
    def _detect_cycles(graph: dict[str, tuple[str, ...]]) -> None:
        """Reject direct or mutual recursion across declared pure functions.

        Args:
            graph (dict[str, tuple[str, ...]]): Mapping from function name to static callees.

        Raises:
            IRValidationError: If an unknown callee or call cycle is detected.
        """
        state: dict[str, int] = {}

        def visit(node: str) -> None:
            """Visit one call-graph node using 3-color DFS cycle detection.

            Args:
                node (str): Function identifier being explored.

            Raises:
                IRValidationError: If a missing callee or cycle is reached.
            """
            if state.get(node) == 1:
                raise IRValidationError("UNSUPPORTED_RECURSION", node, "recursive calls forbidden")
            if state.get(node) == 2:
                return
            state[node] = 1
            for callee in graph[node]:
                if callee not in graph:
                    raise IRValidationError("UNKNOWN_CALLEE", callee, f"called by {node!r}")
                visit(callee)
            state[node] = 2

        for fn_name in graph:
            visit(fn_name)

    @staticmethod
    def _validate_fn_params(fn: PureFunctionDecl) -> None:
        """Validate parameter names and scalar types on one pure helper function.

        Args:
            fn (PureFunctionDecl): Function declaration to check.

        Raises:
            IRValidationError: If any parameter name is empty or type unsupported.
        """
        for pname, ptype in fn.params:
            if not pname or ptype not in VALID_SCALAR_TYPES:
                raise IRValidationError(
                    "INVALID_PARAM", fn.name, f"invalid parameter ({pname!r}, {ptype!r})"
                )

    @classmethod
    def _validate_single_function(
        cls,
        fn: PureFunctionDecl,
        seen: dict[str, PureFunctionDecl],
        max_fuel: int,
    ) -> None:
        """Validate one pure helper function signature, parameters, and step bound.

        Args:
            fn (PureFunctionDecl): Function declaration to check.
            seen (dict[str, PureFunctionDecl]): Already registered functions.
            max_fuel (int): Total program fuel ceiling.

        Raises:
            IRValidationError: If name, return type, params, or step bound are invalid.
        """
        if not fn.name or fn.name in seen or fn.return_type not in VALID_SCALAR_TYPES:
            raise IRValidationError(
                "INVALID_FUNCTION", fn.name or "<empty>", "duplicate name or bad return_type"
            )
        if not (0 < fn.step_bound <= max_fuel):
            raise IRValidationError(
                "FUEL_EXCEEDED", fn.name, "function step_bound must be in (0, max_fuel]"
            )
        cls._validate_fn_params(fn)

    @classmethod
    def _validate_functions(
        cls,
        functions: tuple[PureFunctionDecl, ...],
        max_fuel: int,
    ) -> dict[str, PureFunctionDecl]:
        """Validate pure helper signatures, positive bounds, and acyclic call graph.

        Args:
            functions (tuple[PureFunctionDecl, ...]): Declared pure helper functions.
            max_fuel (int): Maximum program evaluation fuel.

        Returns:
            dict[str, PureFunctionDecl]: Mapping from function name to validated declaration.

        Raises:
            IRValidationError: If signatures, step bounds, or call edges are invalid.
        """
        fn_map: dict[str, PureFunctionDecl] = {}
        for fn in functions:
            cls._validate_single_function(fn, fn_map, max_fuel)
            fn_map[fn.name] = fn
        cls._detect_cycles({name: fn.calls for name, fn in fn_map.items()})
        return fn_map

    @staticmethod
    def _validate_stmt_op(stmt: StmtDecl) -> None:
        """Check statement opcode against supported and explicitly unsupported sets.

        Args:
            stmt (StmtDecl): Statement declaration to inspect.

        Raises:
            IRValidationError: If opcode is unsupported or unrecognized.
        """
        if stmt.op in UNSUPPORTED_CONSTRUCTS:
            raise IRValidationError(
                UNSUPPORTED_CONSTRUCTS[stmt.op], stmt.op, stmt.detail or "unsupported IR statement"
            )
        if stmt.op not in VALID_STMT_OPS:
            raise IRValidationError("UNSUPPORTED_STATEMENT", stmt.op, "unknown decoder opcode")

    @staticmethod
    def _validate_stmt_operands(
        stmt: StmtDecl,
        fn_map: dict[str, PureFunctionDecl],
        scratch_names: set[str],
    ) -> int:
        """Validate non-loop statement operands and return step cost.

        Args:
            stmt (StmtDecl): Validated-opcode statement node.
            fn_map (dict[str, PureFunctionDecl]): Validated pure helpers.
            scratch_names (set[str]): Validated scratch buffer names.

        Returns:
            int: Static step contribution of this statement.

        Raises:
            IRValidationError: If scratch target, callee, or cost mode is invalid.
        """
        if stmt.op == "scratch_write" and stmt.target not in scratch_names:
            raise IRValidationError(
                "UNKNOWN_SCRATCH", str(stmt.target), "undeclared scratch buffer"
            )
        if stmt.op == "call_pure":
            if stmt.callee not in fn_map:
                raise IRValidationError("UNKNOWN_CALLEE", str(stmt.callee), "undeclared callee")
            return fn_map[stmt.callee].step_bound
        if stmt.op == "reduce_cost" and stmt.cost_mode not in VALID_COST_MODES:
            raise IRValidationError(
                "INVALID_COST_MODE", stmt.op, f"unsupported cost_mode {stmt.cost_mode!r}"
            )
        return 1

    @classmethod
    def _validate_statement(
        cls,
        stmt: StmtDecl,
        fn_map: dict[str, PureFunctionDecl],
        scratch_names: set[str],
        max_fuel: int,
    ) -> int:
        """Validate one statement and return its worst-case step count contribution.

        Args:
            stmt (StmtDecl): Statement node to validate.
            fn_map (dict[str, PureFunctionDecl]): Validated pure helpers.
            scratch_names (set[str]): Validated scratch buffer names.
            max_fuel (int): Total fuel ceiling.

        Returns:
            int: Positive static step contribution of this statement.

        Raises:
            IRValidationError: If loop bounds, scratch target, callee, or cost mode fail checks.
        """
        cls._validate_stmt_op(stmt)
        if stmt.op in BOUNDED_LOOP_OPS:
            if stmt.max_steps is None or not (0 < stmt.max_steps <= max_fuel):
                raise IRValidationError("INVALID_LOOP_BOUND", stmt.op, "0 < max_steps <= max_fuel")
            return stmt.max_steps
        return cls._validate_stmt_operands(stmt, fn_map, scratch_names)

    @staticmethod
    def _validate_program_header(spec: DecoderProgramSpec) -> None:
        """Validate decoder schema revision, target backend, fuel budget, and return tail.

        Args:
            spec (DecoderProgramSpec): Decoder program specification.

        Raises:
            IRValidationError: If schema, target, fuel, or trailing return_eval fail checks.
        """
        if not (DECODER_IR_MIN_VERSION <= spec.schema_version <= DECODER_IR_MAX_VERSION):
            raise IRValidationError("UNSUPPORTED_SCHEMA", "decoder_ir", "bad schema version")
        if spec.target != "rust":
            raise IRValidationError(
                "UNSUPPORTED_TARGET", spec.target, "only target='rust' allowed (no silent fallback)"
            )
        if spec.max_fuel <= 0:
            raise IRValidationError("INVALID_FUEL", "max_fuel", "max_fuel must be positive")
        if not spec.statements or spec.statements[-1].op != "return_eval":
            raise IRValidationError("MISSING_RETURN", "statements", "must end with return_eval")

    @classmethod
    def validate_decoder_program(cls, spec: DecoderProgramSpec) -> None:
        """Validate a complete Decoder Program IR specification.

        Args:
            spec (DecoderProgramSpec): Decoder program spec to validate.

        Raises:
            IRValidationError: If schema, target, layout, scratch, loops, or fuel fail checks.
        """
        cls._validate_program_header(spec)
        cls._validate_key_slices(spec.key_slices, spec.key_dimension)
        scratch_names = cls._validate_scratch(spec.scratch_buffers)
        fn_map = cls._validate_functions(spec.functions, spec.max_fuel)
        total_steps = sum(
            cls._validate_statement(stmt, fn_map, scratch_names, spec.max_fuel)
            for stmt in spec.statements
        )
        if total_steps > spec.max_fuel:
            raise IRValidationError(
                "FUEL_EXCEEDED", "statements", f"static steps {total_steps} > {spec.max_fuel}"
            )

    @classmethod
    def validate_boundary(
        cls,
        math_spec: MathModelSpec,
        decoder_spec: DecoderProgramSpec,
    ) -> dict[str, str]:
        """Validate both IR layers and confirm matching family and explicit ownership.

        Args:
            math_spec (MathModelSpec): Mathematical problem specification.
            decoder_spec (DecoderProgramSpec): Random-key decoder specification.

        Returns:
            dict[str, str]: Ownership contract mapping for model, decoder, and verifier.

        Raises:
            IRValidationError: If either layer fails validation or families differ.
        """
        cls.validate_math_model(math_spec)
        cls.validate_decoder_program(decoder_spec)
        if not math_spec.family or math_spec.family != decoder_spec.family:
            raise IRValidationError(
                "FAMILY_MISMATCH",
                math_spec.family or "<empty>",
                f"math family {math_spec.family!r} != decoder family {decoder_spec.family!r}",
            )
        return {
            "family": math_spec.family,
            "math_ir_owner": "rko_solver.modeling",
            "decoder_ir_owner": "rko_solver.declarative",
            "verifier_owner": "independent_original_model_and_phenotype_checker",
        }
