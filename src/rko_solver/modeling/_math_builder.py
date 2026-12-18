"""Mathematical model builder.

Objective:
- Collect declarations and lower them to the canonical mathematical model representation.

Technical approach:
- Keep related records and transformations together behind the modeling exports.

Flow (pseudocode):
1. Read model declarations or expressions.
2. Validate the relevant values and normalize their representation.
3. Return a model component or report the invalid declaration.

Important criteria:
- Preserve canonical terms and named validation diagnostics.

Inputs/Outputs:
- Input: Python model declarations and intermediate model components.
- Output: Validated components used by the mathematical model compiler.
"""

from __future__ import annotations

from ._math_declarations import IndexKey
from ._math_declarations import MathModelError
from ._math_declarations import ParameterSpec
from ._math_declarations import VarDomain
from ._math_declarations import VarSpec
from ._math_declarations import _format_index_key
from ._math_declarations import _validate_finite_real
from ._math_declarations import optional_finite_real
from ._math_declarations import validate_bounds_order
from ._math_expressions import LinearExpr
from ._math_expressions import VarRef
from ._math_model_ir import MATH_MODEL_IR_SCHEMA_VERSION
from ._math_model_ir import ConstraintSpec
from ._math_model_ir import MathModelIR
from ._math_model_ir import ObjectiveSpec
from ._math_model_ir import _canonical_quad
from .options import LinearOptions
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import TypedDict
from typing import Unpack

if TYPE_CHECKING:
    from .math_program import CompiledMathModel

_VAR_OPTION_KEYS = frozenset({"domain", "lower", "upper", "fixed"})


class VarOptions(TypedDict, total=False):
    """Optional domain and bound settings for `MathModel.add_vars`.

    Responsibilities:
    - Keep indexed variable keyword options statically typed without exceeding
      parameter-count limits.

    Attributes:
        domain (VarDomain): Variable domain (`continuous`, `integer`, or `binary`).
        lower (float | None): Finite lower bound (`0.0` default for `binary`).
        upper (float | None): Finite upper bound (`1.0` default for `binary`).
        fixed (float | None): Optional fixed value within `[lower, upper]`.
    """

    domain: VarDomain
    lower: float | None
    upper: float | None
    fixed: float | None


@dataclass(frozen=True, slots=True)
class _VarSpecInput:
    """Internal bundled specification for registering one variable.

    Responsibilities:
    - Pass variable metadata and bounds to `_register_var` without wide signatures.

    Attributes:
        name (str): Canonical unique variable name.
        domain (VarDomain): Variable domain kind.
        lower (float | None): Proposed lower bound.
        upper (float | None): Proposed upper bound.
        fixed (float | None): Optional fixed assignment.
        group (str | None): Optional indexed family name.
        index_label (str | None): Optional canonical index label.
    """

    name: str
    domain: VarDomain
    lower: float | None
    upper: float | None
    fixed: float | None
    group: str | None
    index_label: str | None


class MathModel:
    """Declarative Python builder for bounded linear and mixed-integer `MathModelIR`.

    Responsibilities:
    - Register parameters, scalar/indexed variables, affine objective, and constraints.
    - Freeze into `MathModelIR` or compile directly into a native `CompiledMathModel`.

    Attributes:
        name (str): Model name recorded in the generated IR.
    """

    def __init__(self, name: str = "math_model") -> None:
        """Initialize an empty mathematical model builder.

        Args:
            name (str): Human-readable model identifier.
        """
        self.name = str(name)
        self._parameters: dict[str, ParameterSpec] = {}
        self._variables: list[VarSpec] = []
        self._var_names: set[str] = set()
        self._objective: ObjectiveSpec | None = None
        self._constraints: list[ConstraintSpec] = []
        self._constraint_names: set[str] = set()

    @staticmethod
    def sum(terms: Iterable[VarRef | LinearExpr | int | float]) -> LinearExpr:
        """Sum an iterable of variables, affine expressions, and finite scalars.

        Args:
            terms (Iterable[VarRef | LinearExpr | int | float]): Addends to combine.

        Returns:
            LinearExpr: Canonical summed affine expression.
        """
        raw_terms: list[tuple[str, float]] = []
        constant = 0.0
        for item in terms:
            expr = LinearExpr.coerce(item)
            raw_terms.extend(expr.terms)
            constant += expr.constant
        return LinearExpr.from_terms(raw_terms, constant)

    def add_parameter(self, name: str, value: int | float) -> float:
        """Declare a named finite scalar parameter.

        Args:
            name (str): Unique parameter identifier.
            value (int | float): Finite numeric value.

        Returns:
            float: Validated parameter value.

        Raises:
            MathModelError: If `name` is duplicated or `value` is invalid.
        """
        if name in self._parameters:
            raise MathModelError("DUPLICATE_PARAMETER", f"Duplicate parameter {name!r}.")
        numeric = _validate_finite_real(value, f"parameter {name}")
        self._parameters[name] = ParameterSpec(name=name, values=(("scalar", numeric),))
        return numeric

    def add_parameter_table(
        self, name: str, values: Mapping[IndexKey, int | float]
    ) -> dict[IndexKey, float]:
        """Declare a named indexed finite parameter table.

        Args:
            name (str): Unique parameter table identifier.
            values (Mapping[IndexKey, int | float]): Mapping from index keys to finite scalars.

        Returns:
            dict[IndexKey, float]: Validated mapping preserving original keys.

        Raises:
            MathModelError: If `name` is duplicated or any entry is invalid.
        """
        if name in self._parameters:
            raise MathModelError("DUPLICATE_PARAMETER", f"Duplicate parameter {name!r}.")
        validated: dict[IndexKey, float] = {}
        entries: list[tuple[str, float]] = []
        for key, raw_val in values.items():
            label = _format_index_key(key)
            numeric = _validate_finite_real(raw_val, f"parameter {name}[{label}]")
            validated[key] = numeric
            entries.append((label, numeric))
        entries.sort(key=lambda item: item[0])
        self._parameters[name] = ParameterSpec(name=name, values=tuple(entries))
        return validated

    def add_var(
        self,
        name: str,
        *,
        domain: VarDomain = "continuous",
        lower: float | None = None,
        upper: float | None = None,
        fixed: float | None = None,
    ) -> VarRef:
        """Declare one scalar bounded variable.

        Args:
            name (str): Unique variable name.
            domain (VarDomain): Variable domain (`continuous`, `integer`, or `binary`).
            lower (float | None): Finite lower bound (defaults to `0.0` for `binary`).
            upper (float | None): Finite upper bound (defaults to `1.0` for `binary`).
            fixed (float | None): Optional fixed value within `[lower, upper]`.

        Returns:
            VarRef: Symbolic variable handle for expression building.

        Raises:
            MathModelError: If name is duplicated, domain unsupported, or bounds unbounded.
        """
        return self._register_var(
            _VarSpecInput(
                name=name,
                domain=domain,
                lower=lower,
                upper=upper,
                fixed=fixed,
                group=None,
                index_label=None,
            )
        )

    def add_vars(
        self,
        name: str,
        indices: Iterable[IndexKey],
        **options: Unpack[VarOptions],
    ) -> dict[IndexKey, VarRef]:
        """Declare a family of indexed bounded variables sharing a domain and bounds.

        Args:
            name (str): Base variable family name.
            indices (Iterable[IndexKey]): Index keys (strings, ints, or tuples thereof).
            options (VarOptions): Optional `domain`, `lower`, `upper`, and `fixed` settings.

        Returns:
            dict[IndexKey, VarRef]: Mapping from index key to symbolic `VarRef`.

        Raises:
            TypeError: If an unknown keyword argument is passed.
            MathModelError: If any generated variable name is duplicated or invalid.
        """
        unknown = set(options) - _VAR_OPTION_KEYS
        if unknown:
            bad = sorted(unknown)[0]
            raise TypeError(f"MathModel.add_vars() got an unexpected keyword argument {bad!r}")
        domain: VarDomain = options.get("domain", "continuous")
        lower = options.get("lower")
        upper = options.get("upper")
        fixed = options.get("fixed")
        created: dict[IndexKey, VarRef] = {}
        for key in indices:
            label = _format_index_key(key)
            full_name = f"{name}[{label}]"
            created[key] = self._register_var(
                _VarSpecInput(
                    name=full_name,
                    domain=domain,
                    lower=lower,
                    upper=upper,
                    fixed=fixed,
                    group=name,
                    index_label=label,
                )
            )
        return created

    def minimize(self, expr: VarRef | LinearExpr | int | float) -> None:
        """Set a minimization objective expression.

        Args:
            expr (VarRef | LinearExpr | int | float): Affine objective expression.
        """
        self._objective = ObjectiveSpec(sense="min", expr=LinearExpr.coerce(expr))

    def maximize(self, expr: VarRef | LinearExpr | int | float) -> None:
        """Set a maximization objective expression.

        Args:
            expr (VarRef | LinearExpr | int | float): Affine objective expression.
        """
        self._objective = ObjectiveSpec(sense="max", expr=LinearExpr.coerce(expr))

    def minimize_quadratic(
        self,
        expr: VarRef | LinearExpr | int | float,
        quad: Iterable[tuple[VarRef, VarRef, float]],
    ) -> None:
        """Set a minimization objective `expr + sum(c * x_i * x_j)` with bounded quadratic terms.

        Args:
            expr (VarRef | LinearExpr | int | float): Affine part of the objective.
            quad (Iterable[tuple[VarRef, VarRef, float]]): Triples of variable handles and a
                finite coefficient. Use `(x, x, c)` for `c * x**2`.

        Raises:
            MathModelError: If a coefficient is non-finite or a variable is undeclared.
        """
        self._objective = ObjectiveSpec(
            sense="min",
            expr=LinearExpr.coerce(expr),
            quad=self._quad_terms(quad),
        )

    def maximize_quadratic(
        self,
        expr: VarRef | LinearExpr | int | float,
        quad: Iterable[tuple[VarRef, VarRef, float]],
    ) -> None:
        """Set a maximization objective `expr + sum(c * x_i * x_j)` with bounded quadratic terms.

        Args:
            expr (VarRef | LinearExpr | int | float): Affine part of the objective.
            quad (Iterable[tuple[VarRef, VarRef, float]]): Triples of variable handles and a
                finite coefficient. Use `(x, x, c)` for `c * x**2`.

        Raises:
            MathModelError: If a coefficient is non-finite or a variable is undeclared.
        """
        self._objective = ObjectiveSpec(
            sense="max",
            expr=LinearExpr.coerce(expr),
            quad=self._quad_terms(quad),
        )

    def _quad_terms(
        self, quad: Iterable[tuple[VarRef, VarRef, float]]
    ) -> tuple[tuple[str, str, float], ...]:
        """Convert variable-handle triples into canonical quadratic objective terms.

        Args:
            quad (Iterable[tuple[VarRef, VarRef, float]]): Handle pairs and coefficients.

        Returns:
            tuple[tuple[str, str, float], ...]: Canonical merged triples by variable name.

        Raises:
            MathModelError: If a handle does not belong to a declared variable.
        """
        named: list[tuple[str, str, float]] = []
        for left, right, coeff in quad:
            for handle in (left, right):
                if handle.name not in self._var_names:
                    raise MathModelError(
                        "UNKNOWN_VARIABLE",
                        f"Quadratic term references undeclared variable {handle.name!r}.",
                    )
            named.append((left.name, right.name, coeff))
        return _canonical_quad(named)

    def add_constraint(
        self,
        name: str,
        expr: VarRef | LinearExpr | int | float,
        *,
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        """Add a ranged linear constraint `lower <= expr <= upper`.

        Args:
            name (str): Unique constraint name.
            expr (VarRef | LinearExpr | int | float): Affine constraint body.
            lower (float | None): Optional finite lower bound.
            upper (float | None): Optional finite upper bound.

        Raises:
            MathModelError: If name is duplicated or bounds are invalid.
        """
        if name in self._constraint_names:
            raise MathModelError("DUPLICATE_CONSTRAINT", f"Duplicate constraint {name!r}.")
        lo, hi = self._validate_constraint_bounds(name, lower, upper)
        self._constraints.append(
            ConstraintSpec(name=name, expr=LinearExpr.coerce(expr), lower=lo, upper=hi)
        )
        self._constraint_names.add(name)

    @staticmethod
    def _validate_constraint_bounds(
        name: str, lower: float | None, upper: float | None
    ) -> tuple[float | None, float | None]:
        """Validate lower and upper bounds for one constraint row.

        Args:
            name (str): Constraint identifier.
            lower (float | None): Optional finite lower bound.
            upper (float | None): Optional finite upper bound.

        Returns:
            tuple[float | None, float | None]: Validated `(lower, upper)` pair.

        Raises:
            MathModelError: If both bounds are missing or `lower > upper`.
        """
        lo = optional_finite_real(lower, f"constraint {name} lower")
        hi = optional_finite_real(upper, f"constraint {name} upper")
        if lo is None and hi is None:
            raise MathModelError(
                "UNBOUNDED_CONSTRAINT",
                f"Constraint {name!r} must provide lower and/or upper bound.",
            )
        validate_bounds_order(name, lo, hi)
        return lo, hi

    def add_le(
        self,
        name: str,
        lhs: VarRef | LinearExpr | int | float,
        rhs: VarRef | LinearExpr | int | float,
    ) -> None:
        """Add an inequality constraint `lhs <= rhs`.

        Args:
            name (str): Unique constraint name.
            lhs (VarRef | LinearExpr | int | float): Left-hand affine expression.
            rhs (VarRef | LinearExpr | int | float): Right-hand affine expression.
        """
        diff = LinearExpr.coerce(lhs) - LinearExpr.coerce(rhs)
        self.add_constraint(name, diff, upper=0.0)

    def add_ge(
        self,
        name: str,
        lhs: VarRef | LinearExpr | int | float,
        rhs: VarRef | LinearExpr | int | float,
    ) -> None:
        """Add an inequality constraint `lhs >= rhs`.

        Args:
            name (str): Unique constraint name.
            lhs (VarRef | LinearExpr | int | float): Left-hand affine expression.
            rhs (VarRef | LinearExpr | int | float): Right-hand affine expression.
        """
        diff = LinearExpr.coerce(lhs) - LinearExpr.coerce(rhs)
        self.add_constraint(name, diff, lower=0.0)

    def add_eq(
        self,
        name: str,
        lhs: VarRef | LinearExpr | int | float,
        rhs: VarRef | LinearExpr | int | float,
    ) -> None:
        """Add an equality constraint `lhs == rhs`.

        Args:
            name (str): Unique constraint name.
            lhs (VarRef | LinearExpr | int | float): Left-hand affine expression.
            rhs (VarRef | LinearExpr | int | float): Right-hand affine expression.
        """
        diff = LinearExpr.coerce(lhs) - LinearExpr.coerce(rhs)
        self.add_constraint(name, diff, lower=0.0, upper=0.0)

    def to_ir(self) -> MathModelIR:
        """Validate and freeze the current builder state into a `MathModelIR`.

        Returns:
            MathModelIR: Versioned immutable mathematical model IR.

        Raises:
            MathModelError: If no objective was declared or validation fails.
        """
        if self._objective is None:
            raise MathModelError(
                "MISSING_OBJECTIVE",
                "MathModel must declare an objective via minimize() or maximize().",
            )
        ir = MathModelIR(
            schema_version=MATH_MODEL_IR_SCHEMA_VERSION,
            name=self.name,
            parameters=tuple(self._parameters.values()),
            variables=tuple(self._variables),
            objective=self._objective,
            constraints=tuple(self._constraints),
        )
        ir.validate()
        return ir

    def compile(
        self,
        *,
        target: str = "rust",
        **options: Unpack[LinearOptions],
    ) -> CompiledMathModel:
        """Compile this model directly to a native `CompiledMathModel`.

        Args:
            target (str): Compilation target; only `"rust"` is supported.
            options (LinearOptions): Scoring, tolerance, and bound override options.

        Returns:
            CompiledMathModel: Native problem wrapper compatible with `RKO(..., engine="rust")`.

        Raises:
            MathModelError: If `target` is unsupported or model validation fails.
        """
        from .math_program import CompiledMathModel

        return CompiledMathModel.from_ir(self.to_ir(), target=target, **options)

    def _register_var(self, spec: _VarSpecInput) -> VarRef:
        """Validate and append one variable declaration.

        Args:
            spec (_VarSpecInput): Variable declaration specification.

        Returns:
            VarRef: Symbolic variable handle.

        Raises:
            MathModelError: If name is duplicated, domain invalid, or bounds unbounded.
        """
        if spec.name in self._var_names:
            raise MathModelError("DUPLICATE_VARIABLE", f"Duplicate variable {spec.name!r}.")
        if spec.domain not in ("continuous", "integer", "binary"):
            raise MathModelError("INVALID_DOMAIN", f"Unsupported variable domain {spec.domain!r}.")
        lo, hi = self._resolve_var_bounds(spec.name, spec.domain, spec.lower, spec.upper)
        fixed_val = (
            None if spec.fixed is None else _validate_finite_real(spec.fixed, f"{spec.name} fixed")
        )
        self._variables.append(
            VarSpec(
                name=spec.name,
                domain=spec.domain,
                lower=lo,
                upper=hi,
                fixed=fixed_val,
                group=spec.group,
                index_label=spec.index_label,
            )
        )
        self._var_names.add(spec.name)
        return VarRef(name=spec.name)

    @staticmethod
    def _resolve_var_bounds(
        name: str,
        domain: VarDomain,
        lower: float | None,
        upper: float | None,
    ) -> tuple[float, float]:
        """Resolve and validate finite closed bounds for a declared variable.

        Args:
            name (str): Canonical variable name.
            domain (VarDomain): Variable domain kind.
            lower (float | None): Optional lower bound.
            upper (float | None): Optional upper bound.

        Returns:
            tuple[float, float]: Finite `(lower, upper)` endpoints with `lower <= upper`.

        Raises:
            MathModelError: If required bounds are missing or `lower > upper`.
        """
        if domain == "binary":
            lo = 0.0 if lower is None else _validate_finite_real(lower, f"{name} lower")
            hi = 1.0 if upper is None else _validate_finite_real(upper, f"{name} upper")
        else:
            if lower is None or upper is None:
                raise MathModelError(
                    "UNSUPPORTED_UNBOUNDED_VARIABLE",
                    f"Variable {name!r} requires finite lower and upper bounds.",
                )
            lo = _validate_finite_real(lower, f"{name} lower")
            hi = _validate_finite_real(upper, f"{name} upper")
        if lo > hi:
            raise MathModelError(
                "EMPTY_DOMAIN",
                f"Variable {name!r} has lower={lo} > upper={hi}.",
            )
        return lo, hi
