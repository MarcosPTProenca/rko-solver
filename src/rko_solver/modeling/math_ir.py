"""Typed, versioned Mathematical Model IR and declarative builder for linear and MIP models.

Objective:
- Provide a domain-neutral, typed, JSON-serializable mathematical model representation
  supporting indexed variables, domains, parameters, affine expressions, objectives, and
  ranged linear constraints, backed by the existing `CompiledLinearModel` compiler.

Technical approach:
- Separate declarative model construction (`MathModel`) from the frozen versioned IR
  (`MathModelIR`) and lower directly into `CompiledLinearModel` without creating a
  competing linear-model compiler.
- Reject unsupported nonlinear expressions, unbounded variables, non-finite constants,
  booleans, and Python callables explicitly with coded `MathModelError` diagnostics.

Flow (pseudocode):
1. Declare parameters, scalar or indexed variables, affine expressions, objective, and
   constraints on `MathModel`.
2. Freeze into a versioned `MathModelIR` with canonical SHA-256 digest and dict codecs.
3. Lower `MathModelIR` into `CompiledLinearModel` or native `CompiledMathModel`.

Important criteria:
- Only linear and mixed-integer expressions with fully implemented semantics are accepted.
- No silent constraint dropping, no hidden Python callbacks, and no unbounded variables.

Inputs/Outputs:
- Input: typed variable domains, finite parameters, affine expressions, and constraints.
- Output: frozen `MathModelIR`, `CompiledLinearModel`, or native `CompiledMathModel`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import numpy as np
from .linear import CompiledLinearModel
from .options import LinearOptions
from .records import LinearRow
from .records import LinearVariable
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import Unpack

if TYPE_CHECKING:
    from .math_program import CompiledMathModel

MATH_MODEL_IR_SCHEMA_VERSION = 1
VarDomain = Literal["continuous", "integer", "binary"]
ObjectiveSense = Literal["min", "max"]
IndexKey = str | int | tuple[str | int, ...]


class MathModelError(ValueError):
    """Coded compile-time validation error for unsupported or malformed math models.

    Responsibilities:
    - Carry a machine-readable diagnostic code alongside a human-readable explanation.

    Attributes:
        code (str): Stable uppercase diagnostic identifier.
        detail (str): Objective explanation of why the construct was rejected.
    """

    def __init__(self, code: str, detail: str) -> None:
        """Initialize a coded mathematical model validation error.

        Args:
            code (str): Stable uppercase diagnostic code.
            detail (str): Human-readable description of the validation failure.
        """
        self.code = code
        self.detail = detail
        super().__init__(f"[{code}] {detail}")


def _validate_finite_real(value: object, context: str) -> float:
    """Validate that `value` is a finite non-boolean real scalar.

    Args:
        value (object): Candidate numeric scalar.
        context (str): Field name for diagnostics.

    Returns:
        float: Validated finite float64 scalar.

    Raises:
        MathModelError: If `value` is callable, boolean, non-numeric, or non-finite.
    """
    if callable(value):
        raise MathModelError(
            "UNSUPPORTED_PYTHON_CALLBACK",
            f"{context}: Python callables are not supported in MathModelIR.",
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathModelError(
            "UNSUPPORTED_NON_FINITE",
            f"{context}: expected a finite real number, got {type(value).__name__}.",
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise MathModelError(
            "UNSUPPORTED_NON_FINITE",
            f"{context}: non-finite value {numeric!r} is not supported.",
        )
    return numeric


def _format_index_key(key: IndexKey) -> str:
    """Format a scalar or tuple index key into a canonical string label.

    Args:
        key (IndexKey): Scalar string/int or tuple of strings/ints.

    Returns:
        str: Canonical index suffix without whitespace.

    Raises:
        MathModelError: If an index key component is not `str` or non-bool `int`.
    """
    if isinstance(key, tuple):
        parts = [_format_index_key(part) for part in key]
        return ",".join(parts)
    if isinstance(key, bool) or not isinstance(key, (str, int)):
        raise MathModelError(
            "INVALID_INDEX_KEY",
            f"Index keys must be str, int, or tuples thereof; got {type(key).__name__}.",
        )
    return str(key)


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    """Immutable named parameter declaration in `MathModelIR`.

    Responsibilities:
    - Store a named scalar or indexed numeric parameter table for inspectability and replay.

    Attributes:
        name (str): Unique parameter identifier.
        values (tuple[tuple[str, float], ...]): Sorted `(key_label, value)` entries.
    """

    name: str
    values: tuple[tuple[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this parameter specification to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary representation of the parameter.
        """
        return {"name": self.name, "values": [[k, v] for k, v in self.values]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ParameterSpec:
        """Deserialize a `ParameterSpec` from a dictionary payload.

        Args:
            payload (Mapping[str, Any]): Serialized parameter dictionary.

        Returns:
            ParameterSpec: Validated immutable parameter specification.
        """
        name = str(payload["name"])
        entries = tuple(
            (str(k), _validate_finite_real(v, f"parameter {name}[{k}]"))
            for k, v in payload["values"]
        )
        return cls(name=name, values=entries)


@dataclass(frozen=True, slots=True)
class VarSpec:
    """Immutable typed variable declaration in `MathModelIR`.

    Responsibilities:
    - Record variable identity, group/index metadata, domain kind, finite bounds, and
      optional fixed assignment.

    Attributes:
        name (str): Unique canonical variable identifier.
        domain (VarDomain): Variable domain (`continuous`, `integer`, or `binary`).
        lower (float): Finite inclusive lower bound.
        upper (float): Finite inclusive upper bound.
        fixed (float | None): Optional fixed assignment within `[lower, upper]`.
        group (str | None): Optional indexed variable family name.
        index_label (str | None): Optional canonical index key label.
    """

    name: str
    domain: VarDomain
    lower: float
    upper: float
    fixed: float | None = None
    group: str | None = None
    index_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this variable declaration to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary representation of the variable.
        """
        return {
            "name": self.name,
            "domain": self.domain,
            "lower": self.lower,
            "upper": self.upper,
            "fixed": self.fixed,
            "group": self.group,
            "index_label": self.index_label,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VarSpec:
        """Deserialize a `VarSpec` from a dictionary payload.

        Args:
            payload (Mapping[str, Any]): Serialized variable dictionary.

        Returns:
            VarSpec: Validated variable specification.

        Raises:
            MathModelError: If domain or bounds are invalid.
        """
        domain = payload["domain"]
        if domain not in ("continuous", "integer", "binary"):
            raise MathModelError("INVALID_DOMAIN", f"Unsupported variable domain {domain!r}.")
        name = str(payload["name"])
        lower = _validate_finite_real(payload["lower"], f"variable {name} lower")
        upper = _validate_finite_real(payload["upper"], f"variable {name} upper")
        fixed_raw = payload.get("fixed")
        fixed = None if fixed_raw is None else _validate_finite_real(fixed_raw, f"{name} fixed")
        return cls(
            name=name,
            domain=domain,
            lower=lower,
            upper=upper,
            fixed=fixed,
            group=payload.get("group"),
            index_label=payload.get("index_label"),
        )


@dataclass(frozen=True, slots=True)
class LinearExpr:
    """Immutable canonical affine expression `sum(coeff * var) + constant`.

    Responsibilities:
    - Combine variables and finite scalars declaratively without runtime callbacks.
    - Reject nonlinear variable-by-variable multiplication, division, or exponentiation.

    Attributes:
        terms (tuple[tuple[str, float], ...]): Sorted `(var_name, coeff)` nonzero pairs.
        constant (float): Finite constant offset.
    """

    terms: tuple[tuple[str, float], ...] = ()
    constant: float = 0.0

    @classmethod
    def from_terms(cls, terms: Iterable[tuple[str, float]], constant: float = 0.0) -> LinearExpr:
        """Canonicalize terms by summing duplicate variable coefficients and dropping zeros.

        Args:
            terms (Iterable[tuple[str, float]]): Pairs of `(var_name, coefficient)`.
            constant (float): Finite constant offset.

        Returns:
            LinearExpr: Canonical immutable affine expression.
        """
        const = _validate_finite_real(constant, "expression constant")
        acc: dict[str, float] = {}
        for var_name, raw_coeff in terms:
            coeff = _validate_finite_real(raw_coeff, f"coefficient for {var_name}")
            acc[var_name] = acc.get(var_name, 0.0) + coeff
        canonical = tuple(sorted((k, v) for k, v in acc.items() if v != 0.0))
        return cls(terms=canonical, constant=const)

    @classmethod
    def coerce(cls, value: object) -> LinearExpr:
        """Coerce a `VarRef`, `LinearExpr`, or finite scalar into a `LinearExpr`.

        Args:
            value (object): Expression operand.

        Returns:
            LinearExpr: Equivalent affine expression.

        Raises:
            MathModelError: If `value` is not a supported affine operand.
        """
        if isinstance(value, LinearExpr):
            return value
        if isinstance(value, VarRef):
            return cls(terms=((value.name, 1.0),), constant=0.0)
        return cls(terms=(), constant=_validate_finite_real(value, "expression operand"))

    def __add__(self, other: object) -> LinearExpr:
        """Add another expression, variable, or finite scalar.

        Args:
            other (object): Right-hand operand.

        Returns:
            LinearExpr: Summed affine expression.
        """
        rhs = LinearExpr.coerce(other)
        return LinearExpr.from_terms((*self.terms, *rhs.terms), self.constant + rhs.constant)

    def __radd__(self, other: object) -> LinearExpr:
        """Add a left-hand scalar or variable to this expression.

        Args:
            other (object): Left-hand operand.

        Returns:
            LinearExpr: Summed affine expression.
        """
        return self.__add__(other)

    def __neg__(self) -> LinearExpr:
        """Negate all coefficients and constant in this expression.

        Returns:
            LinearExpr: Negated affine expression.
        """
        return LinearExpr(
            terms=tuple((name, -coeff) for name, coeff in self.terms),
            constant=-self.constant,
        )

    def __sub__(self, other: object) -> LinearExpr:
        """Subtract another expression, variable, or finite scalar.

        Args:
            other (object): Right-hand operand.

        Returns:
            LinearExpr: Difference affine expression.
        """
        return self.__add__(-LinearExpr.coerce(other))

    def __rsub__(self, other: object) -> LinearExpr:
        """Subtract this expression from a left-hand scalar or variable.

        Args:
            other (object): Left-hand operand.

        Returns:
            LinearExpr: Difference affine expression.
        """
        return LinearExpr.coerce(other).__sub__(self)

    def __mul__(self, other: object) -> LinearExpr:
        """Scale this expression by a finite scalar; reject variable multiplication.

        Args:
            other (object): Scalar multiplier.

        Returns:
            LinearExpr: Scaled affine expression.

        Raises:
            MathModelError: If `other` contains variables (nonlinear product).
        """
        if isinstance(other, (VarRef, LinearExpr)):
            raise MathModelError(
                "UNSUPPORTED_NONLINEAR_EXPR",
                "Multiplying two variables or expressions is nonlinear and unsupported in IR v1.",
            )
        scale = _validate_finite_real(other, "expression multiplier")
        if scale == 0.0:
            return LinearExpr()
        return LinearExpr.from_terms(
            ((name, coeff * scale) for name, coeff in self.terms),
            self.constant * scale,
        )

    def __rmul__(self, other: object) -> LinearExpr:
        """Scale this expression by a left-hand finite scalar.

        Args:
            other (object): Scalar multiplier.

        Returns:
            LinearExpr: Scaled affine expression.
        """
        return self.__mul__(other)

    def __truediv__(self, other: object) -> LinearExpr:
        """Divide this expression by a nonzero finite scalar.

        Args:
            other (object): Scalar divisor.

        Returns:
            LinearExpr: Scaled affine expression.

        Raises:
            MathModelError: If dividing by a variable, expression, or zero.
        """
        if isinstance(other, (VarRef, LinearExpr)):
            raise MathModelError(
                "UNSUPPORTED_NONLINEAR_EXPR",
                "Dividing by a variable or expression is nonlinear and unsupported in IR v1.",
            )
        divisor = _validate_finite_real(other, "expression divisor")
        if divisor == 0.0:
            raise MathModelError("UNSUPPORTED_NON_FINITE", "Division by zero is not allowed.")
        return self.__mul__(1.0 / divisor)

    def __rtruediv__(self, other: object) -> LinearExpr:
        """Reject division by an expression.

        Args:
            other (object): Numerator operand.

        Raises:
            MathModelError: Always raised because reciprocal expressions are nonlinear.
        """
        raise MathModelError(
            "UNSUPPORTED_NONLINEAR_EXPR",
            "Dividing by a variable or expression is nonlinear and unsupported in IR v1.",
        )

    def __pow__(self, exponent: object) -> LinearExpr:
        """Reject exponentiation of an expression.

        Args:
            exponent (object): Power exponent.

        Raises:
            MathModelError: Always raised because powers are nonlinear in IR v1.
        """
        raise MathModelError(
            "UNSUPPORTED_NONLINEAR_EXPR",
            "Exponentiation of variables or expressions is nonlinear and unsupported in IR v1.",
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this expression to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary with `terms` and `constant`.
        """
        return {"terms": [[name, coeff] for name, coeff in self.terms], "constant": self.constant}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LinearExpr:
        """Deserialize a `LinearExpr` from a dictionary payload.

        Args:
            payload (Mapping[str, Any]): Serialized expression dictionary.

        Returns:
            LinearExpr: Canonicalized affine expression.
        """
        terms = [(str(name), float(coeff)) for name, coeff in payload["terms"]]
        return cls.from_terms(terms, float(payload.get("constant", 0.0)))


@dataclass(frozen=True, slots=True)
class VarRef:
    """Lightweight symbolic handle to a declared variable inside `MathModel`.

    Responsibilities:
    - Support natural arithmetic composition into `LinearExpr` without mutating state.

    Attributes:
        name (str): Canonical declared variable name.
    """

    name: str

    def to_expr(self) -> LinearExpr:
        """Convert this variable handle into a unit `LinearExpr`.

        Returns:
            LinearExpr: Affine expression `1.0 * self`.
        """
        return LinearExpr(terms=((self.name, 1.0),), constant=0.0)

    def __add__(self, other: object) -> LinearExpr:
        """Add another operand to this variable.

        Args:
            other (object): Right-hand operand.

        Returns:
            LinearExpr: Resulting affine expression.
        """
        return self.to_expr() + other

    def __radd__(self, other: object) -> LinearExpr:
        """Add a left-hand operand to this variable.

        Args:
            other (object): Left-hand operand.

        Returns:
            LinearExpr: Resulting affine expression.
        """
        return self.to_expr() + other

    def __neg__(self) -> LinearExpr:
        """Negate this variable.

        Returns:
            LinearExpr: Expression `-1.0 * self`.
        """
        return -self.to_expr()

    def __sub__(self, other: object) -> LinearExpr:
        """Subtract another operand from this variable.

        Args:
            other (object): Right-hand operand.

        Returns:
            LinearExpr: Resulting affine expression.
        """
        return self.to_expr() - other

    def __rsub__(self, other: object) -> LinearExpr:
        """Subtract this variable from a left-hand operand.

        Args:
            other (object): Left-hand operand.

        Returns:
            LinearExpr: Resulting affine expression.
        """
        return LinearExpr.coerce(other) - self.to_expr()

    def __mul__(self, other: object) -> LinearExpr:
        """Scale this variable by a finite scalar; reject variable-by-variable products.

        Args:
            other (object): Scalar multiplier.

        Returns:
            LinearExpr: Scaled affine expression.
        """
        return self.to_expr() * other

    def __rmul__(self, other: object) -> LinearExpr:
        """Scale this variable by a left-hand finite scalar.

        Args:
            other (object): Scalar multiplier.

        Returns:
            LinearExpr: Scaled affine expression.
        """
        return self.to_expr() * other

    def __truediv__(self, other: object) -> LinearExpr:
        """Divide this variable by a nonzero finite scalar.

        Args:
            other (object): Scalar divisor.

        Returns:
            LinearExpr: Scaled affine expression.
        """
        return self.to_expr() / other

    def __rtruediv__(self, other: object) -> LinearExpr:
        """Reject division by a variable.

        Args:
            other (object): Numerator operand.

        Raises:
            MathModelError: Always raised because reciprocal expressions are nonlinear.
        """
        return self.to_expr().__rtruediv__(other)

    def __pow__(self, exponent: object) -> LinearExpr:
        """Reject variable exponentiation.

        Args:
            exponent (object): Power exponent.

        Raises:
            MathModelError: Always raised because powers are nonlinear in IR v1.
        """
        return self.to_expr().__pow__(exponent)


@dataclass(frozen=True, slots=True)
class ObjectiveSpec:
    """Immutable objective declaration in `MathModelIR`.

    Responsibilities:
    - Pair an optimization sense (`min` or `max`) with a canonical `LinearExpr`.

    Attributes:
        sense (ObjectiveSense): Optimization direction (`min` or `max`).
        expr (LinearExpr): Affine objective expression.
    """

    sense: ObjectiveSense
    expr: LinearExpr
    quad: tuple[tuple[str, str, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this objective to a JSON-compatible dictionary.

        The `quad` key is emitted only when quadratic terms exist, so purely affine
        models keep their previously published digests.

        Returns:
            dict[str, Any]: Dictionary with `sense`, `expr`, and optional `quad` triples.
        """
        payload: dict[str, Any] = {"sense": self.sense, "expr": self.expr.to_dict()}
        if self.quad:
            payload["quad"] = [[i, j, c] for i, j, c in self.quad]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ObjectiveSpec:
        """Deserialize an `ObjectiveSpec` from a dictionary payload.

        Args:
            payload (Mapping[str, Any]): Serialized objective dictionary.

        Returns:
            ObjectiveSpec: Validated objective specification.

        Raises:
            MathModelError: If sense is unsupported.
        """
        sense = payload["sense"]
        if sense not in ("min", "max"):
            raise MathModelError("INVALID_SENSE", f"Unsupported objective sense {sense!r}.")
        quad = _canonical_quad((str(i), str(j), float(c)) for i, j, c in payload.get("quad", []))
        return cls(sense=sense, expr=LinearExpr.from_dict(payload["expr"]), quad=quad)


def _canonical_quad(
    terms: Iterable[tuple[str, str, float]],
) -> tuple[tuple[str, str, float], ...]:
    """Canonicalize quadratic objective terms into sorted, merged `(i, j, coeff)` triples.

    Args:
        terms (Iterable[tuple[str, str, float]]): Variable-name pairs and finite coefficients.

    Returns:
        tuple[tuple[str, str, float], ...]: Pairs with `i <= j`, duplicates summed, zeros removed,
        sorted lexicographically.

    Raises:
        MathModelError: If a coefficient is non-finite or not a real number.
    """
    merged: dict[tuple[str, str], float] = {}
    for left, right, raw in terms:
        coeff = _validate_finite_real(raw, f"quadratic term {left}*{right}")
        pair = (left, right) if left <= right else (right, left)
        merged[pair] = merged.get(pair, 0.0) + coeff
    return tuple((i, j, c) for (i, j), c in sorted(merged.items()) if c != 0.0)


def quad_endpoints(
    quad: tuple[tuple[str, str, float], ...],
    bounds: Mapping[str, tuple[float, float]],
) -> tuple[float, float]:
    """Compute exact endpoints of a quadratic form over a box of variable bounds.

    Bilinear terms take their extrema at box corners. Squares take 0 as the minimum when the
    interval contains zero, otherwise the nearer endpoint squared.

    Args:
        quad (tuple[tuple[str, str, float], ...]): Canonical quadratic triples.
        bounds (Mapping[str, tuple[float, float]]): Inclusive `(lower, upper)` per variable name.

    Returns:
        tuple[float, float]: Conservative `(minimum, maximum)` of the quadratic part.
    """
    lows: list[float] = []
    highs: list[float] = []
    for left, right, coeff in quad:
        li, ui = bounds[left]
        lj, uj = bounds[right]
        if left == right:
            squares = (li * li, ui * ui)
            lo_term = 0.0 if li <= 0.0 <= ui else min(squares)
            hi_term = max(squares)
        else:
            corners = (li * lj, li * uj, ui * lj, ui * uj)
            lo_term, hi_term = min(corners), max(corners)
        if coeff >= 0.0:
            lows.append(coeff * lo_term)
            highs.append(coeff * hi_term)
        else:
            lows.append(coeff * hi_term)
            highs.append(coeff * lo_term)
    return math.fsum(lows), math.fsum(highs)


@dataclass(frozen=True, slots=True)
class ConstraintSpec:
    """Immutable ranged linear constraint `lower <= expr <= upper`.

    Responsibilities:
    - Represent equality, inequality, and two-sided ranged linear constraints canonically.

    Attributes:
        name (str): Unique constraint identifier.
        expr (LinearExpr): Affine constraint body.
        lower (float | None): Optional finite lower bound (`None` for `-inf`).
        upper (float | None): Optional finite upper bound (`None` for `+inf`).
    """

    name: str
    expr: LinearExpr
    lower: float | None = None
    upper: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this constraint to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary representation of the constraint.
        """
        return {
            "name": self.name,
            "expr": self.expr.to_dict(),
            "lower": self.lower,
            "upper": self.upper,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConstraintSpec:
        """Deserialize a `ConstraintSpec` from a dictionary payload.

        Args:
            payload (Mapping[str, Any]): Serialized constraint dictionary.

        Returns:
            ConstraintSpec: Validated constraint specification.
        """
        name = str(payload["name"])
        lower_raw = payload.get("lower")
        upper_raw = payload.get("upper")
        lower = None if lower_raw is None else _validate_finite_real(lower_raw, f"{name} lower")
        upper = None if upper_raw is None else _validate_finite_real(upper_raw, f"{name} upper")
        return cls(
            name=name,
            expr=LinearExpr.from_dict(payload["expr"]),
            lower=lower,
            upper=upper,
        )


@dataclass(frozen=True, slots=True)
class MathModelIR:
    """Frozen, versioned Mathematical Model IR for bounded linear and MIP models.

    Responsibilities:
    - Store validated parameters, variables, objective, and constraints portably.
    - Lower cleanly into `CompiledLinearModel` (reusing `LinearCompiler`) and reconstruct
      from an existing `CompiledLinearModel`.

    Attributes:
        schema_version (int): Runtime `MATH_MODEL_IR_SCHEMA_VERSION`, independent of
            the benchmark fixture format.
        name (str): Human-readable model identifier.
        parameters (tuple[ParameterSpec, ...]): Declared immutable parameter tables.
        variables (tuple[VarSpec, ...]): Ordered typed variable declarations.
        objective (ObjectiveSpec): Objective sense and affine expression.
        constraints (tuple[ConstraintSpec, ...]): Ordered linear constraint declarations.
    """

    schema_version: int
    name: str
    parameters: tuple[ParameterSpec, ...]
    variables: tuple[VarSpec, ...]
    objective: ObjectiveSpec
    constraints: tuple[ConstraintSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete IR to a portable JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Versioned dictionary representation.
        """
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "parameters": [p.to_dict() for p in self.parameters],
            "variables": [v.to_dict() for v in self.variables],
            "objective": self.objective.to_dict(),
            "constraints": [c.to_dict() for c in self.constraints],
        }

    def digest(self) -> str:
        """Compute a deterministic SHA-256 digest of the canonical IR JSON.

        Returns:
            str: Hexadecimal SHA-256 hash string.
        """
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(canonical).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MathModelIR:
        """Deserialize and validate a `MathModelIR` from a dictionary payload.

        Args:
            payload (Mapping[str, Any]): Serialized IR dictionary.

        Returns:
            MathModelIR: Validated immutable model IR.

        Raises:
            MathModelError: If schema version or referenced variables are invalid.
        """
        version = payload.get("schema_version")
        if version != MATH_MODEL_IR_SCHEMA_VERSION:
            raise MathModelError(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Expected MathModelIR schema_version={MATH_MODEL_IR_SCHEMA_VERSION}, "
                f"got {version!r}.",
            )
        ir = cls(
            schema_version=MATH_MODEL_IR_SCHEMA_VERSION,
            name=str(payload.get("name", "model")),
            parameters=tuple(ParameterSpec.from_dict(p) for p in payload.get("parameters", ())),
            variables=tuple(VarSpec.from_dict(v) for v in payload["variables"]),
            objective=ObjectiveSpec.from_dict(payload["objective"]),
            constraints=tuple(ConstraintSpec.from_dict(c) for c in payload.get("constraints", ())),
        )
        ir.validate()
        return ir

    def validate(self) -> None:
        """Verify variable uniqueness, finite bounds, and referential integrity.

        Raises:
            MathModelError: If any variable, bound, or expression reference is invalid.
        """
        if self.schema_version != MATH_MODEL_IR_SCHEMA_VERSION:
            raise MathModelError(
                "UNSUPPORTED_SCHEMA_VERSION",
                f"Unsupported schema_version {self.schema_version!r}.",
            )
        var_names = self._validate_variables()
        for name, _ in self.objective.expr.terms:
            if name not in var_names:
                raise MathModelError(
                    "UNKNOWN_VARIABLE",
                    f"Objective references undeclared variable {name!r}.",
                )
        for left, right, _ in self.objective.quad:
            for name in (left, right):
                if name not in var_names:
                    raise MathModelError(
                        "UNKNOWN_VARIABLE",
                        f"Quadratic objective references undeclared variable {name!r}.",
                    )
        self._validate_constraints(var_names)

    def _validate_variables(self) -> set[str]:
        """Validate all variable declarations and return the set of declared names.

        Returns:
            set[str]: Unique canonical variable names.

        Raises:
            MathModelError: If variables are empty, duplicated, unbounded, or inverted.
        """
        if not self.variables:
            raise MathModelError("EMPTY_MODEL", "MathModelIR must declare at least one variable.")
        var_names: set[str] = set()
        for var in self.variables:
            if var.name in var_names:
                raise MathModelError("DUPLICATE_VARIABLE", f"Duplicate variable {var.name!r}.")
            if not math.isfinite(var.lower) or not math.isfinite(var.upper):
                raise MathModelError(
                    "UNSUPPORTED_UNBOUNDED_VARIABLE",
                    f"Variable {var.name!r} must have finite bounds.",
                )
            if var.lower > var.upper:
                raise MathModelError(
                    "EMPTY_DOMAIN",
                    f"Variable {var.name!r} has lower={var.lower} > upper={var.upper}.",
                )
            var_names.add(var.name)
        return var_names

    def _validate_constraints(self, var_names: set[str]) -> None:
        """Validate constraint uniqueness, bounds, and variable references.

        Args:
            var_names (set[str]): Validated declared variable names.

        Raises:
            MathModelError: If any constraint is duplicated, unbounded, or references
                an undeclared variable.
        """
        row_names: set[str] = set()
        for row in self.constraints:
            if row.name in row_names:
                raise MathModelError(
                    "DUPLICATE_CONSTRAINT",
                    f"Duplicate constraint {row.name!r}.",
                )
            if row.lower is None and row.upper is None:
                raise MathModelError(
                    "UNBOUNDED_CONSTRAINT",
                    f"Constraint {row.name!r} must specify at least one finite bound.",
                )
            if row.lower is not None and row.upper is not None and row.lower > row.upper:
                raise MathModelError(
                    "INFEASIBLE_CONSTRAINT_BOUNDS",
                    f"Constraint {row.name!r} has lower={row.lower} > upper={row.upper}.",
                )
            for name, _ in row.expr.terms:
                if name not in var_names:
                    raise MathModelError(
                        "UNKNOWN_VARIABLE",
                        f"Constraint {row.name!r} references undeclared variable {name!r}.",
                    )
            row_names.add(row.name)

    def without_quadratic_objective(self) -> MathModelIR:
        """Return a copy whose objective keeps only the affine part.

        Native lowering compiles the affine part through `LinearCompiler` and adds the quadratic
        terms separately, so the linear model never silently drops them.

        Returns:
            MathModelIR: Same variables, constraints and affine objective with no quadratic terms.
        """
        affine = ObjectiveSpec(sense=self.objective.sense, expr=self.objective.expr)
        return dataclasses.replace(self, objective=affine)

    def to_compiled_linear_model(self, **options: Unpack[LinearOptions]) -> CompiledLinearModel:
        """Lower this affine IR into the canonical `CompiledLinearModel` via `LinearCompiler`.

        Args:
            options (LinearOptions): Numerical scoring, tolerance, and repair options.

        Returns:
            CompiledLinearModel: Immutable compiled sparse linear model.

        Raises:
            MathModelError: If the objective contains quadratic terms, which the linear
                compiler cannot represent.
        """
        if self.objective.quad:
            raise MathModelError(
                "UNSUPPORTED_QUADRATIC_OBJECTIVE",
                "The linear compiler cannot represent quadratic objective terms; compile with "
                "RKO.from_model/MathModel.compile to use the native quadratic path.",
            )
        self.validate()
        var_index = {var.name: idx for idx, var in enumerate(self.variables)}
        linear_vars = tuple(
            LinearVariable(
                identifier=var.name,
                label=var.name,
                domain=var.domain,
                lower=var.lower,
                upper=var.upper,
                fixed=var.fixed,
            )
            for var in self.variables
        )
        obj_coeffs = [0.0] * len(self.variables)
        for name, coeff in self.objective.expr.terms:
            obj_coeffs[var_index[name]] = coeff
        linear_rows = tuple(
            LinearRow(
                identifier=row.name,
                coefficients=tuple((var_index[name], coeff) for name, coeff in row.expr.terms),
                lower=-math.inf if row.lower is None else row.lower,
                upper=math.inf if row.upper is None else row.upper,
                constant=row.expr.constant,
            )
            for row in self.constraints
        )
        merged: dict[str, Any] = dict(options)
        merged.setdefault("maximize", self.objective.sense == "max")
        merged.setdefault("objective_constant", self.objective.expr.constant)
        return CompiledLinearModel(linear_vars, tuple(obj_coeffs), linear_rows, **merged)

    @classmethod
    def from_compiled_linear_model(
        cls, compiled: CompiledLinearModel, name: str = "linear_model"
    ) -> MathModelIR:
        """Construct a `MathModelIR` from an existing `CompiledLinearModel` snapshot.

        Args:
            compiled (CompiledLinearModel): Existing compiled linear model (e.g. `from_model`).
            name (str): Name assigned to the resulting IR.

        Returns:
            MathModelIR: Equivalent versioned mathematical model IR.
        """
        variables = tuple(
            VarSpec(
                name=var.identifier,
                domain=var.domain,
                lower=domain.lower,
                upper=domain.upper,
                fixed=domain.lower if domain.fixed else None,
            )
            for var, domain in zip(compiled.variables, compiled.domains, strict=True)
        )
        free_indices = compiled._free
        free_arr = np.frombuffer(free_indices, dtype=np.intp)
        obj_arr = np.frombuffer(compiled._objective, dtype=float)
        obj_terms = [
            (compiled.variables[int(v_idx)].identifier, float(coeff))
            for v_idx, coeff in zip(free_arr, obj_arr, strict=True)
            if float(coeff) != 0.0
        ]
        objective = ObjectiveSpec(
            sense="max" if compiled.maximize else "min",
            expr=LinearExpr.from_terms(obj_terms, compiled._objective_constant),
        )
        constraints = tuple(
            ConstraintSpec(
                name=row.identifier,
                expr=LinearExpr.from_terms(
                    (
                        (compiled.variables[col].identifier, float(coeff))
                        for col, coeff in row.coefficients
                    ),
                    float(row.constant),
                ),
                lower=(
                    None if row.lower is None or not math.isfinite(row.lower) else float(row.lower)
                ),
                upper=(
                    None if row.upper is None or not math.isfinite(row.upper) else float(row.upper)
                ),
            )
            for row in compiled.rows
        )
        ir = cls(
            schema_version=MATH_MODEL_IR_SCHEMA_VERSION,
            name=name,
            parameters=(),
            variables=variables,
            objective=objective,
            constraints=constraints,
        )
        ir.validate()
        return ir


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
            name=name,
            domain=domain,
            lower=lower,
            upper=upper,
            fixed=fixed,
            group=None,
            index_label=None,
        )

    def add_vars(
        self,
        name: str,
        indices: Iterable[IndexKey],
        *,
        domain: VarDomain = "continuous",
        lower: float | None = None,
        upper: float | None = None,
        fixed: float | None = None,
    ) -> dict[IndexKey, VarRef]:
        """Declare a family of indexed bounded variables sharing a domain and bounds.

        Args:
            name (str): Base variable family name.
            indices (Iterable[IndexKey]): Index keys (strings, ints, or tuples thereof).
            domain (VarDomain): Variable domain (`continuous`, `integer`, or `binary`).
            lower (float | None): Finite lower bound (defaults to `0.0` for `binary`).
            upper (float | None): Finite upper bound (defaults to `1.0` for `binary`).
            fixed (float | None): Optional fixed value within `[lower, upper]`.

        Returns:
            dict[IndexKey, VarRef]: Mapping from index key to symbolic `VarRef`.

        Raises:
            MathModelError: If any generated variable name is duplicated or invalid.
        """
        created: dict[IndexKey, VarRef] = {}
        for key in indices:
            label = _format_index_key(key)
            full_name = f"{name}[{label}]"
            created[key] = self._register_var(
                name=full_name,
                domain=domain,
                lower=lower,
                upper=upper,
                fixed=fixed,
                group=name,
                index_label=label,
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
        lo = None if lower is None else _validate_finite_real(lower, f"constraint {name} lower")
        hi = None if upper is None else _validate_finite_real(upper, f"constraint {name} upper")
        if lo is None and hi is None:
            raise MathModelError(
                "UNBOUNDED_CONSTRAINT",
                f"Constraint {name!r} must provide lower and/or upper bound.",
            )
        if lo is not None and hi is not None and lo > hi:
            raise MathModelError(
                "INFEASIBLE_CONSTRAINT_BOUNDS",
                f"Constraint {name!r} has lower={lo} > upper={hi}.",
            )
        self._constraints.append(
            ConstraintSpec(name=name, expr=LinearExpr.coerce(expr), lower=lo, upper=hi)
        )
        self._constraint_names.add(name)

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

    def _register_var(
        self,
        *,
        name: str,
        domain: VarDomain,
        lower: float | None,
        upper: float | None,
        fixed: float | None,
        group: str | None,
        index_label: str | None,
    ) -> VarRef:
        """Validate and append one variable declaration.

        Args:
            name (str): Canonical unique variable name.
            domain (VarDomain): Domain kind.
            lower (float | None): Lower bound or `None`.
            upper (float | None): Upper bound or `None`.
            fixed (float | None): Optional fixed value.
            group (str | None): Optional indexed group name.
            index_label (str | None): Optional canonical index label.

        Returns:
            VarRef: Symbolic variable handle.

        Raises:
            MathModelError: If name is duplicated, domain invalid, or bounds unbounded.
        """
        if name in self._var_names:
            raise MathModelError("DUPLICATE_VARIABLE", f"Duplicate variable {name!r}.")
        if domain not in ("continuous", "integer", "binary"):
            raise MathModelError("INVALID_DOMAIN", f"Unsupported variable domain {domain!r}.")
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
        fixed_val = None if fixed is None else _validate_finite_real(fixed, f"{name} fixed")
        self._variables.append(
            VarSpec(
                name=name,
                domain=domain,
                lower=lo,
                upper=hi,
                fixed=fixed_val,
                group=group,
                index_label=index_label,
            )
        )
        self._var_names.add(name)
        return VarRef(name=name)
