"""Canonical mathematical model intermediate representation.

Objective:
- Validate and serialize complete mathematical model specifications.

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

import dataclasses
import hashlib
import json
import math
from ._math_declarations import MathModelError
from ._math_declarations import ObjectiveSense
from ._math_declarations import ParameterSpec
from ._math_declarations import VarSpec
from ._math_declarations import _validate_finite_real
from ._math_declarations import validate_bounds_order
from ._math_expressions import LinearExpr
from .linear import CompiledLinearModel
from .options import LinearOptions
from .records import LinearRow
from .records import LinearVariable
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from typing import Unpack

MATH_MODEL_IR_SCHEMA_VERSION = 1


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


def _variable_bounds(
    bounds: Mapping[str, tuple[float | None, float | None]], name: str
) -> tuple[float, float]:
    """Resolve and validate finite closed bounds for a quadratic variable.

    Args:
        bounds (Mapping[str, tuple[float | None, float | None]]): Variable bound mapping.
        name (str): Canonical variable name.

    Returns:
        tuple[float, float]: Finite `(lower, upper)` endpoints with `lower <= upper`.

    Raises:
        MathModelError: If the variable is absent, unbounded, or has `lower > upper`.
    """
    pair = bounds.get(name)
    if pair is None:
        raise MathModelError(
            "UNKNOWN_VARIABLE",
            f"Quadratic objective references undeclared variable {name!r}.",
        )
    raw_lo, raw_hi = pair
    if raw_lo is None or raw_hi is None:
        raise MathModelError(
            "UNSUPPORTED_UNBOUNDED_VARIABLE",
            f"Variable {name!r} in quadratic objective must have finite bounds.",
        )
    lo = float(raw_lo)
    hi = float(raw_hi)
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise MathModelError(
            "UNSUPPORTED_UNBOUNDED_VARIABLE",
            f"Variable {name!r} in quadratic objective must have finite bounds.",
        )
    if lo > hi:
        raise MathModelError(
            "EMPTY_DOMAIN",
            f"Variable {name!r} has lower={lo} > upper={hi}.",
        )
    return lo, hi


def quad_endpoints(
    quad: tuple[tuple[str, str, float], ...],
    bounds: Mapping[str, tuple[float | None, float | None]],
) -> tuple[float, float]:
    """Compute exact endpoints of a quadratic form over a box of variable bounds.

    Bilinear terms take their extrema at box corners. Squares take 0 as the minimum when the
    interval contains zero, otherwise the nearer endpoint squared.

    Args:
        quad (tuple[tuple[str, str, float], ...]): Canonical quadratic triples.
        bounds (Mapping[str, tuple[float | None, float | None]]): Inclusive `(lower, upper)` per
            variable name.

    Returns:
        tuple[float, float]: Conservative `(minimum, maximum)` of the quadratic part.

    Raises:
        MathModelError: If a variable is missing, unbounded, or has `lower > upper`.
    """
    lows: list[float] = []
    highs: list[float] = []
    for left, right, coeff in quad:
        li, ui = _variable_bounds(bounds, left)
        lj, uj = _variable_bounds(bounds, right)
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
            self._validate_constraint_row(row, var_names)
            row_names.add(row.name)

    @staticmethod
    def _validate_constraint_row(row: ConstraintSpec, var_names: set[str]) -> None:
        """Validate one constraint row against bounds and declared variables.

        Args:
            row (ConstraintSpec): Constraint specification to validate.
            var_names (set[str]): Validated declared variable names.

        Raises:
            MathModelError: If unbounded, inverted, or referencing unknown variables.
        """
        if row.lower is None and row.upper is None:
            raise MathModelError(
                "UNBOUNDED_CONSTRAINT",
                f"Constraint {row.name!r} must specify at least one finite bound.",
            )
        validate_bounds_order(row.name, row.lower, row.upper)
        for name, _ in row.expr.terms:
            if name not in var_names:
                raise MathModelError(
                    "UNKNOWN_VARIABLE",
                    f"Constraint {row.name!r} references undeclared variable {name!r}.",
                )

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
        linear_rows = self._build_linear_rows(var_index)
        merged: dict[str, Any] = dict(options)
        merged.setdefault("maximize", self.objective.sense == "max")
        merged.setdefault("objective_constant", self.objective.expr.constant)
        return CompiledLinearModel(linear_vars, tuple(obj_coeffs), linear_rows, **merged)

    def _build_linear_rows(self, var_index: Mapping[str, int]) -> tuple[LinearRow, ...]:
        """Lower IR constraints into canonical `LinearRow` records.

        Args:
            var_index (Mapping[str, int]): Mapping from variable name to column index.

        Returns:
            tuple[LinearRow, ...]: Ordered linear rows for `CompiledLinearModel`.
        """
        return tuple(
            LinearRow(
                identifier=row.name,
                coefficients=tuple((var_index[name], coeff) for name, coeff in row.expr.terms),
                lower=-math.inf if row.lower is None else row.lower,
                upper=math.inf if row.upper is None else row.upper,
                constant=row.expr.constant,
            )
            for row in self.constraints
        )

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
        data = compiled.native_linear_data()
        obj_terms = [
            (var.identifier, float(coeff))
            for var, coeff in zip(compiled.variables, data["obj_coeffs"], strict=True)
            if float(coeff) != 0.0
        ]
        objective = ObjectiveSpec(
            sense="max" if compiled.maximize else "min",
            expr=LinearExpr.from_terms(obj_terms, float(data["obj_constant"])),
        )
        constraints = cls._constraints_from_linear(compiled)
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

    @classmethod
    def _constraints_from_linear(cls, compiled: CompiledLinearModel) -> tuple[ConstraintSpec, ...]:
        """Reconstruct IR constraints from a `CompiledLinearModel`.

        Args:
            compiled (CompiledLinearModel): Compiled sparse linear model.

        Returns:
            tuple[ConstraintSpec, ...]: Immutable constraint specifications.
        """
        return tuple(
            ConstraintSpec(
                name=row.identifier,
                expr=LinearExpr.from_terms(
                    (
                        (compiled.variables[col].identifier, float(coeff))
                        for col, coeff in row.coefficients
                    ),
                    float(row.constant),
                ),
                lower=cls._finite_row_bound(row.lower),
                upper=cls._finite_row_bound(row.upper),
            )
            for row in compiled.rows
        )

    @staticmethod
    def _finite_row_bound(value: float | None) -> float | None:
        """Translate a missing or nonfinite compiler bound to an omitted model bound.

        Args:
            value (float | None): Existing row boundary.

        Returns:
            float | None: Finite bound, or no bound.
        """
        return float(value) if value is not None and math.isfinite(value) else None
