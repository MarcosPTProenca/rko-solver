"""Mathematical model expressions.

Objective:
- Build canonical linear expressions and track references to model variables.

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

from ._math_declarations import MathModelError
from ._math_declarations import _validate_finite_real
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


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
