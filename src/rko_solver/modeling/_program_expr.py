"""Typed decoder expressions.

Objective:
- Represent the scalar expression tree of a decoder program.

Technical approach:
- Build typed nodes and normalize Python literals before serialization.

Flow (pseudocode):
1. Validate or coerce operands.
2. Build the scalar expression node.
3. Return its typed wrapper.

Important criteria:
- Reject mixed or unsupported operand types with named diagnostics.

Inputs/Outputs:
- Input: Numeric literals and typed nodes.
- Output: Boolean, integer, or floating-point expressions.
"""

from __future__ import annotations

from ._program_scalar import BoolExpr
from ._program_scalar import _check_finite_float
from ._program_scalar import _check_int
from typing import Any


def _as_f64(value: F64Expr | int | float) -> F64Expr:
    """Coerce a Python numeric literal or `F64Expr` into an `F64Expr`.

    Args:
        value (F64Expr | int | float): Expression or finite numeric literal.

    Returns:
        F64Expr: Typed floating-point expression.

    Raises:
        ProgramIRValidationError: If the value is not convertible to `F64Expr`.
    """
    if isinstance(value, F64Expr):
        return value
    return F64Expr({"kind": "const", "value": _check_finite_float(value, "f64 literal")})


def _as_i64(value: I64Expr | int) -> I64Expr:
    """Coerce a Python integer literal or `I64Expr` into an `I64Expr`.

    Args:
        value (I64Expr | int): Expression or exact integer literal.

    Returns:
        I64Expr: Typed 64-bit integer expression.

    Raises:
        ProgramIRValidationError: If the value is not convertible to `I64Expr`.
    """
    if isinstance(value, I64Expr):
        return value
    return I64Expr({"kind": "const", "value": _check_int(value, "i64 literal")})


class F64Expr:
    """Typed floating-point AST expression node for the programmable decoder language.

    Responsibilities:
    - Compose arithmetic, unary, min/max, and comparison expressions over `f64` values.

    Attributes:
        node (dict[str, Any]): Immutable dictionary representation of the AST node.
    """

    def __init__(self, node: dict[str, Any]) -> None:
        """Wrap a serialized `f64` AST dictionary.

        Args:
            node (dict[str, Any]): Floating-point expression dictionary.
        """
        self.node = node

    def __neg__(self) -> F64Expr:
        """Negate this floating-point expression.

        Returns:
            F64Expr: Negated expression.
        """
        return F64Expr({"kind": "neg", "arg": self.node})

    def abs(self) -> F64Expr:
        """Compute the absolute value of this expression.

        Returns:
            F64Expr: Absolute value expression.
        """
        return F64Expr({"kind": "abs", "arg": self.node})

    def floor_i64(self) -> I64Expr:
        """Convert the floor of this floating-point expression to `i64`.

        Returns:
            I64Expr: Floored integer expression.
        """
        return I64Expr({"kind": "floor_f64", "arg": self.node})

    def min(self, other: F64Expr | int | float) -> F64Expr:
        """Compute the minimum of two floating-point expressions.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            F64Expr: Minimum expression.
        """
        return F64Expr(
            {"kind": "binary", "op": "min", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def max(self, other: F64Expr | int | float) -> F64Expr:
        """Compute the maximum of two floating-point expressions.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            F64Expr: Maximum expression.
        """
        return F64Expr(
            {"kind": "binary", "op": "max", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __add__(self, other: F64Expr | int | float) -> F64Expr:
        """Add another `f64` expression or literal.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            F64Expr: Sum expression.
        """
        return F64Expr(
            {"kind": "binary", "op": "add", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __radd__(self, other: int | float) -> F64Expr:
        """Add this expression to a left-hand numeric literal.

        Args:
            other (int | float): Left-hand literal.

        Returns:
            F64Expr: Sum expression.
        """
        return _as_f64(other) + self

    def __sub__(self, other: F64Expr | int | float) -> F64Expr:
        """Subtract another `f64` expression or literal.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            F64Expr: Difference expression.
        """
        return F64Expr(
            {"kind": "binary", "op": "sub", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __rsub__(self, other: int | float) -> F64Expr:
        """Subtract this expression from a left-hand numeric literal.

        Args:
            other (int | float): Left-hand literal.

        Returns:
            F64Expr: Difference expression.
        """
        return _as_f64(other) - self

    def __mul__(self, other: F64Expr | int | float) -> F64Expr:
        """Multiply by another `f64` expression or literal.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            F64Expr: Product expression.
        """
        return F64Expr(
            {"kind": "binary", "op": "mul", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __rmul__(self, other: int | float) -> F64Expr:
        """Multiply a left-hand numeric literal by this expression.

        Args:
            other (int | float): Left-hand literal.

        Returns:
            F64Expr: Product expression.
        """
        return _as_f64(other) * self

    def __truediv__(self, other: F64Expr | int | float) -> F64Expr:
        """Divide by another `f64` expression or literal.

        Args:
            other (F64Expr | int | float): Divisor operand.

        Returns:
            F64Expr: Quotient expression.
        """
        return F64Expr(
            {"kind": "binary", "op": "div", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __rtruediv__(self, other: int | float) -> F64Expr:
        """Divide a left-hand numeric literal by this expression.

        Args:
            other (int | float): Dividend literal.

        Returns:
            F64Expr: Quotient expression.
        """
        return _as_f64(other) / self

    def eq(self, other: F64Expr | int | float) -> BoolExpr:
        """Compare equality against another `f64` expression.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            BoolExpr: Equality comparison.
        """
        return BoolExpr(
            {"kind": "cmp_f64", "op": "eq", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def ne(self, other: F64Expr | int | float) -> BoolExpr:
        """Compare inequality against another `f64` expression.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            BoolExpr: Inequality comparison.
        """
        return BoolExpr(
            {"kind": "cmp_f64", "op": "ne", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __lt__(self, other: F64Expr | int | float) -> BoolExpr:
        """Compare less-than against another `f64` expression.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            BoolExpr: Less-than comparison.
        """
        return BoolExpr(
            {"kind": "cmp_f64", "op": "lt", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __le__(self, other: F64Expr | int | float) -> BoolExpr:
        """Compare less-or-equal against another `f64` expression.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            BoolExpr: Less-or-equal comparison.
        """
        return BoolExpr(
            {"kind": "cmp_f64", "op": "le", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __gt__(self, other: F64Expr | int | float) -> BoolExpr:
        """Compare greater-than against another `f64` expression.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            BoolExpr: Greater-than comparison.
        """
        return BoolExpr(
            {"kind": "cmp_f64", "op": "gt", "lhs": self.node, "rhs": _as_f64(other).node}
        )

    def __ge__(self, other: F64Expr | int | float) -> BoolExpr:
        """Compare greater-or-equal against another `f64` expression.

        Args:
            other (F64Expr | int | float): Right-hand operand.

        Returns:
            BoolExpr: Greater-or-equal comparison.
        """
        return BoolExpr(
            {"kind": "cmp_f64", "op": "ge", "lhs": self.node, "rhs": _as_f64(other).node}
        )


class I64Expr:
    """Typed 64-bit integer AST expression node for the programmable decoder language.

    Responsibilities:
    - Compose integer arithmetic, casts to `f64`, min/max, and integer comparisons.

    Attributes:
        node (dict[str, Any]): Immutable dictionary representation of the AST node.
    """

    def __init__(self, node: dict[str, Any]) -> None:
        """Wrap a serialized `i64` AST dictionary.

        Args:
            node (dict[str, Any]): Integer expression dictionary.
        """
        self.node = node

    def __neg__(self) -> I64Expr:
        """Negate this integer expression.

        Returns:
            I64Expr: Negated integer expression.
        """
        return I64Expr({"kind": "neg", "arg": self.node})

    def abs(self) -> I64Expr:
        """Compute the absolute value of this integer expression.

        Returns:
            I64Expr: Absolute value expression.
        """
        return I64Expr({"kind": "abs", "arg": self.node})

    def to_f64(self) -> F64Expr:
        """Convert this integer expression to `f64`.

        Returns:
            F64Expr: Converted floating-point expression.
        """
        return F64Expr({"kind": "from_i64", "arg": self.node})

    def min(self, other: I64Expr | int) -> I64Expr:
        """Compute the minimum of two integer expressions.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            I64Expr: Minimum expression.
        """
        return I64Expr(
            {"kind": "binary", "op": "min", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def max(self, other: I64Expr | int) -> I64Expr:
        """Compute the maximum of two integer expressions.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            I64Expr: Maximum expression.
        """
        return I64Expr(
            {"kind": "binary", "op": "max", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __add__(self, other: I64Expr | int) -> I64Expr:
        """Add another `i64` expression or literal.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            I64Expr: Integer sum expression.
        """
        return I64Expr(
            {"kind": "binary", "op": "add", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __radd__(self, other: int) -> I64Expr:
        """Add this expression to a left-hand integer literal.

        Args:
            other (int): Left-hand literal.

        Returns:
            I64Expr: Integer sum expression.
        """
        return _as_i64(other) + self

    def __sub__(self, other: I64Expr | int) -> I64Expr:
        """Subtract another `i64` expression or literal.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            I64Expr: Integer difference expression.
        """
        return I64Expr(
            {"kind": "binary", "op": "sub", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __rsub__(self, other: int) -> I64Expr:
        """Subtract this expression from a left-hand integer literal.

        Args:
            other (int): Left-hand literal.

        Returns:
            I64Expr: Integer difference expression.
        """
        return _as_i64(other) - self

    def __mul__(self, other: I64Expr | int) -> I64Expr:
        """Multiply by another `i64` expression or literal.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            I64Expr: Integer product expression.
        """
        return I64Expr(
            {"kind": "binary", "op": "mul", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __rmul__(self, other: int) -> I64Expr:
        """Multiply a left-hand integer literal by this expression.

        Args:
            other (int): Left-hand literal.

        Returns:
            I64Expr: Integer product expression.
        """
        return _as_i64(other) * self

    def __floordiv__(self, other: I64Expr | int) -> I64Expr:
        """Divide by another `i64` expression or literal using integer division.

        Args:
            other (I64Expr | int): Divisor operand.

        Returns:
            I64Expr: Integer quotient expression.
        """
        return I64Expr(
            {"kind": "binary", "op": "div", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __mod__(self, other: I64Expr | int) -> I64Expr:
        """Compute integer remainder modulo another `i64` expression or literal.

        Args:
            other (I64Expr | int): Modulus operand.

        Returns:
            I64Expr: Integer remainder expression.
        """
        return I64Expr(
            {"kind": "binary", "op": "mod", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def eq(self, other: I64Expr | int) -> BoolExpr:
        """Compare equality against another `i64` expression.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            BoolExpr: Equality comparison.
        """
        return BoolExpr(
            {"kind": "cmp_i64", "op": "eq", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def ne(self, other: I64Expr | int) -> BoolExpr:
        """Compare inequality against another `i64` expression.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            BoolExpr: Inequality comparison.
        """
        return BoolExpr(
            {"kind": "cmp_i64", "op": "ne", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __lt__(self, other: I64Expr | int) -> BoolExpr:
        """Compare less-than against another `i64` expression.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            BoolExpr: Less-than comparison.
        """
        return BoolExpr(
            {"kind": "cmp_i64", "op": "lt", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __le__(self, other: I64Expr | int) -> BoolExpr:
        """Compare less-or-equal against another `i64` expression.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            BoolExpr: Less-or-equal comparison.
        """
        return BoolExpr(
            {"kind": "cmp_i64", "op": "le", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __gt__(self, other: I64Expr | int) -> BoolExpr:
        """Compare greater-than against another `i64` expression.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            BoolExpr: Greater-than comparison.
        """
        return BoolExpr(
            {"kind": "cmp_i64", "op": "gt", "lhs": self.node, "rhs": _as_i64(other).node}
        )

    def __ge__(self, other: I64Expr | int) -> BoolExpr:
        """Compare greater-or-equal against another `i64` expression.

        Args:
            other (I64Expr | int): Right-hand operand.

        Returns:
            BoolExpr: Greater-or-equal comparison.
        """
        return BoolExpr(
            {"kind": "cmp_i64", "op": "ge", "lhs": self.node, "rhs": _as_i64(other).node}
        )
