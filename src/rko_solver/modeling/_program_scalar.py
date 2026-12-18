"""Scalar validation and Boolean expressions for decoder programs.

Objective:
- Encode Boolean expressions and validate scalar literals.

Technical approach:
- Represent logical operations as typed nodes and diagnose invalid operands.

Flow (pseudocode):
1. Check the operand type.
2. Normalize scalar literals or construct a logical node.
3. Return the checked value or report the invalid operand.

Important criteria:
- Reject Boolean values where numeric constants are required.

Inputs/Outputs:
- Input: Scalar values and Boolean expression nodes.
- Output: Validated scalar values or typed Boolean expressions.
"""

from __future__ import annotations

import math
from typing import Any


class ProgramIRValidationError(ValueError):
    """Structured compile-time error for invalid or unsupported decoder programs.

    Responsibilities:
    - Carry a stable uppercase diagnostic code and actionable message.

    Attributes:
        code (str): Machine-readable uppercase error identifier.
        message (str): Human-readable diagnostic explanation.
    """

    def __init__(self, code: str, message: str) -> None:
        """Initialize a coded decoder program validation error.

        Args:
            code (str): Stable uppercase error code.
            message (str): Human-readable error detail.
        """
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _check_finite_float(value: object, context: str) -> float:
    """Validate that a value is a finite real number and not a boolean.

    Args:
        value (Any): Candidate numeric value.
        context (str): Field name for error reporting.

    Returns:
        float: Validated finite float.

    Raises:
        ProgramIRValidationError: If the value is a bool, non-numeric, or non-finite.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProgramIRValidationError(
            "INVALID_NUMBER", f"{context} must be a finite real number, got {type(value).__name__}."
        )
    out = float(value)
    if not math.isfinite(out):
        raise ProgramIRValidationError("NON_FINITE_CONSTANT", f"{context} must be finite.")
    return out


def _check_int(value: object, context: str) -> int:
    """Validate that a value is an exact integer and not a boolean.

    Args:
        value (Any): Candidate integer value.
        context (str): Field name for error reporting.

    Returns:
        int: Validated integer.

    Raises:
        ProgramIRValidationError: If the value is a bool or not an integer.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProgramIRValidationError(
            "INVALID_INTEGER", f"{context} must be an integer, got {type(value).__name__}."
        )
    return int(value)


def _as_bool(value: BoolExpr | bool) -> BoolExpr:
    """Coerce a Python bool literal or `BoolExpr` into a `BoolExpr`.

    Args:
        value (BoolExpr | bool): Expression or boolean literal.

    Returns:
        BoolExpr: Typed boolean expression.

    Raises:
        ProgramIRValidationError: If the value is not convertible to `BoolExpr`.
    """
    if isinstance(value, BoolExpr):
        return value
    if not isinstance(value, bool):
        raise ProgramIRValidationError(
            "INVALID_BOOL", f"Expected BoolExpr or bool, got {type(value).__name__}."
        )
    return BoolExpr({"kind": "const", "value": value})


class BoolExpr:
    """Typed boolean AST expression node for the programmable decoder language.

    Responsibilities:
    - Compose logical negation, conjunction, and disjunction expressions.

    Attributes:
        node (dict[str, Any]): Immutable dictionary representation of the AST node.
    """

    def __init__(self, node: dict[str, Any]) -> None:
        """Wrap a serialized boolean AST dictionary.

        Args:
            node (dict[str, Any]): Boolean expression dictionary.
        """
        self.node = node

    def __invert__(self) -> BoolExpr:
        """Negate this boolean expression.

        Returns:
            BoolExpr: Logical NOT expression.
        """
        return BoolExpr({"kind": "not", "arg": self.node})

    def __and__(self, other: BoolExpr | bool) -> BoolExpr:
        """Build logical conjunction with another boolean expression.

        Args:
            other (BoolExpr | bool): Right-hand boolean operand.

        Returns:
            BoolExpr: Logical AND expression.
        """
        return BoolExpr(
            {"kind": "logic", "op": "and", "lhs": self.node, "rhs": _as_bool(other).node}
        )

    def __or__(self, other: BoolExpr | bool) -> BoolExpr:
        """Build logical disjunction with another boolean expression.

        Args:
            other (BoolExpr | bool): Right-hand boolean operand.

        Returns:
            BoolExpr: Logical OR expression.
        """
        return BoolExpr(
            {"kind": "logic", "op": "or", "lhs": self.node, "rhs": _as_bool(other).node}
        )
