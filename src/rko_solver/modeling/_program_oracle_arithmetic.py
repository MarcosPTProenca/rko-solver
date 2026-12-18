"""Scalar arithmetic for the independent decoder interpreter.

Objective:
- Match native scalar operations and diagnose invalid numeric results.

Technical approach:
- Implement checked arithmetic and comparisons using standard Python values.

Flow (pseudocode):
1. Select the scalar operation.
2. Apply the operation and check its numeric range.
3. Return the value or raise a named validation error.

Important criteria:
- Integer division rounds toward zero, and floating-point results must be finite.

Inputs/Outputs:
- Input: Scalar values and operation names.
- Output: Checked numeric or Boolean values.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from rko_solver.modeling.program_ir import ProgramIRValidationError
from typing import Any

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_F64_OPS: dict[str, Callable[[float, float], float]] = {
    "add": lambda lhs, rhs: lhs + rhs,
    "sub": lambda lhs, rhs: lhs - rhs,
    "mul": lambda lhs, rhs: lhs * rhs,
    "min": min,
    "max": max,
}


def _canonical_f64(value: float) -> float:
    """Normalize negative zero to positive zero for deterministic sorting.

    Args:
        value (float): Finite floating-point value.

    Returns:
        float: Canonical float with `-0.0` normalized to `0.0`.
    """
    return 0.0 if value == 0.0 else value


def _check_i64_range(value: int, op_name: str) -> int:
    """Verify an integer result fits within signed 64-bit bounds.

    Args:
        value (int): Computed integer value.
        op_name (str): Operation label for diagnostics.

    Returns:
        int: Validated 64-bit signed integer.

    Raises:
        ProgramIRValidationError: If the integer overflows `i64`.
    """
    if value < _I64_MIN or value > _I64_MAX:
        raise ProgramIRValidationError("INTEGER_OVERFLOW", f"i64 overflow in '{op_name}'.")
    return value


def _trunc_div(lhs: int, rhs: int) -> int:
    """Compute Rust-compatible truncating integer division.

    Args:
        lhs (int): Dividend.
        rhs (int): Non-zero divisor.

    Returns:
        int: Quotient truncated toward zero.

    Raises:
        ProgramIRValidationError: On division by zero or overflow.
    """
    if rhs == 0:
        raise ProgramIRValidationError("DIV_BY_ZERO", "i64 division by zero.")
    if lhs == _I64_MIN and rhs == -1:
        raise ProgramIRValidationError("INTEGER_OVERFLOW", "i64 division overflow.")
    quot = abs(lhs) // abs(rhs)
    return -quot if (lhs < 0) ^ (rhs < 0) else quot


def _trunc_rem(lhs: int, rhs: int) -> int:
    """Compute Rust-compatible truncating integer remainder.

    Args:
        lhs (int): Dividend.
        rhs (int): Non-zero divisor.

    Returns:
        int: Remainder with the sign of `lhs`.

    Raises:
        ProgramIRValidationError: On remainder by zero or overflow.
    """
    if rhs == 0:
        raise ProgramIRValidationError("DIV_BY_ZERO", "i64 remainder by zero.")
    if lhs == _I64_MIN and rhs == -1:
        raise ProgramIRValidationError("INTEGER_OVERFLOW", "i64 remainder overflow.")
    return lhs - _trunc_div(lhs, rhs) * rhs


def _f64_binop(op: str, lhs: float, rhs: float) -> float:
    """Execute one checked floating-point binary operation.

    Args:
        op (str): Binary operator name.
        lhs (float): Left operand.
        rhs (float): Right operand.

    Returns:
        float: Finite floating-point result.

    Raises:
        ProgramIRValidationError: If division by zero or non-finite result occurs.
    """
    if op == "div":
        if rhs == 0.0:
            raise ProgramIRValidationError("DIV_BY_ZERO", "f64 division by zero.")
        out = lhs / rhs
    else:
        fn = _F64_OPS.get(op)
        if fn is None:
            raise ProgramIRValidationError("UNSUPPORTED_OP", f"Unsupported f64 op '{op}'.")
        out = fn(lhs, rhs)
    if not math.isfinite(out):
        raise ProgramIRValidationError("NON_FINITE_RESULT", f"Non-finite f64 result in '{op}'.")
    return out


_I64_OPS: dict[str, Callable[[int, int], int]] = {
    "add": lambda lhs, rhs: _check_i64_range(lhs + rhs, "add"),
    "sub": lambda lhs, rhs: _check_i64_range(lhs - rhs, "sub"),
    "mul": lambda lhs, rhs: _check_i64_range(lhs * rhs, "mul"),
    "div": _trunc_div,
    "mod": _trunc_rem,
    "min": min,
    "max": max,
}


def _i64_binop(op: str, lhs: int, rhs: int) -> int:
    """Execute one checked 64-bit integer binary operation.

    Args:
        op (str): Binary operator name.
        lhs (int): Left operand.
        rhs (int): Right operand.

    Returns:
        int: Checked 64-bit integer result.

    Raises:
        ProgramIRValidationError: On overflow, division by zero, or unknown op.
    """
    fn = _I64_OPS.get(op)
    if fn is None:
        raise ProgramIRValidationError("UNSUPPORTED_OP", f"Unsupported i64 op '{op}'.")
    return fn(lhs, rhs)


def _cmp_values(op: str, lhs: float | int, rhs: float | int) -> bool:
    """Evaluate a relational comparison operator.

    Args:
        op (str): Comparison operator name.
        lhs (float | int): Left operand.
        rhs (float | int): Right operand.

    Returns:
        bool: Comparison result.

    Raises:
        ProgramIRValidationError: If the operator is unsupported.
    """
    ops: dict[str, Callable[[Any, Any], bool]] = {
        "eq": lambda a, b: a == b,
        "ne": lambda a, b: a != b,
        "lt": lambda a, b: a < b,
        "le": lambda a, b: a <= b,
        "gt": lambda a, b: a > b,
        "ge": lambda a, b: a >= b,
    }
    fn = ops.get(op)
    if fn is None:
        raise ProgramIRValidationError("UNSUPPORTED_OP", f"Unsupported cmp op '{op}'.")
    return fn(lhs, rhs)
