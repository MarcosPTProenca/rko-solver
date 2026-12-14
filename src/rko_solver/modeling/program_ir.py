"""Programmable Decoder Language IR, typed Python builder, and native Rust wrapper.

Objective:
- Provide a general, statically typed, bounded decoder programming language that compiles
  once to `rko_solver._native.CompiledDecoderProgramProblem` and executes lock-free in Rust.

Technical approach:
- Represent expressions (`F64Expr`, `I64Expr`, `BoolExpr`), pure helper functions, reusable
  native kernels (`sort_key_indices`, `sort_by_score`, `argmin_masked`), bounded loops,
  conditionals, and scratch arrays as immutable plain-dictionary IR nodes.
- Expose `DecoderProgramBuilder` with operator overloading and scoped block helpers so
  users author general constructive decoders without writing Python search callbacks.
- Serialize `DecoderProgramIR` canonically to JSON with SHA-256 digests and validate
  structural bounds, finiteness, and acyclicity before lowering to Rust.

Flow (pseudocode):
1. Instantiate `DecoderProgramBuilder(key_dimension, max_fuel, infeasibility_penalty)`.
2. Declare immutable data arrays, local scalars, scratch arrays, and pure functions.
3. Emit statements (`sort_key_indices`, `for_range`, `while_bounded`, `if_then`, etc.).
4. Call `build()` to produce a validated `DecoderProgramIR` and `compile()` for Rust.

Important criteria:
- Zero Python callbacks execute during search; every loop has a positive `max_steps` cap.
- Pure helper functions must be acyclic; recursive calls fail with `UNSUPPORTED_RECURSION`.
- Non-finite constants, booleans in numeric slots, and invalid indices fail explicitly.

Inputs/Outputs:
- Input: typed builder statements or JSON-compatible `DecoderProgramIR` dictionary.
- Output: validated `DecoderProgramIR` and lock-free `CompiledDecoderProgram`.
"""

from __future__ import annotations

import hashlib
import json
import math
import numpy as np
from collections.abc import Iterator
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from typing import Literal

PROGRAM_IR_SCHEMA_VERSION = 1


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


@dataclass(frozen=True)
class ScalarSlot:
    """Typed handle to a local scalar slot allocated in `DecoderProgramBuilder`.

    Responsibilities:
    - Identify a typed local variable slot (`f64`, `i64`, or `bool`) and produce read expressions.

    Attributes:
        kind (Literal["f64", "i64", "bool"]): Scalar storage type.
        slot (int): Zero-based slot index.
        name (str): Diagnostic variable name.
    """

    kind: Literal["f64", "i64", "bool"]
    slot: int
    name: str

    def expr_f64(self) -> F64Expr:
        """Return an `F64Expr` reading this slot.

        Returns:
            F64Expr: Variable read expression.

        Raises:
            ProgramIRValidationError: If the slot is not an `f64` scalar.
        """
        if self.kind != "f64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Slot '{self.name}' is {self.kind}, not f64."
            )
        return F64Expr({"kind": "var", "slot": self.slot})

    def expr_i64(self) -> I64Expr:
        """Return an `I64Expr` reading this slot.

        Returns:
            I64Expr: Variable read expression.

        Raises:
            ProgramIRValidationError: If the slot is not an `i64` scalar.
        """
        if self.kind != "i64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Slot '{self.name}' is {self.kind}, not i64."
            )
        return I64Expr({"kind": "var", "slot": self.slot})

    def expr_bool(self) -> BoolExpr:
        """Return a `BoolExpr` reading this slot.

        Returns:
            BoolExpr: Variable read expression.

        Raises:
            ProgramIRValidationError: If the slot is not a `bool` scalar.
        """
        if self.kind != "bool":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Slot '{self.name}' is {self.kind}, not bool."
            )
        return BoolExpr({"kind": "var", "slot": self.slot})


@dataclass(frozen=True)
class ArrayHandle:
    """Typed handle to an immutable data array or mutable scratch array.

    Responsibilities:
    - Produce bounds-typed element lookup expressions for data or scratch storage.

    Attributes:
        storage (Literal["data", "scratch"]): Storage bank.
        kind (Literal["f64", "i64"]): Element type.
        slot (int): Zero-based array table index.
        length (int): Fixed element count.
        name (str): Diagnostic array name.
    """

    storage: Literal["data", "scratch"]
    kind: Literal["f64", "i64"]
    slot: int
    length: int
    name: str

    def at_f64(self, index: I64Expr | int) -> F64Expr:
        """Build an `F64Expr` reading `array[index]`.

        Args:
            index (I64Expr | int): Element index expression.

        Returns:
            F64Expr: Array element lookup expression.

        Raises:
            ProgramIRValidationError: If the array does not store `f64` elements.
        """
        if self.kind != "f64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Array '{self.name}' is {self.kind}, not f64."
            )
        expr_kind = "data_at" if self.storage == "data" else "scratch_at"
        return F64Expr({"kind": expr_kind, "array": self.slot, "index": _as_i64(index).node})

    def at_i64(self, index: I64Expr | int) -> I64Expr:
        """Build an `I64Expr` reading `array[index]`.

        Args:
            index (I64Expr | int): Element index expression.

        Returns:
            I64Expr: Array element lookup expression.

        Raises:
            ProgramIRValidationError: If the array does not store `i64` elements.
        """
        if self.kind != "i64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Array '{self.name}' is {self.kind}, not i64."
            )
        expr_kind = "data_at" if self.storage == "data" else "scratch_at"
        return I64Expr({"kind": expr_kind, "array": self.slot, "index": _as_i64(index).node})


@dataclass(frozen=True)
class PureFunctionHandle:
    """Typed handle to a registered pure helper function.

    Responsibilities:
    - Produce typed `call_pure` expressions matching the declared parameter arities.

    Attributes:
        func_id (int): Zero-based function table index.
        name (str): Diagnostic function name.
        n_f64_params (int): Expected `f64` argument count.
        n_i64_params (int): Expected `i64` argument count.
        return_type (Literal["f64", "i64"]): Declared return type.
    """

    func_id: int
    name: str
    n_f64_params: int
    n_i64_params: int
    return_type: Literal["f64", "i64"]

    def call_f64(
        self,
        *,
        f64_args: Sequence[F64Expr | int | float] = (),
        i64_args: Sequence[I64Expr | int] = (),
    ) -> F64Expr:
        """Build a pure function call returning `f64`.

        Args:
            f64_args (Sequence[F64Expr | int | float]): Floating-point arguments.
            i64_args (Sequence[I64Expr | int]): Integer arguments.

        Returns:
            F64Expr: Pure call expression.

        Raises:
            ProgramIRValidationError: If return type or argument counts do not match.
        """
        if self.return_type != "f64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Function '{self.name}' returns {self.return_type}, not f64."
            )
        self._check_arity(len(f64_args), len(i64_args))
        return F64Expr(
            {
                "kind": "call_pure",
                "func_id": self.func_id,
                "f64_args": [_as_f64(arg).node for arg in f64_args],
                "i64_args": [_as_i64(arg).node for arg in i64_args],
            }
        )

    def call_i64(
        self,
        *,
        f64_args: Sequence[F64Expr | int | float] = (),
        i64_args: Sequence[I64Expr | int] = (),
    ) -> I64Expr:
        """Build a pure function call returning `i64`.

        Args:
            f64_args (Sequence[F64Expr | int | float]): Floating-point arguments.
            i64_args (Sequence[I64Expr | int]): Integer arguments.

        Returns:
            I64Expr: Pure call expression.

        Raises:
            ProgramIRValidationError: If return type or argument counts do not match.
        """
        if self.return_type != "i64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Function '{self.name}' returns {self.return_type}, not i64."
            )
        self._check_arity(len(f64_args), len(i64_args))
        return I64Expr(
            {
                "kind": "call_pure",
                "func_id": self.func_id,
                "f64_args": [_as_f64(arg).node for arg in f64_args],
                "i64_args": [_as_i64(arg).node for arg in i64_args],
            }
        )

    def _check_arity(self, n_f64: int, n_i64: int) -> None:
        """Verify argument counts against declared parameter counts.

        Args:
            n_f64 (int): Provided `f64` argument count.
            n_i64 (int): Provided `i64` argument count.

        Raises:
            ProgramIRValidationError: If either arity mismatches.
        """
        if n_f64 != self.n_f64_params or n_i64 != self.n_i64_params:
            raise ProgramIRValidationError(
                "INVALID_CALL_ARITY",
                f"Function '{self.name}' expects ({self.n_f64_params} f64, "
                f"{self.n_i64_params} i64) args, got ({n_f64}, {n_i64}).",
            )


@dataclass(frozen=True)
class DecodedProgramResult:
    """Structured decode witness returned by `CompiledDecoderProgram` or `DecoderProgramOracle`.

    Responsibilities:
    - Report unpenalized objective, scalar minimization score, feasibility, violations,
      fuel consumed, and declared phenotype outputs.

    Attributes:
        objective (float): Unpenalized objective value set by the program.
        score (float): Scalar minimization score returned to RKO.
        feasible (bool): True iff zero positive violations were recorded.
        max_violation (float): Maximum recorded violation amount.
        total_violation (float): Sum of recorded violation amounts.
        fuel_used (int): Runtime fuel steps consumed.
        output_i64 (tuple[int, ...]): Integer phenotype output array (empty if undeclared).
        output_f64 (tuple[float, ...]): Float phenotype output array (empty if undeclared).
    """

    objective: float
    score: float
    feasible: bool
    max_violation: float
    total_violation: float
    fuel_used: int
    output_i64: tuple[int, ...]
    output_f64: tuple[float, ...]


@dataclass(frozen=True)
class DecoderProgramIR:
    """Versioned, immutable, JSON-serializable programmable decoder IR.

    Responsibilities:
    - Hold the complete typed program specification independent of runtime execution.
    - Provide deterministic canonical JSON serialization and SHA-256 digesting.
    - Compile directly to a native Rust `CompiledDecoderProgram`.

    Attributes:
        payload (dict[str, Any]): Validated plain-dictionary IR payload.
    """

    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a deep copy of the JSON-compatible IR dictionary.

        Returns:
            dict[str, Any]: Deep-copied IR dictionary.
        """
        return json.loads(self.to_json())

    def to_json(self) -> str:
        """Serialize the IR to canonical sorted-key JSON.

        Returns:
            str: Canonical JSON representation.
        """
        return json.dumps(self.payload, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def digest(self) -> str:
        """Compute the deterministic SHA-256 hex digest of this IR.

        Returns:
            str: 64-character lowercase hexadecimal SHA-256 digest.
        """
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecoderProgramIR:
        """Construct and validate a `DecoderProgramIR` from a dictionary.

        Args:
            data (dict[str, Any]): Candidate IR dictionary.

        Returns:
            DecoderProgramIR: Validated immutable IR.

        Raises:
            ProgramIRValidationError: If schema version or top-level fields are invalid.
        """
        if not isinstance(data, dict):
            raise ProgramIRValidationError("INVALID_IR", "DecoderProgramIR payload must be a dict.")
        schema = data.get("schema_version")
        if schema != PROGRAM_IR_SCHEMA_VERSION:
            raise ProgramIRValidationError(
                "UNSUPPORTED_SCHEMA",
                f"Expected schema_version {PROGRAM_IR_SCHEMA_VERSION}, got {schema!r}.",
            )
        key_dim = _check_int(data.get("key_dimension"), "key_dimension")
        if key_dim <= 0:
            raise ProgramIRValidationError("INVALID_DIMENSION", "key_dimension must be positive.")
        max_fuel = _check_int(data.get("max_fuel"), "max_fuel")
        if max_fuel <= 0:
            raise ProgramIRValidationError("INVALID_FUEL", "max_fuel must be positive.")
        penalty = _check_finite_float(data.get("infeasibility_penalty"), "infeasibility_penalty")
        if penalty < 0.0:
            raise ProgramIRValidationError(
                "INVALID_PENALTY", "infeasibility_penalty must be finite and non-negative."
            )
        canonical = json.loads(json.dumps(data, sort_keys=True, allow_nan=False))
        return cls(payload=canonical)

    @classmethod
    def from_json(cls, raw: str) -> DecoderProgramIR:
        """Deserialize and validate a `DecoderProgramIR` from a JSON string.

        Args:
            raw (str): JSON string produced by `to_json()`.

        Returns:
            DecoderProgramIR: Validated immutable IR.

        Raises:
            ProgramIRValidationError: If JSON or IR structure is invalid.
        """
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProgramIRValidationError("INVALID_JSON", f"Malformed IR JSON: {exc}") from exc
        return cls.from_dict(loaded)

    def compile(self) -> CompiledDecoderProgram:
        """Compile this IR into a lock-free Rust `CompiledDecoderProgram`.

        Returns:
            CompiledDecoderProgram: Compiled native problem ready for `RKO(..., engine='rust')`.

        Raises:
            ProgramIRValidationError: If Rust compile-time validation rejects the IR.
        """
        return CompiledDecoderProgram.from_ir(self)


class DecoderProgramBuilder:
    """Ergonomic typed builder for general bounded constructive decoder programs.

    Responsibilities:
    - Allocate typed scalar slots, data arrays, mutable scratch arrays, and pure functions.
    - Emit structured statements including conditionals, bounded loops, and native ops.
    - Produce a validated `DecoderProgramIR` and compile it to Rust.

    Attributes:
        key_dimension (int): Expected length of the random-key vector.
        max_fuel (int): Maximum runtime fuel steps per evaluation.
        infeasibility_penalty (float): Default penalty multiplier on `total_violation`.
    """

    def __init__(
        self,
        key_dimension: int,
        *,
        max_fuel: int = 100_000,
        infeasibility_penalty: float = 1_000_000.0,
    ) -> None:
        """Initialize an empty decoder program builder.

        Args:
            key_dimension (int): Positive number of random keys.
            max_fuel (int): Positive runtime fuel limit per evaluation.
            infeasibility_penalty (float): Non-negative default violation penalty weight.

        Raises:
            ProgramIRValidationError: If dimensions, fuel, or penalty are invalid.
        """
        self.key_dimension = _check_int(key_dimension, "key_dimension")
        if self.key_dimension <= 0:
            raise ProgramIRValidationError("INVALID_DIMENSION", "key_dimension must be positive.")
        self.max_fuel = _check_int(max_fuel, "max_fuel")
        if self.max_fuel <= 0:
            raise ProgramIRValidationError("INVALID_FUEL", "max_fuel must be positive.")
        self.infeasibility_penalty = _check_finite_float(
            infeasibility_penalty, "infeasibility_penalty"
        )
        if self.infeasibility_penalty < 0.0:
            raise ProgramIRValidationError(
                "INVALID_PENALTY", "infeasibility_penalty must be non-negative."
            )
        self._data_f64: list[list[float]] = []
        self._data_i64: list[list[int]] = []
        self._n_vars_f64 = 0
        self._n_vars_i64 = 0
        self._n_vars_bool = 0
        self._scratch_f64_lens: list[int] = []
        self._scratch_i64_lens: list[int] = []
        self._output_i64_array: int | None = None
        self._output_f64_array: int | None = None
        self._functions: list[dict[str, Any]] = []
        self._body: list[dict[str, Any]] = []
        self._block_stack: list[list[dict[str, Any]]] = [self._body]

    def data_f64(self, name: str, values: Sequence[int | float]) -> ArrayHandle:
        """Register an immutable `f64` instance data array.

        Args:
            name (str): Diagnostic array name.
            values (Sequence[int | float]): Finite numeric entries.

        Returns:
            ArrayHandle: Typed handle for `at_f64` lookups.

        Raises:
            ProgramIRValidationError: If any entry is non-finite or a boolean.
        """
        parsed = [_check_finite_float(v, f"data_f64[{name}]") for v in values]
        slot = len(self._data_f64)
        self._data_f64.append(parsed)
        return ArrayHandle("data", "f64", slot, len(parsed), name)

    def data_i64(self, name: str, values: Sequence[int]) -> ArrayHandle:
        """Register an immutable `i64` instance data array.

        Args:
            name (str): Diagnostic array name.
            values (Sequence[int]): Integer entries.

        Returns:
            ArrayHandle: Typed handle for `at_i64` lookups.

        Raises:
            ProgramIRValidationError: If any entry is not an integer or is a boolean.
        """
        parsed = [_check_int(v, f"data_i64[{name}]") for v in values]
        slot = len(self._data_i64)
        self._data_i64.append(parsed)
        return ArrayHandle("data", "i64", slot, len(parsed), name)

    def var_f64(self, name: str) -> ScalarSlot:
        """Allocate a local `f64` scalar variable slot (zero-initialized each evaluation).

        Args:
            name (str): Diagnostic variable name.

        Returns:
            ScalarSlot: Typed `f64` scalar handle.
        """
        slot = self._n_vars_f64
        self._n_vars_f64 += 1
        return ScalarSlot("f64", slot, name)

    def var_i64(self, name: str) -> ScalarSlot:
        """Allocate a local `i64` scalar variable slot (zero-initialized each evaluation).

        Args:
            name (str): Diagnostic variable name.

        Returns:
            ScalarSlot: Typed `i64` scalar handle.
        """
        slot = self._n_vars_i64
        self._n_vars_i64 += 1
        return ScalarSlot("i64", slot, name)

    def var_bool(self, name: str) -> ScalarSlot:
        """Allocate a local `bool` scalar variable slot (false-initialized each evaluation).

        Args:
            name (str): Diagnostic variable name.

        Returns:
            ScalarSlot: Typed `bool` scalar handle.
        """
        slot = self._n_vars_bool
        self._n_vars_bool += 1
        return ScalarSlot("bool", slot, name)

    def scratch_f64(self, name: str, length: int) -> ArrayHandle:
        """Allocate a fixed-length mutable `f64` scratch array.

        Args:
            name (str): Diagnostic array name.
            length (int): Positive element count.

        Returns:
            ArrayHandle: Typed scratch `f64` handle.

        Raises:
            ProgramIRValidationError: If length is not a positive integer.
        """
        n = _check_int(length, f"scratch_f64[{name}].length")
        if n <= 0:
            raise ProgramIRValidationError(
                "INVALID_SCRATCH_LEN", f"Scratch '{name}' must have positive length."
            )
        slot = len(self._scratch_f64_lens)
        self._scratch_f64_lens.append(n)
        return ArrayHandle("scratch", "f64", slot, n, name)

    def scratch_i64(self, name: str, length: int) -> ArrayHandle:
        """Allocate a fixed-length mutable `i64` scratch array.

        Args:
            name (str): Diagnostic array name.
            length (int): Positive element count.

        Returns:
            ArrayHandle: Typed scratch `i64` handle.

        Raises:
            ProgramIRValidationError: If length is not a positive integer.
        """
        n = _check_int(length, f"scratch_i64[{name}].length")
        if n <= 0:
            raise ProgramIRValidationError(
                "INVALID_SCRATCH_LEN", f"Scratch '{name}' must have positive length."
            )
        slot = len(self._scratch_i64_lens)
        self._scratch_i64_lens.append(n)
        return ArrayHandle("scratch", "i64", slot, n, name)

    def set_output_i64(self, array: ArrayHandle) -> None:
        """Declare a scratch `i64` array as the integer phenotype output.

        Args:
            array (ArrayHandle): Mutable scratch `i64` array handle.

        Raises:
            ProgramIRValidationError: If the array is not a scratch `i64` array.
        """
        if array.storage != "scratch" or array.kind != "i64":
            raise ProgramIRValidationError(
                "INVALID_OUTPUT_ARRAY", "output_i64 must be a scratch_i64 array."
            )
        self._output_i64_array = array.slot

    def set_output_f64(self, array: ArrayHandle) -> None:
        """Declare a scratch `f64` array as the float phenotype output.

        Args:
            array (ArrayHandle): Mutable scratch `f64` array handle.

        Raises:
            ProgramIRValidationError: If the array is not a scratch `f64` array.
        """
        if array.storage != "scratch" or array.kind != "f64":
            raise ProgramIRValidationError(
                "INVALID_OUTPUT_ARRAY", "output_f64 must be a scratch_f64 array."
            )
        self._output_f64_array = array.slot

    @staticmethod
    def key_at(index: I64Expr | int) -> F64Expr:
        """Build an expression reading `keys[index]`.

        Args:
            index (I64Expr | int): Random-key index expression.

        Returns:
            F64Expr: Key lookup expression.
        """
        return F64Expr({"kind": "key_at", "index": _as_i64(index).node})

    @staticmethod
    def param_f64(slot: int) -> F64Expr:
        """Build an expression reading pure-function `f64` parameter `slot`.

        Args:
            slot (int): Zero-based `f64` parameter index.

        Returns:
            F64Expr: Parameter read expression.
        """
        return F64Expr({"kind": "param", "slot": _check_int(slot, "param_f64.slot")})

    @staticmethod
    def param_i64(slot: int) -> I64Expr:
        """Build an expression reading pure-function `i64` parameter `slot`.

        Args:
            slot (int): Zero-based `i64` parameter index.

        Returns:
            I64Expr: Parameter read expression.
        """
        return I64Expr({"kind": "param", "slot": _check_int(slot, "param_i64.slot")})

    @staticmethod
    def select_f64(
        cond: BoolExpr | bool, then_val: F64Expr | int | float, else_val: F64Expr | int | float
    ) -> F64Expr:
        """Build a conditional `f64` expression.

        Args:
            cond (BoolExpr | bool): Branch condition.
            then_val (F64Expr | int | float): Value when condition is true.
            else_val (F64Expr | int | float): Value when condition is false.

        Returns:
            F64Expr: Conditional expression.
        """
        return F64Expr(
            {
                "kind": "select",
                "cond": _as_bool(cond).node,
                "then_val": _as_f64(then_val).node,
                "else_val": _as_f64(else_val).node,
            }
        )

    @staticmethod
    def select_i64(
        cond: BoolExpr | bool, then_val: I64Expr | int, else_val: I64Expr | int
    ) -> I64Expr:
        """Build a conditional `i64` expression.

        Args:
            cond (BoolExpr | bool): Branch condition.
            then_val (I64Expr | int): Value when condition is true.
            else_val (I64Expr | int): Value when condition is false.

        Returns:
            I64Expr: Conditional expression.
        """
        return I64Expr(
            {
                "kind": "select",
                "cond": _as_bool(cond).node,
                "then_val": _as_i64(then_val).node,
                "else_val": _as_i64(else_val).node,
            }
        )

    def add_pure_function(
        self,
        name: str,
        *,
        n_f64_params: int = 0,
        n_i64_params: int = 0,
        body: F64Expr | I64Expr,
    ) -> PureFunctionHandle:
        """Register a side-effect-free pure helper function.

        Args:
            name (str): Diagnostic function name.
            n_f64_params (int): Count of `f64` parameters.
            n_i64_params (int): Count of `i64` parameters.
            body (F64Expr | I64Expr): Pure return expression.

        Returns:
            PureFunctionHandle: Typed handle for emitting `call_pure` expressions.

        Raises:
            ProgramIRValidationError: If parameter counts or body type are invalid.
        """
        nf = _check_int(n_f64_params, "n_f64_params")
        ni = _check_int(n_i64_params, "n_i64_params")
        if nf < 0 or ni < 0:
            raise ProgramIRValidationError(
                "INVALID_PARAM_COUNT", "Parameter counts must be non-negative."
            )
        if isinstance(body, F64Expr):
            ret_type: Literal["f64", "i64"] = "f64"
        elif isinstance(body, I64Expr):
            ret_type = "i64"
        else:
            raise ProgramIRValidationError(
                "UNSUPPORTED_CALLBACK",
                "Pure function body must be a typed F64Expr or I64Expr, "
                "not an arbitrary Python callable.",
            )
        func_id = len(self._functions)
        self._functions.append(
            {
                "name": name,
                "n_f64_params": nf,
                "n_i64_params": ni,
                "return_type": ret_type,
                "body": body.node,
            }
        )
        return PureFunctionHandle(func_id, name, nf, ni, ret_type)

    def _emit(self, stmt: dict[str, Any]) -> None:
        """Append a statement dictionary to the currently active block.

        Args:
            stmt (dict[str, Any]): Serialized statement dictionary.
        """
        self._block_stack[-1].append(stmt)

    def set_f64(self, slot: ScalarSlot, value: F64Expr | int | float) -> None:
        """Emit an assignment to a local `f64` scalar slot.

        Args:
            slot (ScalarSlot): Target `f64` scalar handle.
            value (F64Expr | int | float): Assigned expression.

        Raises:
            ProgramIRValidationError: If slot is not `f64`.
        """
        if slot.kind != "f64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Slot '{slot.name}' is {slot.kind}, not f64."
            )
        self._emit({"kind": "set_f64", "slot": slot.slot, "value": _as_f64(value).node})

    def set_i64(self, slot: ScalarSlot, value: I64Expr | int) -> None:
        """Emit an assignment to a local `i64` scalar slot.

        Args:
            slot (ScalarSlot): Target `i64` scalar handle.
            value (I64Expr | int): Assigned expression.

        Raises:
            ProgramIRValidationError: If slot is not `i64`.
        """
        if slot.kind != "i64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Slot '{slot.name}' is {slot.kind}, not i64."
            )
        self._emit({"kind": "set_i64", "slot": slot.slot, "value": _as_i64(value).node})

    def set_bool(self, slot: ScalarSlot, value: BoolExpr | bool) -> None:
        """Emit an assignment to a local `bool` scalar slot.

        Args:
            slot (ScalarSlot): Target `bool` scalar handle.
            value (BoolExpr | bool): Assigned expression.

        Raises:
            ProgramIRValidationError: If slot is not `bool`.
        """
        if slot.kind != "bool":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Slot '{slot.name}' is {slot.kind}, not bool."
            )
        self._emit({"kind": "set_bool", "slot": slot.slot, "value": _as_bool(value).node})

    def scratch_set_f64(
        self, array: ArrayHandle, index: I64Expr | int, value: F64Expr | int | float
    ) -> None:
        """Emit a write to a mutable scratch `f64` array element.

        Args:
            array (ArrayHandle): Target scratch `f64` array.
            index (I64Expr | int): Element index expression.
            value (F64Expr | int | float): Value expression.

        Raises:
            ProgramIRValidationError: If array is not a mutable scratch `f64` array.
        """
        if array.storage != "scratch" or array.kind != "f64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Array '{array.name}' must be a mutable scratch_f64 array."
            )
        self._emit(
            {
                "kind": "scratch_set_f64",
                "array": array.slot,
                "index": _as_i64(index).node,
                "value": _as_f64(value).node,
            }
        )

    def scratch_set_i64(
        self, array: ArrayHandle, index: I64Expr | int, value: I64Expr | int
    ) -> None:
        """Emit a write to a mutable scratch `i64` array element.

        Args:
            array (ArrayHandle): Target scratch `i64` array.
            index (I64Expr | int): Element index expression.
            value (I64Expr | int): Value expression.

        Raises:
            ProgramIRValidationError: If array is not a mutable scratch `i64` array.
        """
        if array.storage != "scratch" or array.kind != "i64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", f"Array '{array.name}' must be a mutable scratch_i64 array."
            )
        self._emit(
            {
                "kind": "scratch_set_i64",
                "array": array.slot,
                "index": _as_i64(index).node,
                "value": _as_i64(value).node,
            }
        )

    def sort_key_indices(self, key_offset: int, length: int, out_scratch: ArrayHandle) -> None:
        """Emit native `sort_key_indices` sorting `0..length` by ascending `(keys[offset+i], i)`.

        Args:
            key_offset (int): Starting key index.
            length (int): Number of elements to sort.
            out_scratch (ArrayHandle): Target scratch `i64` array.

        Raises:
            ProgramIRValidationError: If arguments are out of range or wrong type.
        """
        if out_scratch.storage != "scratch" or out_scratch.kind != "i64":
            raise ProgramIRValidationError("TYPE_MISMATCH", "out_scratch must be scratch_i64.")
        self._emit(
            {
                "kind": "native",
                "op": "sort_key_indices",
                "key_offset": _check_int(key_offset, "key_offset"),
                "len": _check_int(length, "length"),
                "out_scratch_i64": out_scratch.slot,
            }
        )

    def sort_by_score(
        self, length: int, score_scratch: ArrayHandle, out_scratch: ArrayHandle
    ) -> None:
        """Emit native `sort_by_score` sorting `0..length` by ascending `(score_scratch[i], i)`.

        Args:
            length (int): Number of elements to sort.
            score_scratch (ArrayHandle): Source scratch `f64` array.
            out_scratch (ArrayHandle): Target scratch `i64` array.

        Raises:
            ProgramIRValidationError: If array types do not match.
        """
        if score_scratch.storage != "scratch" or score_scratch.kind != "f64":
            raise ProgramIRValidationError("TYPE_MISMATCH", "score_scratch must be scratch_f64.")
        if out_scratch.storage != "scratch" or out_scratch.kind != "i64":
            raise ProgramIRValidationError("TYPE_MISMATCH", "out_scratch must be scratch_i64.")
        self._emit(
            {
                "kind": "native",
                "op": "sort_by_score",
                "len": _check_int(length, "length"),
                "score_scratch_f64": score_scratch.slot,
                "out_scratch_i64": out_scratch.slot,
            }
        )

    def argmin_masked(
        self,
        length: int,
        score_scratch: ArrayHandle,
        mask_scratch: ArrayHandle,
        out_var: ScalarSlot,
    ) -> None:
        """Emit native `argmin_masked` writing best eligible index (or `-1`) to `out_var`.

        Args:
            length (int): Number of candidates to inspect.
            score_scratch (ArrayHandle): Source scratch `f64` scores.
            mask_scratch (ArrayHandle): Source scratch `i64` mask (nonzero = eligible).
            out_var (ScalarSlot): Target local `i64` scalar slot.

        Raises:
            ProgramIRValidationError: If handle types do not match.
        """
        if score_scratch.storage != "scratch" or score_scratch.kind != "f64":
            raise ProgramIRValidationError("TYPE_MISMATCH", "score_scratch must be scratch_f64.")
        if mask_scratch.storage != "scratch" or mask_scratch.kind != "i64":
            raise ProgramIRValidationError("TYPE_MISMATCH", "mask_scratch must be scratch_i64.")
        if out_var.kind != "i64":
            raise ProgramIRValidationError("TYPE_MISMATCH", "out_var must be an i64 scalar slot.")
        self._emit(
            {
                "kind": "native",
                "op": "argmin_masked",
                "len": _check_int(length, "length"),
                "score_scratch_f64": score_scratch.slot,
                "mask_scratch_i64": mask_scratch.slot,
                "out_var_i64": out_var.slot,
            }
        )

    def record_violation(self, amount: F64Expr | int | float) -> None:
        """Emit a feasibility violation recording statement.

        Args:
            amount (F64Expr | int | float): Non-negative violation amount expression.
        """
        self._emit({"kind": "record_violation", "amount": _as_f64(amount).node})

    def set_objective(self, value: F64Expr | int | float) -> None:
        """Emit a statement setting the candidate's unpenalized objective value.

        Args:
            value (F64Expr | int | float): Objective expression.
        """
        self._emit({"kind": "set_objective", "value": _as_f64(value).node})

    def set_score(self, value: F64Expr | int | float) -> None:
        """Emit a statement explicitly overriding the candidate's minimization score.

        Args:
            value (F64Expr | int | float): Score expression.
        """
        self._emit({"kind": "set_score", "value": _as_f64(value).node})

    @contextmanager
    def if_then(self, cond: BoolExpr | bool) -> Iterator[list[dict[str, Any]]]:
        """Open a conditional `if` block; yields the `else_body` list for optional `else_block`.

        Args:
            cond (BoolExpr | bool): Branch condition expression.

        Yields:
            list[dict[str, Any]]: Mutable `else_body` statement list for pairing with `else_block`.
        """
        then_body: list[dict[str, Any]] = []
        else_body: list[dict[str, Any]] = []
        self._emit(
            {
                "kind": "if",
                "cond": _as_bool(cond).node,
                "then_body": then_body,
                "else_body": else_body,
            }
        )
        self._block_stack.append(then_body)
        try:
            yield else_body
        finally:
            self._block_stack.pop()

    @contextmanager
    def else_block(self, else_body: list[dict[str, Any]]) -> Iterator[None]:
        """Populate the `else` branch yielded by `if_then`.

        Args:
            else_body (list[dict[str, Any]]): Else-body list yielded by `if_then`.

        Yields:
            None: Context for emitting statements into the `else` branch.
        """
        self._block_stack.append(else_body)
        try:
            yield
        finally:
            self._block_stack.pop()

    @contextmanager
    def for_range(
        self,
        var_slot: ScalarSlot,
        start: I64Expr | int,
        end: I64Expr | int,
        *,
        max_steps: int,
    ) -> Iterator[None]:
        """Open a bounded counted loop `for var_slot in start..end` capped at `max_steps`.

        Args:
            var_slot (ScalarSlot): Induction variable `i64` scalar slot.
            start (I64Expr | int): Inclusive start bound.
            end (I64Expr | int): Exclusive end bound.
            max_steps (int): Positive hard iteration limit.

        Yields:
            None: Context for emitting loop body statements.

        Raises:
            ProgramIRValidationError: If `var_slot` is not `i64` or `max_steps <= 0`.
        """
        if var_slot.kind != "i64":
            raise ProgramIRValidationError(
                "TYPE_MISMATCH", "for_range induction variable must be i64."
            )
        cap = _check_int(max_steps, "for_range.max_steps")
        if cap <= 0:
            raise ProgramIRValidationError(
                "UNSUPPORTED_UNBOUNDED_LOOP", "for_range requires a positive max_steps bound."
            )
        body: list[dict[str, Any]] = []
        self._emit(
            {
                "kind": "for_range",
                "var_slot": var_slot.slot,
                "start": _as_i64(start).node,
                "end": _as_i64(end).node,
                "max_steps": cap,
                "body": body,
            }
        )
        self._block_stack.append(body)
        try:
            yield
        finally:
            self._block_stack.pop()

    @contextmanager
    def while_bounded(self, cond: BoolExpr | bool, *, max_steps: int) -> Iterator[None]:
        """Open a bounded `while cond` loop capped at `max_steps`.

        Args:
            cond (BoolExpr | bool): Continuation condition expression.
            max_steps (int): Positive hard iteration limit.

        Yields:
            None: Context for emitting loop body statements.

        Raises:
            ProgramIRValidationError: If `max_steps <= 0`.
        """
        cap = _check_int(max_steps, "while_bounded.max_steps")
        if cap <= 0:
            raise ProgramIRValidationError(
                "UNSUPPORTED_UNBOUNDED_LOOP", "while_bounded requires a positive max_steps bound."
            )
        body: list[dict[str, Any]] = []
        self._emit(
            {
                "kind": "while_bounded",
                "cond": _as_bool(cond).node,
                "max_steps": cap,
                "body": body,
            }
        )
        self._block_stack.append(body)
        try:
            yield
        finally:
            self._block_stack.pop()

    def build(self) -> DecoderProgramIR:
        """Freeze and validate the built program into an immutable `DecoderProgramIR`.

        Returns:
            DecoderProgramIR: Validated serializable IR.

        Raises:
            ProgramIRValidationError: If any block is still open or metadata is invalid.
        """
        if len(self._block_stack) != 1:
            raise ProgramIRValidationError(
                "UNCLOSED_BLOCK", "Cannot build IR while a block context is open."
            )
        payload: dict[str, Any] = {
            "schema_version": PROGRAM_IR_SCHEMA_VERSION,
            "key_dimension": self.key_dimension,
            "max_fuel": self.max_fuel,
            "infeasibility_penalty": self.infeasibility_penalty,
            "data_f64": [list(arr) for arr in self._data_f64],
            "data_i64": [list(arr) for arr in self._data_i64],
            "n_vars_f64": self._n_vars_f64,
            "n_vars_i64": self._n_vars_i64,
            "n_vars_bool": self._n_vars_bool,
            "scratch_f64_lens": list(self._scratch_f64_lens),
            "scratch_i64_lens": list(self._scratch_i64_lens),
            "output_i64_array": self._output_i64_array,
            "output_f64_array": self._output_f64_array,
            "functions": list(self._functions),
            "body": list(self._body),
        }
        return DecoderProgramIR.from_dict(payload)

    def compile(self) -> CompiledDecoderProgram:
        """Build the IR and compile it immediately to a native Rust `CompiledDecoderProgram`.

        Returns:
            CompiledDecoderProgram: Lock-free native decoder program.
        """
        return self.build().compile()


class CompiledDecoderProgram:
    """Lock-free native Rust wrapper for a compiled `DecoderProgramIR`.

    Responsibilities:
    - Expose `dimension`, `evaluate`, `decode`, `native()`, and `to_ir()` for `RKO`.
    - Transfer the validated IR dictionary once to Rust `CompiledDecoderProgramProblem`.

    Attributes:
        ir (DecoderProgramIR): Frozen source IR.
        digest (str): Canonical SHA-256 IR digest.
        dimension (int): Expected random-key vector length.
    """

    def __init__(self, ir: DecoderProgramIR, native_problem: object) -> None:
        """Wrap an already-compiled native `CompiledDecoderProgramProblem`.

        Args:
            ir (DecoderProgramIR): Source IR.
            native_problem (object): Frozen PyO3 `CompiledDecoderProgramProblem`.
        """
        self.ir = ir
        native_ref: Any = native_problem
        self._native: Any = native_ref
        self.digest = ir.digest()
        self.dimension = int(native_ref.dimension)

    @classmethod
    def from_ir(cls, ir: DecoderProgramIR) -> CompiledDecoderProgram:
        """Compile a `DecoderProgramIR` into a native Rust problem object.

        Args:
            ir (DecoderProgramIR): Validated decoder program IR.

        Returns:
            CompiledDecoderProgram: Compiled native wrapper.

        Raises:
            ProgramIRValidationError: If Rust static validation rejects the IR.
        """
        from rko_solver.engines.rust.runner import NativeRunner

        native_mod = NativeRunner.module()
        payload = ir.to_dict()
        payload["program_digest"] = ir.digest()
        try:
            native_problem = native_mod.CompiledDecoderProgramProblem(payload)
        except ValueError as exc:
            message = str(exc)
            code = "RUST_VALIDATION_ERROR"
            if message.startswith("[") and "]" in message:
                code = message[1 : message.index("]")]
            raise ProgramIRValidationError(code, message) from exc
        return cls(ir=ir, native_problem=native_problem)

    def native(self) -> object:
        """Return the frozen PyO3 `CompiledDecoderProgramProblem` for lock-free RKO search.

        Returns:
            object: Native `CompiledDecoderProgramProblem`.
        """
        return self._native

    def to_ir(self) -> DecoderProgramIR:
        """Return the immutable `DecoderProgramIR` that produced this compiled program.

        Returns:
            DecoderProgramIR: Frozen IR.
        """
        return self.ir

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> float:
        """Evaluate the scalar minimization score for a random-key vector in Rust.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length `dimension`.

        Returns:
            float: Scalar minimization score.
        """
        return float(self._native.evaluate(keys))

    def decode(self, keys: Sequence[float] | np.ndarray) -> DecodedProgramResult:
        """Decode a random-key vector in Rust and return the full structured outcome witness.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length `dimension`.

        Returns:
            DecodedProgramResult: Objective, score, feasibility, violations, fuel, and outputs.
        """
        raw = self._native.decode(keys)
        return DecodedProgramResult(
            objective=float(raw["objective"]),
            score=float(raw["score"]),
            feasible=bool(raw["feasible"]),
            max_violation=float(raw["max_violation"]),
            total_violation=float(raw["total_violation"]),
            fuel_used=int(raw["fuel_used"]),
            output_i64=tuple(int(v) for v in raw["output_i64"]),
            output_f64=tuple(float(v) for v in raw["output_f64"]),
        )
