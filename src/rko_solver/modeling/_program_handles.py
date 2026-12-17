"""Decoder program declaration handles.

Objective:
- Provide typed references to declared slots, arrays and pure functions.

Technical approach:
- Encode slot and function indices into expression nodes.

Flow (pseudocode):
1. Validate the handle kind.
2. Normalize index or argument expressions.
3. Return a reference to the declared resource.

Important criteria:
- Validate arity and retain the declaration type.

Inputs/Outputs:
- Input: Declaration metadata and operands.
- Output: Typed program expressions.
"""

from __future__ import annotations

from ._program_expr import F64Expr
from ._program_expr import I64Expr
from ._program_expr import _as_f64
from ._program_expr import _as_i64
from ._program_scalar import BoolExpr
from ._program_scalar import ProgramIRValidationError
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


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
