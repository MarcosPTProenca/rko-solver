"""Decoder program builder declarations.

Objective:
- Register the typed resources used by program statements.

Technical approach:
- Assign indices in declaration order and retain their canonical metadata.

Flow (pseudocode):
1. Validate program limits.
2. Register resources and return typed handles.
3. Retain declaration data for assembly.

Important criteria:
- Keep stable slot and array indices.

Inputs/Outputs:
- Input: Limits, resource names, sizes, and constants.
- Output: Typed handles and declaration metadata.
"""

from __future__ import annotations

from ._program_expr import F64Expr
from ._program_expr import I64Expr
from ._program_expr import _as_f64
from ._program_expr import _as_i64
from ._program_handles import ArrayHandle
from ._program_handles import PureFunctionHandle
from ._program_handles import ScalarSlot
from ._program_scalar import BoolExpr
from ._program_scalar import ProgramIRValidationError
from ._program_scalar import _as_bool
from ._program_scalar import _check_finite_float
from ._program_scalar import _check_int
from collections.abc import Sequence
from typing import Any
from typing import Literal


class _ProgramDeclarations:
    """Own the typed resource declarations shared by decoder builder methods.

    Responsibilities:
    - Validate program limits and register typed handles.

    Attributes:
        key_dimension (int): Number of candidate keys.
        max_fuel (int): Maximum execution steps.
        infeasibility_penalty (float): Weight of recorded violations.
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
