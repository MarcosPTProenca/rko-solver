"""Programmable Decoder Language IR, typed Python builder, and native Rust wrapper.

Objective:
- Provide a general, statically typed, bounded decoder programming language that compiles
  once to `rko_solver._native.CompiledDecoderProgramProblem` and executes in Rust.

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
- Output: validated `DecoderProgramIR` and native `CompiledDecoderProgram`.
"""

from __future__ import annotations

from ._program_declarations import _ProgramDeclarations
from ._program_expr import F64Expr as F64Expr
from ._program_expr import I64Expr as I64Expr
from ._program_expr import _as_f64
from ._program_expr import _as_i64
from ._program_handles import ArrayHandle as ArrayHandle
from ._program_handles import PureFunctionHandle as PureFunctionHandle
from ._program_handles import ScalarSlot as ScalarSlot
from ._program_model_ir import PROGRAM_IR_SCHEMA_VERSION as PROGRAM_IR_SCHEMA_VERSION
from ._program_model_ir import CompiledDecoderProgram as CompiledDecoderProgram
from ._program_model_ir import DecodedProgramResult as DecodedProgramResult
from ._program_model_ir import DecoderProgramIR as DecoderProgramIR
from ._program_scalar import BoolExpr as BoolExpr
from ._program_scalar import ProgramIRValidationError as ProgramIRValidationError
from ._program_scalar import _as_bool
from ._program_scalar import _check_int
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class DecoderProgramBuilder(_ProgramDeclarations):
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
        """Open a counted loop that fails evaluation if it needs more than `max_steps`.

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
        """Open a conditional loop that fails evaluation if it needs more than `max_steps`.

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
            CompiledDecoderProgram: Native decoder program.
        """
        return self.build().compile()
