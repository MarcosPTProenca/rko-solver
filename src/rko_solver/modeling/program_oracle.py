"""Independent Python reference oracle for `DecoderProgramIR`.

Objective:
- Execute `DecoderProgramIR` directly in pure Python with identical bounded fuel,
  checked arithmetic, tie-breaking, and violation semantics to the Rust VM.

Technical approach:
- Use a cohesive `DecoderProgramOracle` class with clean dispatch tables for `f64`,
  `i64`, `bool` expressions, pure helper calls, native operations, and statements.
- Enforce identical zero-initialized local/scratch state, `(-0.0 -> 0.0)` sort tie-breaking,
  explicit positive `max_steps` loop caps, and `max_fuel` step counting.

Flow (pseudocode):
1. Construct `DecoderProgramOracle(ir)` from a validated `DecoderProgramIR`.
2. Call `decode(keys)` or `evaluate(keys)` to execute the program in pure Python.
3. Compare `DecodedProgramResult` fields differentially against `CompiledDecoderProgram`.

Important criteria:
- Zero reliance on Rust `_native`; serves as an independent specification oracle.
- Non-finite intermediates, division by zero, out-of-bounds indices, and fuel exhaustion
  raise `ProgramIRValidationError` with matching error codes.

Inputs/Outputs:
- Input: `DecoderProgramIR` and finite random-key sequence.
- Output: `DecodedProgramResult` or scalar float minimization score.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from rko_solver.modeling.program_ir import DecodedProgramResult
from rko_solver.modeling.program_ir import DecoderProgramIR
from rko_solver.modeling.program_ir import ProgramIRValidationError
from typing import Any

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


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
    if op == "add":
        out = lhs + rhs
    elif op == "sub":
        out = lhs - rhs
    elif op == "mul":
        out = lhs * rhs
    elif op == "div":
        if rhs == 0.0:
            raise ProgramIRValidationError("DIV_BY_ZERO", "f64 division by zero.")
        out = lhs / rhs
    elif op == "min":
        out = min(lhs, rhs)
    elif op == "max":
        out = max(lhs, rhs)
    else:
        raise ProgramIRValidationError("UNSUPPORTED_OP", f"Unsupported f64 op '{op}'.")
    if not math.isfinite(out):
        raise ProgramIRValidationError("NON_FINITE_RESULT", f"Non-finite f64 result in '{op}'.")
    return out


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
    if op == "add":
        return _check_i64_range(lhs + rhs, "add")
    if op == "sub":
        return _check_i64_range(lhs - rhs, "sub")
    if op == "mul":
        return _check_i64_range(lhs * rhs, "mul")
    if op == "div":
        return _trunc_div(lhs, rhs)
    if op == "mod":
        return _trunc_rem(lhs, rhs)
    if op == "min":
        return min(lhs, rhs)
    if op == "max":
        return max(lhs, rhs)
    raise ProgramIRValidationError("UNSUPPORTED_OP", f"Unsupported i64 op '{op}'.")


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


@dataclass
class _EvalState:
    """Mutable per-evaluation interpreter state owned by `DecoderProgramOracle`.

    Responsibilities:
    - Track random keys, local scalar slots, scratch arrays, fuel counter, and outcome fields.

    Attributes:
        keys (list[float]): Validated finite random-key vector.
        vars_f64 (list[float]): Local `f64` scalar slots.
        vars_i64 (list[int]): Local `i64` scalar slots.
        vars_bool (list[bool]): Local `bool` scalar slots.
        scratch_f64 (list[list[float]]): Mutable scratch `f64` arrays.
        scratch_i64 (list[list[int]]): Mutable scratch `i64` arrays.
        fuel_used (int): Consumed runtime fuel steps.
        objective (float): Current unpenalized objective value.
        score_override (float | None): Optional explicit score override.
        max_violation (float): Maximum positive violation recorded.
        total_violation (float): Sum of positive violations recorded.
    """

    keys: list[float]
    vars_f64: list[float]
    vars_i64: list[int]
    vars_bool: list[bool]
    scratch_f64: list[list[float]]
    scratch_i64: list[list[int]]
    fuel_used: int = 0
    objective: float = 0.0
    score_override: float | None = None
    max_violation: float = 0.0
    total_violation: float = 0.0


class DecoderProgramOracle:
    """Independent pure-Python reference interpreter for `DecoderProgramIR`.

    Responsibilities:
    - Execute every IR construct deterministically without invoking Rust.
    - Provide ground-truth witnesses for differential parity testing against Rust.

    Attributes:
        ir (DecoderProgramIR): Frozen source program IR.
        plan (dict[str, Any]): Unpacked immutable IR dictionary.
    """

    def __init__(self, ir: DecoderProgramIR) -> None:
        """Initialize the Python reference interpreter from a `DecoderProgramIR`.

        Args:
            ir (DecoderProgramIR): Validated programmable decoder IR.
        """
        self.ir = ir
        self.plan = ir.to_dict()

    def evaluate(self, keys: Sequence[float]) -> float:
        """Evaluate the scalar minimization score for `keys` in pure Python.

        Args:
            keys (Sequence[float]): Random-key vector of length `key_dimension`.

        Returns:
            float: Scalar minimization score.
        """
        return self.decode(keys).score

    def decode(self, keys: Sequence[float]) -> DecodedProgramResult:
        """Decode `keys` in pure Python and return the full structured outcome witness.

        Args:
            keys (Sequence[float]): Random-key vector of length `key_dimension`.

        Returns:
            DecodedProgramResult: Objective, score, feasibility, violations, fuel, and outputs.

        Raises:
            ProgramIRValidationError: On invalid keys, bounds error, or fuel exhaustion.
        """
        key_dim = int(self.plan["key_dimension"])
        if len(keys) != key_dim:
            raise ProgramIRValidationError(
                "KEY_DIMENSION_MISMATCH", f"Expected {key_dim} keys, got {len(keys)}."
            )
        if any(isinstance(k, bool) for k in keys):
            raise ProgramIRValidationError("BOOL_KEY", "Boolean values are not valid numeric keys.")
        parsed_keys = [float(k) for k in keys]
        if any(not math.isfinite(k) for k in parsed_keys):
            raise ProgramIRValidationError("NON_FINITE_KEY", "All keys must be finite.")
        state = _EvalState(
            keys=parsed_keys,
            vars_f64=[0.0] * int(self.plan["n_vars_f64"]),
            vars_i64=[0] * int(self.plan["n_vars_i64"]),
            vars_bool=[False] * int(self.plan["n_vars_bool"]),
            scratch_f64=[[0.0] * int(n) for n in self.plan["scratch_f64_lens"]],
            scratch_i64=[[0] * int(n) for n in self.plan["scratch_i64_lens"]],
        )
        self._exec_block(state, self.plan["body"])
        score = (
            state.score_override
            if state.score_override is not None
            else state.objective + float(self.plan["infeasibility_penalty"]) * state.total_violation
        )
        if not math.isfinite(score):
            raise ProgramIRValidationError("NON_FINITE_SCORE", "Final score must be finite.")
        out_i64_slot = self.plan["output_i64_array"]
        out_f64_slot = self.plan["output_f64_array"]
        return DecodedProgramResult(
            objective=state.objective,
            score=score,
            feasible=state.total_violation == 0.0,
            max_violation=state.max_violation,
            total_violation=state.total_violation,
            fuel_used=state.fuel_used,
            output_i64=tuple(state.scratch_i64[out_i64_slot]) if out_i64_slot is not None else (),
            output_f64=tuple(state.scratch_f64[out_f64_slot]) if out_f64_slot is not None else (),
        )

    def _consume_fuel(self, state: _EvalState, cost: int = 1) -> None:
        """Charge runtime fuel and abort if `max_fuel` is exceeded.

        Args:
            state (_EvalState): Current evaluation state.
            cost (int): Fuel units to charge.

        Raises:
            ProgramIRValidationError: If fuel exceeds `max_fuel`.
        """
        state.fuel_used += cost
        if state.fuel_used > int(self.plan["max_fuel"]):
            raise ProgramIRValidationError(
                "FUEL_EXCEEDED", f"Program exceeded max_fuel ({self.plan['max_fuel']})."
            )

    def _checked_index(self, index: int, length: int, label: str) -> int:
        """Validate a dynamic array index against `[0, length)`.

        Args:
            index (int): Evaluated index.
            length (int): Array length.
            label (str): Array context for diagnostics.

        Returns:
            int: Validated non-negative index.

        Raises:
            ProgramIRValidationError: If index is out of bounds.
        """
        if index < 0 or index >= length:
            raise ProgramIRValidationError(
                "INDEX_OUT_OF_BOUNDS",
                f"Index {index} out of bounds for {label} of length {length}.",
            )
        return index

    def _exec_block(self, state: _EvalState, stmts: list[dict[str, Any]]) -> None:
        """Execute a sequence of statements in order.

        Args:
            state (_EvalState): Current evaluation state.
            stmts (list[dict[str, Any]]): Statements to execute.
        """
        for stmt in stmts:
            self._exec_stmt(state, stmt)

    def _exec_stmt(self, state: _EvalState, stmt: dict[str, Any]) -> None:
        """Execute a single typed statement node.

        Args:
            state (_EvalState): Current evaluation state.
            stmt (dict[str, Any]): Statement dictionary.

        Raises:
            ProgramIRValidationError: On unknown statement kind or runtime violation.
        """
        self._consume_fuel(state, 1)
        kind = stmt["kind"]
        if kind == "set_f64":
            state.vars_f64[stmt["slot"]] = self._eval_f64(state, stmt["value"], (), ())
            return
        if kind == "set_i64":
            state.vars_i64[stmt["slot"]] = self._eval_i64(state, stmt["value"], (), ())
            return
        if kind == "set_bool":
            state.vars_bool[stmt["slot"]] = self._eval_bool(state, stmt["value"], (), ())
            return
        if kind == "scratch_set_f64":
            arr = state.scratch_f64[stmt["array"]]
            idx = self._checked_index(
                self._eval_i64(state, stmt["index"], (), ()), len(arr), "scratch_f64"
            )
            arr[idx] = self._eval_f64(state, stmt["value"], (), ())
            return
        if kind == "scratch_set_i64":
            arr = state.scratch_i64[stmt["array"]]
            idx = self._checked_index(
                self._eval_i64(state, stmt["index"], (), ()), len(arr), "scratch_i64"
            )
            arr[idx] = self._eval_i64(state, stmt["value"], (), ())
            return
        self._exec_control_or_special(state, stmt)

    def _exec_control_or_special(self, state: _EvalState, stmt: dict[str, Any]) -> None:
        """Execute control-flow, native-op, violation, and objective/score statements.

        Args:
            state (_EvalState): Current evaluation state.
            stmt (dict[str, Any]): Statement dictionary.

        Raises:
            ProgramIRValidationError: On unsupported statement or negative violation.
        """
        kind = stmt["kind"]
        if kind == "if":
            branch = (
                stmt["then_body"]
                if self._eval_bool(state, stmt["cond"], (), ())
                else stmt["else_body"]
            )
            self._exec_block(state, branch)
            return
        if kind == "for_range":
            start = self._eval_i64(state, stmt["start"], (), ())
            end = self._eval_i64(state, stmt["end"], (), ())
            cur = start
            steps = 0
            while cur < end and steps < int(stmt["max_steps"]):
                self._consume_fuel(state, 1)
                state.vars_i64[stmt["var_slot"]] = cur
                self._exec_block(state, stmt["body"])
                cur = _check_i64_range(cur + 1, "for_range")
                steps += 1
            return
        if kind == "while_bounded":
            steps = 0
            while steps < int(stmt["max_steps"]) and self._eval_bool(state, stmt["cond"], (), ()):
                self._consume_fuel(state, 1)
                self._exec_block(state, stmt["body"])
                steps += 1
            return
        if kind == "native":
            self._exec_native(state, stmt)
            return
        if kind == "record_violation":
            amount = self._eval_f64(state, stmt["amount"], (), ())
            if amount < 0.0:
                raise ProgramIRValidationError(
                    "NEGATIVE_VIOLATION", "Violation amount must be non-negative."
                )
            if amount > 0.0:
                state.total_violation += amount
                state.max_violation = max(state.max_violation, amount)
            return
        if kind == "set_objective":
            state.objective = self._eval_f64(state, stmt["value"], (), ())
            return
        if kind == "set_score":
            state.score_override = self._eval_f64(state, stmt["value"], (), ())
            return
        raise ProgramIRValidationError("UNSUPPORTED_STMT", f"Unsupported statement kind '{kind}'.")

    def _exec_native(self, state: _EvalState, stmt: dict[str, Any]) -> None:
        """Execute a reusable native kernel statement.

        Args:
            state (_EvalState): Current evaluation state.
            stmt (dict[str, Any]): Native statement dictionary.

        Raises:
            ProgramIRValidationError: On unknown native op.
        """
        op = stmt["op"]
        if op == "sort_key_indices":
            offset = int(stmt["key_offset"])
            length = int(stmt["len"])
            order = sorted(range(length), key=lambda i: (_canonical_f64(state.keys[offset + i]), i))
            out = state.scratch_i64[stmt["out_scratch_i64"]]
            for pos, idx in enumerate(order):
                out[pos] = idx
            return
        if op == "sort_by_score":
            length = int(stmt["len"])
            scores = state.scratch_f64[stmt["score_scratch_f64"]]
            order = sorted(range(length), key=lambda i: (_canonical_f64(scores[i]), i))
            out = state.scratch_i64[stmt["out_scratch_i64"]]
            for pos, idx in enumerate(order):
                out[pos] = idx
            return
        if op == "argmin_masked":
            length = int(stmt["len"])
            scores = state.scratch_f64[stmt["score_scratch_f64"]]
            mask = state.scratch_i64[stmt["mask_scratch_i64"]]
            best_idx = -1
            best_val = math.inf
            for i in range(length):
                if mask[i] != 0:
                    val = _canonical_f64(scores[i])
                    if best_idx == -1 or val < best_val:
                        best_idx = i
                        best_val = val
            state.vars_i64[stmt["out_var_i64"]] = best_idx
            return
        raise ProgramIRValidationError("UNSUPPORTED_NATIVE_OP", f"Unsupported native op '{op}'.")

    def _eval_f64(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> float:
        """Evaluate a typed `f64` expression node.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): `f64` expression dictionary.
            p_f64 (tuple[float, ...]): Active pure-function `f64` parameters.
            p_i64 (tuple[int, ...]): Active pure-function `i64` parameters.

        Returns:
            float: Evaluated finite `f64` value.
        """
        kind = expr["kind"]
        if kind == "const":
            return float(expr["value"])
        if kind == "var":
            return state.vars_f64[expr["slot"]]
        if kind == "param":
            return p_f64[expr["slot"]]
        if kind == "key_at":
            idx = self._checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(state.keys), "keys"
            )
            return state.keys[idx]
        if kind == "data_at":
            arr = self.plan["data_f64"][expr["array"]]
            idx = self._checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(arr), "data_f64"
            )
            return float(arr[idx])
        if kind == "scratch_at":
            arr = state.scratch_f64[expr["array"]]
            idx = self._checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(arr), "scratch_f64"
            )
            return arr[idx]
        return self._eval_f64_compound(state, expr, p_f64, p_i64)

    def _eval_f64_compound(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> float:
        """Evaluate compound `f64` unary, binary, conditional, and pure-call nodes.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): `f64` expression dictionary.
            p_f64 (tuple[float, ...]): Active pure-function `f64` parameters.
            p_i64 (tuple[int, ...]): Active pure-function `i64` parameters.

        Returns:
            float: Evaluated finite `f64` value.

        Raises:
            ProgramIRValidationError: If the expression kind is unsupported.
        """
        kind = expr["kind"]
        if kind == "neg":
            return -self._eval_f64(state, expr["arg"], p_f64, p_i64)
        if kind == "abs":
            return abs(self._eval_f64(state, expr["arg"], p_f64, p_i64))
        if kind == "from_i64":
            return float(self._eval_i64(state, expr["arg"], p_f64, p_i64))
        if kind == "binary":
            lhs = self._eval_f64(state, expr["lhs"], p_f64, p_i64)
            rhs = self._eval_f64(state, expr["rhs"], p_f64, p_i64)
            return _f64_binop(expr["op"], lhs, rhs)
        if kind == "select":
            cond = self._eval_bool(state, expr["cond"], p_f64, p_i64)
            return self._eval_f64(
                state, expr["then_val"] if cond else expr["else_val"], p_f64, p_i64
            )
        if kind == "call_pure":
            fn = self.plan["functions"][expr["func_id"]]
            args_f = tuple(self._eval_f64(state, a, p_f64, p_i64) for a in expr["f64_args"])
            args_i = tuple(self._eval_i64(state, a, p_f64, p_i64) for a in expr["i64_args"])
            return self._eval_f64(state, fn["body"], args_f, args_i)
        raise ProgramIRValidationError("UNSUPPORTED_EXPR", f"Unsupported f64 expr '{kind}'.")

    def _eval_i64(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> int:
        """Evaluate a typed `i64` expression node.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): `i64` expression dictionary.
            p_f64 (tuple[float, ...]): Active pure-function `f64` parameters.
            p_i64 (tuple[int, ...]): Active pure-function `i64` parameters.

        Returns:
            int: Evaluated 64-bit signed integer value.
        """
        kind = expr["kind"]
        if kind == "const":
            return int(expr["value"])
        if kind == "var":
            return state.vars_i64[expr["slot"]]
        if kind == "param":
            return p_i64[expr["slot"]]
        if kind == "data_at":
            arr = self.plan["data_i64"][expr["array"]]
            idx = self._checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(arr), "data_i64"
            )
            return int(arr[idx])
        if kind == "scratch_at":
            arr = state.scratch_i64[expr["array"]]
            idx = self._checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(arr), "scratch_i64"
            )
            return arr[idx]
        if kind == "neg":
            return _check_i64_range(-self._eval_i64(state, expr["arg"], p_f64, p_i64), "neg")
        if kind == "abs":
            return _check_i64_range(abs(self._eval_i64(state, expr["arg"], p_f64, p_i64)), "abs")
        if kind == "floor_f64":
            return _check_i64_range(
                math.floor(self._eval_f64(state, expr["arg"], p_f64, p_i64)), "floor_f64"
            )
        if kind == "binary":
            lhs = self._eval_i64(state, expr["lhs"], p_f64, p_i64)
            rhs = self._eval_i64(state, expr["rhs"], p_f64, p_i64)
            return _i64_binop(expr["op"], lhs, rhs)
        if kind == "select":
            cond = self._eval_bool(state, expr["cond"], p_f64, p_i64)
            return self._eval_i64(
                state, expr["then_val"] if cond else expr["else_val"], p_f64, p_i64
            )
        if kind == "call_pure":
            fn = self.plan["functions"][expr["func_id"]]
            args_f = tuple(self._eval_f64(state, a, p_f64, p_i64) for a in expr["f64_args"])
            args_i = tuple(self._eval_i64(state, a, p_f64, p_i64) for a in expr["i64_args"])
            return self._eval_i64(state, fn["body"], args_f, args_i)
        raise ProgramIRValidationError("UNSUPPORTED_EXPR", f"Unsupported i64 expr '{kind}'.")

    def _eval_bool(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> bool:
        """Evaluate a typed `bool` expression node.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): `bool` expression dictionary.
            p_f64 (tuple[float, ...]): Active pure-function `f64` parameters.
            p_i64 (tuple[int, ...]): Active pure-function `i64` parameters.

        Returns:
            bool: Evaluated boolean value.
        """
        kind = expr["kind"]
        if kind == "const":
            return bool(expr["value"])
        if kind == "var":
            return state.vars_bool[expr["slot"]]
        if kind == "not":
            return not self._eval_bool(state, expr["arg"], p_f64, p_i64)
        if kind == "logic":
            lhs = self._eval_bool(state, expr["lhs"], p_f64, p_i64)
            if expr["op"] == "and":
                return lhs and self._eval_bool(state, expr["rhs"], p_f64, p_i64)
            return lhs or self._eval_bool(state, expr["rhs"], p_f64, p_i64)
        if kind == "cmp_f64":
            return _cmp_values(
                expr["op"],
                self._eval_f64(state, expr["lhs"], p_f64, p_i64),
                self._eval_f64(state, expr["rhs"], p_f64, p_i64),
            )
        if kind == "cmp_i64":
            return _cmp_values(
                expr["op"],
                self._eval_i64(state, expr["lhs"], p_f64, p_i64),
                self._eval_i64(state, expr["rhs"], p_f64, p_i64),
            )
        raise ProgramIRValidationError("UNSUPPORTED_EXPR", f"Unsupported bool expr '{kind}'.")
