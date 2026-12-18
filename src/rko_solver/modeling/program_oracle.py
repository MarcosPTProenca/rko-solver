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
from collections.abc import Sequence
from rko_solver.modeling._program_oracle_arithmetic import _check_i64_range
from rko_solver.modeling._program_oracle_arithmetic import _cmp_values
from rko_solver.modeling._program_oracle_arithmetic import _f64_binop
from rko_solver.modeling._program_oracle_arithmetic import _i64_binop
from rko_solver.modeling._program_oracle_state import _EvalState
from rko_solver.modeling._program_oracle_state import checked_index
from rko_solver.modeling._program_oracle_state import exec_native
from rko_solver.modeling.program_ir import DecodedProgramResult
from rko_solver.modeling.program_ir import DecoderProgramIR
from rko_solver.modeling.program_ir import ProgramIRValidationError
from typing import Any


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
        state = _EvalState(
            keys=self._parse_keys(keys),
            vars_f64=[0.0] * int(self.plan["n_vars_f64"]),
            vars_i64=[0] * int(self.plan["n_vars_i64"]),
            vars_bool=[False] * int(self.plan["n_vars_bool"]),
            scratch_f64=[[0.0] * int(n) for n in self.plan["scratch_f64_lens"]],
            scratch_i64=[[0] * int(n) for n in self.plan["scratch_i64_lens"]],
        )
        self._exec_block(state, self.plan["body"])
        return state.result(self.plan)

    def _parse_keys(self, keys: Sequence[float]) -> list[float]:
        """Check candidate dimension and convert finite numeric keys.

        Args:
            keys (Sequence[float]): Candidate values from the caller.

        Returns:
            list[float]: Validated keys in candidate order.

        Raises:
            ProgramIRValidationError: If key count or values are invalid.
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
        return parsed_keys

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
        state.consume_fuel(int(self.plan["max_fuel"]), 1)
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
            idx = checked_index(
                self._eval_i64(state, stmt["index"], (), ()), len(arr), "scratch_f64"
            )
            arr[idx] = self._eval_f64(state, stmt["value"], (), ())
            return
        if kind == "scratch_set_i64":
            arr = state.scratch_i64[stmt["array"]]
            idx = checked_index(
                self._eval_i64(state, stmt["index"], (), ()), len(arr), "scratch_i64"
            )
            arr[idx] = self._eval_i64(state, stmt["value"], (), ())
            return
        self._exec_control_or_special(state, stmt)

    def _exec_control_or_special(self, state: _EvalState, stmt: dict[str, Any]) -> None:
        """Execute control-flow, native-op, or outcome statements.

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
        if kind in {"for_range", "while_bounded"}:
            self._exec_loop(state, stmt)
            return
        if kind == "native":
            exec_native(state, stmt)
            return
        self._exec_outcome(state, stmt)

    def _exec_outcome(self, state: _EvalState, stmt: dict[str, Any]) -> None:
        """Execute violation, objective, or score assignment statements.

        Args:
            state (_EvalState): Current evaluation state.
            stmt (dict[str, Any]): Outcome statement dictionary.

        Raises:
            ProgramIRValidationError: On unsupported statement kind or invalid violation.
        """
        kind = stmt["kind"]
        if kind == "record_violation":
            state.record_violation(self._eval_f64(state, stmt["amount"], (), ()))
            return
        if kind == "set_objective":
            state.objective = self._eval_f64(state, stmt["value"], (), ())
            return
        if kind == "set_score":
            state.score_override = self._eval_f64(state, stmt["value"], (), ())
            return
        raise ProgramIRValidationError("UNSUPPORTED_STMT", f"Unsupported statement kind '{kind}'.")

    def _exec_loop(self, state: _EvalState, stmt: dict[str, Any]) -> None:
        """Execute a counted or conditional loop up to its explicit cap.

        Args:
            state (_EvalState): Current evaluation state.
            stmt (dict[str, Any]): Validated loop statement.

        Raises:
            ProgramIRValidationError: On loop cap, fuel exhaustion, or invalid expressions.
        """
        limit = int(stmt["max_steps"])
        max_fuel = int(self.plan["max_fuel"])
        if stmt["kind"] == "for_range":
            start = self._eval_i64(state, stmt["start"], (), ())
            end = self._eval_i64(state, stmt["end"], (), ())
            for index in range(start, min(end, start + limit)):
                state.consume_fuel(max_fuel, 1)
                state.vars_i64[stmt["var_slot"]] = index
                self._exec_block(state, stmt["body"])
            if end - start > limit:
                raise ProgramIRValidationError(
                    "LOOP_LIMIT_EXCEEDED", "for_range requires more than max_steps iterations."
                )
            return
        for _ in range(limit):
            if not self._eval_bool(state, stmt["cond"], (), ()):
                return
            state.consume_fuel(max_fuel, 1)
            self._exec_block(state, stmt["body"])
        if self._eval_bool(state, stmt["cond"], (), ()):
            raise ProgramIRValidationError(
                "LOOP_LIMIT_EXCEEDED", "while_bounded requires more than max_steps iterations."
            )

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
            idx = checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(state.keys), "keys"
            )
            return state.keys[idx]
        if kind == "data_at":
            arr = self.plan["data_f64"][expr["array"]]
            idx = checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(arr), "data_f64"
            )
            return float(arr[idx])
        if kind == "scratch_at":
            arr = state.scratch_f64[expr["array"]]
            idx = checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(arr), "scratch_f64"
            )
            return arr[idx]
        return self._eval_f64_compound(state, expr, p_f64, p_i64)

    def _eval_call_args(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> tuple[dict[str, Any], tuple[float, ...], tuple[int, ...]]:
        """Evaluate typed arguments for a pure function invocation.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): `call_pure` expression dictionary.
            p_f64 (tuple[float, ...]): Caller `f64` parameters.
            p_i64 (tuple[int, ...]): Caller `i64` parameters.

        Returns:
            tuple[dict[str, Any], tuple[float, ...], tuple[int, ...]]: Target function record,
                evaluated `f64` args, and evaluated `i64` args.
        """
        fn = self.plan["functions"][expr["func_id"]]
        args_f = tuple(self._eval_f64(state, a, p_f64, p_i64) for a in expr["f64_args"])
        args_i = tuple(self._eval_i64(state, a, p_f64, p_i64) for a in expr["i64_args"])
        return fn, args_f, args_i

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
        return self._eval_f64_branch_or_call(state, expr, p_f64, p_i64)

    def _eval_f64_branch_or_call(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> float:
        """Evaluate binary, conditional, and pure-call `f64` nodes.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): Compound `f64` expression dictionary.
            p_f64 (tuple[float, ...]): Active pure-function `f64` parameters.
            p_i64 (tuple[int, ...]): Active pure-function `i64` parameters.

        Returns:
            float: Evaluated finite `f64` value.

        Raises:
            ProgramIRValidationError: If the expression kind is unsupported.
        """
        kind = expr["kind"]
        if kind == "binary":
            lhs = self._eval_f64(state, expr["lhs"], p_f64, p_i64)
            rhs = self._eval_f64(state, expr["rhs"], p_f64, p_i64)
            return _f64_binop(expr["op"], lhs, rhs)
        if kind == "select":
            cond = self._eval_bool(state, expr["cond"], p_f64, p_i64)
            branch = expr["then_val"] if cond else expr["else_val"]
            return self._eval_f64(state, branch, p_f64, p_i64)
        if kind == "call_pure":
            fn, args_f, args_i = self._eval_call_args(state, expr, p_f64, p_i64)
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
            idx = checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(arr), "data_i64"
            )
            return int(arr[idx])
        if kind == "scratch_at":
            arr = state.scratch_i64[expr["array"]]
            idx = checked_index(
                self._eval_i64(state, expr["index"], p_f64, p_i64), len(arr), "scratch_i64"
            )
            return arr[idx]
        return self._eval_i64_compound(state, expr, p_f64, p_i64)

    def _eval_i64_compound(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> int:
        """Evaluate compound integer expressions in the current call frame.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): Compound integer expression dictionary.
            p_f64 (tuple[float, ...]): Active floating-point parameters.
            p_i64 (tuple[int, ...]): Active integer parameters.

        Returns:
            int: Evaluated signed 64-bit integer.

        Raises:
            ProgramIRValidationError: On invalid arithmetic or unsupported expressions.
        """
        kind = expr["kind"]
        if kind == "neg":
            return _check_i64_range(-self._eval_i64(state, expr["arg"], p_f64, p_i64), "neg")
        if kind == "abs":
            return _check_i64_range(abs(self._eval_i64(state, expr["arg"], p_f64, p_i64)), "abs")
        if kind == "floor_f64":
            return _check_i64_range(
                math.floor(self._eval_f64(state, expr["arg"], p_f64, p_i64)), "floor_f64"
            )
        return self._eval_i64_branch_or_call(state, expr, p_f64, p_i64)

    def _eval_i64_branch_or_call(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> int:
        """Evaluate binary, conditional, and pure-call `i64` nodes.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): Compound integer expression dictionary.
            p_f64 (tuple[float, ...]): Active floating-point parameters.
            p_i64 (tuple[int, ...]): Active integer parameters.

        Returns:
            int: Evaluated signed 64-bit integer.

        Raises:
            ProgramIRValidationError: On invalid arithmetic or unsupported expressions.
        """
        kind = expr["kind"]
        if kind == "binary":
            lhs = self._eval_i64(state, expr["lhs"], p_f64, p_i64)
            rhs = self._eval_i64(state, expr["rhs"], p_f64, p_i64)
            return _i64_binop(expr["op"], lhs, rhs)
        if kind == "select":
            cond = self._eval_bool(state, expr["cond"], p_f64, p_i64)
            branch = expr["then_val"] if cond else expr["else_val"]
            return self._eval_i64(state, branch, p_f64, p_i64)
        if kind == "call_pure":
            fn, args_f, args_i = self._eval_call_args(state, expr, p_f64, p_i64)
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
            return self._eval_logic(state, expr, p_f64, p_i64)
        return self._eval_cmp(state, expr, p_f64, p_i64)

    def _eval_logic(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> bool:
        """Evaluate short-circuiting boolean conjunction or disjunction.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): `logic` expression dictionary.
            p_f64 (tuple[float, ...]): Active pure-function `f64` parameters.
            p_i64 (tuple[int, ...]): Active pure-function `i64` parameters.

        Returns:
            bool: Evaluated boolean value.
        """
        lhs = self._eval_bool(state, expr["lhs"], p_f64, p_i64)
        if expr["op"] == "and":
            return lhs and self._eval_bool(state, expr["rhs"], p_f64, p_i64)
        return lhs or self._eval_bool(state, expr["rhs"], p_f64, p_i64)

    def _eval_cmp(
        self,
        state: _EvalState,
        expr: dict[str, Any],
        p_f64: tuple[float, ...],
        p_i64: tuple[int, ...],
    ) -> bool:
        """Evaluate a typed relational comparison expression.

        Args:
            state (_EvalState): Current evaluation state.
            expr (dict[str, Any]): Comparison expression dictionary.
            p_f64 (tuple[float, ...]): Active pure-function `f64` parameters.
            p_i64 (tuple[int, ...]): Active pure-function `i64` parameters.

        Returns:
            bool: Evaluated comparison value.

        Raises:
            ProgramIRValidationError: If the expression kind is unsupported.
        """
        kind = expr["kind"]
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
