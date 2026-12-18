"""Per-candidate state for the independent decoder checker.

Objective:
- Keep mutable evaluator storage separate from decoding instructions.

Technical approach:
- Hold local scalar slots, scratch arrays, fuel, and objective data.

Flow (pseudocode):
1. Allocate state for one candidate.
2. Accumulate assignments and violations during execution.
3. Finalize the score and copy declared outputs into the witness.

Important criteria:
- Do not publish non-finite scores or mutable output storage.

Inputs/Outputs:
- Input: Per-candidate state and the plan's penalty and output slots.
- Output: Structured candidate witness.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from rko_solver.modeling._program_oracle_arithmetic import _canonical_f64
from rko_solver.modeling.program_ir import DecodedProgramResult
from rko_solver.modeling.program_ir import ProgramIRValidationError
from typing import Any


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

    def consume_fuel(self, max_fuel: int, cost: int = 1) -> None:
        """Charge runtime fuel and abort if `max_fuel` is exceeded.

        Args:
            max_fuel (int): Configured execution fuel limit.
            cost (int): Fuel units to charge for the current step.

        Raises:
            ProgramIRValidationError: If cumulative fuel exceeds `max_fuel`.
        """
        self.fuel_used += cost
        if self.fuel_used > max_fuel:
            raise ProgramIRValidationError(
                "FUEL_EXCEEDED", f"Program exceeded max_fuel ({max_fuel})."
            )

    def record_violation(self, amount: float) -> None:
        """Accumulate one validated non-negative feasibility violation.

        Args:
            amount (float): Violation magnitude evaluated by the program.

        Raises:
            ProgramIRValidationError: If the violation magnitude is negative.
        """
        if amount < 0.0:
            raise ProgramIRValidationError(
                "NEGATIVE_VIOLATION", "Violation amount must be non-negative."
            )
        if amount > 0.0:
            self.total_violation += amount
            self.max_violation = max(self.max_violation, amount)

    def result(self, plan: Mapping[str, Any]) -> DecodedProgramResult:
        """Build the score and outputs from completed interpreter self.

        Args:
            plan (Mapping[str, Any]): Plan containing the penalty and output slots.

        Returns:
            DecodedProgramResult: Objective, feasibility, and outputs.

        Raises:
            ProgramIRValidationError: If the final score is not finite.
        """
        score = (
            self.score_override
            if self.score_override is not None
            else self.objective + float(plan["infeasibility_penalty"]) * self.total_violation
        )
        if not math.isfinite(score):
            raise ProgramIRValidationError("NON_FINITE_SCORE", "Final score must be finite.")
        out_i64_slot = plan["output_i64_array"]
        out_f64_slot = plan["output_f64_array"]
        return DecodedProgramResult(
            objective=self.objective,
            score=score,
            feasible=self.total_violation == 0.0,
            max_violation=self.max_violation,
            total_violation=self.total_violation,
            fuel_used=self.fuel_used,
            output_i64=tuple(self.scratch_i64[out_i64_slot]) if out_i64_slot is not None else (),
            output_f64=tuple(self.scratch_f64[out_f64_slot]) if out_f64_slot is not None else (),
        )


def checked_index(index: int, length: int, label: str) -> int:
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


def _exec_sort_key_indices(state: _EvalState, stmt: dict[str, Any]) -> None:
    """Sort key indices by `(key, original_index)` into integer scratch.

    Args:
        state (_EvalState): Current evaluation state.
        stmt (dict[str, Any]): Native `sort_key_indices` statement.
    """
    offset = int(stmt["key_offset"])
    length = int(stmt["len"])
    order = sorted(range(length), key=lambda i: (_canonical_f64(state.keys[offset + i]), i))
    out = state.scratch_i64[stmt["out_scratch_i64"]]
    for pos, idx in enumerate(order):
        out[pos] = idx


def _exec_sort_by_score(state: _EvalState, stmt: dict[str, Any]) -> None:
    """Sort indices by `(score, original_index)` into integer scratch.

    Args:
        state (_EvalState): Current evaluation state.
        stmt (dict[str, Any]): Native `sort_by_score` statement.
    """
    length = int(stmt["len"])
    scores = state.scratch_f64[stmt["score_scratch_f64"]]
    order = sorted(range(length), key=lambda i: (_canonical_f64(scores[i]), i))
    out = state.scratch_i64[stmt["out_scratch_i64"]]
    for pos, idx in enumerate(order):
        out[pos] = idx


def _exec_argmin_masked(state: _EvalState, stmt: dict[str, Any]) -> None:
    """Find the first unmasked minimum score index, or `-1`.

    Args:
        state (_EvalState): Current evaluation state.
        stmt (dict[str, Any]): Native `argmin_masked` statement.
    """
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


_NATIVE_HANDLERS = {
    "sort_key_indices": _exec_sort_key_indices,
    "sort_by_score": _exec_sort_by_score,
    "argmin_masked": _exec_argmin_masked,
}


def exec_native(state: _EvalState, stmt: dict[str, Any]) -> None:
    """Execute one reusable native kernel statement against `state`.

    Args:
        state (_EvalState): Current evaluation state.
        stmt (dict[str, Any]): Native statement dictionary.

    Raises:
        ProgramIRValidationError: On unknown native op.
    """
    op = str(stmt["op"])
    handler = _NATIVE_HANDLERS.get(op)
    if handler is None:
        raise ProgramIRValidationError("UNSUPPORTED_NATIVE_OP", f"Unsupported native op '{op}'.")
    handler(state, stmt)
