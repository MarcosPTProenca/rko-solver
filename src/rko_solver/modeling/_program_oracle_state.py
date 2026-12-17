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
