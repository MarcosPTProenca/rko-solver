"""Native compiled wrapper bridging `MathModelIR` and `CompiledLinearModel` to Rust.

Objective:
- Lower a validated `MathModelIR` or `CompiledLinearModel` into the Rust
  `CompiledMathModelProblem` once, exposing a `NativeProblem`-compatible handle for
  native portfolio execution in `RKO(..., engine="rust")` without Python callbacks.

Technical approach:
- Reuse `CompiledLinearModel` (`LinearCompiler`) for all domain validation, fixed-variable
  folding, objective bounds, and tolerance/scale compilation.
- Convert the COO sparse rows of `CompiledLinearModel` into CSR offsets once at compile
  time and transfer immutable buffers into `rko_solver._native.CompiledMathModelProblem`.
- Expose `evaluate`, `decode`, `evaluate_assignment`, and `verify` (via `MathModelOracle`).

Flow (pseudocode):
1. Validate `target == "rust"` and compile `MathModelIR` via `CompiledLinearModel`.
2. Build CSR arrays and transfer once to `CompiledMathModelProblem`.
3. Expose `dimension` and `native()` for `RKO(..., engine="rust")` without Python callbacks.

Important criteria:
- Unsupported targets fail explicitly with `MathModelError("UNSUPPORTED_TARGET", ...)`.
- Zero Python callbacks during native portfolio execution.

Inputs/Outputs:
- Input: `MathModelIR` (or `CompiledLinearModel`) and candidate key/value vectors.
- Output: `CompiledMathModel`, scalar scores, `MathModelEvaluation`, and `MathOracleReport`.
"""

from __future__ import annotations

import numpy as np
from .linear import CompiledLinearModel
from .math_ir import MATH_MODEL_IR_SCHEMA_VERSION
from .math_ir import MathModelError
from .math_ir import MathModelIR
from .math_ir import quad_endpoints
from .math_oracle import MathModelOracle
from .math_oracle import MathOracleReport
from .options import LinearOptions
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from typing import Protocol
from typing import Unpack


class _NativeMathProblem(Protocol):
    """Structural protocol for the frozen PyO3 `CompiledMathModelProblem` handle.

    Responsibilities:
    - Type the compiled Rust math model methods without importing `_native` eagerly.
    """

    @property
    def dimension(self) -> int:
        """Number of free random-key coordinates."""
        ...

    @property
    def n_vars(self) -> int:
        """Total number of original variables."""
        ...

    @property
    def n_rows(self) -> int:
        """Total number of compiled constraint rows."""
        ...

    @property
    def schema_version(self) -> int:
        """IR schema version."""
        ...

    @property
    def model_digest(self) -> str:
        """SHA-256 digest of the compiled model IR."""
        ...

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> float:
        """Evaluate keys and return scalar score."""
        ...

    def decode(self, keys: Sequence[float] | np.ndarray) -> Mapping[str, Any]:
        """Decode keys into a witness mapping."""
        ...

    def evaluate_assignment(self, values: Sequence[float] | np.ndarray) -> Mapping[str, Any]:
        """Evaluate an explicit variable assignment into a witness mapping."""
        ...


@dataclass(frozen=True, slots=True)
class MathModelEvaluation:
    """Native evaluation witness returned by `CompiledMathModel.decode`.

    Responsibilities:
    - Expose decoded variable values, original objective, search score, feasibility, and
      violation summary returned by the Rust evaluator.

    Attributes:
        values (dict[str, float]): Decoded variable values keyed by canonical variable name.
        objective (float): Original unnegated objective value.
        score (float): Scalar minimization score used by the search engine.
        feasible (bool): Whether all constraints satisfy declared tolerances.
        max_violation (float): Maximum adjusted row violation.
        total_violation (float): Sum of adjusted row violations.
    """

    values: dict[str, float]
    objective: float
    score: float
    feasible: bool
    max_violation: float
    total_violation: float


class CompiledMathModel:
    """Compiled native mathematical model compatible with `RKO(..., engine="rust")`.

    Responsibilities:
    - Own the frozen `MathModelIR`, compiled `CompiledLinearModel`, and native Rust handle.
    - Implement the `NativeProblem` protocol (`dimension`, `native()`) for native search.
    - Provide independent oracle verification via `verify()`.

    Attributes:
        ir (MathModelIR): Frozen mathematical model IR.
        linear_model (CompiledLinearModel): Canonical compiled sparse linear snapshot.
        schema_version (int): IR schema version.
        model_digest (str): SHA-256 digest of the canonical `MathModelIR`.
    """

    def __init__(
        self,
        ir: MathModelIR,
        linear_model: CompiledLinearModel,
        native_problem: _NativeMathProblem,
    ) -> None:
        """Wrap validated IR, linear snapshot, and compiled Rust problem.

        Args:
            ir (MathModelIR): Frozen mathematical model IR.
            linear_model (CompiledLinearModel): Compiled sparse linear model.
            native_problem (Any): Frozen `CompiledMathModelProblem` instance.
        """
        self.ir = ir
        self.linear_model = linear_model
        self._native = native_problem
        self.schema_version = int(native_problem.schema_version)
        self.model_digest = str(native_problem.model_digest)

    @property
    def dimension(self) -> int:
        """Number of free random-key coordinates required by the solver.

        Returns:
            int: Nonnegative chromosome dimension.
        """
        return int(self._native.dimension)

    @property
    def n_vars(self) -> int:
        """Total number of original model variables (free and fixed).

        Returns:
            int: Variable count.
        """
        return int(self._native.n_vars)

    @property
    def n_rows(self) -> int:
        """Number of compiled linear constraint rows.

        Returns:
            int: Constraint row count.
        """
        return int(self._native.n_rows)

    def native(self) -> object:
        """Return the underlying frozen Rust `CompiledMathModelProblem`.

        Returns:
            object: Native problem accepted by `rko_solver._native.run`.
        """
        return self._native

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> float:
        """Evaluate a random-key vector in Rust and return its scalar search score.

        Args:
            keys (Sequence[float] | np.ndarray): Finite keys in `[0, 1]`.

        Returns:
            float: Scalar minimization score.
        """
        return float(self._native.evaluate(keys))

    def decode(self, keys: Sequence[float] | np.ndarray) -> MathModelEvaluation:
        """Decode `keys` in Rust and return variable assignments and feasibility witness.

        Args:
            keys (Sequence[float] | np.ndarray): Finite keys in `[0, 1]`.

        Returns:
            MathModelEvaluation: Detailed native evaluation witness.
        """
        raw = self._native.decode(keys)
        return self._build_evaluation(raw)

    def evaluate_assignment(
        self, assignment: Mapping[str, float] | Sequence[float] | np.ndarray
    ) -> MathModelEvaluation:
        """Evaluate an externally supplied variable assignment in Rust.

        Args:
            assignment (Mapping[str, float] | Sequence[float] | np.ndarray): Complete
                variable assignment by canonical name or declared variable order.

        Returns:
            MathModelEvaluation: Detailed native evaluation witness.

        Raises:
            ValueError: If any variable is missing or invalid.
        """
        if isinstance(assignment, Mapping):
            ordered = [float(assignment[var.name]) for var in self.ir.variables]
            raw = self._native.evaluate_assignment(ordered)
        else:
            raw = self._native.evaluate_assignment(assignment)
        return self._build_evaluation(raw)

    def verify(self, keys: Sequence[float] | np.ndarray) -> MathOracleReport:
        """Independently verify `keys` against `self.ir` using `MathModelOracle`.

        Args:
            keys (Sequence[float] | np.ndarray): Candidate random-key vector.

        Returns:
            MathOracleReport: Independent Python feasibility and objective report.
        """
        oracle = MathModelOracle(
            self.ir,
            absolute_tolerance=self.linear_model.absolute_tolerance,
            relative_tolerance=self.linear_model.relative_tolerance,
        )
        return oracle.evaluate_keys([float(k) for k in keys])

    def _build_evaluation(self, raw: Mapping[str, Any]) -> MathModelEvaluation:
        """Convert a Rust witness dictionary into a typed `MathModelEvaluation`.

        Args:
            raw (Mapping[str, Any]): Dictionary returned by `_native`.

        Returns:
            MathModelEvaluation: Typed evaluation record.
        """
        values_vec = raw["values"]
        named = {
            var.name: float(val) for var, val in zip(self.ir.variables, values_vec, strict=True)
        }
        return MathModelEvaluation(
            values=named,
            objective=float(raw["objective"]),
            score=float(raw["score"]),
            feasible=bool(raw["feasible"]),
            max_violation=float(raw["max_violation"]),
            total_violation=float(raw["total_violation"]),
        )

    @classmethod
    def from_ir(
        cls,
        ir: MathModelIR,
        *,
        target: str = "rust",
        **options: Unpack[LinearOptions],
    ) -> CompiledMathModel:
        """Compile a `MathModelIR` into a native `CompiledMathModel`.

        Args:
            ir (MathModelIR): Validated mathematical model IR.
            target (str): Execution target; only `"rust"` is supported.
            options (LinearOptions): Numerical scoring and tolerance options.

        Returns:
            CompiledMathModel: Native compiled problem ready for `RKO(..., engine="rust")`.

        Raises:
            MathModelError: If `target` is unsupported or model has zero free variables.
        """
        if target != "rust":
            raise MathModelError(
                "UNSUPPORTED_TARGET",
                f"Unsupported compile target {target!r}; only target='rust' is supported.",
            )
        linear_model = ir.without_quadratic_objective().to_compiled_linear_model(**options)
        return cls._from_linear_and_ir(ir, linear_model)

    @classmethod
    def from_compiled_linear_model(
        cls,
        linear_model: CompiledLinearModel,
        *,
        name: str = "linear_model",
        target: str = "rust",
    ) -> CompiledMathModel:
        """Lift an existing `CompiledLinearModel` (e.g. `from_model`) to native Rust.

        Args:
            linear_model (CompiledLinearModel): Existing compiled linear model.
            name (str): Name assigned to the derived `MathModelIR`.
            target (str): Execution target; only `"rust"` is supported.

        Returns:
            CompiledMathModel: Native compiled problem ready for `RKO(..., engine="rust")`.

        Raises:
            MathModelError: If `target` is unsupported.
        """
        if target != "rust":
            raise MathModelError(
                "UNSUPPORTED_TARGET",
                f"Unsupported compile target {target!r}; only target='rust' is supported.",
            )
        ir = MathModelIR.from_compiled_linear_model(linear_model, name=name)
        return cls._from_linear_and_ir(ir, linear_model)

    @classmethod
    def _from_linear_and_ir(
        cls, ir: MathModelIR, linear_model: CompiledLinearModel
    ) -> CompiledMathModel:
        """Serialize `CompiledLinearModel` buffers into CSR and construct the Rust problem.

        Args:
            ir (MathModelIR): Frozen mathematical model IR.
            linear_model (CompiledLinearModel): Canonical compiled linear model.

        Returns:
            CompiledMathModel: Native compiled mathematical model.
        """
        payload = _build_native_payload(ir, linear_model)
        from ..engines.rust.runner import NativeRunner

        native_mod = NativeRunner.module()
        native_problem = native_mod.CompiledMathModelProblem(payload)
        return cls(ir=ir, linear_model=linear_model, native_problem=native_problem)


def _build_native_payload(ir: MathModelIR, linear_model: CompiledLinearModel) -> dict[str, Any]:
    """Build the numeric dictionary consumed once by Rust.

    Args:
        ir (MathModelIR): Validated, immutable mathematical model.
        linear_model (CompiledLinearModel): Validated sparse linear model.

    Returns:
        dict[str, Any]: Linear snapshot extended with model metadata and quadratic terms.
    """
    payload = linear_model.native_linear_data()
    name_index = {var.name: index for index, var in enumerate(ir.variables)}
    bounds = {var.name: (var.lower, var.upper) for var in ir.variables}
    quad = ir.objective.quad
    quad_lo, quad_hi = quad_endpoints(quad, bounds)
    payload.update(
        schema_version=MATH_MODEL_IR_SCHEMA_VERSION,
        model_digest=ir.digest(),
        quad_i=[name_index[left] for left, _, _ in quad],
        quad_j=[name_index[right] for _, right, _ in quad],
        quad_coeffs=[coefficient for _, _, coefficient in quad],
        obj_lower=payload["obj_lower"] + quad_lo,
        obj_upper=payload["obj_upper"] + quad_hi,
    )
    return payload
