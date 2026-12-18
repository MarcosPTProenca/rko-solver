"""Independent Python feasibility and objective oracle for `MathModelIR`.

Objective:
- Verify candidate variable assignments and random-key vectors directly against the
  original `MathModelIR` declarations without sharing evaluation code with Rust or
  `CompiledLinearModel`.

Technical approach:
- Evaluate every variable domain, finite bound, fixed assignment, original objective
  expression, and ranged linear constraint directly with `math.fsum`.
- Reproduce the documented key-to-variable domain mapping independently so differential
  tests can verify parity against both `CompiledLinearModel` and Rust `CompiledMathModel`.

Flow (pseudocode):
1. Validate assignment completeness or map unit-interval keys to original variable domains.
2. Check domain integrality, bounds, and fixed values for every `VarSpec`.
3. Evaluate original objective and every `ConstraintSpec` violation using `math.fsum`.
4. Return an immutable `MathOracleReport` separating feasibility, objective, and violations.

Important criteria:
- Independent of Rust and `LinearCompiler` internal buffers.
- Never silently drops constraints or relaxes integrality/bound checks.

Inputs/Outputs:
- Input: `MathModelIR` and a candidate variable assignment or random-key vector.
- Output: immutable `MathOracleReport` with exact feasibility and violation breakdown.
"""

from __future__ import annotations

import math
from .math_ir import ConstraintSpec
from .math_ir import MathModelIR
from .math_ir import VarSpec
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MathOracleReport:
    """Independent verification report for one candidate solution of a `MathModelIR`.

    Responsibilities:
    - Report original objective, feasibility status, domain errors, and per-constraint
      adjusted violations independently of any solver backend.

    Attributes:
        feasible (bool): Whether all variable domains and constraints are satisfied.
        objective (float): Original unnegated objective value.
        max_violation (float): Maximum adjusted constraint violation across all rows.
        total_violation (float): Sum of adjusted constraint violations across all rows.
        domain_violations (tuple[str, ...]): Descriptions of any domain/bound violations.
        constraint_violations (tuple[tuple[str, float], ...]): `(name, violation)` for
            each violated constraint.
        values (dict[str, float]): Candidate assignment keyed by canonical variable name.
    """

    feasible: bool
    objective: float
    max_violation: float
    total_violation: float
    domain_violations: tuple[str, ...]
    constraint_violations: tuple[tuple[str, float], ...]
    values: dict[str, float]


class MathModelOracle:
    """Independent Python verifier directly interpreting `MathModelIR` semantics.

    Responsibilities:
    - Verify variable assignments against declared domains, bounds, and constraints.
    - Independently map random keys in `[0, 1]` to variable assignments for differential
      parity checks against native Rust evaluation.

    Attributes:
        ir (MathModelIR): Frozen mathematical model specification under verification.
        absolute_tolerance (float): Absolute feasibility tolerance.
        relative_tolerance (float): Relative feasibility tolerance.
    """

    def __init__(
        self,
        ir: MathModelIR,
        *,
        absolute_tolerance: float = 1e-9,
        relative_tolerance: float = 1e-9,
    ) -> None:
        """Bind the independent oracle to a validated `MathModelIR`.

        Args:
            ir (MathModelIR): Validated immutable mathematical model IR.
            absolute_tolerance (float): Absolute constraint feasibility tolerance.
            relative_tolerance (float): Relative constraint feasibility tolerance.
        """
        ir.validate()
        self.ir = ir
        self.absolute_tolerance = float(absolute_tolerance)
        self.relative_tolerance = float(relative_tolerance)

    def decode_keys(self, keys: Sequence[float]) -> dict[str, float]:
        """Map a unit-interval random-key vector to original variable values independently.

        Args:
            keys (Sequence[float]): Finite random keys in `[0, 1]` for non-fixed variables.

        Returns:
            dict[str, float]: Mapping from canonical variable name to decoded value.

        Raises:
            ValueError: If key count or key range is invalid.
        """
        free_vars = [var for var in self.ir.variables if not self._is_fixed(var)]
        if len(keys) != len(free_vars):
            raise ValueError(f"Expected {len(free_vars)} keys, got {len(keys)}.")
        values: dict[str, float] = {}
        key_idx = 0
        for var in self.ir.variables:
            val, key_idx = self._decode_var_value(var, keys, key_idx)
            values[var.name] = val
        return values

    def _decode_var_value(
        self, var: VarSpec, keys: Sequence[float], key_idx: int
    ) -> tuple[float, int]:
        """Map one declared variable using either its singleton bound or the next key.

        Args:
            var (VarSpec): Variable declaration.
            keys (Sequence[float]): Candidate key vector.
            key_idx (int): Next unread key index.

        Returns:
            tuple[float, int]: Decoded variable value and updated key index.

        Raises:
            ValueError: If the consumed key is outside `[0, 1]` or non-finite.
        """
        lo, hi = self._effective_bounds(var)
        if var.fixed is not None:
            return float(var.fixed), key_idx
        if lo == hi:
            return lo, key_idx
        key = float(keys[key_idx])
        if not 0.0 <= key <= 1.0:
            raise ValueError(f"Key at index {key_idx} must be finite in [0, 1].")
        return self._map_key(key, lo, hi, integer=var.domain != "continuous"), key_idx + 1

    @staticmethod
    def _map_key(key: float, lo: float, hi: float, *, integer: bool) -> float:
        """Map one validated key into a closed continuous or integer interval.

        Args:
            key (float): Finite unit-interval key.
            lo (float): Effective lower bound.
            hi (float): Effective upper bound.
            integer (bool): Whether to allocate equal intervals to integer values.

        Returns:
            float: The mapped value within the effective bounds.
        """
        if integer:
            mapped = lo + math.floor(key * (hi - lo + 1.0))
        else:
            mapped = lo + key * (hi - lo)
        return min(hi, max(lo, mapped))

    def evaluate_keys(self, keys: Sequence[float]) -> MathOracleReport:
        """Decode `keys` independently and verify the resulting assignment.

        Args:
            keys (Sequence[float]): Finite random-key vector in `[0, 1]`.

        Returns:
            MathOracleReport: Independent feasibility and objective verification report.
        """
        return self.verify(self.decode_keys(keys))

    def verify(self, assignment: Mapping[str, float] | Sequence[float]) -> MathOracleReport:
        """Verify a candidate variable assignment directly against `MathModelIR`.

        Args:
            assignment (Mapping[str, float] | Sequence[float]): Variable values by name
                or in declared `ir.variables` order.

        Returns:
            MathOracleReport: Complete independent feasibility and objective report.

        Raises:
            ValueError: If variables are missing or values are non-finite.
        """
        values = self._normalize_assignment(assignment)
        domain_violations = self._check_domains(values)
        objective = math.fsum(
            [
                self._eval_expr(
                    self.ir.objective.expr.terms,
                    self.ir.objective.expr.constant,
                    values,
                ),
                *(
                    coeff * values[left] * values[right]
                    for left, right, coeff in self.ir.objective.quad
                ),
            ]
        )
        constraint_violations, max_viol, total_viol = self._check_constraints(values)
        feasible = not domain_violations and not constraint_violations
        return MathOracleReport(
            feasible=feasible,
            objective=objective,
            max_violation=max_viol,
            total_violation=total_viol,
            domain_violations=tuple(domain_violations),
            constraint_violations=tuple(constraint_violations),
            values=values,
        )

    def _normalize_assignment(
        self, assignment: Mapping[str, float] | Sequence[float]
    ) -> dict[str, float]:
        """Convert a mapping or ordered sequence into a complete validated value map.

        Args:
            assignment (Mapping[str, float] | Sequence[float]): Candidate variable values.

        Returns:
            dict[str, float]: Validated finite values keyed by variable name.

        Raises:
            ValueError: If length mismatches, keys are missing, or values are non-finite.
        """
        values: dict[str, float] = {}
        if isinstance(assignment, Mapping):
            for var in self.ir.variables:
                if var.name not in assignment:
                    raise ValueError(f"Missing variable {var.name!r} in candidate assignment.")
                values[var.name] = self._validate_scalar_value(var.name, assignment[var.name])
            return values
        if len(assignment) != len(self.ir.variables):
            raise ValueError(
                f"Expected {len(self.ir.variables)} variable values, got {len(assignment)}."
            )
        for var, raw in zip(self.ir.variables, assignment, strict=True):
            values[var.name] = self._validate_scalar_value(var.name, raw)
        return values

    @staticmethod
    def _validate_scalar_value(name: str, raw: object) -> float:
        """Convert one candidate variable value to finite float, rejecting booleans.

        Args:
            name (str): Variable identifier for diagnostics.
            raw (object): Candidate value.

        Returns:
            float: Validated finite float value.

        Raises:
            ValueError: If `raw` is a boolean or non-finite.
        """
        if isinstance(raw, bool):
            raise ValueError(f"Non-finite value for variable {name!r}.")
        val = float(raw)  # type: ignore[arg-type]
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for variable {name!r}.")
        return val

    def _check_domains(self, values: Mapping[str, float]) -> list[str]:
        """Verify domain bounds, integrality, and fixed assignments.

        Args:
            values (Mapping[str, float]): Candidate values keyed by variable name.

        Returns:
            list[str]: Human-readable domain violation diagnostics.
        """
        violations: list[str] = []
        for var in self.ir.variables:
            self._var_domain_violations(var, values[var.name], violations)
        return violations

    def _var_domain_violations(self, var: VarSpec, val: float, violations: list[str]) -> None:
        """Append any bound, integrality, or fixed-value violations for one variable.

        Args:
            var (VarSpec): Variable declaration.
            val (float): Candidate scalar value.
            violations (list[str]): Output violation list updated in place.
        """
        lo, hi = self._effective_bounds(var)
        if val < lo - self.absolute_tolerance or val > hi + self.absolute_tolerance:
            violations.append(f"{var.name}={val} outside [{lo}, {hi}]")
        if var.domain != "continuous" and not math.isclose(
            val, round(val), abs_tol=self.absolute_tolerance
        ):
            violations.append(f"{var.name}={val} violates {var.domain} integrality")
        if var.fixed is not None and not math.isclose(
            val, var.fixed, abs_tol=self.absolute_tolerance
        ):
            violations.append(f"{var.name}={val} violates fixed={var.fixed}")

    def _check_constraints(
        self, values: Mapping[str, float]
    ) -> tuple[list[tuple[str, float]], float, float]:
        """Evaluate every linear constraint independently with `math.fsum`.

        Args:
            values (Mapping[str, float]): Candidate values keyed by variable name.

        Returns:
            tuple[list[tuple[str, float]], float, float]: Violated `(name, amount)` list,
                maximum adjusted violation, and total adjusted violation.
        """
        violations: list[tuple[str, float]] = []
        max_viol = 0.0
        total_viol = 0.0
        for row in self.ir.constraints:
            viol = self._row_violation(row, values)
            if viol > 0.0:
                violations.append((row.name, viol))
                max_viol = max(max_viol, viol)
                total_viol += viol
        return violations, max_viol, total_viol

    def _row_violation(self, row: ConstraintSpec, values: Mapping[str, float]) -> float:
        """Compute adjusted violation for one ranged linear constraint.

        Args:
            row (ConstraintSpec): Constraint specification.
            values (Mapping[str, float]): Candidate variable values.

        Returns:
            float: Adjusted nonnegative violation amount (`0.0` when satisfied).
        """
        activity = self._eval_expr(row.expr.terms, row.expr.constant, values)
        lv = 0.0
        if row.lower is not None:
            tol = self.absolute_tolerance + self.relative_tolerance * abs(row.lower)
            lv = max(0.0, row.lower - activity - tol)
        uv = 0.0
        if row.upper is not None:
            tol = self.absolute_tolerance + self.relative_tolerance * abs(row.upper)
            uv = max(0.0, activity - row.upper - tol)
        return lv + uv

    @staticmethod
    def _eval_expr(
        terms: tuple[tuple[str, float], ...],
        constant: float,
        values: Mapping[str, float],
    ) -> float:
        """Evaluate an affine expression using `math.fsum`.

        Args:
            terms (tuple[tuple[str, float], ...]): `(var_name, coeff)` pairs.
            constant (float): Constant offset.
            values (Mapping[str, float]): Variable assignment.

        Returns:
            float: Evaluated expression value.
        """
        return math.fsum([constant, *(coeff * values[name] for name, coeff in terms)])

    @staticmethod
    def _effective_bounds(var: VarSpec) -> tuple[float, float]:
        """Compute effective closed bounds for a variable declaration.

        Args:
            var (VarSpec): Variable declaration.

        Returns:
            tuple[float, float]: Effective `(lower, upper)` bounds.
        """
        lo, hi = var.lower, var.upper
        if var.domain == "binary":
            lo = max(lo, 0.0)
            hi = min(hi, 1.0)
        if var.domain != "continuous":
            lo = float(math.ceil(lo))
            hi = float(math.floor(hi))
        return lo, hi

    @classmethod
    def _is_fixed(cls, var: VarSpec) -> bool:
        """Return whether a variable has a singleton effective domain.

        Args:
            var (VarSpec): Variable declaration.

        Returns:
            bool: True if fixed explicitly or `lower == upper`.
        """
        if var.fixed is not None:
            return True
        lo, hi = cls._effective_bounds(var)
        return lo == hi
