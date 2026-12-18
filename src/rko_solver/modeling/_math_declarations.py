"""Mathematical model declarations and diagnostics.

Objective:
- Validate variable declarations, parameters, and numeric operands.

Technical approach:
- Keep related records and transformations together behind the modeling exports.

Flow (pseudocode):
1. Read model declarations or expressions.
2. Validate the relevant values and normalize their representation.
3. Return a model component or report the invalid declaration.

Important criteria:
- Preserve canonical terms and named validation diagnostics.

Inputs/Outputs:
- Input: Python model declarations and intermediate model components.
- Output: Validated components used by the mathematical model compiler.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from typing import Literal

VarDomain = Literal["continuous", "integer", "binary"]
ObjectiveSense = Literal["min", "max"]
IndexKey = str | int | tuple[str | int, ...]


class MathModelError(ValueError):
    """Coded compile-time validation error for unsupported or malformed math models.

    Responsibilities:
    - Carry a machine-readable diagnostic code alongside a human-readable explanation.

    Attributes:
        code (str): Stable uppercase diagnostic identifier.
        detail (str): Objective explanation of why the construct was rejected.
    """

    def __init__(self, code: str, detail: str) -> None:
        """Initialize a coded mathematical model validation error.

        Args:
            code (str): Stable uppercase diagnostic code.
            detail (str): Human-readable description of the validation failure.
        """
        self.code = code
        self.detail = detail
        super().__init__(f"[{code}] {detail}")


def _validate_finite_real(value: object, context: str) -> float:
    """Validate that `value` is a finite non-boolean real scalar.

    Args:
        value (object): Candidate numeric scalar.
        context (str): Field name for diagnostics.

    Returns:
        float: Validated finite float64 scalar.

    Raises:
        MathModelError: If `value` is callable, boolean, non-numeric, or non-finite.
    """
    if callable(value):
        raise MathModelError(
            "UNSUPPORTED_PYTHON_CALLBACK",
            f"{context}: Python callables are not supported in MathModelIR.",
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathModelError(
            "UNSUPPORTED_NON_FINITE",
            f"{context}: expected a finite real number, got {type(value).__name__}.",
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise MathModelError(
            "UNSUPPORTED_NON_FINITE",
            f"{context}: non-finite value {numeric!r} is not supported.",
        )
    return numeric


def optional_finite_real(value: float | None, context: str) -> float | None:
    """Validate an optional scalar bound, preserving `None`.

    Args:
        value (float | None): Optional finite scalar bound.
        context (str): Field context for diagnostics.

    Returns:
        float | None: Validated finite float or `None`.
    """
    return None if value is None else _validate_finite_real(value, context)


def validate_bounds_order(name: str, lower: float | None, upper: float | None) -> None:
    """Reject constraint bounds whose lower limit exceeds the upper limit.

    Args:
        name (str): Constraint identifier.
        lower (float | None): Optional finite lower bound.
        upper (float | None): Optional finite upper bound.

    Raises:
        MathModelError: If both bounds are set and `lower > upper`.
    """
    if lower is not None and upper is not None and lower > upper:
        raise MathModelError(
            "INFEASIBLE_CONSTRAINT_BOUNDS",
            f"Constraint {name!r} has lower={lower} > upper={upper}.",
        )


def _format_index_key(key: IndexKey) -> str:
    """Format a scalar or tuple index key into a canonical string label.

    Args:
        key (IndexKey): Scalar string/int or tuple of strings/ints.

    Returns:
        str: Canonical index suffix without whitespace.

    Raises:
        MathModelError: If an index key component is not `str` or non-bool `int`.
    """
    if isinstance(key, tuple):
        parts = [_format_index_key(part) for part in key]
        return ",".join(parts)
    if isinstance(key, bool) or not isinstance(key, (str, int)):
        raise MathModelError(
            "INVALID_INDEX_KEY",
            f"Index keys must be str, int, or tuples thereof; got {type(key).__name__}.",
        )
    return str(key)


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    """Immutable named parameter declaration in `MathModelIR`.

    Responsibilities:
    - Store a named scalar or indexed numeric parameter table for inspectability and replay.

    Attributes:
        name (str): Unique parameter identifier.
        values (tuple[tuple[str, float], ...]): Sorted `(key_label, value)` entries.
    """

    name: str
    values: tuple[tuple[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this parameter specification to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary representation of the parameter.
        """
        return {"name": self.name, "values": [[k, v] for k, v in self.values]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ParameterSpec:
        """Deserialize a `ParameterSpec` from a dictionary payload.

        Args:
            payload (Mapping[str, Any]): Serialized parameter dictionary.

        Returns:
            ParameterSpec: Validated immutable parameter specification.
        """
        name = str(payload["name"])
        entries = tuple(
            (str(k), _validate_finite_real(v, f"parameter {name}[{k}]"))
            for k, v in payload["values"]
        )
        return cls(name=name, values=entries)


@dataclass(frozen=True, slots=True)
class VarSpec:
    """Immutable typed variable declaration in `MathModelIR`.

    Responsibilities:
    - Record variable identity, group/index metadata, domain kind, finite bounds, and
      optional fixed assignment.

    Attributes:
        name (str): Unique canonical variable identifier.
        domain (VarDomain): Variable domain (`continuous`, `integer`, or `binary`).
        lower (float): Finite inclusive lower bound.
        upper (float): Finite inclusive upper bound.
        fixed (float | None): Optional fixed assignment within `[lower, upper]`.
        group (str | None): Optional indexed variable family name.
        index_label (str | None): Optional canonical index key label.
    """

    name: str
    domain: VarDomain
    lower: float
    upper: float
    fixed: float | None = None
    group: str | None = None
    index_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this variable declaration to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary representation of the variable.
        """
        return {
            "name": self.name,
            "domain": self.domain,
            "lower": self.lower,
            "upper": self.upper,
            "fixed": self.fixed,
            "group": self.group,
            "index_label": self.index_label,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VarSpec:
        """Deserialize a `VarSpec` from a dictionary payload.

        Args:
            payload (Mapping[str, Any]): Serialized variable dictionary.

        Returns:
            VarSpec: Validated variable specification.

        Raises:
            MathModelError: If domain or bounds are invalid.
        """
        domain = payload["domain"]
        if domain not in ("continuous", "integer", "binary"):
            raise MathModelError("INVALID_DOMAIN", f"Unsupported variable domain {domain!r}.")
        name = str(payload["name"])
        lower = _validate_finite_real(payload["lower"], f"variable {name} lower")
        upper = _validate_finite_real(payload["upper"], f"variable {name} upper")
        fixed_raw = payload.get("fixed")
        fixed = None if fixed_raw is None else _validate_finite_real(fixed_raw, f"{name} fixed")
        return cls(
            name=name,
            domain=domain,
            lower=lower,
            upper=upper,
            fixed=fixed,
            group=payload.get("group"),
            index_label=payload.get("index_label"),
        )
