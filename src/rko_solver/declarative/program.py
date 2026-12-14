"""Compiled declarative program wrapper and decoded assignment witness.

Objective:
- Wrap a validated `DecoderIR`, immutable `DecoderData`, and compiled Rust
  `CompiledDecoderProblem` in a `NativeProblem`-compatible `CompiledProgram`.

Technical approach:
- Validate candidate random-key vectors once per direct Python call (`evaluate`/`decode`)
  while `RKO(..., engine="rust")` passes `native()` straight into lock-free Rust execution.
- Represent full phenotype, feasibility, and score evidence in `DecodedAssignment`.

Flow (pseudocode):
1. Receive validated `DecoderIR`, `DecoderData`, and `CompiledDecoderProblem` at compile time.
2. Expose `dimension` and `native()` to `RKO` for zero-GIL native portfolio solving.
3. Validate key length/finiteness in `evaluate()` and `decode()` for direct inspection.

Important criteria:
- Key vectors containing booleans, wrong dimensions, or NaN/Inf fail with `ValueError`.
- Every field is exposed or serialized cleanly with zero dead-code attributes.

Inputs/Outputs:
- Input: Compiled native problem artifact and candidate key vectors.
- Output: Scalar scores, `DecodedAssignment` witnesses, and `NativeProblem` adapters.
"""

from __future__ import annotations

import math
import numpy as np
from .data import COST_PER_ASSIGNMENT
from .data import DecoderData
from .ir import DecoderIR
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from typing import TypeGuard


def _check_key_items(items: list[object]) -> list[float]:
    """Validate that every element of a candidate key list is a non-boolean real number.

    Args:
        items (list[object]): Materialized Python elements.

    Returns:
        list[float]: Float key coordinates.

    Raises:
        ValueError: If any entry is a boolean or non-numeric object.
    """
    out: list[float] = []
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(
            item, (int, float, np.integer, np.floating)
        ):
            raise ValueError("'keys' must contain finite real floats, not bool.")
        out.append(float(item))
    return out


def _materialize_ndarray(keys: np.ndarray) -> list[float]:
    """Validate and materialize a 1-D real NumPy key array.

    Args:
        keys (np.ndarray): Candidate NumPy key array.

    Returns:
        list[float]: Float key coordinates.

    Raises:
        ValueError: If `keys` is not 1-D or has boolean/non-real dtype.
    """
    if keys.ndim != 1 or keys.dtype == np.bool_:
        raise ValueError("'keys' must be a 1-D real numeric array.")
    if not (np.issubdtype(keys.dtype, np.integer) or np.issubdtype(keys.dtype, np.floating)):
        raise ValueError("'keys' must be a 1-D real numeric array.")
    return [float(item) for item in keys.tolist()]


def _materialize_keys(keys: Sequence[float] | np.ndarray) -> list[float]:
    """Materialize a 1-D real sequence or NumPy array into a list of floats.

    Args:
        keys (Sequence[float] | np.ndarray): Candidate random-key vector.

    Returns:
        list[float]: Materialized float coordinates.

    Raises:
        ValueError: If `keys` is not 1-D numeric or contains booleans.
    """
    if isinstance(keys, np.ndarray):
        return _materialize_ndarray(keys)
    try:
        items: list[object] = list(keys)
    except TypeError as error:
        raise ValueError("'keys' must be a 1-D numeric sequence.") from error
    return _check_key_items(items)


def _is_fast_key_array(keys: object, dimension: int) -> TypeGuard[np.ndarray]:
    """Return whether `keys` is already a contiguous 1-D float64 array of length `dimension`.

    Args:
        keys (object): Candidate random-key input.
        dimension (int): Required chromosome length.

    Returns:
        TypeGuard[np.ndarray]: True when zero-copy handoff to Rust is valid.
    """
    if not isinstance(keys, np.ndarray):
        return False
    return (
        keys.ndim == 1
        and keys.dtype == np.float64
        and bool(keys.flags.c_contiguous)
        and keys.shape[0] == dimension
    )


def _prepare_keys(keys: Sequence[float] | np.ndarray, dimension: int) -> np.ndarray:
    """Validate and return a contiguous 1-D float64 array without redundant copies.

    Args:
        keys (Sequence[float] | np.ndarray): Candidate random-key vector.
        dimension (int): Required chromosome length.

    Returns:
        np.ndarray: Contiguous 1-D `float64` array of length `dimension`.

    Raises:
        ValueError: If `keys` has booleans, wrong shape/length, or non-finite values.
    """
    if _is_fast_key_array(keys, dimension):
        return keys
    if isinstance(keys, (str, bytes, bool, np.bool_)):
        raise ValueError("'keys' must be a 1-D numeric sequence.")
    raw = _materialize_keys(keys)
    if len(raw) != dimension:
        raise ValueError(f"Expected {dimension} keys, got {len(raw)}.")
    if not all(math.isfinite(item) for item in raw):
        raise ValueError("All keys must be finite floats.")
    return np.ascontiguousarray(raw, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class DecodedAssignment:
    """Deterministic decoded assignment, feasibility witness, and score breakdown.

    Responsibilities:
    - Expose native decoded order, resource assignments, remaining capacity, feasibility,
      unpenalized objective, and penalized search score to Python callers.

    Attributes:
        order (tuple[int, ...]): Entity IDs ordered by ascending `(key, entity_id)`.
        assignments (tuple[int, ...]): Assigned resource ID per entity, or `UNASSIGNED` (`-1`).
        remaining_capacity (tuple[int, ...]): Remaining capacity per resource.
        unassigned_count (int): Count of entities left unassigned.
        feasible (bool): Whether every entity received an eligible resource.
        objective (float): Unpenalized objective under `cost_mode`.
        score (float): Penalized minimization score (`objective + penalty * unassigned`).
        cost_mode (str): Cost semantics (`per_assignment` or `fixed_activation`).
    """

    order: tuple[int, ...]
    assignments: tuple[int, ...]
    remaining_capacity: tuple[int, ...]
    unassigned_count: int
    feasible: bool
    objective: float
    score: float
    cost_mode: str = COST_PER_ASSIGNMENT

    @classmethod
    def from_native_dict(
        cls,
        payload: Mapping[str, Any],
        cost_mode: str = COST_PER_ASSIGNMENT,
    ) -> DecodedAssignment:
        """Convert the dictionary returned by `CompiledDecoderProblem.decode` into a record.

        Args:
            payload (Mapping[str, Any]): Native decode mapping returned from Rust.
            cost_mode (str): Cost mode used when compiling the decoder.

        Returns:
            DecodedAssignment: Immutable decoded assignment witness.
        """
        return cls(
            order=tuple(int(item) for item in payload["order"]),
            assignments=tuple(int(item) for item in payload["assignments"]),
            remaining_capacity=tuple(int(item) for item in payload["remaining_capacity"]),
            unassigned_count=int(payload["unassigned_count"]),
            feasible=bool(payload["feasible"]),
            objective=float(payload["objective"]),
            score=float(payload["score"]),
            cost_mode=cost_mode,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize the decoded assignment witness into plain Python containers.

        Returns:
            dict[str, object]: JSON-compatible dictionary of all outcome fields.
        """
        return {
            "order": list(self.order),
            "assignments": list(self.assignments),
            "remaining_capacity": list(self.remaining_capacity),
            "unassigned_count": self.unassigned_count,
            "feasible": self.feasible,
            "objective": self.objective,
            "score": self.score,
            "cost_mode": self.cost_mode,
        }


@dataclass(frozen=True, slots=True)
class CompiledProgram:
    """Compiled native declarative decoder satisfying the RKO `NativeProblem` contract.

    Responsibilities:
    - Hold the validated `DecoderIR`, immutable `DecoderData`, and compiled Rust problem.
    - Expose `dimension` and `native()` for lock-free execution inside `RKO(..., engine='rust')`.
    - Provide direct `evaluate()` and `decode()` helpers backed by the compiled Rust runtime.

    Attributes:
        ir (DecoderIR): Validated typed IR document.
        data (DecoderData): Immutable instance buffers bound at compile time.
        target (str): Selected compilation backend (`rust`).
        _native_problem (Any): Frozen `rko_solver._native.CompiledDecoderProblem` instance.
        _cost_mode (str): Compiled cost semantics (`per_assignment` or `fixed_activation`).
    """

    ir: DecoderIR
    data: DecoderData
    target: str
    _native_problem: Any
    _cost_mode: str

    @property
    def dimension(self) -> int:
        """Return the positive random-key chromosome dimension.

        Returns:
            int: Expected number of random keys per candidate.
        """
        return self.ir.key_dimension

    @property
    def schema_version(self) -> int:
        """Return the IR schema version compiled into this program.

        Returns:
            int: Schema version integer (`1`).
        """
        return self.ir.schema_version

    @property
    def instance_digest(self) -> str:
        """Return the canonical SHA-256 digest of the bound instance data and penalty.

        Returns:
            str: Lowercase hexadecimal SHA-256 digest.
        """
        return self.ir.instance_digest

    @property
    def cost_mode(self) -> str:
        """Return the objective accumulation mode compiled into this program.

        Returns:
            str: `per_assignment` or `fixed_activation`.
        """
        return self._cost_mode

    def native(self) -> object:
        """Return the compiled PyO3 problem object executed without the GIL.

        Returns:
            object: Frozen `rko_solver._native.CompiledDecoderProblem` instance.
        """
        return self._native_problem

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> float:
        """Evaluate a candidate key vector through the compiled Rust decoder.

        Args:
            keys (Sequence[float] | np.ndarray): Finite random-key vector of length `dimension`.

        Returns:
            float: Penalized scalar minimization score.

        Raises:
            ValueError: If `keys` fails length, numeric, or finiteness validation.
        """
        prepared = _prepare_keys(keys, self.dimension)
        return float(self._native_problem.evaluate(prepared))

    def decode(self, keys: Sequence[float] | np.ndarray) -> DecodedAssignment:
        """Decode and score a candidate key vector, returning full phenotype evidence.

        Args:
            keys (Sequence[float] | np.ndarray): Finite random-key vector of length `dimension`.

        Returns:
            DecodedAssignment: Order, assignments, remaining capacities, feasibility, and score.

        Raises:
            ValueError: If `keys` fails length, numeric, or finiteness validation.
        """
        prepared = _prepare_keys(keys, self.dimension)
        payload = self._native_problem.decode(prepared)
        return DecodedAssignment.from_native_dict(payload, cost_mode=self._cost_mode)

    def to_dict(self) -> dict[str, object]:
        """Serialize program metadata and validated IR for inspection or diagnostics.

        Returns:
            dict[str, object]: Inspectable summary dictionary.
        """
        return {
            "target": self.target,
            "schema_version": self.schema_version,
            "instance_digest": self.instance_digest,
            "dimension": self.dimension,
            "cost_mode": self.cost_mode,
            "data_entities": self.data.entity_count,
            "data_resources": self.data.resource_count,
            "ir": self.ir.to_dict(),
        }
