"""Immutable numeric data containers and domain validators for declarative decoders.

Objective:
- Store validated, read-only numeric arrays and CSR eligibility graphs shared across
  declarative IR compilation and one-time native PyO3 transfer.

Technical approach:
- Reject booleans, non-1D inputs, negative integers/costs, non-finite floats, and
  out-of-range CSR offsets/targets during array coercion.
- Freeze all owned NumPy arrays (`write=False`) and compute canonical SHA-256 digests
  matching the Slice 0 reference fixture contract.

Flow (pseudocode):
1. Coerce `demands` and `capacities` (`int64`), CSR `offsets`/`ids` (`uint32`), and
   `costs` (`float64`) into copied read-only arrays.
2. Validate dimensions, non-negativity, finite costs, and CSR monotonicity/bounds.
3. Expose `digest()` and `to_native_dict()` for IR binding and PyO3 construction.

Important criteria:
- Booleans (`bool`, `np.bool_`) are always rejected, never promoted to `0`/`1`.
- Entity and resource counts must be positive and below `2^32 - 1`.

Inputs/Outputs:
- Input: Python sequences or NumPy arrays describing an assignment instance.
- Output: Immutable `DecoderData` container and typed native transfer dictionary.
"""

from __future__ import annotations

import hashlib
import json
import math
import numpy as np
from collections.abc import Sequence
from dataclasses import dataclass

UNASSIGNED = -1
COST_PER_ASSIGNMENT = "per_assignment"
COST_FIXED_ACTIVATION = "fixed_activation"
VALID_COST_MODES = (COST_PER_ASSIGNMENT, COST_FIXED_ACTIVATION)
DEFAULT_INFEASIBILITY_PENALTY = 1000.0
U32_LIMIT = (1 << 32) - 1
I64_LIMIT = 1 << 63


def _validate_non_bool_sequence(values: object, field: str) -> None:
    """Reject strings, booleans, and non-1D arrays before numeric coercion.

    Args:
        values (object): Caller-supplied array-like input.
        field (str): Field name for diagnostic messages.

    Raises:
        ValueError: If `values` is scalar string/bytes/bool, not 1-D, or boolean dtype.
    """
    if isinstance(values, (str, bytes, bool, np.bool_)):
        raise ValueError(f"'{field}' must be a 1-D numeric sequence, not {type(values).__name__}.")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"'{field}' must be 1-D, got {values.ndim}-D array.")
        if values.dtype == np.bool_:
            raise ValueError(f"'{field}' cannot use boolean dtype.")


def validate_infeasibility_penalty(value: object) -> float:
    """Validate a finite non-negative scalar infeasibility penalty.

    Args:
        value (object): Candidate scalar penalty value.

    Returns:
        float: Validated penalty as a Python float.

    Raises:
        ValueError: If `value` is boolean, non-numeric, non-finite, or negative.
    """
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError("'infeasibility_penalty' must be a finite non-negative float.")
    return float(value)


def _check_int_items(raw: list[object], field: str) -> list[int]:
    """Verify every element in `raw` is a non-boolean integer.

    Args:
        raw (list[object]): Materialized Python sequence elements.
        field (str): Field name for error messages.

    Returns:
        list[int]: Validated integer entries.

    Raises:
        ValueError: If any entry is boolean or non-integer.
    """
    out: list[int] = []
    for item in raw:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"'{field}' must contain integers, not bool or float.")
        out.append(int(item))
    return out


def _materialize_ints(values: Sequence[int] | np.ndarray, field: str) -> list[int]:
    """Convert an integer array-like input to a Python list while rejecting bools and floats.

    Args:
        values (Sequence[int] | np.ndarray): Input integer sequence or NumPy array.
        field (str): Field name for error messages.

    Returns:
        list[int]: Validated Python integers.

    Raises:
        ValueError: If `values` is not iterable or contains booleans or non-integers.
    """
    _validate_non_bool_sequence(values, field)
    if isinstance(values, np.ndarray):
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"'{field}' must have an integer dtype, got {values.dtype}.")
        return [int(item) for item in values.tolist()]
    try:
        raw: list[object] = list(values)
    except TypeError as error:
        raise ValueError(f"'{field}' must be a 1-D integer sequence.") from error
    return _check_int_items(raw, field)


def _check_int_bounds(values: list[int], field: str, upper_bound: int | None) -> None:
    """Validate non-negativity and integer range bounds.

    Args:
        values (list[int]): Materialized integer values.
        field (str): Field name for error messages.
        upper_bound (int | None): Optional strict exclusive upper bound.

    Raises:
        ValueError: If any entry is negative or exceeds the target integer limit.
    """
    limit = I64_LIMIT if upper_bound is None else upper_bound
    for index, item in enumerate(values):
        if item < 0:
            raise ValueError(f"'{field}' must be non-negative (index {index} is {item}).")
        if item >= limit:
            raise ValueError(f"'{field}[{index}]' = {item} must be below {limit}.")


def _coerce_int_array(
    values: Sequence[int] | np.ndarray,
    field: str,
    dtype: type[np.int64] | type[np.uint32],
    upper_bound: int | None = None,
) -> np.ndarray:
    """Validate and copy integers into a read-only NumPy array.

    Args:
        values (Sequence[int] | np.ndarray): Input integer sequence or NumPy array.
        field (str): Field name for error messages.
        dtype (type[np.int64] | type[np.uint32]): Target NumPy integer dtype.
        upper_bound (int | None): Optional strict exclusive upper bound.

    Returns:
        np.ndarray: Immutable 1-D NumPy array with the requested dtype.

    Raises:
        ValueError: If values fail integer type or range checks.
    """
    raw = _materialize_ints(values, field)
    _check_int_bounds(raw, field, upper_bound)
    array = np.array(raw, dtype=dtype)
    array.setflags(write=False)
    return array


def _check_float_items(raw: list[object], field: str) -> list[float]:
    """Verify every element in `raw` is a non-boolean real number.

    Args:
        raw (list[object]): Materialized Python sequence elements.
        field (str): Field name for error messages.

    Returns:
        list[float]: Materialized Python float values.

    Raises:
        ValueError: If any entry is boolean or non-numeric.
    """
    out: list[float] = []
    for item in raw:
        if isinstance(item, (bool, np.bool_)) or not isinstance(
            item, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"'{field}' must contain finite real numbers, not bool.")
        out.append(float(item))
    return out


def _materialize_floats(values: Sequence[float] | np.ndarray, field: str) -> list[float]:
    """Convert a real numeric array-like input to Python floats while rejecting booleans.

    Args:
        values (Sequence[float] | np.ndarray): Input float sequence or NumPy array.
        field (str): Field name for error messages.

    Returns:
        list[float]: Materialized float entries.

    Raises:
        ValueError: If `values` is not numeric or contains booleans.
    """
    _validate_non_bool_sequence(values, field)
    if isinstance(values, np.ndarray):
        if not (
            np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.floating)
        ):
            raise ValueError(f"'{field}' must have a real numeric dtype, got {values.dtype}.")
        return [float(item) for item in values.tolist()]
    try:
        raw: list[object] = list(values)
    except TypeError as error:
        raise ValueError(f"'{field}' must be a 1-D numeric sequence.") from error
    return _check_float_items(raw, field)


def _coerce_float_array(values: Sequence[float] | np.ndarray, field: str) -> np.ndarray:
    """Validate and copy finite non-negative numbers into a read-only float64 array.

    Args:
        values (Sequence[float] | np.ndarray): Input numeric sequence or NumPy array.
        field (str): Field name for error messages.

    Returns:
        np.ndarray: Immutable 1-D float64 NumPy array.

    Raises:
        ValueError: If entries are non-numeric, non-finite, or negative.
    """
    raw = _materialize_floats(values, field)
    for index, cost in enumerate(raw):
        if not math.isfinite(cost):
            raise ValueError(f"'{field}[{index}]' must be finite.")
        if cost < 0.0:
            raise ValueError(f"'{field}[{index}]' must be non-negative.")
    array = np.array(raw, dtype=np.float64)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True)
class DecoderData:
    """Immutable numeric arrays and CSR eligibility graph for declarative compilation.

    Responsibilities:
    - Own read-only copies of demands, capacities, CSR eligibility arrays, and costs.
    - Enforce structural and numerical invariants before Rust handoff.

    Attributes:
        demands (np.ndarray): Read-only 1-D `int64` demand array of length `entity_count`.
        capacities (np.ndarray): Read-only 1-D `int64` capacity array of length `resource_count`.
        eligibility_offsets (np.ndarray): Read-only 1-D `uint32` CSR row offsets.
        eligibility_ids (np.ndarray): Read-only 1-D `uint32` CSR candidate resource IDs.
        costs (np.ndarray): Read-only 1-D `float64` resource cost array.
    """

    demands: np.ndarray
    capacities: np.ndarray
    eligibility_offsets: np.ndarray
    eligibility_ids: np.ndarray
    costs: np.ndarray

    @classmethod
    def from_arrays(
        cls,
        *,
        demands: Sequence[int] | np.ndarray,
        capacities: Sequence[int] | np.ndarray,
        eligibility_offsets: Sequence[int] | np.ndarray,
        eligibility_ids: Sequence[int] | np.ndarray,
        costs: Sequence[float] | np.ndarray,
    ) -> DecoderData:
        """Validate, copy, and freeze numeric arrays for declarative compilation.

        Args:
            demands (Sequence[int] | np.ndarray): Non-negative integer demand per entity.
            capacities (Sequence[int] | np.ndarray): Non-negative integer capacity per resource.
            eligibility_offsets (Sequence[int] | np.ndarray): CSR offsets of length entities + 1.
            eligibility_ids (Sequence[int] | np.ndarray): CSR candidate resource indices.
            costs (Sequence[float] | np.ndarray): Non-negative finite cost per resource.

        Returns:
            DecoderData: Immutable container holding read-only numeric buffers.

        Raises:
            ValueError: If any input array fails domain, dtype, shape, or CSR validation.
        """
        demands_arr = _coerce_int_array(demands, "demands", np.int64)
        capacities_arr = _coerce_int_array(capacities, "capacities", np.int64)
        if demands_arr.size == 0 or capacities_arr.size == 0:
            raise ValueError("'demands' and 'capacities' must both be nonempty.")
        if demands_arr.size >= U32_LIMIT or capacities_arr.size >= U32_LIMIT:
            raise ValueError("Entity and resource counts must be below 2^32 - 1.")
        offsets_arr = _coerce_int_array(
            eligibility_offsets, "eligibility_offsets", np.uint32, U32_LIMIT
        )
        ids_arr = _coerce_int_array(
            eligibility_ids, "eligibility_ids", np.uint32, int(capacities_arr.size)
        )
        costs_arr = _coerce_float_array(costs, "costs")
        instance = cls(
            demands=demands_arr,
            capacities=capacities_arr,
            eligibility_offsets=offsets_arr,
            eligibility_ids=ids_arr,
            costs=costs_arr,
        )
        instance.validate()
        return instance

    @property
    def entity_count(self) -> int:
        """Return the number of entities.

        Returns:
            int: Positive entity count matching `demands`.
        """
        return int(self.demands.size)

    @property
    def resource_count(self) -> int:
        """Return the number of resources.

        Returns:
            int: Positive resource count matching `capacities`.
        """
        return int(self.capacities.size)

    def validate(self) -> None:
        """Validate dimensions, numeric domains, read-only flags, and CSR invariants.

        Raises:
            ValueError: If any structural or numeric constraint is violated.
        """
        if self.demands.size == 0 or self.capacities.size == 0:
            raise ValueError("'demands' and 'capacities' must both be nonempty.")
        if self.costs.size != self.capacities.size:
            raise ValueError("'costs' length must equal 'capacities' length.")
        if self.eligibility_offsets.size != self.demands.size + 1:
            raise ValueError("'eligibility_offsets' length must equal len(demands) + 1.")
        self._validate_domains()
        self._validate_csr()
        self._freeze_arrays()

    def _validate_domains(self) -> None:
        """Ensure array elements remain non-negative and costs remain finite.

        Raises:
            ValueError: If any array contains negative values or non-finite costs.
        """
        if bool(np.any(self.demands < 0)):
            raise ValueError("'demands' must be non-negative.")
        if bool(np.any(self.capacities < 0)):
            raise ValueError("'capacities' must be non-negative.")
        if not bool(np.all(np.isfinite(self.costs))) or bool(np.any(self.costs < 0.0)):
            raise ValueError("'costs' must contain finite non-negative values.")

    def _freeze_arrays(self) -> None:
        """Mark all owned buffers read-only if still writeable."""
        for array in (
            self.demands,
            self.capacities,
            self.eligibility_offsets,
            self.eligibility_ids,
            self.costs,
        ):
            if array.flags.writeable:
                array.setflags(write=False)

    def _validate_csr(self) -> None:
        """Validate CSR endpoint indices, monotonicity, and target bounds.

        Raises:
            ValueError: If CSR offsets or targets fail structural invariants.
        """
        if int(self.eligibility_offsets[0]) != 0:
            raise ValueError("'eligibility_offsets[0]' must be 0.")
        if int(self.eligibility_offsets[-1]) != int(self.eligibility_ids.size):
            raise ValueError("'eligibility_offsets[-1]' must equal len(eligibility_ids).")
        if self.eligibility_offsets.size > 1 and bool(
            np.any(self.eligibility_offsets[1:] < self.eligibility_offsets[:-1])
        ):
            raise ValueError("'eligibility_offsets' must be non-decreasing.")
        if self.eligibility_ids.size > 0 and int(np.max(self.eligibility_ids)) >= int(
            self.capacities.size
        ):
            raise ValueError("'eligibility_ids' entries must index valid resources.")

    def digest(self, infeasibility_penalty: float = DEFAULT_INFEASIBILITY_PENALTY) -> str:
        """Compute canonical SHA-256 hex digest matching the Slice 0 reference fixture.

        Args:
            infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.

        Returns:
            str: Lowercase hexadecimal SHA-256 digest.
        """
        payload = {
            "entity_count": self.entity_count,
            "resource_count": self.resource_count,
            "demands": [int(value) for value in self.demands.tolist()],
            "capacities": [int(value) for value in self.capacities.tolist()],
            "eligibility_offsets": [int(value) for value in self.eligibility_offsets.tolist()],
            "eligibility_targets": [int(value) for value in self.eligibility_ids.tolist()],
            "resource_costs": [float(value) for value in self.costs.tolist()],
            "infeasibility_penalty": float(infeasibility_penalty),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_native_dict(self, infeasibility_penalty: float) -> dict[str, object]:
        """Build the numeric buffer mapping transferred once to Rust via PyO3.

        Args:
            infeasibility_penalty (float): Non-negative finite infeasibility penalty.

        Returns:
            dict[str, object]: Typed buffer dictionary matching `CompiledDecoderProblem`.
        """
        return {
            "entity_count": self.entity_count,
            "resource_count": self.resource_count,
            "demands": self.demands,
            "capacities": self.capacities,
            "eligibility_offsets": self.eligibility_offsets,
            "eligibility_targets": self.eligibility_ids,
            "resource_costs": self.costs,
            "infeasibility_penalty": float(infeasibility_penalty),
        }
