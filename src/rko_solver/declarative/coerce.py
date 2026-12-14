"""Numeric, boolean-safe sequence coercers and extension merge helpers.

Objective:
- Centralize strict 1-D integer/float array validation, scalar penalty validation, and immutable
  named-extension dictionary merging shared across `tables.py` and `data.py`.

Technical approach:
- Reject booleans (`bool`, `np.bool_`) explicitly rather than coercing them to `0` or `1`.
- Copy and freeze every materialized NumPy buffer (`write=False`) inside validated bounds.

Flow (pseudocode):
1. Reject non-1D arrays, strings, bytes, and booleans via `validate_non_bool_sequence`.
2. Materialize integer/float items and verify inclusive range or finite non-negativity.
3. Merge named extension tables in `merge_named_entries` without shadowing primary slots.

Important criteria:
- Signed 64-bit bounds (`I64_MIN..I64_MAX`) and `u32` upper bounds are checked before copy.
- Every helper keeps shallow branching (`<= 7` cyclomatic complexity).

Inputs/Outputs:
- Input: Python sequences, NumPy arrays, scalar penalties, and extension mappings.
- Output: Validated Python scalars, immutable `np.ndarray`s, and merged `(name, value)` tuples.
"""

from __future__ import annotations

import math
import numpy as np
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence

U32_LIMIT = (1 << 32) - 1
I64_MAX = (1 << 63) - 1
I64_MIN = -(1 << 63)


def validate_non_bool_sequence(values: object, field: str) -> None:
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


def validate_penalty(value: object, field: str = "infeasibility_penalty") -> float:
    """Validate a finite non-negative scalar penalty value.

    Args:
        value (object): Candidate scalar penalty value.
        field (str): Field name for diagnostic error messages.

    Returns:
        float: Validated penalty as a Python float.

    Raises:
        ValueError: If `value` is boolean, non-numeric, non-finite, or negative.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"'{field}' must be a finite non-negative float.")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"'{field}' must be a finite non-negative float.")
    return scalar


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
    validate_non_bool_sequence(values, field)
    if isinstance(values, np.ndarray):
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"'{field}' must have an integer dtype, got {values.dtype}.")
        return [int(item) for item in values.tolist()]
    try:
        raw: list[object] = list(values)
    except TypeError as error:
        raise ValueError(f"'{field}' must be a 1-D integer sequence.") from error
    return _check_int_items(raw, field)


def _check_int_bounds(
    values: list[int],
    field: str,
    lower_bound: int,
    upper_bound: int,
) -> None:
    """Validate inclusive lower and inclusive upper bounds for integer elements.

    Args:
        values (list[int]): Materialized integer values.
        field (str): Field name for error messages.
        lower_bound (int): Minimum permitted integer value.
        upper_bound (int): Maximum permitted integer value.

    Raises:
        ValueError: If any entry falls outside `[lower_bound, upper_bound]`.
    """
    for index, item in enumerate(values):
        if item < lower_bound:
            raise ValueError(f"'{field}' must be >= {lower_bound} (index {index} is {item}).")
        if item > upper_bound:
            raise ValueError(f"'{field}[{index}]' = {item} must be <= {upper_bound}.")


def coerce_signed_int_array(values: Sequence[int] | np.ndarray, field: str) -> np.ndarray:
    """Validate and copy signed 64-bit integers into a read-only NumPy array.

    Args:
        values (Sequence[int] | np.ndarray): Input integer sequence or NumPy array.
        field (str): Field name for error messages.

    Returns:
        np.ndarray: Immutable 1-D `int64` NumPy array.

    Raises:
        ValueError: If values fail integer type or signed 64-bit range checks.
    """
    raw = _materialize_ints(values, field)
    _check_int_bounds(raw, field, I64_MIN, I64_MAX)
    array = np.array(raw, dtype=np.int64)
    array.setflags(write=False)
    return array


def coerce_nonneg_int_array(
    values: Sequence[int] | np.ndarray,
    field: str,
    dtype: type[np.int64] | type[np.uint32],
    upper_bound: int | None = None,
) -> np.ndarray:
    """Validate and copy non-negative integers into a read-only NumPy array.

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
    max_val = I64_MAX if upper_bound is None else upper_bound - 1
    _check_int_bounds(raw, field, 0, max_val)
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
    validate_non_bool_sequence(values, field)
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


def coerce_nonneg_float_array(values: Sequence[float] | np.ndarray, field: str) -> np.ndarray:
    """Validate and copy finite non-negative numbers into a read-only float64 array.

    Args:
        values (Sequence[float] | np.ndarray): Input numeric sequence or NumPy array.
        field (str): Field name for error messages.

    Returns:
        np.ndarray: Immutable 1-D `float64` NumPy array.

    Raises:
        ValueError: If entries are non-numeric, non-finite, or negative.
    """
    raw = _materialize_floats(values, field)
    for index, value in enumerate(raw):
        if not math.isfinite(value):
            raise ValueError(f"'{field}[{index}]' must be finite.")
        if value < 0.0:
            raise ValueError(f"'{field}[{index}]' must be non-negative.")
    array = np.array(raw, dtype=np.float64)
    array.setflags(write=False)
    return array


def merge_named_entries[T](
    existing: tuple[tuple[str, T], ...],
    updates: Mapping[str, object],
    reserved: frozenset[str],
    coerce_fn: Callable[[object, str], T],
) -> tuple[tuple[str, T], ...]:
    """Validate and merge named immutable entries onto an existing ordered pair tuple.

    Args:
        existing (tuple[tuple[str, T], ...]): Current immutable `(name, value)` pairs.
        updates (Mapping[str, object]): New or updated entries to attach.
        reserved (frozenset[str]): Reserved primary names that cannot be overridden.
        coerce_fn (Callable[[object, str], T]): Coercion and validation callback per value.

    Returns:
        tuple[tuple[str, T], ...]: Merged immutable tuple preserving deterministic order.

    Raises:
        ValueError: If `updates` is not a mapping or uses blank/reserved names.
    """
    if not isinstance(updates, Mapping):
        raise ValueError("Extension updates must be provided as a mapping.")
    merged = dict(existing)
    for raw_name, raw_value in updates.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Extension field name must be a nonempty string, got {raw_name!r}.")
        if raw_name in reserved:
            raise ValueError(f"Cannot override reserved primary field {raw_name!r}.")
        merged[raw_name] = coerce_fn(raw_value, raw_name)
    return tuple(merged.items())
