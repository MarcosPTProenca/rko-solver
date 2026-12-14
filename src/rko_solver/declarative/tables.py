"""Immutable typed relation and interval tables with strict domain coercion.

Objective:
- Define `RelationCsr` and `IntervalTable` containers reused by `DecoderData` and native
  predicate lowering.

Technical approach:
- Reuse 1-D non-boolean integer coercers from `.coerce`.
- Enforce sorted strictly increasing CSR target rows and half-open interval ordering
  `0 <= start <= end`, freezing every buffer read-only.

Flow (pseudocode):
1. Construct `RelationCsr` via `from_csr()` or deduplicated `from_pairs()`.
2. Construct `IntervalTable` via `from_arrays()` and validate bounds against resource counts.
3. Expose deterministic `to_digest_dict()` and `to_native_dict()` views.

Important criteria:
- Booleans (`bool`, `np.bool_`) are rejected on all pair and scalar inputs.
- CSR targets per row remain strictly increasing and free of duplicate indices.

Inputs/Outputs:
- Input: Python sequences, NumPy arrays, or edge pair lists.
- Output: Frozen `RelationCsr` and `IntervalTable` instances.
"""

from __future__ import annotations

import numpy as np
from .coerce import U32_LIMIT
from .coerce import coerce_nonneg_float_array
from .coerce import coerce_nonneg_int_array
from .coerce import coerce_signed_int_array
from collections.abc import Sequence
from dataclasses import dataclass

RELATION_ENTITY_RESOURCE = "entity_resource"
RELATION_ENTITY_ENTITY = "entity_entity"
VALID_RELATION_DOMAINS = (RELATION_ENTITY_RESOURCE, RELATION_ENTITY_ENTITY)


def _check_pair_int(value: object) -> int:
    """Validate one relation pair coordinate is a non-boolean integer.

    Args:
        value (object): Candidate pair element.

    Returns:
        int: Integer coordinate value.

    Raises:
        ValueError: If `value` is a boolean or non-integer.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Relation pairs cannot contain boolean values.")
    if not isinstance(value, (int, np.integer)):
        raise ValueError("Relation pairs must contain integers.")
    return int(value)


def _check_pair_bounds(src: int, dst: int, row_count: int, symmetric: bool) -> None:
    """Verify `(src, dst)` lie within row/symmetric CSR bounds.

    Args:
        src (int): Source row index.
        dst (int): Target index.
        row_count (int): Number of source rows.
        symmetric (bool): Whether target must also stay below `row_count`.

    Raises:
        ValueError: If source or target indices violate bounds.
    """
    if src < 0 or src >= row_count or dst < 0:
        raise ValueError(f"Relation pair ({src}, {dst}) is out of bounds.")
    if symmetric and dst >= row_count:
        raise ValueError(f"Symmetric relation target {dst} exceeds row_count {row_count}.")


def _validate_pair_endpoints(pair: object, row_count: int, symmetric: bool) -> tuple[int, int]:
    """Validate one `(source, target)` index pair before CSR normalization.

    Args:
        pair (object): Candidate two-element integer tuple.
        row_count (int): Valid source row bound.
        symmetric (bool): When True, target also indexes `0..row_count`.

    Returns:
        tuple[int, int]: Validated `(source, target)` integers.

    Raises:
        ValueError: If `pair` is malformed, contains booleans, or exceeds bounds.
    """
    if not isinstance(pair, Sequence) or len(pair) != 2:
        raise ValueError("Each relation pair must be a 2-tuple (source, target).")
    src_int = _check_pair_int(pair[0])
    dst_int = _check_pair_int(pair[1])
    _check_pair_bounds(src_int, dst_int, row_count, symmetric)
    return src_int, dst_int


def _validate_from_pairs_header(domain: str, row_count: int, symmetric: bool) -> None:
    """Validate domain, symmetry flag, and row bound for `RelationCsr.from_pairs`.

    Args:
        domain (str): Relation domain (`entity_resource` or `entity_entity`).
        row_count (int): Positive number of source rows.
        symmetric (bool): Whether to mirror edges symmetrically.

    Raises:
        ValueError: If any header parameter is invalid.
    """
    if domain not in VALID_RELATION_DOMAINS:
        raise ValueError(f"Unsupported relation domain {domain!r}.")
    if symmetric and domain != RELATION_ENTITY_ENTITY:
        raise ValueError("symmetric=True is valid only for 'entity_entity' relations.")
    if type(row_count) is not int or row_count <= 0 or row_count >= U32_LIMIT:
        raise ValueError("'row_count' must be a positive integer below 2^32 - 1.")


@dataclass(frozen=True, slots=True)
class RelationCsr:
    """Immutable sorted CSR compatibility or exclusion relation table.

    Responsibilities:
    - Store domain (`entity_resource` or `entity_entity`) and read-only sorted CSR buffers.
    - Enforce CSR bounds, monotonicity, and strict per-row target sorting.

    Attributes:
        domain (str): Relation index domain (`entity_resource` or `entity_entity`).
        offsets (np.ndarray): Read-only `uint32` CSR row offsets.
        targets (np.ndarray): Read-only `uint32` sorted target indices per row.
    """

    domain: str
    offsets: np.ndarray
    targets: np.ndarray

    @classmethod
    def from_csr(
        cls,
        *,
        domain: str,
        offsets: Sequence[int] | np.ndarray,
        targets: Sequence[int] | np.ndarray,
    ) -> RelationCsr:
        """Construct and validate a `RelationCsr` from explicit CSR buffers.

        Args:
            domain (str): Relation domain (`entity_resource` or `entity_entity`).
            offsets (Sequence[int] | np.ndarray): CSR row offsets.
            targets (Sequence[int] | np.ndarray): Strictly sorted CSR target IDs per row.

        Returns:
            RelationCsr: Frozen relation container.

        Raises:
            ValueError: If domain or CSR arrays are invalid or unsorted.
        """
        if domain not in VALID_RELATION_DOMAINS:
            raise ValueError(f"Unsupported relation domain {domain!r}.")
        offsets_arr = coerce_nonneg_int_array(offsets, "relation_offsets", np.uint32, U32_LIMIT)
        targets_arr = coerce_nonneg_int_array(targets, "relation_targets", np.uint32, U32_LIMIT)
        rel = cls(domain=domain, offsets=offsets_arr, targets=targets_arr)
        rel._validate_csr_structure(None)
        return rel

    @classmethod
    def from_pairs(
        cls,
        *,
        domain: str,
        row_count: int,
        pairs: Sequence[tuple[int, int]],
        symmetric: bool = False,
    ) -> RelationCsr:
        """Normalize raw `(row, target)` pairs into a sorted deduplicated `RelationCsr`.

        Args:
            domain (str): Relation domain (`entity_resource` or `entity_entity`).
            row_count (int): Positive number of source rows.
            pairs (Sequence[tuple[int, int]]): Raw `(source, target)` edge pairs.
            symmetric (bool): Mirror `(target, source)` edges for `entity_entity` relations.

        Returns:
            RelationCsr: Frozen sorted CSR relation.

        Raises:
            ValueError: If domain, `row_count`, symmetry, or pair indices fail checks.
        """
        _validate_from_pairs_header(domain, row_count, symmetric)
        buckets: list[set[int]] = [set() for _ in range(row_count)]
        for pair in pairs:
            src, dst = _validate_pair_endpoints(pair, row_count, symmetric)
            buckets[src].add(dst)
            if symmetric:
                buckets[dst].add(src)
        offsets = [0]
        targets: list[int] = []
        for bucket in buckets:
            targets.extend(sorted(bucket))
            offsets.append(len(targets))
        return cls.from_csr(domain=domain, offsets=offsets, targets=targets)

    def _validate_csr_row(self, start: int, stop: int, target_limit: int | None) -> None:
        """Validate strict target sorting and optional bound for one CSR row.

        Args:
            start (int): Row slice start offset.
            stop (int): Row slice end offset.
            target_limit (int | None): Optional strict exclusive target index upper bound.

        Raises:
            ValueError: If offsets decrease, targets repeat/unsort, or target exceeds limit.
        """
        if start > stop:
            raise ValueError("'relation_offsets' must be non-decreasing.")
        row_targets = self.targets[start:stop]
        if row_targets.size > 1 and bool(np.any(row_targets[1:] <= row_targets[:-1])):
            raise ValueError("Relation CSR targets per row must be strictly increasing.")
        if target_limit is not None:
            self._check_row_limit(row_targets, target_limit)

    @staticmethod
    def _check_row_limit(row_targets: np.ndarray, target_limit: int) -> None:
        """Verify all targets in one row lie strictly below `target_limit`.

        Args:
            row_targets (np.ndarray): Sorted target ID slice for one row.
            target_limit (int): Strict exclusive upper bound.

        Raises:
            ValueError: If any target index reaches or exceeds `target_limit`.
        """
        if row_targets.size > 0 and int(np.max(row_targets)) >= target_limit:
            raise ValueError(f"Relation target index exceeds domain limit {target_limit}.")

    def _validate_csr_structure(self, target_limit: int | None) -> None:
        """Validate CSR offsets, monotonicity, per-row strict sorting, and optional target bound.

        Args:
            target_limit (int | None): Optional strict exclusive target index upper bound.

        Raises:
            ValueError: If CSR structure or sorting invariants fail.
        """
        if self.offsets.size == 0 or int(self.offsets[0]) != 0:
            raise ValueError("'relation_offsets[0]' must be 0.")
        if int(self.offsets[-1]) != int(self.targets.size):
            raise ValueError("'relation_offsets[-1]' must equal len(relation_targets).")
        for row in range(int(self.offsets.size) - 1):
            self._validate_csr_row(int(self.offsets[row]), int(self.offsets[row + 1]), target_limit)

    def validate(self, entity_count: int, resource_count: int) -> None:
        """Validate relation dimensions and domain bounds against `DecoderData` counts.

        Args:
            entity_count (int): Number of entities in the instance.
            resource_count (int): Number of resources in the instance.

        Raises:
            ValueError: If domain, offset count, or target indices violate instance bounds.
        """
        if self.domain not in VALID_RELATION_DOMAINS:
            raise ValueError(f"Unsupported relation domain {self.domain!r}.")
        if self.offsets.size != entity_count + 1:
            raise ValueError("'relation_offsets' length must equal entity_count + 1.")
        target_limit = resource_count if self.domain == RELATION_ENTITY_RESOURCE else entity_count
        self._validate_csr_structure(target_limit)
        for array in (self.offsets, self.targets):
            if array.flags.writeable:
                array.setflags(write=False)

    def to_digest_dict(self) -> dict[str, object]:
        """Serialize relation buffers for canonical SHA-256 digest computation.

        Returns:
            dict[str, object]: JSON-compatible dictionary of relation domain and arrays.
        """
        return {
            "domain": self.domain,
            "offsets": [int(item) for item in self.offsets.tolist()],
            "targets": [int(item) for item in self.targets.tolist()],
        }

    def to_native_dict(self) -> dict[str, object]:
        """Build the relation buffer dictionary transferred once to Rust via PyO3.

        Returns:
            dict[str, object]: Native dictionary accepted by `CompiledDecoderProblem`.
        """
        return {"domain": self.domain, "offsets": self.offsets, "targets": self.targets}


@dataclass(frozen=True, slots=True)
class IntervalTable:
    """Immutable per-resource half-open interval table `[start, end)`.

    Responsibilities:
    - Own read-only `int64` `starts` and `ends` buffers per resource.
    - Enforce `0 <= starts[r] <= ends[r]` across all resources.

    Attributes:
        starts (np.ndarray): Read-only 1-D `int64` interval start array.
        ends (np.ndarray): Read-only 1-D `int64` interval end array.
    """

    starts: np.ndarray
    ends: np.ndarray

    @classmethod
    def from_arrays(
        cls,
        *,
        starts: Sequence[int] | np.ndarray,
        ends: Sequence[int] | np.ndarray,
    ) -> IntervalTable:
        """Validate, copy, and freeze aligned resource interval start and end arrays.

        Args:
            starts (Sequence[int] | np.ndarray): Non-negative integer interval starts.
            ends (Sequence[int] | np.ndarray): Integer interval ends `>= starts`.

        Returns:
            IntervalTable: Immutable validated interval table.

        Raises:
            ValueError: If lengths mismatch, starts are negative, or `end < start`.
        """
        starts_arr = coerce_nonneg_int_array(starts, "interval_starts", np.int64)
        ends_arr = coerce_nonneg_int_array(ends, "interval_ends", np.int64)
        if starts_arr.size == 0 or starts_arr.size != ends_arr.size:
            raise ValueError("'starts' and 'ends' must be nonempty and of equal length.")
        table = cls(starts=starts_arr, ends=ends_arr)
        table.validate(int(starts_arr.size))
        return table

    def validate(self, resource_count: int) -> None:
        """Validate interval lengths, non-negativity, and `starts <= ends`.

        Args:
            resource_count (int): Number of resources in the bound instance.

        Raises:
            ValueError: If lengths mismatch `resource_count` or any `end < start`.
        """
        if self.starts.size != resource_count or self.ends.size != resource_count:
            raise ValueError("'starts' and 'ends' lengths must equal resource_count.")
        if bool(np.any(self.starts < 0)):
            raise ValueError("'interval_starts' must be non-negative.")
        if bool(np.any(self.ends < self.starts)):
            raise ValueError("Interval 'ends' must be >= 'starts' for every resource.")
        for array in (self.starts, self.ends):
            if array.flags.writeable:
                array.setflags(write=False)

    def to_digest_dict(self) -> dict[str, object]:
        """Serialize interval arrays for canonical SHA-256 digest computation.

        Returns:
            dict[str, object]: JSON-compatible interval dictionary.
        """
        return {
            "starts": [int(item) for item in self.starts.tolist()],
            "ends": [int(item) for item in self.ends.tolist()],
        }

    def to_native_dict(self) -> dict[str, object]:
        """Build the interval buffer dictionary transferred once to Rust via PyO3.

        Returns:
            dict[str, object]: Native dictionary accepted by `CompiledDecoderProblem`.
        """
        return {"starts": self.starts, "ends": self.ends}


def coerce_relation_entry(value: object, field: str) -> RelationCsr:
    """Verify a relation mapping entry is an immutable `RelationCsr`.

    Args:
        value (object): Caller-provided value.
        field (str): Extension field name for diagnostic messages.

    Returns:
        RelationCsr: Validated `RelationCsr` container.

    Raises:
        ValueError: If `value` is not a `RelationCsr`.
    """
    if not isinstance(value, RelationCsr):
        raise ValueError(f"Relation '{field}' must be a RelationCsr instance.")
    return value


def coerce_interval_entry(value: object, field: str) -> IntervalTable:
    """Verify an interval mapping entry is an immutable `IntervalTable`.

    Args:
        value (object): Caller-provided value.
        field (str): Extension field name for diagnostic messages.

    Returns:
        IntervalTable: Validated `IntervalTable` container.

    Raises:
        ValueError: If `value` is not an `IntervalTable`.
    """
    if not isinstance(value, IntervalTable):
        raise ValueError(f"Interval table '{field}' must be an IntervalTable instance.")
    return value


def coerce_numeric_col(kind: str, value: object, field: str) -> np.ndarray:
    """Validate and freeze a 1-D Slice 2 attribute, capacity, or cost array.

    Args:
        kind (str): Numeric array category (`signed`, `cap`, or `cost`).
        value (object): Caller-provided 1-D sequence or array.
        field (str): Extension field name for diagnostic messages.

    Returns:
        np.ndarray: Immutable validated NumPy buffer.

    Raises:
        ValueError: If `value` is not 1-D numeric or violates signed/nonneg constraints.
    """
    if not isinstance(value, (Sequence, np.ndarray)):
        raise ValueError(f"'{field}' must be a 1-D sequence or NumPy array.")
    if kind == "signed":
        return coerce_signed_int_array(value, field)
    if kind == "cap":
        return coerce_nonneg_int_array(value, field, np.int64)
    return coerce_nonneg_float_array(value, field)
