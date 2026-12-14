"""Typed native predicate nodes, validation, and slot lowering for IR v2 decoders.

Objective:
- Represent composable equality/membership, CSR compatibility, capacity-fit, same-attribute,
  and interval conflict predicates validated and lowered cleanly into Rust `PredicateAtom`s.

Technical approach:
- Flatten `AllOfPredicate` conjunctions deterministically into atomic predicate tuples.
- Validate referenced attribute/relation/interval names against `DecoderData.slot_maps()` and
  verify context compatibility (`filter` vs `group`) before lowering.

Flow (pseudocode):
1. Construct typed predicate nodes via dataclass builders or `Decoder` helper methods.
2. Flatten `AllOfPredicate` trees with `flatten_predicates`.
3. Validate atoms against bound `DecoderData` and lower into dense integer slot dicts.

Important criteria:
- Zero Python callbacks or runtime closures; all predicates lower to typed IR v2 atoms.
- Unsupported contexts or missing attribute/relation names raise `ValueError`.

Inputs/Outputs:
- Input: Predicate dataclasses, `DecoderData`, and context (`filter` or `group`).
- Output: Validated predicate atoms and PyO3 native dictionaries.
"""

from __future__ import annotations

import numpy as np
from collections.abc import Sequence
from dataclasses import dataclass

VALID_COMPAT_MODES = ("allow", "forbid")


@dataclass(frozen=True, slots=True)
class AttrEqPredicate:
    """Typed equality predicate comparing attributes across entities/resources or constants.

    Responsibilities:
    - Represent `entity.attr == resource.attr`, `entity.attr == k`, or `resource.attr == k`.

    Attributes:
        subject (str): Subject kind (`entity`, `resource`, or `entity_resource`).
        attr (str): Primary attribute name (`entity` or `resource` attribute).
        value (int | None): Constant integer target when `subject` is `entity` or `resource`.
        resource_attr (str | None): Resource attribute name when `subject` is `entity_resource`.
    """

    subject: str
    attr: str
    value: int | None = None
    resource_attr: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize this equality predicate to a JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable predicate dictionary.
        """
        if self.subject == "entity_resource":
            return {
                "kind": "attr_eq",
                "entity_attr": self.attr,
                "resource_attr": self.resource_attr,
            }
        return {"kind": "eq", "subject": self.subject, "attr": self.attr, "value": self.value}


@dataclass(frozen=True, slots=True)
class InSetPredicate:
    """Typed membership predicate requiring an attribute value to belong to a constant set.

    Responsibilities:
    - Hold strictly sorted unique integer constants for `O(log n)` membership testing.

    Attributes:
        subject (str): Attribute domain (`entity` or `resource`).
        attr (str): Attribute column name.
        values (tuple[int, ...]): Sorted unique integer constants.
    """

    subject: str
    attr: str
    values: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize this membership predicate to a JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable predicate dictionary.
        """
        return {
            "kind": "in_set",
            "subject": self.subject,
            "attr": self.attr,
            "values": list(self.values),
        }


@dataclass(frozen=True, slots=True)
class CompatiblePredicate:
    """Typed CSR compatibility or exclusion predicate over a named `RelationCsr`.

    Responsibilities:
    - Express required membership (`allow`) or forbidden conflict (`forbid`) in a relation.

    Attributes:
        relation (str): Named relation in `DecoderData.relations`.
        mode (str): Matching mode (`allow` or `forbid`).
    """

    relation: str
    mode: str = "allow"

    def to_dict(self) -> dict[str, object]:
        """Serialize this compatibility predicate to a JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable predicate dictionary.
        """
        return {"kind": "compatible", "relation": self.relation, "mode": self.mode}


@dataclass(frozen=True, slots=True)
class SameAttrPredicate:
    """Group uniformity predicate requiring members to match on an entity attribute.

    Responsibilities:
    - Enforce `entity_attr[e] == entity_attr[group_head]` unconditionally or when `when` holds.

    Attributes:
        attr (str): Entity attribute name.
        when (Predicate | None): Optional resource-only static guard predicate.
    """

    attr: str
    when: Predicate | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize this group uniformity predicate to a JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable predicate dictionary.
        """
        payload: dict[str, object] = {"kind": "same_attribute", "attr": self.attr}
        if self.when is not None:
            payload["when"] = self.when.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class CapacityFitsPredicate:
    """Explicit hard capacity feasibility predicate bound to a named capacity buffer.

    Responsibilities:
    - Enforce `remaining[r] >= demand[e]` against the named capacity buffer.

    Attributes:
        capacity (str): Capacity buffer name (`capacities` or extra capacity key).
        demand (str): Entity demand buffer name (`demands`).
    """

    capacity: str = "capacities"
    demand: str = "demands"

    def to_dict(self) -> dict[str, object]:
        """Serialize this capacity predicate to a JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable predicate dictionary.
        """
        return {"kind": "capacity_fits", "capacity": self.capacity, "demand": self.demand}


@dataclass(frozen=True, slots=True)
class NoTimeConflictPredicate:
    """Non-overlapping interval conflict predicate over an `IntervalTable`.

    Responsibilities:
    - Prevent overlapping `[start, end)` intervals per entity owner and/or resource owner.

    Attributes:
        intervals (str): Named `IntervalTable` in `DecoderData.resource_intervals`.
        owner (str | None): Optional entity attribute identifying conflict owners.
        resource_owner (str | None): Optional resource attribute identifying shared hosts.
    """

    intervals: str
    owner: str | None = None
    resource_owner: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize this interval-conflict predicate to a JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable predicate dictionary.
        """
        return {
            "kind": "no_time_conflict",
            "intervals": self.intervals,
            "owner": self.owner,
            "resource_owner": self.resource_owner,
        }


@dataclass(frozen=True, slots=True)
class AllOfPredicate:
    """Conjunction combining two or more predicates with logical AND semantics.

    Responsibilities:
    - Compose multiple atomic or nested conjunction predicates cleanly.

    Attributes:
        predicates (tuple[Predicate, ...]): Nonempty tuple of child predicates.
    """

    predicates: tuple[Predicate, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize this conjunction predicate to a JSON-compatible dictionary.

        Returns:
            dict[str, object]: Inspectable predicate dictionary.
        """
        return {"kind": "all_of", "predicates": [item.to_dict() for item in self.predicates]}


Predicate = (
    AttrEqPredicate
    | InSetPredicate
    | CompatiblePredicate
    | SameAttrPredicate
    | CapacityFitsPredicate
    | NoTimeConflictPredicate
    | AllOfPredicate
)
AtomicPredicate = (
    AttrEqPredicate
    | InSetPredicate
    | CompatiblePredicate
    | SameAttrPredicate
    | CapacityFitsPredicate
    | NoTimeConflictPredicate
)


def check_non_bool_int(value: object, field: str) -> int:
    """Verify a scalar integer argument is not a boolean and return Python `int`.

    Args:
        value (object): Candidate scalar integer.
        field (str): Field name for diagnostic messages.

    Returns:
        int: Validated integer.

    Raises:
        ValueError: If `value` is a boolean or not an integer.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"'{field}' must be an integer, not bool or float.")
    return int(value)


def normalize_in_set_values(values: Sequence[int]) -> tuple[int, ...]:
    """Validate and sort non-boolean integer constants for `InSetPredicate`.

    Args:
        values (Sequence[int]): Candidate integer values.

    Returns:
        tuple[int, ...]: Nonempty strictly increasing tuple of integers.

    Raises:
        ValueError: If `values` is empty, non-iterable, or contains booleans/non-integers.
    """
    if isinstance(values, (str, bytes, bool, np.bool_)):
        raise ValueError("'values' must be a nonempty sequence of integers.")
    try:
        items = list(values)
    except TypeError as error:
        raise ValueError("'values' must be a nonempty sequence of integers.") from error
    if not items:
        raise ValueError("'values' must contain at least one integer.")
    cleaned = sorted({check_non_bool_int(item, "values") for item in items})
    return tuple(cleaned)


def flatten_predicates(predicate: Predicate) -> tuple[AtomicPredicate, ...]:
    """Flatten nested `AllOfPredicate` trees into an ordered tuple of atomic predicates.

    Args:
        predicate (Predicate): Root predicate expression.

    Returns:
        tuple[AtomicPredicate, ...]: Nonempty flat tuple of atomic predicates.

    Raises:
        ValueError: If an `AllOfPredicate` is empty or an unknown node appears.
    """
    if isinstance(predicate, AllOfPredicate):
        if not predicate.predicates:
            raise ValueError("'all_of' requires at least one predicate.")
        out: list[AtomicPredicate] = []
        for child in predicate.predicates:
            out.extend(flatten_predicates(child))
        return tuple(out)
    if isinstance(
        predicate,
        (
            AttrEqPredicate,
            InSetPredicate,
            CompatiblePredicate,
            SameAttrPredicate,
            CapacityFitsPredicate,
            NoTimeConflictPredicate,
        ),
    ):
        return (predicate,)
    raise ValueError(f"Unsupported predicate node {predicate!r}.")


class PredicateBuilderMixin:
    """Static predicate constructors mixed onto `Decoder` for fluent pipeline composition.

    Responsibilities:
    - Provide typed static factory methods for all supported IR v2 atomic and conjunction nodes.
    - Reject booleans and unsupported predicate subjects at construction time.
    """

    @staticmethod
    def attr_eq(entity_attr: str, resource_attr: str) -> AttrEqPredicate:
        """Construct an entity-attribute equals resource-attribute predicate.

        Args:
            entity_attr (str): Entity integer attribute name.
            resource_attr (str): Resource integer attribute name.

        Returns:
            AttrEqPredicate: Typed equality predicate.
        """
        return AttrEqPredicate(
            subject="entity_resource", attr=entity_attr, resource_attr=resource_attr
        )

    @staticmethod
    def eq(subject: str, attr: str, value: int) -> AttrEqPredicate:
        """Construct an equality predicate comparing an entity or resource attribute to a constant.

        Args:
            subject (str): Target domain (`entity` or `resource`).
            attr (str): Integer attribute column name.
            value (int): Non-boolean integer constant.

        Returns:
            AttrEqPredicate: Typed constant equality predicate.

        Raises:
            ValueError: If `subject` is unsupported or `value` is boolean/non-integer.
        """
        if subject not in ("entity", "resource"):
            raise ValueError(
                f"Unsupported eq subject {subject!r}; expected 'entity' or 'resource'."
            )
        return AttrEqPredicate(subject=subject, attr=attr, value=check_non_bool_int(value, "value"))

    @staticmethod
    def in_set(subject: str, attr: str, values: Sequence[int]) -> InSetPredicate:
        """Construct a constant membership predicate for an entity or resource attribute.

        Args:
            subject (str): Target domain (`entity` or `resource`).
            attr (str): Integer attribute column name.
            values (Sequence[int]): Nonempty integer membership set.

        Returns:
            InSetPredicate: Typed sorted-set membership predicate.

        Raises:
            ValueError: If `subject` is invalid or `values` is empty/non-integer.
        """
        if subject not in ("entity", "resource"):
            raise ValueError(
                f"Unsupported in_set subject {subject!r}; expected 'entity' or 'resource'."
            )
        return InSetPredicate(subject=subject, attr=attr, values=normalize_in_set_values(values))

    @staticmethod
    def compatible(relation: str, *, mode: str = "allow") -> CompatiblePredicate:
        """Construct a CSR compatibility (`allow`) or exclusion (`forbid`) predicate.

        Args:
            relation (str): Relation name registered on `DecoderData.with_relations`.
            mode (str): Matching policy (`allow` or `forbid`).

        Returns:
            CompatiblePredicate: Typed CSR relation predicate.
        """
        return CompatiblePredicate(relation=relation, mode=mode)

    @staticmethod
    def same_attribute(attr: str, *, when: Predicate | None = None) -> SameAttrPredicate:
        """Construct a group uniformity predicate requiring matching `attr` among members.

        Args:
            attr (str): Entity attribute column name checked against group head.
            when (Predicate | None): Optional resource-only static guard predicate.

        Returns:
            SameAttrPredicate: Typed uniformity predicate for `group_compatible`.
        """
        return SameAttrPredicate(attr=attr, when=when)

    @staticmethod
    def capacity_fits(
        capacity: str = "capacities", *, demand: str = "demands"
    ) -> CapacityFitsPredicate:
        """Construct an explicit hard capacity feasibility predicate.

        Args:
            capacity (str): Capacity buffer name (`capacities` or extra capacity buffer).
            demand (str): Entity demand buffer name (`demands`).

        Returns:
            CapacityFitsPredicate: Typed capacity-fit predicate.
        """
        return CapacityFitsPredicate(capacity=capacity, demand=demand)

    @staticmethod
    def no_time_conflict(
        intervals: str,
        *,
        owner: str | None = None,
        resource_owner: str | None = None,
    ) -> NoTimeConflictPredicate:
        """Construct a half-open interval overlap exclusion predicate.

        Args:
            intervals (str): Interval table name registered via `with_resource_intervals`.
            owner (str | None): Optional entity attribute partitioning conflict timelines.
            resource_owner (str | None): Optional resource host attribute sharing timelines.

        Returns:
            NoTimeConflictPredicate: Typed non-overlap predicate.
        """
        return NoTimeConflictPredicate(
            intervals=intervals, owner=owner, resource_owner=resource_owner
        )

    @staticmethod
    def all_of(*predicates: Predicate) -> AllOfPredicate:
        """Combine one or more predicates with logical AND semantics.

        Args:
            *predicates (Predicate): Nonempty predicate arguments to conjoin.

        Returns:
            AllOfPredicate: Conjunction predicate tree.

        Raises:
            ValueError: If fewer than one predicate is supplied.
        """
        if not predicates:
            raise ValueError("'all_of' requires at least one predicate.")
        return AllOfPredicate(predicates=tuple(predicates))
