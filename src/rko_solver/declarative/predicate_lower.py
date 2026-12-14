"""Predicate validation and slot-indexed native lowering for declarative IR v2 plans.

Objective:
- Validate composable predicate atoms against bound `DecoderData` tables and operator context,
  then lower them into dense integer slot dictionaries consumed by PyO3.

Technical approach:
- Centralize validation and lowering rules inside `PredicateCompiler` using lookup tables for
  entity vs resource attributes so branches remain shallow and deterministic.
- Verify that static predicates appear only in `filter_candidates`, `same_attribute` appears
  only in `group_compatible`, and relation domains match the calling context.

Flow (pseudocode):
1. Construct `PredicateCompiler` from `DecoderData` slot maps and relations.
2. Validate each `AtomicPredicate` against attribute maps, relations, capacities, and intervals.
3. Lower each validated atom to its exact Rust `PredicateAtom` tag and dense buffer indices.

Important criteria:
- Zero runtime Python callbacks; unknown names or domain mismatches fail eagerly with `ValueError`.
- Cyclomatic complexity stays bounded per method via explicit subject/domain lookup tables.

Inputs/Outputs:
- Input: Sequence of `AtomicPredicate`, bound `DecoderData`, and `filter`/`group` context.
- Output: Validated predicate dictionaries suitable for `decoder_parse.rs`.
"""

from __future__ import annotations

from .data import DecoderData
from .predicates import VALID_COMPAT_MODES
from .predicates import AtomicPredicate
from .predicates import AttrEqPredicate
from .predicates import CapacityFitsPredicate
from .predicates import CompatiblePredicate
from .predicates import InSetPredicate
from .predicates import NoTimeConflictPredicate
from .predicates import SameAttrPredicate
from .predicates import check_non_bool_int
from .predicates import flatten_predicates
from .predicates import normalize_in_set_values
from .tables import RELATION_ENTITY_ENTITY
from .tables import RELATION_ENTITY_RESOURCE
from collections.abc import Sequence

_SUBJECT_SPECS = {
    "entity": ("entity_attributes", "entity_attr_eq_const", "entity_attr_in_set"),
    "resource": ("resource_attributes", "resource_attr_eq_const", "resource_attr_in_set"),
}


class PredicateCompiler:
    """Validate and lower atomic predicates against a bound `DecoderData` instance.

    Responsibilities:
    - Check predicate attribute, relation, capacity, and interval names against slot maps.
    - Lower each validated predicate node to dense PyO3-compatible native dictionaries.

    Attributes:
        maps (dict[str, dict[str, int]]): Dense slot lookup tables from `DecoderData`.
        relation_domains (dict[str, str]): Relation domain tag keyed by relation name.
    """

    def __init__(self, data: DecoderData) -> None:
        """Bind compiler lookup tables to `data`.

        Args:
            data (DecoderData): Validated declarative instance data.
        """
        self.maps = data.slot_maps()
        self.relation_domains = {name: rel.domain for name, rel in data.relations}

    def validate(self, atoms: Sequence[AtomicPredicate], context: str) -> None:
        """Validate all atomic predicates for either `filter` or `group` operator context.

        Args:
            atoms (Sequence[AtomicPredicate]): Flattened atomic predicates.
            context (str): Calling operator context (`filter` or `group`).

        Raises:
            ValueError: If any predicate violates context rules or references missing data.
        """
        for atom in atoms:
            self._validate_atom(atom, context)

    def _validate_atom(self, atom: AtomicPredicate, context: str) -> None:
        """Dispatch single-atom validation according to predicate variant.

        Args:
            atom (AtomicPredicate): Atomic predicate node.
            context (str): Calling operator context (`filter` or `group`).

        Raises:
            ValueError: If predicate validation fails.
        """
        if isinstance(atom, (AttrEqPredicate, InSetPredicate)):
            if context == "group":
                raise ValueError("Static attribute predicates belong in filter_candidates().")
            self._validate_static(atom)
            return
        if isinstance(atom, CompatiblePredicate):
            self._validate_compatible(atom, context)
            return
        if isinstance(atom, SameAttrPredicate):
            self._validate_same_attr(atom, context)
            return
        if isinstance(atom, CapacityFitsPredicate):
            self._validate_capacity_fits(atom)
            return
        self._validate_time_conflict(atom)

    def _validate_attr_name(self, subject: str, attr: str) -> None:
        """Verify `attr` exists in the attribute map for `subject` (`entity` or `resource`).

        Args:
            subject (str): Subject kind (`entity` or `resource`).
            attr (str): Attribute name to verify.

        Raises:
            ValueError: If `subject` or `attr` is invalid.
        """
        spec = _SUBJECT_SPECS.get(subject)
        if spec is None:
            raise ValueError(f"Unsupported predicate subject {subject!r}.")
        if attr not in self.maps[spec[0]]:
            raise ValueError(f"Unknown {subject} attribute {attr!r}.")

    def _validate_static(self, atom: AttrEqPredicate | InSetPredicate) -> None:
        """Validate static equality and set-membership predicates.

        Args:
            atom (AttrEqPredicate | InSetPredicate): Static predicate node.

        Raises:
            ValueError: If subject, attribute name, constant, or values fail checks.
        """
        if isinstance(atom, AttrEqPredicate) and atom.subject == "entity_resource":
            self._validate_attr_name("entity", atom.attr)
            if atom.resource_attr is None:
                raise ValueError("'entity_resource' equality predicate requires resource_attr.")
            self._validate_attr_name("resource", atom.resource_attr)
            return
        self._validate_attr_name(atom.subject, atom.attr)
        if isinstance(atom, AttrEqPredicate):
            check_non_bool_int(atom.value, "value")
        else:
            normalize_in_set_values(atom.values)

    def _validate_compatible(self, atom: CompatiblePredicate, context: str) -> None:
        """Validate relation name, mode, and `entity_resource` vs `entity_entity` domain.

        Args:
            atom (CompatiblePredicate): Compatibility predicate node.
            context (str): Calling operator context (`filter` or `group`).

        Raises:
            ValueError: If mode is unknown, relation is missing, or domain mismatches context.
        """
        if atom.mode not in VALID_COMPAT_MODES:
            raise ValueError(f"Unsupported compatibility mode {atom.mode!r}.")
        domain = self.relation_domains.get(atom.relation)
        if domain is None:
            raise ValueError(f"Unknown relation {atom.relation!r}.")
        expected = RELATION_ENTITY_RESOURCE if context == "filter" else RELATION_ENTITY_ENTITY
        if domain != expected:
            raise ValueError(
                f"Relation {atom.relation!r} domain {domain!r} is invalid in {context!r} context."
            )

    def _validate_same_attr(self, atom: SameAttrPredicate, context: str) -> None:
        """Validate group uniformity predicate and optional resource-only `when` guard.

        Args:
            atom (SameAttrPredicate): Group uniformity predicate node.
            context (str): Calling operator context (`filter` or `group`).

        Raises:
            ValueError: If used outside `group`, attribute is missing, or `when` is non-resource.
        """
        if context != "group":
            raise ValueError("same_attribute() predicate is valid only inside group_compatible().")
        self._validate_attr_name("entity", atom.attr)
        if atom.when is None:
            return
        for guard in flatten_predicates(atom.when):
            if (
                not isinstance(guard, (AttrEqPredicate, InSetPredicate))
                or guard.subject != "resource"
            ):
                raise ValueError(
                    "same_attribute(when=...) supports only resource attribute guards."
                )
            self._validate_static(guard)

    def _validate_capacity_fits(self, atom: CapacityFitsPredicate) -> None:
        """Validate capacity and demand buffer names referenced by `CapacityFitsPredicate`.

        Args:
            atom (CapacityFitsPredicate): Capacity predicate node.

        Raises:
            ValueError: If capacity buffer is missing or demand buffer is unsupported.
        """
        if atom.capacity not in self.maps["capacities"]:
            raise ValueError(f"Unknown capacity buffer {atom.capacity!r}.")
        if atom.demand != "demands":
            raise ValueError(f"Unsupported demand buffer {atom.demand!r}; expected 'demands'.")

    def _validate_time_conflict(self, atom: NoTimeConflictPredicate) -> None:
        """Validate interval table and optional owner attributes for time conflict checks.

        Args:
            atom (NoTimeConflictPredicate): Time conflict predicate node.

        Raises:
            ValueError: If interval table or owner attribute names are unknown.
        """
        if atom.intervals not in self.maps["intervals"]:
            raise ValueError(f"Unknown interval table {atom.intervals!r}.")
        if atom.owner is not None:
            self._validate_attr_name("entity", atom.owner)
        if atom.resource_owner is not None:
            self._validate_attr_name("resource", atom.resource_owner)

    def lower(self, atoms: Sequence[AtomicPredicate]) -> list[dict[str, object]]:
        """Lower validated atomic predicates into native PyO3 dictionaries.

        Args:
            atoms (Sequence[AtomicPredicate]): Validated flat atomic predicates.

        Returns:
            list[dict[str, object]]: Dense slot-indexed predicate dictionaries.
        """
        return [self._lower_atom(atom) for atom in atoms]

    def _lower_atom(self, atom: AtomicPredicate) -> dict[str, object]:
        """Lower one validated atomic predicate into its native dictionary representation.

        Args:
            atom (AtomicPredicate): Validated atomic predicate node.

        Returns:
            dict[str, object]: Native predicate dictionary.
        """
        if isinstance(atom, AttrEqPredicate):
            return self._lower_attr_eq(atom)
        if isinstance(atom, InSetPredicate):
            map_key, _, in_set_tag = _SUBJECT_SPECS[atom.subject]
            return {
                "kind": in_set_tag,
                "attr": self.maps[map_key][atom.attr],
                "values": list(atom.values),
            }
        if isinstance(atom, CompatiblePredicate):
            return self._lower_compatible(atom)
        return self._lower_dynamic_atom(atom)

    def _lower_attr_eq(self, atom: AttrEqPredicate) -> dict[str, object]:
        """Lower an equality predicate (`entity_resource` or constant comparison).

        Args:
            atom (AttrEqPredicate): Validated equality predicate node.

        Returns:
            dict[str, object]: Native equality predicate dictionary.
        """
        if atom.subject == "entity_resource":
            assert atom.resource_attr is not None
            return {
                "kind": "entity_resource_attr_eq",
                "entity_attr": self.maps["entity_attributes"][atom.attr],
                "resource_attr": self.maps["resource_attributes"][atom.resource_attr],
            }
        assert atom.value is not None
        map_key, eq_tag, _ = _SUBJECT_SPECS[atom.subject]
        return {"kind": eq_tag, "attr": self.maps[map_key][atom.attr], "value": int(atom.value)}

    def _lower_compatible(self, atom: CompatiblePredicate) -> dict[str, object]:
        """Lower a CSR compatibility predicate using its domain in `relation_domains`.

        Args:
            atom (CompatiblePredicate): Validated compatibility predicate node.

        Returns:
            dict[str, object]: Native compatibility predicate dictionary.
        """
        domain = self.relation_domains[atom.relation]
        tag = (
            "compatible_entity_resource"
            if domain == RELATION_ENTITY_RESOURCE
            else "compatible_entity_entity"
        )
        return {
            "kind": tag,
            "relation": self.maps["relations"][atom.relation],
            "forbid": atom.mode == "forbid",
        }

    def _lower_dynamic_atom(self, atom: AtomicPredicate) -> dict[str, object]:
        """Lower group uniformity, capacity fit, or interval conflict predicates.

        Args:
            atom (AtomicPredicate): Validated group or dynamic predicate node.

        Returns:
            dict[str, object]: Native dynamic predicate dictionary.
        """
        if isinstance(atom, SameAttrPredicate):
            guards = flatten_predicates(atom.when) if atom.when is not None else ()
            return {
                "kind": "same_entity_attr",
                "attr": self.maps["entity_attributes"][atom.attr],
                "resource_filter": [self._lower_atom(guard) for guard in guards],
            }
        if isinstance(atom, CapacityFitsPredicate):
            return {
                "kind": "capacity_fits",
                "capacity_buffer": self.maps["capacities"][atom.capacity],
            }
        assert isinstance(atom, NoTimeConflictPredicate)
        return self._lower_time_conflict(atom)

    def _lower_time_conflict(self, atom: NoTimeConflictPredicate) -> dict[str, object]:
        """Lower a `NoTimeConflictPredicate` with optional owner attribute slots.

        Args:
            atom (NoTimeConflictPredicate): Validated interval-conflict predicate node.

        Returns:
            dict[str, object]: Native `no_time_conflict` predicate dictionary.
        """
        entity_slot = self.maps["entity_attributes"][atom.owner] if atom.owner is not None else None
        resource_slot = (
            self.maps["resource_attributes"][atom.resource_owner]
            if atom.resource_owner is not None
            else None
        )
        return {
            "kind": "no_time_conflict",
            "interval_table": self.maps["intervals"][atom.intervals],
            "entity_owner_attr": entity_slot,
            "resource_owner_attr": resource_slot,
        }


def validate_predicate_atoms(
    atoms: Sequence[AtomicPredicate],
    data: DecoderData,
    context: str,
) -> None:
    """Validate flat atomic predicates against `data` for `filter` or `group` context.

    Args:
        atoms (Sequence[AtomicPredicate]): Flattened atomic predicates.
        data (DecoderData): Bound instance container.
        context (str): Calling operator context (`filter` or `group`).

    Raises:
        ValueError: If any predicate fails validation against `data`.
    """
    PredicateCompiler(data).validate(atoms, context)


def lower_predicate_atoms(
    atoms: Sequence[AtomicPredicate],
    data: DecoderData,
) -> list[dict[str, object]]:
    """Lower validated atomic predicates into native dictionaries indexed by `data` slots.

    Args:
        atoms (Sequence[AtomicPredicate]): Validated flat atomic predicates.
        data (DecoderData): Bound instance container.

    Returns:
        list[dict[str, object]]: Native predicate dictionaries consumed by `decoder_parse.rs`.
    """
    return PredicateCompiler(data).lower(atoms)
