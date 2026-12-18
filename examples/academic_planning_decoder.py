"""Reduced academic class-planning decoder built from domain-neutral Slice 2 primitives.

Objective:
- Demonstrate a realistic multi-constraint class-planning instance solved natively via
  `Decoder` IR v2, paired with an independent pure-Python reference oracle and an explicit
  constraint support matrix against `class_planning (2).ipynb`.

Technical approach:
- Build immutable `DecoderData` carrying cohort demands, offer capacities, attribute columns,
  CSR `campus_eligibility` and symmetric `brand_exclusion` relations, and half-open time slots.
- Compose `sort -> filter_candidates -> group_compatible -> split_by_capacity -> reduce_cost`
  using `CostSpec(mode="composite", ...)` so shared offer hours are never double-counted.
- Validate decoded outputs against `AcademicReferenceOracle` across feasible, conflicting,
  excluded, and tied random-key vectors, then solve with `RKO(..., engine="rust")`.

Flow (pseudocode):
1. Construct the reduced 6-cohort x 7-offer `AcademicFixture` dataset and build its `Decoder`.
2. Verify native `CompiledProgram.decode()` parity against `reference_decode_academic()`.
3. Run `RKO(..., engine="rust")` and verify optimal decoded output against the oracle.

Important criteria:
- This example is a reduced single-period fixture and does NOT claim full notebook CP-SAT parity;
  see `NOTEBOOK_SUPPORT_MATRIX` for `supported`, `partial`, and `unsupported` features.

Inputs/Outputs:
- Input: Reduced fixture parameters and optional `--max-evaluations`/`--time-limit` CLI flags.
- Output: Verified parity assertions and JSON optimization summary.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from rko_solver import RKO
from rko_solver import CompiledProgram
from rko_solver import CostSpec
from rko_solver import DecodedAssignment
from rko_solver import Decoder
from rko_solver import DecoderData
from rko_solver import GroupConfig
from rko_solver import IntervalTable
from rko_solver import RelationCsr

NOTEBOOK_SUPPORT_MATRIX: dict[str, str] = {
    "cohort_content_matching": "supported: attr_eq('content', 'content') filter",
    "open_offer_and_modality_filter": "supported: eq/in_set resource filter",
    "campus_eligibility_csr": "supported: compatible('campus_eligibility', mode='allow')",
    "brand_pairwise_exclusion": "supported: symmetric EntityEntity RelationCsr forbid",
    "in_person_campus_uniformity": "supported: same_attribute('campus', when=modality==1)",
    "sync_and_in_person_shift_uniformity": "supported: same_attribute('shift', when=modality<3)",
    "weekly_slot_time_conflict": "supported: no_time_conflict('weekly_slots', owner='cohort')",
    "classroom_and_group_limits": "supported: group_compatible capacity + max_groups",
    "breakout_subroom_capacity_split": "supported: split_by_capacity sub_capacity + max_splits",
    "non_double_counted_shared_hours": "supported: CostSpec(mode='composite')",
    "multi_level_join_penalty_ladder": "partial: single-guard SameAttr vs 5-level theta ladder",
    "break_floor_ceiling_and_beta_overrides": "partial: per-split activation vs A'/beta rules",
    "soft_capacity_override_toggle": "partial: global soft overflow vs classroom force flag",
    "multi_period_horizon_and_windows": "supported: PeriodHorizon virtual resources (fixture K=1)",
    "cross_period_content_precedence": "unsupported: PeriodHorizon has no period ordering rule",
    "dynamic_multipass_priority_resorting": "unsupported: static key order; ngc/hd deferred",
    "in_person_modality_ratio_rho": "unsupported: aggregate modality ratio constraint deferred",
    "minimum_cohort_hours_H": "unsupported: post-allocation lower bound penalty H[c] deferred",
}

ENTITY_COUNT = 6
RESOURCE_COUNT = 7
INFEASIBILITY_PENALTY = 1000.0
CAPACITY_VIOLATION_PENALTY = 250.0
_GroupLists = tuple[list[int], list[list[int]], list[int]]
_AssignVecs = tuple[list[int], list[int], list[int]]
_GroupStats = tuple[list[int], list[int], int]
_SlotsMap = dict[int, list[tuple[int, int]]]


@dataclass(frozen=True, slots=True)
class AcademicFixture:
    """Reduced 6-cohort x 7-offer academic planning dataset and generic buffer tables.

    Responsibilities:
    - Hold canonical cohort/offer vectors and construct immutable `DecoderData`.

    Attributes:
        demands (tuple[int, ...]): Student count per cohort request.
        capacities (tuple[int, ...]): Primary classroom capacity per offer.
        sub_capacities (tuple[int, ...]): Breakout sub-room capacity per offer.
        max_groups (tuple[int, ...]): Maximum simultaneous groups per offer.
        max_splits (tuple[int, ...]): Maximum breakout splits per group.
        cohort_content (tuple[int, ...]): Requested content ID per cohort.
        cohort_campus (tuple[int, ...]): Home campus ID per cohort.
        cohort_shift (tuple[int, ...]): Academic shift ID per cohort.
        cohort_group (tuple[int, ...]): Student cohort timeline owner per entity.
        offer_content (tuple[int, ...]): Content ID supplied per offer.
        open_status (tuple[int, ...]): Open (`1`) or closed (`0`) status per offer.
        modality (tuple[int, ...]): Modality per offer (`1`=in-person, `2`=sync, `3`=async).
        slot_starts (tuple[int, ...]): Half-open time slot start offset per offer.
        slot_ends (tuple[int, ...]): Half-open time slot end offset (`start==end` free).
        campus_edges (tuple[tuple[int, tuple[int, ...]], ...]): Allowed offers per cohort.
        brand_pairs (tuple[tuple[int, int], ...]): Mutually exclusive `(cohort, cohort)` pairs.
        material_costs (tuple[float, ...]): Per-assigned-entity material cost per offer.
        offer_hours (tuple[float, ...]): Once-per-group instructor hours per offer.
        lab_hours (tuple[float, ...]): Once-per-split room hours per offer.
    """

    demands: tuple[int, ...] = (4, 4, 3, 4, 3, 2)
    capacities: tuple[int, ...] = (8, 8, 10, 8, 8, 6, 10)
    sub_capacities: tuple[int, ...] = (5, 5, 10, 5, 5, 4, 10)
    max_groups: tuple[int, ...] = (2, 1, 1, 1, 2, 1, 1)
    max_splits: tuple[int, ...] = (2, 2, 1, 2, 2, 2, 1)
    cohort_content: tuple[int, ...] = (100, 100, 200, 200, 100, 300)
    cohort_campus: tuple[int, ...] = (1, 1, 1, 2, 1, 1)
    cohort_shift: tuple[int, ...] = (10, 20, 10, 20, 10, 10)
    cohort_group: tuple[int, ...] = (0, 1, 0, 2, 3, 4)
    offer_content: tuple[int, ...] = (100, 100, 100, 200, 200, 300, 300)
    open_status: tuple[int, ...] = (1, 1, 1, 1, 1, 1, 0)
    modality: tuple[int, ...] = (1, 2, 3, 1, 1, 1, 1)
    slot_starts: tuple[int, ...] = (0, 0, 0, 0, 2, 4, 0)
    slot_ends: tuple[int, ...] = (2, 2, 0, 2, 4, 6, 2)
    campus_edges: tuple[tuple[int, tuple[int, ...]], ...] = (
        (0, (0, 1, 2)),
        (1, (0, 1, 2)),
        (2, (3, 4)),
        (3, (3, 4)),
        (4, (0, 2)),
        (5, (5, 6)),
    )
    brand_pairs: tuple[tuple[int, int], ...] = ((0, 4),)
    material_costs: tuple[float, ...] = (1.0, 2.0, 3.0, 1.5, 2.5, 1.0, 0.1)
    offer_hours: tuple[float, ...] = (10.0, 12.0, 6.0, 10.0, 11.0, 8.0, 1.0)
    lab_hours: tuple[float, ...] = (3.0, 4.0, 1.0, 3.0, 3.5, 2.0, 1.0)

    def to_decoder_data(self) -> DecoderData:
        """Materialize immutable `DecoderData` with attributes, relations, and intervals.

        Returns:
            DecoderData: Validated Slice 2 instance container.
        """
        f = self
        offsets = [idx * RESOURCE_COUNT for idx in range(ENTITY_COUNT + 1)]
        ids = list(range(RESOURCE_COUNT)) * ENTITY_COUNT
        campus_pairs = [(ent, res) for ent, offers in f.campus_edges for res in offers]
        base = DecoderData.from_arrays(
            demands=f.demands,
            capacities=f.capacities,
            eligibility_offsets=offsets,
            eligibility_ids=ids,
            costs=f.material_costs,
        )
        ent_attrs = {
            "content": f.cohort_content,
            "campus": f.cohort_campus,
            "shift": f.cohort_shift,
            "cohort_group": f.cohort_group,
        }
        res_attrs = {
            "content": f.offer_content,
            "open_status": f.open_status,
            "modality": f.modality,
        }
        caps = {
            "max_offer_groups": f.max_groups,
            "subroom_capacities": f.sub_capacities,
            "max_subrooms": f.max_splits,
        }
        costs = {
            "student_material_cost": f.material_costs,
            "offer_hours": f.offer_hours,
            "lab_room_hours": f.lab_hours,
        }
        rels = {
            "campus_eligibility": RelationCsr.from_pairs(
                domain="entity_resource", row_count=ENTITY_COUNT, pairs=campus_pairs
            ),
            "brand_exclusion": RelationCsr.from_pairs(
                domain="entity_entity", row_count=ENTITY_COUNT, pairs=f.brand_pairs, symmetric=True
            ),
        }
        slots = {"weekly_slots": IntervalTable.from_arrays(starts=f.slot_starts, ends=f.slot_ends)}
        return (
            base.with_entity_attributes(ent_attrs)
            .with_resource_attributes(res_attrs)
            .with_resource_capacities(caps)
            .with_resource_costs(costs)
            .with_relations(rels)
            .with_resource_intervals(slots)
        )


def build_academic_decoder() -> Decoder:
    """Construct the declarative IR v2 decoder pipeline over domain-neutral primitives.

    Returns:
        Decoder: Minimized declarative decoder ready to compile with `AcademicFixture`.
    """
    d = Decoder.define(key_layout={"entity_priority": ENTITY_COUNT})
    order = d.sort("entities", by=d.keys("entity_priority"))
    filtered = d.filter_candidates(
        d.all_of(
            d.attr_eq("content", "content"),
            d.eq("resource", "open_status", 1),
            d.in_set("resource", "modality", (1, 2, 3)),
            d.compatible("campus_eligibility", mode="allow"),
        )
    )
    grouped = d.group_compatible(
        order,
        candidates=filtered,
        predicate=d.all_of(
            d.compatible("brand_exclusion", mode="forbid"),
            d.same_attribute("campus", when=d.eq("resource", "modality", 1)),
            d.same_attribute("shift", when=d.in_set("resource", "modality", (1, 2))),
            d.no_time_conflict("weekly_slots", owner="cohort_group"),
        ),
        config=GroupConfig(capacity="capacities", max_groups="max_offer_groups"),
    )
    splits = d.split_by_capacity(
        grouped, sub_capacity="subroom_capacities", max_splits="max_subrooms"
    )
    return d.minimize(
        d.reduce_cost(
            splits,
            CostSpec(
                mode="composite",
                per_assignment="student_material_cost",
                activation="offer_hours",
                split_activation="lab_room_hours",
                infeasibility_penalty=INFEASIBILITY_PENALTY,
                capacity_violation_penalty=CAPACITY_VIOLATION_PENALTY,
            ),
        )
    )


class AcademicReferenceOracle:
    """Independent pure-Python reference decoder verifying declared Slice 2 semantics.

    Responsibilities:
    - Execute sorting, filtering, compatible grouping, sub-room splitting, and separated
      composite costing without calling `rko_solver.declarative`.

    Attributes:
        fixture (AcademicFixture): Reduced academic planning fixture parameters.
    """

    def __init__(self, fixture: AcademicFixture) -> None:
        """Bind oracle and precompute lookup sets from an immutable `AcademicFixture`.

        Args:
            fixture (AcademicFixture): Academic planning dataset.
        """
        self.fixture = fixture
        self._allowed: list[set[int]] = [set() for _ in range(ENTITY_COUNT)]
        for ent, offers in fixture.campus_edges:
            self._allowed[ent].update(offers)
        self._excluded: list[set[int]] = [set() for _ in range(ENTITY_COUNT)]
        for left, right in fixture.brand_pairs:
            self._excluded[left].add(right)
            self._excluded[right].add(left)

    def _filtered_candidates(self, entity: int) -> list[int]:
        """Return eligible resource indices in CSR order for `entity`.

        Args:
            entity (int): Entity index in `0..ENTITY_COUNT`.

        Returns:
            list[int]: Filtered ascending resource indices.
        """
        content = self.fixture.cohort_content[entity]
        return [
            res
            for res in range(RESOURCE_COUNT)
            if res in self._allowed[entity]
            and self.fixture.open_status[res] == 1
            and self.fixture.offer_content[res] == content
            and self.fixture.modality[res] in (1, 2, 3)
        ]

    def _has_time_conflict(self, entity: int, res: int, owner_slots: _SlotsMap) -> bool:
        """Check whether `[slot_start, slot_end)` overlaps existing slots for `cohort_group`.

        Args:
            entity (int): Candidate entity index.
            res (int): Candidate resource index.
            owner_slots (dict[int, list[tuple[int, int]]]): Recorded intervals per owner.

        Returns:
            bool: True on non-empty half-open interval overlap.
        """
        start, end = self.fixture.slot_starts[res], self.fixture.slot_ends[res]
        if start == end:
            return False
        owner = self.fixture.cohort_group[entity]
        return any(max(start, prev_s) < min(end, prev_e) for prev_s, prev_e in owner_slots[owner])

    def _group_accepts(self, entity: int, res: int, members: list[int], load: int) -> bool:
        """Verify capacity, brand exclusion, and modality-guarded attribute uniformity.

        Args:
            entity (int): Candidate entity index.
            res (int): Backing resource index of existing group.
            members (list[int]): Ordered entity members already in the group.
            load (int): Current demand sum in the group.

        Returns:
            bool: True when `entity` fits all constraints in this existing group.
        """
        if load + self.fixture.demands[entity] > self.fixture.capacities[res]:
            return False
        if any(member in self._excluded[entity] for member in members):
            return False
        return self._uniformity_ok(entity, res, members[0])

    def _uniformity_ok(self, entity: int, res: int, head: int) -> bool:
        """Check campus uniformity for in-person and shift uniformity for live offers.

        Args:
            entity (int): Candidate entity index.
            res (int): Backing resource index.
            head (int): Representative first entity of the group.

        Returns:
            bool: True when modality-guarded attribute equality holds.
        """
        mod = self.fixture.modality[res]
        if mod == 1 and self.fixture.cohort_campus[entity] != self.fixture.cohort_campus[head]:
            return False
        if mod in (1, 2) and self.fixture.cohort_shift[entity] != self.fixture.cohort_shift[head]:
            return False
        return True

    def _split_one_group(
        self, res: int, members: list[int], split_loads: list[int], split_assign: list[int]
    ) -> None:
        """Partition one active group across sub-room capacity splits.

        Args:
            res (int): Backing resource index of this group.
            members (list[int]): Ordered member entity indices.
            split_loads (list[int]): Global accumulated load per split sub-group.
            split_assign (list[int]): Output split index per entity.
        """
        cap, limit = self.fixture.sub_capacities[res], self.fixture.max_splits[res]
        local_splits: list[int] = []
        for entity in members:
            demand = self.fixture.demands[entity]
            chosen = next((s for s in local_splits if split_loads[s] + demand <= cap), None)
            if chosen is None and len(local_splits) < limit:
                chosen = len(split_loads)
                split_loads.append(0)
                local_splits.append(chosen)
            if chosen is None:
                chosen = min(local_splits, key=lambda idx: split_loads[idx])
            split_loads[chosen] += demand
            split_assign[entity] = chosen

    def _try_existing_group(self, entity: int, res: int, groups: _GroupLists) -> int | None:
        """Find first compatible existing group on `res` and append `entity` if found.

        Args:
            entity (int): Candidate entity index.
            res (int): Resource index under consideration.
            groups (_GroupLists): `(res, members, loads)`.

        Returns:
            int | None: Group index when matched, else None.
        """
        group_res, group_members, group_loads = groups
        for g_idx, g_r in enumerate(group_res):
            if g_r == res and self._group_accepts(
                entity, res, group_members[g_idx], group_loads[g_idx]
            ):
                group_members[g_idx].append(entity)
                group_loads[g_idx] += self.fixture.demands[entity]
                return g_idx
        return None

    def _try_open_group(self, entity: int, res: int, groups: _GroupLists) -> int | None:
        """Open a fresh group on `res` for `entity` if `max_groups` and capacity allow.

        Args:
            entity (int): Candidate entity index.
            res (int): Resource index under consideration.
            groups (_GroupLists): `(res, members, loads)`.

        Returns:
            int | None: Newly opened group index, or None when capped/over-capacity.
        """
        group_res, group_members, group_loads = groups
        opened = sum(1 for item in group_res if item == res)
        if (
            opened >= self.fixture.max_groups[res]
            or self.fixture.demands[entity] > self.fixture.capacities[res]
        ):
            return None
        group_res.append(res)
        group_members.append([entity])
        group_loads.append(self.fixture.demands[entity])
        return len(group_res) - 1

    def _place_in_groups(
        self, entity: int, groups: _GroupLists, owner_slots: _SlotsMap
    ) -> tuple[int, int] | None:
        """Try joining an existing compatible group or opening a new group on eligible offers.

        Args:
            entity (int): Current entity index in key order.
            groups (_GroupLists): `(res, members, loads)`.
            owner_slots (_SlotsMap): Recorded intervals per owner.

        Returns:
            tuple[int, int] | None: `(res, group_id)` if placed cleanly, else None.
        """
        for res in self._filtered_candidates(entity):
            if self._has_time_conflict(entity, res, owner_slots):
                continue
            existing = self._try_existing_group(entity, res, groups)
            if existing is not None:
                return res, existing
            opened = self._try_open_group(entity, res, groups)
            if opened is not None:
                return res, opened
        return None

    def decode(self, keys: Sequence[float]) -> DecodedAssignment:
        """Decode `keys` independently and return full witness matching `CompiledProgram.decode`.

        Args:
            keys (Sequence[float]): Coordinate vector of length `ENTITY_COUNT`.

        Returns:
            DecodedAssignment: Independent oracle decoded assignment and score breakdown.
        """
        order = tuple(sorted(range(ENTITY_COUNT), key=lambda idx: (float(keys[idx]), idx)))
        assign = [-1] * ENTITY_COUNT
        group_assign = [-1] * ENTITY_COUNT
        group_res: list[int] = []
        group_members: list[list[int]] = []
        group_loads: list[int] = []
        owner_slots: dict[int, list[tuple[int, int]]] = {idx: [] for idx in range(ENTITY_COUNT)}
        for entity in order:
            placed = self._place_in_groups(
                entity, (group_res, group_members, group_loads), owner_slots
            )
            if placed is not None:
                res, g_idx = placed
                assign[entity], group_assign[entity] = res, g_idx
                start, end = self.fixture.slot_starts[res], self.fixture.slot_ends[res]
                if end > start:
                    owner_slots[self.fixture.cohort_group[entity]].append((start, end))
        split_assign = [-1] * ENTITY_COUNT
        split_loads: list[int] = []
        for g_idx, res in enumerate(group_res):
            self._split_one_group(res, group_members[g_idx], split_loads, split_assign)
        return self._summarize(
            order, (assign, group_assign, split_assign), (group_res, group_loads, len(split_loads))
        )

    def _remaining_capacities(
        self, group_res: list[int], group_loads: list[int]
    ) -> tuple[int, ...]:
        """Compute remaining group-backed capacity per resource.

        Args:
            group_res (list[int]): Backing resource per active group.
            group_loads (list[int]): Accumulated demand per active group.

        Returns:
            tuple[int, ...]: Remaining capacity across `0..RESOURCE_COUNT`.
        """
        counts = [group_res.count(r) for r in range(RESOURCE_COUNT)]
        rem = [
            cap * (counts[r] if counts[r] else 1) for r, cap in enumerate(self.fixture.capacities)
        ]
        for g_idx, res in enumerate(group_res):
            rem[res] -= group_loads[g_idx]
        return tuple(rem)

    def _cost_terms(
        self, assign: list[int], group_res: list[int], split_assign: list[int], split_count: int
    ) -> tuple[float, float]:
        """Compute separated per-assignment and activation cost totals.

        Args:
            assign (list[int]): Assigned resource per entity.
            group_res (list[int]): Backing resource per active group.
            split_assign (list[int]): Assigned split index per entity.
            split_count (int): Total opened sub-room splits.

        Returns:
            tuple[float, float]: `(per_assignment_cost, activation_cost)`.
        """
        per_cost = sum(self.fixture.material_costs[r] for r in assign if r >= 0)
        s_res = {split_assign[e]: assign[e] for e in range(ENTITY_COUNT) if split_assign[e] >= 0}
        act_cost = sum(self.fixture.offer_hours[r] for r in group_res) + sum(
            self.fixture.lab_hours[s_res[s]] for s in range(split_count)
        )
        return per_cost, act_cost

    def _summarize(
        self, order: tuple[int, ...], assign_vecs: _AssignVecs, group_state: _GroupStats
    ) -> DecodedAssignment:
        """Assemble separated objective terms and remaining capacities for oracle witness.

        Args:
            order (tuple[int, ...]): Sorted entity order.
            assign_vecs (_AssignVecs): Assignment vectors.
            group_state (_GroupStats): Group/split aggregates.

        Returns:
            DecodedAssignment: Independent reference witness matching Rust fields.
        """
        assign, group_assign, split_assign = assign_vecs
        group_res, group_loads, split_count = group_state
        remaining = self._remaining_capacities(group_res, group_loads)
        per_cost, act_cost = self._cost_terms(assign, group_res, split_assign, split_count)
        unassigned = sum(1 for res in assign if res < 0)
        objective = per_cost + act_cost
        return DecodedAssignment(
            order=order,
            assignments=tuple(assign),
            remaining_capacity=remaining,
            unassigned_count=unassigned,
            feasible=(unassigned == 0),
            objective=objective,
            score=objective + INFEASIBILITY_PENALTY * unassigned,
            cost_mode="composite",
            per_assignment_cost=per_cost,
            activation_cost=act_cost,
            capacity_violation=0,
            group_assignments=tuple(group_assign),
            group_resources=tuple(group_res),
            split_assignments=tuple(split_assign),
            active_group_count=len(group_res),
            active_split_count=split_count,
        )


def compile_academic_example() -> tuple[AcademicFixture, CompiledProgram]:
    """Compile the reduced academic fixture cleanly for examples and differential tests.

    Returns:
        tuple[AcademicFixture, CompiledProgram]: Immutable fixture and compiled native program.
    """
    fixture = AcademicFixture()
    return fixture, build_academic_decoder().compile(fixture.to_decoder_data(), target="rust")


def reference_decode_academic(keys: Sequence[float]) -> DecodedAssignment:
    """Run the independent pure-Python academic reference decoder on `keys`.

    Args:
        keys (Sequence[float]): Candidate key vector of length `ENTITY_COUNT`.

    Returns:
        DecodedAssignment: Independent reference witness.
    """
    return AcademicReferenceOracle(AcademicFixture()).decode(keys)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI args, check parity, run `RKO(..., engine='rust')`, and print JSON output.

    Args:
        argv (Sequence[str] | None): Optional CLI argument list; None reads `sys.argv`.
    """
    parser = argparse.ArgumentParser(description="Run Slice 2 academic planning decoder.")
    parser.add_argument("--max-evaluations", type=int, default=400)
    parser.add_argument("--time-limit", type=float, default=10.0)
    args = parser.parse_args(argv)
    _, program = compile_academic_example()
    for vec in (
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        [0.9, 0.2, 0.3, 0.4, 0.1, 0.6],
        [0.5, 0.5, 0.1, 0.2, 0.5, 0.9],
    ):
        assert program.decode(vec) == reference_decode_academic(vec)
    res = RKO(
        program,
        engine="rust",
        algorithms=["ILS", "SA"],
        random_state=42,
        max_evaluations=args.max_evaluations,
    ).solve(args.time_limit)
    best = program.decode(res.keys)
    assert best == reference_decode_academic(res.keys)
    print(json.dumps({"engine": res.engine, "cost": res.cost, "decoded": best.to_dict()}, indent=2))


if __name__ == "__main__":
    main()
