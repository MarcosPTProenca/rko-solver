"""Representative independent CSR assignment instances for #208 Slice 3 qualification.

Objective:
- Provide deterministic, independently verifiable sparse capacity-assignment instances
  across problem scales and both supported IR v1 cost modes (`per_assignment` and
  `fixed_activation`).

Technical approach:
- Build each synthetic instance around a planted feasible assignment with controlled
  capacity slack so at least one feasible solution is guaranteed while random key
  orderings still face resource contention, infeasibility, and cost trade-offs.
- Reuse `ReferenceAssignmentFixture` as the single independent Python oracle and
  digest source for every instance.

Flow (pseudocode):
1. Seed a local `random.Random` generator per instance specification.
2. Sample entity demands, planted feasible resource assignments, and unique CSR edges.
3. Set resource capacities from planted loads scaled by `capacity_slack` and sample
   heterogeneous finite resource costs.
4. Construct and validate `ReferenceAssignmentFixture` and wrap it in
   `QualificationInstance`.

Important criteria:
- Every instance is deterministic, immutable, and carries a SHA-256 fixture digest.
- No global RNG state is mutated.

Inputs/Outputs:
- Input: `InstanceSpec` parameters or catalog selection names.
- Output: validated `QualificationInstance` records and compiled declarative programs.
"""

from __future__ import annotations

import math
import random
from benchmarks.engines.declarative_decoder_fixture import COST_FIXED_ACTIVATION
from benchmarks.engines.declarative_decoder_fixture import COST_PER_ASSIGNMENT
from benchmarks.engines.declarative_decoder_fixture import ReferenceAssignmentFixture
from dataclasses import dataclass
from rko_solver import CompiledProgram
from rko_solver import Decoder
from rko_solver import DecoderData


@dataclass(frozen=True, slots=True)
class InstanceSpec:
    """Generator specification for one deterministic CSR assignment instance.

    Responsibilities:
    - Group scale, sparsity, capacity slack, cost mode, and seed parameters cleanly.

    Attributes:
        name (str): Unique instance identifier.
        family (str): Scale and cost-mode grouping label.
        entity_count (int): Number of entities to assign.
        resource_count (int): Number of candidate resources.
        min_degree (int): Minimum eligible resources per entity.
        max_degree (int): Maximum eligible resources per entity.
        capacity_slack (float): Multiplier above planted resource load.
        cost_mode (str): Objective mode (`per_assignment` or `fixed_activation`).
        seed (int): Deterministic generator seed.
    """

    name: str
    family: str
    entity_count: int
    resource_count: int
    min_degree: int
    max_degree: int
    capacity_slack: float
    cost_mode: str
    seed: int


@dataclass(frozen=True, slots=True)
class QualificationInstance:
    """Immutable benchmark instance pairing a validated fixture with metadata.

    Responsibilities:
    - Bind a `ReferenceAssignmentFixture` to its scale family, cost mode, and digest.
    - Compile the matching Slice 1 `CompiledProgram` on demand.

    Attributes:
        name (str): Unique instance identifier.
        family (str): Scale and cost-mode grouping label.
        cost_mode (str): Objective mode (`per_assignment` or `fixed_activation`).
        fixture (ReferenceAssignmentFixture): Independent Python oracle and data buffers.
        planted_objective (float): Unpenalized objective of the planted feasible witness.
    """

    name: str
    family: str
    cost_mode: str
    fixture: ReferenceAssignmentFixture
    planted_objective: float

    @property
    def digest(self) -> str:
        """Return the deterministic SHA-256 digest of the underlying fixture.

        Returns:
            str: Hexadecimal SHA-256 fixture digest.
        """
        return self.fixture.digest()

    def build_decoder_data(self) -> DecoderData:
        """Construct the immutable `DecoderData` container for this instance.

        Returns:
            DecoderData: Validated read-only numeric buffers for declarative compilation.
        """
        return DecoderData.from_arrays(
            demands=self.fixture.demands,
            capacities=self.fixture.capacities,
            eligibility_offsets=self.fixture.eligibility_offsets,
            eligibility_ids=self.fixture.eligibility_targets,
            costs=self.fixture.resource_costs,
        )

    def build_decoder(self) -> Decoder:
        """Build the declarative IR v1 `Decoder` matching this instance's semantics.

        Returns:
            Decoder: Typed declarative decoder ready for Rust compilation.
        """
        decoder = Decoder.define(key_layout={"priority": self.fixture.entity_count})
        order = decoder.sort("entities", by=decoder.keys("priority"))
        assignments = decoder.assign(
            order,
            candidates="eligibility",
            policy="first_feasible",
            capacity="capacities",
            demand="demands",
        )
        decoder.minimize(
            decoder.assignment_cost(
                assignments,
                "costs",
                mode=self.cost_mode,
                infeasibility_penalty=self.fixture.infeasibility_penalty,
            )
        )
        return decoder

    def compile_program(self) -> CompiledProgram:
        """Compile this instance into a native Rust `CompiledProgram`.

        Returns:
            CompiledProgram: Frozen compiled native decoder program.
        """
        return self.build_decoder().compile(self.build_decoder_data(), target="rust")


class InstanceCatalog:
    """Deterministic factory of representative CSR assignment qualification instances.

    Responsibilities:
    - Generate planted-feasible sparse CSR assignment instances across scales and cost modes.
    - Expose named catalog lookup and default qualification suites.

    Attributes:
        specs (tuple[InstanceSpec, ...]): Default synthetic generator specifications.
    """

    DEFAULT_SPECS: tuple[InstanceSpec, ...] = (
        InstanceSpec(
            name="small_fixed_24x8",
            family="small_fixed",
            entity_count=24,
            resource_count=8,
            min_degree=2,
            max_degree=4,
            capacity_slack=1.10,
            cost_mode=COST_FIXED_ACTIVATION,
            seed=20801,
        ),
        InstanceSpec(
            name="medium_linear_80x20",
            family="medium_linear",
            entity_count=80,
            resource_count=20,
            min_degree=3,
            max_degree=6,
            capacity_slack=1.12,
            cost_mode=COST_PER_ASSIGNMENT,
            seed=20802,
        ),
        InstanceSpec(
            name="medium_fixed_80x20",
            family="medium_fixed",
            entity_count=80,
            resource_count=20,
            min_degree=3,
            max_degree=6,
            capacity_slack=1.12,
            cost_mode=COST_FIXED_ACTIVATION,
            seed=20803,
        ),
        InstanceSpec(
            name="large_linear_250x50",
            family="large_linear",
            entity_count=250,
            resource_count=50,
            min_degree=4,
            max_degree=8,
            capacity_slack=1.15,
            cost_mode=COST_PER_ASSIGNMENT,
            seed=20804,
        ),
        InstanceSpec(
            name="large_fixed_250x50",
            family="large_fixed",
            entity_count=250,
            resource_count=50,
            min_degree=4,
            max_degree=8,
            capacity_slack=1.15,
            cost_mode=COST_FIXED_ACTIVATION,
            seed=20805,
        ),
    )

    @classmethod
    def canonical(cls) -> QualificationInstance:
        """Return the pinned Slice 0/1 3-entity, 2-resource canonical fixture.

        Returns:
            QualificationInstance: Canonical linear-cost qualification instance.
        """
        fixture = ReferenceAssignmentFixture.canonical()
        return QualificationInstance(
            name="tiny_canonical_3x2",
            family="tiny_canonical",
            cost_mode=COST_PER_ASSIGNMENT,
            fixture=fixture,
            planted_objective=45.0,
        )

    @classmethod
    def build(cls, spec: InstanceSpec) -> QualificationInstance:
        """Generate one deterministic planted-feasible instance from `spec`.

        Args:
            spec (InstanceSpec): Instance scale, sparsity, cost mode, and seed.

        Returns:
            QualificationInstance: Validated qualification instance.
        """
        rng = random.Random(spec.seed)
        demands = tuple(rng.randint(1, 5) for _ in range(spec.entity_count))
        planted = [rng.randrange(spec.resource_count) for _ in range(spec.entity_count)]
        loads = [0] * spec.resource_count
        for entity, resource in enumerate(planted):
            loads[resource] += demands[entity]
        capacities = tuple(
            max(1, int(math.ceil(load * spec.capacity_slack))) if load > 0 else rng.randint(2, 6)
            for load in loads
        )
        costs = tuple(round(10.0 + 110.0 * rng.random(), 2) for _ in range(spec.resource_count))
        offsets, targets = cls._build_csr(spec, planted, rng)
        penalty = round(max(costs) * 20.0, 2)
        fixture = ReferenceAssignmentFixture(
            entity_count=spec.entity_count,
            resource_count=spec.resource_count,
            demands=demands,
            capacities=capacities,
            eligibility_offsets=offsets,
            eligibility_targets=targets,
            resource_costs=costs,
            infeasibility_penalty=penalty,
        )
        fixture.validate()
        planted_objective = cls._planted_objective(planted, costs, spec.cost_mode)
        return QualificationInstance(
            name=spec.name,
            family=spec.family,
            cost_mode=spec.cost_mode,
            fixture=fixture,
            planted_objective=planted_objective,
        )

    @staticmethod
    def _build_csr(
        spec: InstanceSpec,
        planted: list[int],
        rng: random.Random,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Generate deduplicated CSR eligibility arrays containing each planted target.

        Args:
            spec (InstanceSpec): Instance scale and degree bounds.
            planted (list[int]): Planted feasible resource index per entity.
            rng (random.Random): Local deterministic generator.

        Returns:
            tuple[tuple[int, ...], tuple[int, ...]]: `(eligibility_offsets, eligibility_targets)`.
        """
        offsets = [0]
        targets: list[int] = []
        hi_deg = min(spec.max_degree, spec.resource_count)
        lo_deg = min(spec.min_degree, hi_deg)
        for resource in planted:
            degree = rng.randint(lo_deg, hi_deg)
            chosen = {resource}
            while len(chosen) < degree:
                chosen.add(rng.randrange(spec.resource_count))
            row = sorted(chosen)
            rng.shuffle(row)
            targets.extend(row)
            offsets.append(len(targets))
        return tuple(offsets), tuple(targets)

    @staticmethod
    def _planted_objective(
        planted: list[int],
        costs: tuple[float, ...],
        cost_mode: str,
    ) -> float:
        """Compute the unpenalized objective of the planted feasible assignment.

        Args:
            planted (list[int]): Planted resource assignment per entity.
            costs (tuple[float, ...]): Resource costs indexed by resource ID.
            cost_mode (str): Objective mode (`per_assignment` or `fixed_activation`).

        Returns:
            float: Unpenalized reference objective for the planted assignment.
        """
        if cost_mode == COST_FIXED_ACTIVATION:
            active = sorted(set(planted))
            return float(sum(costs[res] for res in active))
        return float(sum(costs[res] for res in planted))

    @classmethod
    def all_instances(cls) -> tuple[QualificationInstance, ...]:
        """Return the full deterministic qualification catalog including the canonical fixture.

        Returns:
            tuple[QualificationInstance, ...]: Ordered tuple of all qualification instances.
        """
        generated = tuple(cls.build(spec) for spec in cls.DEFAULT_SPECS)
        return (cls.canonical(), *generated)

    @classmethod
    def select(cls, names: tuple[str, ...] | None = None) -> tuple[QualificationInstance, ...]:
        """Select a subset of catalog instances by name, or return all when `names` is None.

        Args:
            names (tuple[str, ...] | None): Optional tuple of instance names to select.

        Returns:
            tuple[QualificationInstance, ...]: Selected instances in requested order.

        Raises:
            ValueError: If any requested name is unknown.
        """
        catalog = {item.name: item for item in cls.all_instances()}
        if names is None:
            return tuple(catalog.values())
        missing = [name for name in names if name not in catalog]
        if missing:
            known = ", ".join(sorted(catalog))
            raise ValueError(f"Unknown instance name(s): {', '.join(missing)}. Known: {known}")
        return tuple(catalog[name] for name in names)
