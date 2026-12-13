"""Reference assignment fixture and independent evaluator for #208 Slice 0.

Objective:
- Pin a tiny, domain-neutral sparse assignment problem and independent reference
  evaluator before building any declarative IR compiler or native backend.

Technical approach:
- Represent entities, resources, demands, capacities, and sparse CSR eligibility as
  immutable numeric tuples and read-only NumPy arrays.
- Decode random keys by ascending `(key, entity_id)` order and greedily assign each
  entity to the first eligible resource with sufficient remaining capacity.
- Separate original objective value (`per_assignment` vs `fixed_activation`) and
  feasibility (`unassigned_count == 0`) from the penalized scalar search score.

Flow (pseudocode):
1. Validate fixture structure, CSR bounds, non-negative capacities/costs, and finite keys.
2. Sort entity IDs `0..entity_count` stably by `(float(keys[entity]), entity)`.
3. For each entity in order, scan `eligibility_targets[offsets[e]:offsets[e + 1]]` and pick
   the first resource `r` where `remaining[r] >= demands[e]`; otherwise mark unassigned.
4. Compute objective according to `cost_mode` and add `infeasibility_penalty * unassigned`.

Important criteria:
- Keys must be finite floats whose length equals `entity_count`.
- Tie-breaking is deterministic on `(key, stable_entity_id)`.
- Unassigned entities take `UNASSIGNED = -1` and never disappear silently.

Inputs/Outputs:
- Input: random-key sequence of length `entity_count` and cost mode.
- Output: deterministic `AssignmentOutcome` with order, assignments, remaining capacity,
  feasibility, original objective, and penalized minimization score.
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


@dataclass(frozen=True, slots=True)
class AssignmentOutcome:
    """Deterministic decoded assignment, feasibility witness, and score.

    Responsibilities:
    - Record entity processing order, resource assignments, and remaining capacities.
    - Expose both original objective value and penalized search score.

    Attributes:
        order (tuple[int, ...]): Entity IDs ordered by ascending `(key, stable_id)`.
        assignments (tuple[int, ...]): Assigned resource ID per entity, or `-1`.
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
    cost_mode: str


@dataclass(frozen=True, slots=True)
class ReferenceCase:
    """Pinned test vector and expected reference evaluator outputs.

    Responsibilities:
    - Hold one deterministic key vector and expected outcomes across both cost modes.

    Attributes:
        name (str): Descriptive scenario identifier.
        keys (tuple[float, ...]): Input random-key vector.
        expected_order (tuple[int, ...]): Expected deterministic processing order.
        expected_assignments (tuple[int, ...]): Expected resource per entity or `-1`.
        expected_remaining (tuple[int, ...]): Expected remaining resource capacities.
        expected_feasible (bool): Expected feasibility flag.
        expected_per_assignment_objective (float): Unpenalized linear assignment objective.
        expected_per_assignment_score (float): Penalized linear assignment score.
        expected_fixed_activation_objective (float): Unpenalized shared activation objective.
        expected_fixed_activation_score (float): Penalized shared activation score.
    """

    name: str
    keys: tuple[float, ...]
    expected_order: tuple[int, ...]
    expected_assignments: tuple[int, ...]
    expected_remaining: tuple[int, ...]
    expected_feasible: bool
    expected_per_assignment_objective: float
    expected_per_assignment_score: float
    expected_fixed_activation_objective: float
    expected_fixed_activation_score: float


@dataclass(frozen=True, slots=True)
class ReferenceAssignmentFixture:
    """Immutable capacity-constrained CSR assignment fixture and Python oracle.

    Responsibilities:
    - Validate structural, CSR, and numerical invariants of the instance definition.
    - Evaluate candidate key vectors deterministically without native dependencies.
    - Provide pinned reference cases and read-only NumPy views for baseline backends.

    Attributes:
        entity_count (int): Number of entities to assign.
        resource_count (int): Number of candidate resources.
        demands (tuple[int, ...]): Non-negative integer demand per entity.
        capacities (tuple[int, ...]): Non-negative integer capacity per resource.
        eligibility_offsets (tuple[int, ...]): CSR row offsets of length `entity_count + 1`.
        eligibility_targets (tuple[int, ...]): CSR candidate resource indices.
        resource_costs (tuple[float, ...]): Non-negative finite cost per resource.
        infeasibility_penalty (float): Non-negative finite penalty per unassigned entity.
    """

    entity_count: int
    resource_count: int
    demands: tuple[int, ...]
    capacities: tuple[int, ...]
    eligibility_offsets: tuple[int, ...]
    eligibility_targets: tuple[int, ...]
    resource_costs: tuple[float, ...]
    infeasibility_penalty: float

    @classmethod
    def canonical(cls) -> ReferenceAssignmentFixture:
        """Return the validated canonical 3-entity, 2-resource Slice 0 fixture.

        Returns:
            ReferenceAssignmentFixture: Validated immutable fixture instance.
        """
        fixture = cls(
            entity_count=3,
            resource_count=2,
            demands=(1, 1, 1),
            capacities=(2, 1),
            eligibility_offsets=(0, 2, 3, 4),
            eligibility_targets=(1, 0, 1, 0),
            resource_costs=(10.0, 25.0),
            infeasibility_penalty=1000.0,
        )
        fixture.validate()
        return fixture

    def validate(self) -> None:
        """Validate dimensions, CSR offsets/targets, capacities, demands, and costs.

        Raises:
            ValueError: If any structural or numerical invariant is violated.
        """
        self._validate_dimensions()
        self._validate_non_negative_ints()
        self._validate_finite_costs()
        self._validate_csr_offsets()
        self._validate_csr_targets()

    def _validate_dimensions(self) -> None:
        """Validate positive counts and tuple lengths matching entity/resource sizes.

        Raises:
            ValueError: If counts are non-positive or tuple lengths do not match.
        """
        if self.entity_count <= 0 or self.resource_count <= 0:
            raise ValueError("entity_count and resource_count must be positive.")
        if len(self.demands) != self.entity_count:
            raise ValueError("demands length must equal entity_count.")
        if len(self.capacities) != self.resource_count:
            raise ValueError("capacities length must equal resource_count.")
        if len(self.resource_costs) != self.resource_count:
            raise ValueError("resource_costs length must equal resource_count.")

    def _validate_non_negative_ints(self) -> None:
        """Validate non-negative integer capacities and demands.

        Raises:
            ValueError: If any demand or capacity is negative.
        """
        if any(value < 0 for value in self.demands):
            raise ValueError("demands must be non-negative.")
        if any(value < 0 for value in self.capacities):
            raise ValueError("capacities must be non-negative.")

    def _validate_finite_costs(self) -> None:
        """Validate finite non-negative resource costs and infeasibility penalty.

        Raises:
            ValueError: If any resource cost or infeasibility penalty is non-finite or negative.
        """
        if any(not math.isfinite(cost) for cost in self.resource_costs):
            raise ValueError("resource_costs must be finite.")
        if any(cost < 0.0 for cost in self.resource_costs):
            raise ValueError("resource_costs must be non-negative.")
        if not math.isfinite(self.infeasibility_penalty):
            raise ValueError("infeasibility_penalty must be finite.")
        if self.infeasibility_penalty < 0.0:
            raise ValueError("infeasibility_penalty must be non-negative.")

    def _validate_csr_offsets(self) -> None:
        """Validate CSR offsets length, endpoints, and monotonicity.

        Raises:
            ValueError: If CSR offsets are malformed or non-monotonic.
        """
        if len(self.eligibility_offsets) != self.entity_count + 1:
            raise ValueError("eligibility_offsets length must equal entity_count + 1.")
        if self.eligibility_offsets[0] != 0:
            raise ValueError("eligibility_offsets[0] must be 0.")
        if self.eligibility_offsets[-1] != len(self.eligibility_targets):
            raise ValueError("eligibility_offsets[-1] must equal len(eligibility_targets).")
        for idx in range(self.entity_count):
            if self.eligibility_offsets[idx] > self.eligibility_offsets[idx + 1]:
                raise ValueError("eligibility_offsets must be non-decreasing.")

    def _validate_csr_targets(self) -> None:
        """Validate CSR resource target indices against `resource_count`.

        Raises:
            ValueError: If any CSR edge target falls outside `0..resource_count`.
        """
        for target in self.eligibility_targets:
            if target < 0 or target >= self.resource_count:
                raise ValueError("eligibility_targets entries must index valid resources.")

    def digest(self) -> str:
        """Return a deterministic SHA-256 hex digest of the fixture definition.

        Returns:
            str: Lowercase hexadecimal SHA-256 digest.
        """
        payload = {
            "entity_count": self.entity_count,
            "resource_count": self.resource_count,
            "demands": self.demands,
            "capacities": self.capacities,
            "eligibility_offsets": self.eligibility_offsets,
            "eligibility_targets": self.eligibility_targets,
            "resource_costs": self.resource_costs,
            "infeasibility_penalty": self.infeasibility_penalty,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def as_arrays(self) -> dict[str, np.ndarray]:
        """Return read-only NumPy array buffers matching the typed IR layout.

        Returns:
            dict[str, np.ndarray]: Immutable `demands`, `capacities`, `offsets`,
                `targets`, and `resource_costs` arrays.
        """
        buffers = {
            "demands": np.asarray(self.demands, dtype=np.int64),
            "capacities": np.asarray(self.capacities, dtype=np.int64),
            "offsets": np.asarray(self.eligibility_offsets, dtype=np.int64),
            "targets": np.asarray(self.eligibility_targets, dtype=np.int64),
            "resource_costs": np.asarray(self.resource_costs, dtype=np.float64),
        }
        for array in buffers.values():
            array.setflags(write=False)
        return buffers

    @staticmethod
    def reference_cases() -> tuple[ReferenceCase, ...]:
        """Return pinned reference vectors covering fallback, infeasibility, and ties.

        Returns:
            tuple[ReferenceCase, ...]: Five deterministic reference scenarios.
        """
        return (
            ReferenceCase(
                name="feasible_fallback",
                keys=(0.8, 0.2, 0.5),
                expected_order=(1, 2, 0),
                expected_assignments=(0, 1, 0),
                expected_remaining=(0, 0),
                expected_feasible=True,
                expected_per_assignment_objective=45.0,
                expected_per_assignment_score=45.0,
                expected_fixed_activation_objective=35.0,
                expected_fixed_activation_score=35.0,
            ),
            ReferenceCase(
                name="infeasible_starvation",
                keys=(0.1, 0.5, 0.9),
                expected_order=(0, 1, 2),
                expected_assignments=(1, UNASSIGNED, 0),
                expected_remaining=(1, 0),
                expected_feasible=False,
                expected_per_assignment_objective=35.0,
                expected_per_assignment_score=1035.0,
                expected_fixed_activation_objective=35.0,
                expected_fixed_activation_score=1035.0,
            ),
            ReferenceCase(
                name="tied_all_equal",
                keys=(0.5, 0.5, 0.5),
                expected_order=(0, 1, 2),
                expected_assignments=(1, UNASSIGNED, 0),
                expected_remaining=(1, 0),
                expected_feasible=False,
                expected_per_assignment_objective=35.0,
                expected_per_assignment_score=1035.0,
                expected_fixed_activation_objective=35.0,
                expected_fixed_activation_score=1035.0,
            ),
            ReferenceCase(
                name="tied_boundary_flip",
                keys=(0.5, 0.5, 0.1),
                expected_order=(2, 0, 1),
                expected_assignments=(1, UNASSIGNED, 0),
                expected_remaining=(1, 0),
                expected_feasible=False,
                expected_per_assignment_objective=35.0,
                expected_per_assignment_score=1035.0,
                expected_fixed_activation_objective=35.0,
                expected_fixed_activation_score=1035.0,
            ),
            ReferenceCase(
                name="tied_feasible",
                keys=(0.5, 0.2, 0.5),
                expected_order=(1, 0, 2),
                expected_assignments=(0, 1, 0),
                expected_remaining=(0, 0),
                expected_feasible=True,
                expected_per_assignment_objective=45.0,
                expected_per_assignment_score=45.0,
                expected_fixed_activation_objective=35.0,
                expected_fixed_activation_score=35.0,
            ),
        )

    def _validate_inputs(self, keys: Sequence[float] | np.ndarray, cost_mode: str) -> list[float]:
        """Validate evaluation inputs and return finite float coordinates.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector to check.
            cost_mode (str): Selected cost accumulation mode.

        Returns:
            list[float]: Validated finite coordinate values.

        Raises:
            ValueError: If key count, finiteness, or `cost_mode` is invalid.
        """
        if cost_mode not in VALID_COST_MODES:
            raise ValueError(f"cost_mode must be one of {VALID_COST_MODES}, got {cost_mode!r}.")
        values = [float(value) for value in keys]
        if len(values) != self.entity_count:
            raise ValueError(f"Expected {self.entity_count} keys, got {len(values)}.")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("All keys must be finite floats.")
        return values

    def _first_feasible(self, entity: int, remaining: list[int]) -> int:
        """Select the first eligible resource with sufficient remaining capacity.

        Args:
            entity (int): Entity index to assign.
            remaining (list[int]): Mutable remaining capacity buffer per resource.

        Returns:
            int: Assigned resource index, or `UNASSIGNED` if no eligible resource fits.
        """
        demand = self.demands[entity]
        start = self.eligibility_offsets[entity]
        stop = self.eligibility_offsets[entity + 1]
        for target in self.eligibility_targets[start:stop]:
            if remaining[target] >= demand:
                remaining[target] -= demand
                return target
        return UNASSIGNED

    def _compute_objective(self, assignments: list[int], cost_mode: str) -> float:
        """Compute original objective from entity assignments under the selected cost mode.

        Args:
            assignments (list[int]): Assigned resource index or `UNASSIGNED` per entity.
            cost_mode (str): Cost semantics (`per_assignment` or `fixed_activation`).

        Returns:
            float: Unpenalized objective value.
        """
        if cost_mode == COST_PER_ASSIGNMENT:
            return math.fsum(self.resource_costs[res] for res in assignments if res >= 0)
        activated = {res for res in assignments if res >= 0}
        return math.fsum(self.resource_costs[res] for res in sorted(activated))

    def evaluate(
        self,
        keys: Sequence[float] | np.ndarray,
        *,
        cost_mode: str = COST_PER_ASSIGNMENT,
    ) -> AssignmentOutcome:
        """Decode and score a key vector with exact deterministic semantics.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length `entity_count`.
            cost_mode (str): Cost mode (`per_assignment` or `fixed_activation`).

        Returns:
            AssignmentOutcome: Complete deterministic phenotype, feasibility, and score.

        Raises:
            ValueError: If `keys` or `cost_mode` fails validation.
        """
        values = self._validate_inputs(keys, cost_mode)
        order = tuple(sorted(range(self.entity_count), key=lambda idx: (values[idx], idx)))
        remaining = list(self.capacities)
        assignments = [UNASSIGNED] * self.entity_count
        unassigned = 0
        for entity in order:
            chosen = self._first_feasible(entity, remaining)
            assignments[entity] = chosen
            if chosen == UNASSIGNED:
                unassigned += 1
        objective = self._compute_objective(assignments, cost_mode)
        score = objective + self.infeasibility_penalty * float(unassigned)
        return AssignmentOutcome(
            order=order,
            assignments=tuple(assignments),
            remaining_capacity=tuple(remaining),
            unassigned_count=unassigned,
            feasible=(unassigned == 0),
            objective=objective,
            score=score,
            cost_mode=cost_mode,
        )

    def score(
        self,
        keys: Sequence[float] | np.ndarray,
        *,
        cost_mode: str = COST_PER_ASSIGNMENT,
    ) -> float:
        """Return only the scalar penalized minimization score for a key vector.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length `entity_count`.
            cost_mode (str): Cost mode (`per_assignment` or `fixed_activation`).

        Returns:
            float: Penalized scalar score to minimize.
        """
        return self.evaluate(keys, cost_mode=cost_mode).score
