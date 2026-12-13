"""Shared golden outcome helpers plus facility-location and TSP fixtures for #208 PR 0.

Objective:
- Provide shared oracle result containers, strict key validation, and canonical SHA-256 helpers
  alongside the `facility_location` and `tsp` golden problem fixtures.

Technical approach:
- Reuse `ReferenceAssignmentFixture` from `declarative_decoder_fixture` under `fixed_activation`
  semantics so facility opening cost is proven counted once per active facility.
- Provide an asymmetric 4-city TSP fixture with deterministic `(key, city_id)` tie-breaking
  (`-0.0 == +0.0`) and an independent Hamiltonian tour checker.

Flow (pseudocode):
1. Validate finite non-boolean candidate keys (`validate_keys`).
2. Decode keys deterministically (`sorted_ids`) and verify feasibility/objective independently.
3. Expose `MathModelSpec`, `DecoderProgramSpec`, and pinned `GoldenCase` records per family.

Important criteria:
- Signed zeros (`-0.0` and `+0.0`) compare identically, breaking ties strictly by ascending ID.
- All helper methods keep cyclomatic complexity at or below 7.

Inputs/Outputs:
- Input: Random-key sequences or NumPy arrays matching `fixture.dimension`.
- Output: Verified `FamilyOutcome`, `GoldenCase`, `MathModelSpec`, and `DecoderProgramSpec`.
"""

from __future__ import annotations

import hashlib
import json
import math
import numpy as np
from benchmarks.engines.declarative_decoder_fixture import COST_FIXED_ACTIVATION
from benchmarks.engines.declarative_decoder_fixture import COST_PER_ASSIGNMENT
from benchmarks.engines.declarative_decoder_fixture import UNASSIGNED
from benchmarks.engines.declarative_decoder_fixture import ReferenceAssignmentFixture
from benchmarks.engines.general_ir_spec import ConstraintSpec
from benchmarks.engines.general_ir_spec import DecoderProgramSpec
from benchmarks.engines.general_ir_spec import KeySliceDecl
from benchmarks.engines.general_ir_spec import LinearTerm
from benchmarks.engines.general_ir_spec import MathModelSpec
from benchmarks.engines.general_ir_spec import PureFunctionDecl
from benchmarks.engines.general_ir_spec import ScratchDecl
from benchmarks.engines.general_ir_spec import StmtDecl
from benchmarks.engines.general_ir_spec import VarSpec
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class FamilyOutcome:
    """Independently checked evaluation outcome for one golden family fixture.

    Responsibilities:
    - Separate decoded phenotype, feasibility verdict, unpenalized objective, and search score.

    Attributes:
        family (str): Family identifier.
        phenotype (tuple[int | float, ...]): Decoded assignments, permutation, or real vector.
        feasible (bool): Whether all problem constraints hold.
        objective (float): Unpenalized original objective value.
        score (float): Scalar minimization score seen by the search engine.
        violations (tuple[str, ...]): Explicit constraint violation tags when infeasible.
    """

    family: str
    phenotype: tuple[int | float, ...]
    feasible: bool
    objective: float
    score: float
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this evaluation outcome to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary containing all outcome fields.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GoldenCase:
    """Pinned test vector and expected oracle outputs for one golden family.

    Responsibilities:
    - Pin exact keys, expected phenotype, feasibility flag, objective, and search score.

    Attributes:
        name (str): Descriptive scenario identifier.
        keys (tuple[float, ...]): Input random-key vector.
        expected_phenotype (tuple[int | float, ...]): Expected decoded phenotype.
        expected_feasible (bool): Expected feasibility flag.
        expected_objective (float): Expected unpenalized objective.
        expected_score (float): Expected scalar minimization score.
    """

    name: str
    keys: tuple[float, ...]
    expected_phenotype: tuple[int | float, ...]
    expected_feasible: bool
    expected_objective: float
    expected_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this pinned case to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary containing all golden case expectations.
        """
        return asdict(self)


def coerce_finite_key(item: object, *, unit_interval: bool) -> float:
    """Validate and convert one raw key coordinate into a finite float.

    Args:
        item (object): Raw coordinate element.
        unit_interval (bool): Require value in `[0.0, 1.0]` when True.

    Returns:
        float: Validated finite coordinate.

    Raises:
        ValueError: If element is a boolean, non-finite, or out of interval bounds.
    """
    if isinstance(item, (bool, np.bool_)):
        raise ValueError("Boolean keys are not valid random keys.")
    number = float(item)
    if not math.isfinite(number):
        raise ValueError("All keys must be finite floats.")
    if unit_interval and not (0.0 <= number <= 1.0):
        raise ValueError("Continuous fixture keys must lie in [0.0, 1.0].")
    return number


def validate_keys(
    keys: Sequence[float] | np.ndarray,
    dimension: int,
    *,
    unit_interval: bool = False,
) -> tuple[float, ...]:
    """Validate candidate key vector length, non-boolean type, finiteness, and optional bounds.

    Args:
        keys (Sequence[float] | np.ndarray): Candidate random-key vector.
        dimension (int): Expected vector length.
        unit_interval (bool): Require every key to lie in `[0.0, 1.0]` when True.

    Returns:
        tuple[float, ...]: Validated float coordinates.

    Raises:
        ValueError: If length, type, finiteness, or interval constraints fail.
    """
    raw = keys.tolist() if isinstance(keys, np.ndarray) else list(keys)
    if len(raw) != dimension:
        raise ValueError(f"Expected {dimension} keys, got {len(raw)}.")
    return tuple(coerce_finite_key(item, unit_interval=unit_interval) for item in raw)


def sha256_payload(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest for a JSON-serializable fixture dictionary.

    Args:
        payload (dict[str, Any]): Canonical instance dictionary.

    Returns:
        str: Lowercase 64-character hexadecimal SHA-256 digest.
    """
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sorted_ids(values: tuple[float, ...]) -> tuple[int, ...]:
    """Order `0..len(values)` by ascending `(key, index)` treating `-0.0 == +0.0`.

    Args:
        values (tuple[float, ...]): Validated finite key coordinates.

    Returns:
        tuple[int, ...]: Deterministic permutation of `0..len(values)`.
    """
    return tuple(sorted(range(len(values)), key=lambda idx: (values[idx], idx)))


class FacilityLocationFixture:
    """Capacitated CSR facility-activation fixture reusing Slice 0 with `fixed_activation`.

    Responsibilities:
    - Prove facility opening cost is counted once per active facility regardless of customer count.
    - Expose dual MathModel/DecoderProgram specs and pinned tie/infeasibility/signed-zero cases.

    Attributes:
        family (str): Family name (`facility_location`).
        dimension (int): Number of random keys (`3`).
        reference (ReferenceAssignmentFixture): Reused canonical Slice 0 fixture.
    """

    family = "facility_location"
    dimension = 3

    def __init__(self) -> None:
        """Bind the validated canonical Slice 0 fixture with fixed-activation semantics."""
        self.reference = ReferenceAssignmentFixture.canonical()

    def digest(self) -> str:
        """Return deterministic SHA-256 digest matching the canonical reference fixture.

        Returns:
            str: 64-character SHA-256 hex digest.
        """
        return self.reference.digest()

    @staticmethod
    def single_open_check() -> tuple[float, float]:
        """Prove two entities on one facility pay activation once under `fixed_activation`.

        Returns:
            tuple[float, float]: `(fixed_activation_objective, per_assignment_objective)`.
        """
        tiny = ReferenceAssignmentFixture(
            entity_count=2,
            resource_count=1,
            demands=(1, 1),
            capacities=(2,),
            eligibility_offsets=(0, 1, 2),
            eligibility_targets=(0, 0),
            resource_costs=(10.0,),
            infeasibility_penalty=1000.0,
        )
        tiny.validate()
        fixed = tiny.evaluate((0.2, 0.8), cost_mode=COST_FIXED_ACTIVATION)
        linear = tiny.evaluate((0.2, 0.8), cost_mode=COST_PER_ASSIGNMENT)
        return fixed.objective, linear.objective

    def math_spec(self) -> MathModelSpec:
        """Return Mathematical Model IR capturing facility opening, capacity, and CSR edges.

        Returns:
            MathModelSpec: Validated MILP model specification.
        """
        variables = (
            VarSpec("open_0", "binary", 0.0, 1.0),
            VarSpec("open_1", "binary", 0.0, 1.0),
            VarSpec("x_0_1", "binary", 0.0, 1.0),
            VarSpec("x_0_0", "binary", 0.0, 1.0),
            VarSpec("x_1_1", "binary", 0.0, 1.0),
            VarSpec("x_2_0", "binary", 0.0, 1.0),
        )
        constraints = (
            ConstraintSpec(
                "demand_0", "==", (LinearTerm("x_0_1", 1.0), LinearTerm("x_0_0", 1.0)), 1.0
            ),
            ConstraintSpec("demand_1", "==", (LinearTerm("x_1_1", 1.0),), 1.0),
            ConstraintSpec("demand_2", "==", (LinearTerm("x_2_0", 1.0),), 1.0),
            ConstraintSpec(
                "cap_0",
                "<=",
                (LinearTerm("x_0_0", 1.0), LinearTerm("x_2_0", 1.0), LinearTerm("open_0", -2.0)),
                0.0,
            ),
            ConstraintSpec(
                "cap_1",
                "<=",
                (LinearTerm("x_0_1", 1.0), LinearTerm("x_1_1", 1.0), LinearTerm("open_1", -1.0)),
                0.0,
            ),
        )
        return MathModelSpec(
            schema_version=2,
            family=self.family,
            objective_sense="min",
            variables=variables,
            objective_terms=(LinearTerm("open_0", 10.0), LinearTerm("open_1", 25.0)),
            objective_constant=0.0,
            constraints=constraints,
        )

    def decoder_spec(self) -> DecoderProgramSpec:
        """Return Slice 1-compatible Decoder Program IR with fixed-activation cost reduction.

        Returns:
            DecoderProgramSpec: Validated v1 decoder program specification.
        """
        return DecoderProgramSpec(
            schema_version=1,
            family=self.family,
            key_dimension=self.dimension,
            key_slices=(KeySliceDecl("priority", 0, self.dimension),),
            scratch_buffers=(
                ScratchDecl("order", "u32", self.dimension),
                ScratchDecl("remaining", "i64", self.reference.resource_count),
            ),
            functions=(),
            statements=(
                StmtDecl("sort_entities", detail="priority"),
                StmtDecl("assign_first_feasible", detail="eligibility"),
                StmtDecl("reduce_cost", cost_mode=COST_FIXED_ACTIVATION),
                StmtDecl("return_eval"),
            ),
            max_fuel=8,
            target="rust",
        )

    @staticmethod
    def golden_cases() -> tuple[GoldenCase, ...]:
        """Return pinned feasible, infeasible, tied, and signed-zero facility cases.

        Returns:
            tuple[GoldenCase, ...]: Four deterministic facility-location scenarios.
        """
        return (
            GoldenCase("feasible_shared_activation", (0.8, 0.2, 0.5), (0, 1, 0), True, 35.0, 35.0),
            GoldenCase("infeasible_starvation", (0.1, 0.5, 0.9), (1, -1, 0), False, 35.0, 1035.0),
            GoldenCase("tied_all_equal", (0.5, 0.5, 0.5), (1, -1, 0), False, 35.0, 1035.0),
            GoldenCase("signed_zero_tie", (0.0, -0.0, 0.5), (1, -1, 0), False, 35.0, 1035.0),
        )

    def _check_entity_assignment(
        self, entity: int, facility: int, used: list[int], violations: list[str]
    ) -> None:
        """Validate eligibility and demand accounting for one entity assignment.

        Args:
            entity (int): Customer entity index.
            facility (int): Assigned facility index or `UNASSIGNED`.
            used (list[int]): Mutable per-facility demand usage totals.
            violations (list[str]): Mutable violation list.
        """
        if facility == UNASSIGNED:
            violations.append(f"unassigned:{entity}")
            return
        start = self.reference.eligibility_offsets[entity]
        stop = self.reference.eligibility_offsets[entity + 1]
        if facility not in self.reference.eligibility_targets[start:stop]:
            violations.append(f"ineligible:{entity}->{facility}")
        used[facility] += self.reference.demands[entity]

    def _verify_assignments(self, assignments: tuple[int, ...]) -> tuple[float, list[str]]:
        """Independently check CSR eligibility, capacities, and once-per-open activation cost.

        Args:
            assignments (tuple[int, ...]): Assigned facility or `-1` per customer.

        Returns:
            tuple[float, list[str]]: Verified activation cost and any violation tags.
        """
        used = [0] * self.reference.resource_count
        violations: list[str] = []
        for entity, facility in enumerate(assignments):
            self._check_entity_assignment(entity, facility, used, violations)
        violations.extend(
            f"capacity:{res}"
            for res, load in enumerate(used)
            if load > self.reference.capacities[res]
        )
        active_cost = math.fsum(
            self.reference.resource_costs[r] for r, load in enumerate(used) if load > 0
        )
        return active_cost, violations

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> FamilyOutcome:
        """Evaluate keys with fixed activation and verify all facility-location invariants.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length 3.

        Returns:
            FamilyOutcome: Verified phenotype, feasibility, activation cost, and score.
        """
        validated = validate_keys(keys, self.dimension)
        outcome = self.reference.evaluate(validated, cost_mode=COST_FIXED_ACTIVATION)
        verified_cost, violations = self._verify_assignments(outcome.assignments)
        if abs(verified_cost - outcome.objective) > 1e-12:
            raise RuntimeError("Facility activation verifier diverged from oracle objective.")
        return FamilyOutcome(
            family=self.family,
            phenotype=outcome.assignments,
            feasible=outcome.feasible and not violations,
            objective=verified_cost,
            score=outcome.score,
            violations=tuple(violations),
        )


class TspGoldenFixture:
    """Asymmetric 4-city Traveling Salesman golden fixture and permutation verifier.

    Responsibilities:
    - Model closed-tour combinatorial ordering with deterministic `(key, city_id)` tie-breaking.
    - Expose dual MathModel/DecoderProgram specs and independent tour-cost verification.

    Attributes:
        family (str): Family name (`tsp`).
        dimension (int): Number of cities (`4`).
        distances (tuple[tuple[float, ...], ...]): Asymmetric 4x4 distance matrix.
    """

    family = "tsp"
    dimension = 4

    def __init__(self) -> None:
        """Initialize the deterministic 4-city asymmetric distance matrix."""
        self.distances = (
            (0.0, 2.0, 9.0, 10.0),
            (1.0, 0.0, 6.0, 4.0),
            (15.0, 7.0, 0.0, 8.0),
            (6.0, 3.0, 12.0, 0.0),
        )

    def digest(self) -> str:
        """Return deterministic SHA-256 digest of the distance matrix.

        Returns:
            str: 64-character SHA-256 hex digest.
        """
        return sha256_payload({"family": self.family, "distances": self.distances})

    @staticmethod
    def _directed_edges() -> list[tuple[int, int]]:
        """Enumerate ordered distinct `(i, j)` directed city arcs for 4-city TSP.

        Returns:
            list[tuple[int, int]]: Directed arc tuples.
        """
        return [(i, j) for i in range(4) for j in range(4) if i != j]

    @staticmethod
    def _tsp_variables(edges: list[tuple[int, int]]) -> tuple[VarSpec, ...]:
        """Build binary arc variables and bounded integer MTZ order variables.

        Args:
            edges (list[tuple[int, int]]): Directed arc tuples.

        Returns:
            tuple[VarSpec, ...]: Combined binary and integer variable specifications.
        """
        arc_vars = [VarSpec(f"x_{i}_{j}", "binary", 0.0, 1.0) for i, j in edges]
        order_vars = [VarSpec(f"u_{i}", "integer", 0.0, 3.0) for i in range(1, 4)]
        return tuple(arc_vars + order_vars)

    @staticmethod
    def _degree_constraints(edges: list[tuple[int, int]]) -> tuple[ConstraintSpec, ...]:
        """Build outgoing and incoming degree-one equality constraints per city.

        Args:
            edges (list[tuple[int, int]]): Directed arc tuples.

        Returns:
            tuple[ConstraintSpec, ...]: Degree constraints across all 4 cities.
        """
        out_rows = [
            ConstraintSpec(
                f"out_{city}",
                "==",
                tuple(LinearTerm(f"x_{i}_{j}", 1.0) for i, j in edges if i == city),
                1.0,
            )
            for city in range(4)
        ]
        in_rows = [
            ConstraintSpec(
                f"in_{city}",
                "==",
                tuple(LinearTerm(f"x_{i}_{j}", 1.0) for i, j in edges if j == city),
                1.0,
            )
            for city in range(4)
        ]
        return tuple(out_rows + in_rows)

    def math_spec(self) -> MathModelSpec:
        """Return MTZ-style MILP Mathematical Model IR for asymmetric 4-city TSP.

        Returns:
            MathModelSpec: Validated MILP TSP specification.
        """
        edges = self._directed_edges()
        obj_terms = tuple(LinearTerm(f"x_{i}_{j}", self.distances[i][j]) for i, j in edges)
        return MathModelSpec(
            schema_version=2,
            family=self.family,
            objective_sense="min",
            variables=self._tsp_variables(edges),
            objective_terms=obj_terms,
            objective_constant=0.0,
            constraints=self._degree_constraints(edges),
        )

    def decoder_spec(self) -> DecoderProgramSpec:
        """Return Decoder Program IR v2 specification using bounded loop and pure tour sum.

        Returns:
            DecoderProgramSpec: Validated v2 TSP decoder program specification.
        """
        return DecoderProgramSpec(
            schema_version=2,
            family=self.family,
            key_dimension=self.dimension,
            key_slices=(KeySliceDecl("tour_priority", 0, self.dimension),),
            scratch_buffers=(ScratchDecl("tour", "u32", self.dimension),),
            functions=(PureFunctionDecl("tour_cost", (("step", "u32"),), "f64", (), 4),),
            statements=(
                StmtDecl("sort_entities", detail="tour_priority"),
                StmtDecl("for_bounded", max_steps=4, detail="accumulate closed tour"),
                StmtDecl("call_pure", callee="tour_cost"),
                StmtDecl("return_eval"),
            ),
            max_fuel=10,
            target="rust",
        )

    @staticmethod
    def golden_cases() -> tuple[GoldenCase, ...]:
        """Return pinned optimal, equal-tie, signed-zero-tie, and reverse asymmetric tours.

        Returns:
            tuple[GoldenCase, ...]: Four deterministic TSP scenarios.
        """
        return (
            GoldenCase("optimal_tour", (0.1, 0.9, 0.2, 0.5), (0, 2, 3, 1), True, 21.0, 21.0),
            GoldenCase("tied_all_equal", (0.5, 0.5, 0.5, 0.5), (0, 1, 2, 3), True, 22.0, 22.0),
            GoldenCase("signed_zero_tie", (0.0, 0.9, -0.0, 0.5), (0, 2, 3, 1), True, 21.0, 21.0),
            GoldenCase("reverse_asymmetric", (0.9, 0.6, 0.3, 0.1), (3, 2, 1, 0), True, 30.0, 30.0),
        )

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> FamilyOutcome:
        """Decode random keys into a Hamiltonian tour and verify closed-tour cost.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length 4.

        Returns:
            FamilyOutcome: Verified tour permutation, feasibility (`True`), and exact length.
        """
        validated = validate_keys(keys, self.dimension)
        tour = sorted_ids(validated)
        if sorted(tour) != list(range(self.dimension)):
            raise RuntimeError("TSP decoder did not produce a valid permutation.")
        cost = math.fsum(
            self.distances[tour[pos]][tour[(pos + 1) % self.dimension]]
            for pos in range(self.dimension)
        )
        return FamilyOutcome(
            family=self.family,
            phenotype=tour,
            feasible=True,
            objective=cost,
            score=cost,
            violations=(),
        )
