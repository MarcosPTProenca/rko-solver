"""Scheduling and continuous quadratic golden fixtures for Issue #208 PR 0.

Objective:
- Pin deterministic oracles and dual-IR specifications for the reduced `scheduling` family
  (eligibility, capacities, time-overlap conflicts, precedence, and fixed activation) and the
  `continuous_numeric` family (box-mapped quadratic objective with linear budget constraint).

Technical approach:
- Reuse shared key coercion, tie-breaking, digest helpers, and outcome containers from
  `general_ir_fixtures`.
- Separate predicate checks into small helpers (`CCN <= 7`) so both runtime decoding and
  independent verification remain readable and compliant with quality gates.

Flow (pseudocode):
1. `SchedulingGoldenFixture`: sort activities by `(key, id)`, check eligibility/capacity/overlap/
   precedence greedily, and independently re-verify every hard rule and fixed activation cost.
2. `ContinuousNumericFixture`: validate `[0, 1]` keys, affine-map to `[lower, upper]`, evaluate
   weighted squared objective, and enforce linear budget violation.
3. Expose `all_golden_fixtures()` across all four distinct optimization families.

Important criteria:
- Fixed resource activation counts once per active resource in scheduling.
- Non-boolean, finite `[0, 1]` key validation rejects malformed continuous inputs loudly.

Inputs/Outputs:
- Input: Random-key sequences or NumPy arrays matching `fixture.dimension`.
- Output: Verified `FamilyOutcome`, `GoldenCase`, `MathModelSpec`, and `DecoderProgramSpec`.
"""

from __future__ import annotations

import math
import numpy as np
from benchmarks.engines import general_ir_spec
from benchmarks.engines.declarative_decoder_fixture import COST_FIXED_ACTIVATION
from benchmarks.engines.declarative_decoder_fixture import UNASSIGNED
from benchmarks.engines.general_ir_fixtures import FacilityLocationFixture
from benchmarks.engines.general_ir_fixtures import FamilyOutcome
from benchmarks.engines.general_ir_fixtures import GoldenCase
from benchmarks.engines.general_ir_fixtures import TspGoldenFixture
from benchmarks.engines.general_ir_fixtures import sha256_payload
from benchmarks.engines.general_ir_fixtures import sorted_ids
from benchmarks.engines.general_ir_fixtures import validate_keys
from collections.abc import Sequence


class SchedulingGoldenFixture:
    """Reduced scheduling fixture with eligibility, capacities, overlap, and precedence.

    Responsibilities:
    - Model four activities across three slotted resources under overlap and precedence rules.
    - Verify fixed resource activation costs and hard constraint satisfaction independently.

    Attributes:
        family (str): Family name (`scheduling`).
        dimension (int): Number of activities (`4`).
    """

    family = "scheduling"
    dimension = 4

    def __init__(self) -> None:
        """Initialize immutable scheduling instance parameters."""
        self.demands = (1, 1, 1, 1)
        self.capacities = (2, 1, 2)
        self.resource_slots = (0, 0, 1)
        self.activation_costs = (10.0, 15.0, 20.0)
        self.eligibility_offsets = (0, 2, 4, 6, 9)
        self.eligibility_targets = (0, 1, 0, 2, 1, 2, 0, 1, 2)
        self.conflicts = ((0, 1),)
        self.precedences = ((0, 2),)
        self.infeasibility_penalty = 1000.0

    def digest(self) -> str:
        """Return deterministic SHA-256 digest of the scheduling instance.

        Returns:
            str: 64-character SHA-256 hex digest.
        """
        return sha256_payload(
            {
                "family": self.family,
                "demands": self.demands,
                "capacities": self.capacities,
                "resource_slots": self.resource_slots,
                "activation_costs": self.activation_costs,
                "eligibility_offsets": self.eligibility_offsets,
                "eligibility_targets": self.eligibility_targets,
                "conflicts": self.conflicts,
                "precedences": self.precedences,
                "penalty": self.infeasibility_penalty,
            }
        )

    def _model_variables(self) -> tuple[general_ir_spec.VarSpec, ...]:
        """Build opening, slot, and assignment binary/integer variables for scheduling IR.

        Returns:
            tuple[general_ir_spec.VarSpec, ...]: Declared model variables.
        """
        vars_list = [general_ir_spec.VarSpec(f"open_{r}", "binary", 0.0, 1.0) for r in range(3)]
        vars_list.extend(
            general_ir_spec.VarSpec(f"slot_{a}", "integer", 0.0, 1.0) for a in range(4)
        )
        for act in range(4):
            vars_list.extend(
                general_ir_spec.VarSpec(f"x_{act}_{r}", "binary", 0.0, 1.0)
                for r in self._candidates(act)
            )
        return tuple(vars_list)

    def math_spec(self) -> general_ir_spec.MathModelSpec:
        """Return Mathematical Model IR capturing scheduling variables, slots, and precedence.

        Returns:
            general_ir_spec.MathModelSpec: Validated scheduling MILP specification.
        """
        constraints = [
            general_ir_spec.ConstraintSpec(
                f"assign_{act}",
                "==",
                tuple(
                    general_ir_spec.LinearTerm(f"x_{act}_{r}", 1.0) for r in self._candidates(act)
                ),
                1.0,
            )
            for act in range(4)
        ]
        constraints.append(
            general_ir_spec.ConstraintSpec(
                "prec_0_2",
                "<=",
                (
                    general_ir_spec.LinearTerm("slot_0", 1.0),
                    general_ir_spec.LinearTerm("slot_2", -1.0),
                ),
                -1.0,
            )
        )
        return general_ir_spec.MathModelSpec(
            schema_version=2,
            family=self.family,
            objective_sense="min",
            variables=self._model_variables(),
            objective_terms=tuple(
                general_ir_spec.LinearTerm(f"open_{r}", self.activation_costs[r]) for r in range(3)
            ),
            objective_constant=0.0,
            constraints=tuple(constraints),
        )

    def decoder_spec(self) -> general_ir_spec.DecoderProgramSpec:
        """Return Decoder Program IR v2 specification with bounded scheduling loop and predicates.

        Returns:
            general_ir_spec.DecoderProgramSpec: Validated v2 scheduling decoder specification.
        """
        return general_ir_spec.DecoderProgramSpec(
            schema_version=2,
            family=self.family,
            key_dimension=self.dimension,
            key_slices=(general_ir_spec.KeySliceDecl("activity_priority", 0, self.dimension),),
            scratch_buffers=(
                general_ir_spec.ScratchDecl("assignments", "i64", self.dimension),
                general_ir_spec.ScratchDecl("remaining", "i64", 3),
            ),
            functions=(
                general_ir_spec.PureFunctionDecl(
                    "fits_predicates", (("act", "entity_id"),), "bool", (), 3
                ),
            ),
            statements=(
                general_ir_spec.StmtDecl("sort_entities", detail="activity_priority"),
                general_ir_spec.StmtDecl(
                    "for_bounded", max_steps=4, detail="schedule eligible activities"
                ),
                general_ir_spec.StmtDecl("call_pure", callee="fits_predicates"),
                general_ir_spec.StmtDecl("if_branch", detail="check capacity, overlap, precedence"),
                general_ir_spec.StmtDecl("scratch_write", target="assignments"),
                general_ir_spec.StmtDecl("reduce_cost", cost_mode=COST_FIXED_ACTIVATION),
                general_ir_spec.StmtDecl("return_eval"),
            ),
            max_fuel=16,
            target="rust",
        )

    @staticmethod
    def golden_cases() -> tuple[GoldenCase, ...]:
        """Return pinned tie, signed-zero, precedence-trap, and overlap-trap cases.

        Returns:
            tuple[GoldenCase, ...]: Four deterministic scheduling scenarios.
        """
        return (
            GoldenCase("tied_all_equal", (0.5, 0.5, 0.5, 0.5), (0, 2, 2, 0), True, 30.0, 30.0),
            GoldenCase("signed_zero_tie", (-0.0, 0.0, 0.2, 0.3), (0, 2, 2, 0), True, 30.0, 30.0),
            GoldenCase(
                "infeasible_precedence_trap",
                (0.9, 0.5, 0.1, 0.8),
                (-1, 0, 1, 0),
                False,
                25.0,
                1025.0,
            ),
            GoldenCase(
                "infeasible_overlap_trap",
                (0.2, 0.1, 0.6, 0.9),
                (-1, 0, 1, 0),
                False,
                25.0,
                1025.0,
            ),
        )

    def _candidates(self, activity: int) -> tuple[int, ...]:
        """Return ordered eligible resource candidates for one activity.

        Args:
            activity (int): Activity index in `0..4`.

        Returns:
            tuple[int, ...]: Candidate resource indices.
        """
        start = self.eligibility_offsets[activity]
        stop = self.eligibility_offsets[activity + 1]
        return self.eligibility_targets[start:stop]

    def _conflicts_ok(self, activity: int, slot: int, assigned: list[int]) -> bool:
        """Check whether any already-scheduled conflicting activity occupies `slot`.

        Args:
            activity (int): Candidate activity index.
            slot (int): Candidate resource time slot.
            assigned (list[int]): Current activity-to-resource assignments.

        Returns:
            bool: True if no time-overlap conflict is triggered.
        """
        for a, b in self.conflicts:
            if activity not in (a, b):
                continue
            other = b if activity == a else a
            if assigned[other] != UNASSIGNED and slot == self.resource_slots[assigned[other]]:
                return False
        return True

    def _precedence_pair_ok(
        self,
        activity: int,
        slot: int,
        pair: tuple[int, int],
        assigned: list[int],
    ) -> bool:
        """Check one directed precedence edge against already-scheduled neighbors.

        Args:
            activity (int): Candidate activity index.
            slot (int): Candidate resource time slot.
            pair (tuple[int, int]): Directed `(predecessor, successor)` pair.
            assigned (list[int]): Current activity-to-resource assignments.

        Returns:
            bool: True if `pair` permits assigning `activity` to `slot`.
        """
        pred, succ = pair
        if activity == pred and assigned[succ] != UNASSIGNED:
            return slot < self.resource_slots[assigned[succ]]
        if activity == succ and assigned[pred] != UNASSIGNED:
            return self.resource_slots[assigned[pred]] < slot
        return True

    def _precedence_ok(self, activity: int, slot: int, assigned: list[int]) -> bool:
        """Check all directed precedence pairs against already-scheduled neighbors.

        Args:
            activity (int): Candidate activity index.
            slot (int): Candidate resource time slot.
            assigned (list[int]): Current activity-to-resource assignments.

        Returns:
            bool: True if all scheduled precedence partners remain strictly ordered.
        """
        return all(
            self._precedence_pair_ok(activity, slot, pair, assigned) for pair in self.precedences
        )

    def _fits(self, activity: int, res: int, remaining: list[int], assigned: list[int]) -> bool:
        """Check capacity, time-overlap conflict, and precedence predicates for one candidate.

        Args:
            activity (int): Activity being scheduled.
            res (int): Candidate resource index.
            remaining (list[int]): Mutable remaining capacity per resource.
            assigned (list[int]): Already assigned resources (`-1` if unscheduled).

        Returns:
            bool: True if all hard scheduling predicates allow `activity -> res`.
        """
        if remaining[res] < self.demands[activity]:
            return False
        slot = self.resource_slots[res]
        return self._conflicts_ok(activity, slot, assigned) and self._precedence_ok(
            activity, slot, assigned
        )

    def _verify_usage(self, assigned: tuple[int, ...]) -> tuple[list[int], list[str]]:
        """Check eligibility and resource capacities and return resource usage loads.

        Args:
            assigned (tuple[int, ...]): Decoded resource per activity or `-1`.

        Returns:
            tuple[list[int], list[str]]: Resource loads and eligibility/capacity violation tags.
        """
        used = [0, 0, 0]
        violations: list[str] = []
        for act, res in enumerate(assigned):
            if res == UNASSIGNED:
                violations.append(f"unassigned:{act}")
                continue
            if res not in self._candidates(act):
                violations.append(f"ineligible:{act}->{res}")
            used[res] += self.demands[act]
        violations.extend(
            f"capacity:{res}" for res, load in enumerate(used) if load > self.capacities[res]
        )
        return used, violations

    def _verify_pair_rules(self, assigned: tuple[int, ...], violations: list[str]) -> None:
        """Append overlap-conflict and precedence violations observed in `assigned`.

        Args:
            assigned (tuple[int, ...]): Decoded resource per activity or `-1`.
            violations (list[str]): Mutable violation list.
        """
        for a, b in self.conflicts:
            if UNASSIGNED not in (assigned[a], assigned[b]):
                if self.resource_slots[assigned[a]] == self.resource_slots[assigned[b]]:
                    violations.append(f"overlap:{a}-{b}")
        for pred, succ in self.precedences:
            if UNASSIGNED not in (assigned[pred], assigned[succ]):
                if not (self.resource_slots[assigned[pred]] < self.resource_slots[assigned[succ]]):
                    violations.append(f"precedence:{pred}->{succ}")

    def _verify_schedule(self, assigned: tuple[int, ...]) -> tuple[float, list[str]]:
        """Independently check every scheduling constraint and fixed activation cost.

        Args:
            assigned (tuple[int, ...]): Decoded resource per activity or `-1`.

        Returns:
            tuple[float, list[str]]: Verified activation objective and violation tags.
        """
        used, violations = self._verify_usage(assigned)
        self._verify_pair_rules(assigned, violations)
        obj = math.fsum(self.activation_costs[r] for r, load in enumerate(used) if load > 0)
        return obj, violations

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> FamilyOutcome:
        """Decode activity keys into a verified schedule under overlap and precedence rules.

        Args:
            keys (Sequence[float] | np.ndarray): Random-key vector of length 4.

        Returns:
            FamilyOutcome: Verified schedule assignments, feasibility, activation cost, and score.
        """
        validated = validate_keys(keys, self.dimension)
        order = sorted_ids(validated)
        remaining = list(self.capacities)
        assigned = [UNASSIGNED] * self.dimension
        for act in order:
            for res in self._candidates(act):
                if self._fits(act, res, remaining, assigned):
                    remaining[res] -= self.demands[act]
                    assigned[act] = res
                    break
        phenotype = tuple(assigned)
        unassigned = sum(1 for res in phenotype if res == UNASSIGNED)
        obj, violations = self._verify_schedule(phenotype)
        score = obj + self.infeasibility_penalty * float(unassigned)
        return FamilyOutcome(
            family=self.family,
            phenotype=phenotype,
            feasible=(unassigned == 0 and not violations),
            objective=obj,
            score=score,
            violations=tuple(violations),
        )


class ContinuousNumericFixture:
    """Bounded continuous quadratic objective fixture with an explicit linear budget constraint.

    Responsibilities:
    - Exercise non-combinatorial continuous box mapping `[lower, upper]` and constraint penalties.
    - Verify bounds and linear budget feasibility independently from scalar score.

    Attributes:
        family (str): Family name (`continuous_numeric`).
        dimension (int): Number of continuous variables (`3`).
    """

    family = "continuous_numeric"
    dimension = 3

    def __init__(self) -> None:
        """Initialize continuous domain bounds, quadratic targets, and linear budget."""
        self.lower = (-2.0, -2.0, -2.0)
        self.upper = (3.0, 3.0, 3.0)
        self.targets = (1.0, 0.5, -0.5)
        self.weights = (2.0, 1.0, 4.0)
        self.budget = 2.0
        self.penalty_weight = 100.0

    def digest(self) -> str:
        """Return deterministic SHA-256 digest of the continuous numeric instance.

        Returns:
            str: 64-character SHA-256 hex digest.
        """
        return sha256_payload(
            {
                "family": self.family,
                "lower": self.lower,
                "upper": self.upper,
                "targets": self.targets,
                "weights": self.weights,
                "budget": self.budget,
                "penalty": self.penalty_weight,
            }
        )

    def math_spec(self) -> general_ir_spec.MathModelSpec:
        """Return Mathematical Model IR capturing continuous bounds, budget, and quadratic cost.

        Returns:
            general_ir_spec.MathModelSpec: Validated continuous quadratic specification.
        """
        variables = tuple(
            general_ir_spec.VarSpec(f"x_{i}", "continuous", self.lower[i], self.upper[i])
            for i in range(3)
        )
        obj_linear = tuple(
            general_ir_spec.LinearTerm(f"x_{i}", -2.0 * self.weights[i] * self.targets[i])
            for i in range(3)
        )
        obj_quad = tuple(
            general_ir_spec.QuadTerm(f"x_{i}", f"x_{i}", self.weights[i]) for i in range(3)
        )
        const = math.fsum(self.weights[i] * (self.targets[i] ** 2) for i in range(3))
        budget_row = general_ir_spec.ConstraintSpec(
            "linear_budget",
            "<=",
            tuple(general_ir_spec.LinearTerm(f"x_{i}", 1.0) for i in range(3)),
            self.budget,
        )
        return general_ir_spec.MathModelSpec(
            schema_version=2,
            family=self.family,
            objective_sense="min",
            variables=variables,
            objective_terms=obj_linear,
            objective_constant=const,
            constraints=(budget_row,),
            objective_quad_terms=obj_quad,
        )

    def decoder_spec(self) -> general_ir_spec.DecoderProgramSpec:
        """Return Decoder Program IR v2 specification for affine mapping and budget scoring.

        Returns:
            general_ir_spec.DecoderProgramSpec: Validated v2 continuous decoder specification.
        """
        return general_ir_spec.DecoderProgramSpec(
            schema_version=2,
            family=self.family,
            key_dimension=self.dimension,
            key_slices=(general_ir_spec.KeySliceDecl("box_coords", 0, self.dimension),),
            scratch_buffers=(general_ir_spec.ScratchDecl("x", "f64", self.dimension),),
            functions=(
                general_ir_spec.PureFunctionDecl(
                    "weighted_sq_loss", (("idx", "u32"),), "f64", (), 3
                ),
            ),
            statements=(
                general_ir_spec.StmtDecl(
                    "for_bounded", max_steps=3, detail="affine map keys to [lower, upper]"
                ),
                general_ir_spec.StmtDecl("call_pure", callee="weighted_sq_loss"),
                general_ir_spec.StmtDecl("if_branch", detail="penalize sum(x) > budget"),
                general_ir_spec.StmtDecl("return_eval"),
            ),
            max_fuel=10,
            target="rust",
        )

    @staticmethod
    def golden_cases() -> tuple[GoldenCase, ...]:
        """Return pinned exact optimum, feasible boundary, and infeasible budget cases.

        Returns:
            tuple[GoldenCase, ...]: Three deterministic continuous numeric scenarios.
        """
        return (
            GoldenCase("exact_optimum", (0.6, 0.5, 0.3), (1.0, 0.5, -0.5), True, 0.0, 0.0),
            GoldenCase("feasible_boundary", (0.8, 0.6, 0.2), (2.0, 1.0, -1.0), True, 3.25, 3.25),
            GoldenCase(
                "infeasible_over_budget",
                (1.0, 1.0, 0.6),
                (3.0, 3.0, 1.0),
                False,
                23.25,
                523.25,
            ),
        )

    def evaluate(self, keys: Sequence[float] | np.ndarray) -> FamilyOutcome:
        """Map `[0, 1]` keys onto box bounds and evaluate quadratic cost and budget feasibility.

        Args:
            keys (Sequence[float] | np.ndarray): Unit-interval random keys of length 3.

        Returns:
            FamilyOutcome: Verified real coordinates, feasibility, quadratic objective, and score.
        """
        validated = validate_keys(keys, self.dimension, unit_interval=True)
        coords = tuple(
            self.lower[i] + validated[i] * (self.upper[i] - self.lower[i])
            for i in range(self.dimension)
        )
        violations: list[str] = [
            f"bounds:{idx}"
            for idx, val in enumerate(coords)
            if val < self.lower[idx] - 1e-12 or val > self.upper[idx] + 1e-12
        ]
        excess = max(0.0, math.fsum(coords) - self.budget)
        if excess > 1e-12:
            violations.append("linear_budget")
        objective = math.fsum(
            self.weights[i] * ((coords[i] - self.targets[i]) ** 2) for i in range(self.dimension)
        )
        score = objective + self.penalty_weight * excess
        return FamilyOutcome(
            family=self.family,
            phenotype=coords,
            feasible=(not violations),
            objective=objective,
            score=score,
            violations=tuple(violations),
        )


GoldenFixture = (
    FacilityLocationFixture | TspGoldenFixture | SchedulingGoldenFixture | ContinuousNumericFixture
)


def all_golden_fixtures() -> tuple[GoldenFixture, ...]:
    """Return the four distinct golden family fixtures in canonical order.

    Returns:
        tuple[GoldenFixture, ...]: Facility, TSP, scheduling, and continuous numeric fixtures.
    """
    return (
        FacilityLocationFixture(),
        TspGoldenFixture(),
        SchedulingGoldenFixture(),
        ContinuousNumericFixture(),
    )
