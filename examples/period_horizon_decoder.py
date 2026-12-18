"""Solve a two-period assignment through `PeriodHorizon` on the native Rust engine.

Objective:
- Show how per-period capacities and entity windows compile into one declarative decoder.

Technical approach:
- Expand `(resource, period)` pairs into virtual resources with `PeriodHorizon.expand`.
- Reuse the single-level `assign` decoder and map virtual identifiers back with `decode`.

Flow (pseudocode):
1. Build a `PeriodHorizon` from per-resource, per-period capacities and costs.
2. Expand entity eligibility and inclusive period windows into `DecoderData`.
3. Compile the shared `assign` pipeline for Rust and solve it with `RKO`.
4. Report each entity as `(period, resource)` or `None`.

Important criteria:
- Search runs natively without Python callbacks.
- Entities outside every admissible pair stay unassigned and make the result infeasible.

Inputs/Outputs:
- Input: Optional evaluation cap and time limit.
- Output: JSON-serializable dictionary with cost, feasibility and `(period, resource)` pairs.
"""

from __future__ import annotations

import json
from rko_solver import RKO
from rko_solver import Decoder
from rko_solver.declarative import PeriodHorizon


def run_example(max_evaluations: int = 200, time_limit: float = 10.0) -> dict[str, object]:
    """Compile and solve a two-resource, two-period assignment.

    Args:
        max_evaluations (int): Evaluation cap passed to `RKO`.
        time_limit (float): Wall-clock time budget in seconds.

    Returns:
        dict[str, object]: Cost, feasibility and the `(period, resource)` pair of each entity.

    Raises:
        ValueError: If the horizon, windows or solver settings are invalid.
    """
    horizon = PeriodHorizon.from_arrays(capacities=[[1, 1], [1, 1]], costs=[[1.0, 1.0], [2.0, 2.0]])
    data = horizon.expand(
        demands=[1, 1, 1],
        eligibility_offsets=[0, 2, 3, 5],
        eligibility_ids=[0, 1, 0, 0, 1],
        window_start=[0, 1, 0],
        window_end=[1, 1, 1],
    )
    decoder = Decoder.define(key_layout={"priority": data.entity_count})
    order = decoder.sort("entities", by=decoder.keys("priority"))
    assignments = decoder.assign(
        order,
        candidates="eligibility",
        policy="first_feasible",
        capacity="capacities",
        demand="demands",
    )
    decoder.minimize(decoder.assignment_cost(assignments, "costs", mode="per_assignment"))
    program = decoder.compile(data, target="rust")
    result = RKO(
        program, engine="rust", algorithms=["ILS"], random_state=7, max_evaluations=max_evaluations
    ).solve(time_limit)
    decoded = program.decode(result.keys)
    return {
        "engine": result.engine,
        "cost": result.cost,
        "feasible": decoded.feasible,
        "placements": horizon.decode(decoded.assignments),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
