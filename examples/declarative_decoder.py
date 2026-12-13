"""Demonstrate end-to-end compilation and native Rust solving of a declarative decoder.

Objective:
- Compile a minimal capacity-constrained CSR assignment decoder from Python to Rust and solve it
  through `RKO(..., engine="rust")` without Python callbacks during search.

Technical approach:
- Build immutable `DecoderData` arrays matching the Slice 0 reference assignment fixture.
- Define key layout, deterministic entity sort, first-feasible CSR assignment, and cost
  reduction through `Decoder`, compile once for Rust, solve with `ILS`, and inspect the decoded
  phenotype via `program.decode(result.keys)`.

Flow (pseudocode):
1. Construct `DecoderData` from entity demands, resource capacities, CSR eligibility, and costs.
2. Build and minimize the typed declarative pipeline in `Decoder`.
3. Compile to `CompiledProgram(target="rust")` once before optimization.
4. Run `RKO(program, engine="rust", ...)` and print JSON result and decoded assignment evidence.

Important criteria:
- Search evaluations run natively in Rust without Python callbacks or GIL acquisition.
- Unsupported operations or `engine="python"` fail explicitly rather than falling back.

Inputs/Outputs:
- Input: Optional `--max-evaluations`, `--time-limit`, and `--cost-mode` CLI flags.
- Output: JSON report showing solver engine, evaluations, cost, objective, and assignments.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from rko_solver import RKO
from rko_solver import Decoder
from rko_solver import DecoderData
from rko_solver.declarative import COST_FIXED_ACTIVATION
from rko_solver.declarative import COST_PER_ASSIGNMENT


def run_example(
    max_evaluations: int = 500,
    time_limit: float = 10.0,
    cost_mode: str = COST_PER_ASSIGNMENT,
) -> dict[str, object]:
    """Compile the reference CSR assignment decoder and solve it on the Rust engine.

    Args:
        max_evaluations (int): Evaluation cap passed to `RKO`.
        time_limit (float): Wall-clock time budget in seconds.
        cost_mode (str): Objective cost mode (`per_assignment` or `fixed_activation`).

    Returns:
        dict[str, object]: JSON-serializable summary of solver output and decoded phenotype.

    Raises:
        ValueError: If CLI parameters or decoder settings are invalid.
    """
    data = DecoderData.from_arrays(
        demands=[1, 1, 1],
        capacities=[2, 1],
        eligibility_offsets=[0, 2, 3, 4],
        eligibility_ids=[1, 0, 1, 0],
        costs=[10.0, 25.0],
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
    decoder.minimize(decoder.assignment_cost(assignments, "costs", mode=cost_mode))
    program = decoder.compile(data, target="rust")
    result = RKO(
        program,
        engine="rust",
        algorithms=["ILS"],
        random_state=42,
        max_evaluations=max_evaluations,
    ).solve(time_limit)
    decoded = program.decode(result.keys)
    return {
        "engine": result.engine,
        "target": program.target,
        "schema_version": program.schema_version,
        "instance_digest": program.instance_digest,
        "cost": result.cost,
        "evaluations": result.searches[0].n_evaluations if result.searches else 0,
        "decoded": decoded.to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments, execute the declarative decoder solve, and print JSON output.

    Args:
        argv (Sequence[str] | None): Optional CLI argument list; None reads `sys.argv`.

    Raises:
        ValueError: If decoder compilation or solver execution rejects the settings.
    """
    parser = argparse.ArgumentParser(description="Run the Slice 1 declarative decoder example.")
    parser.add_argument("--max-evaluations", type=int, default=500)
    parser.add_argument("--time-limit", type=float, default=10.0)
    parser.add_argument(
        "--cost-mode",
        choices=(COST_PER_ASSIGNMENT, COST_FIXED_ACTIVATION),
        default=COST_PER_ASSIGNMENT,
    )
    args = parser.parse_args(argv)
    summary = run_example(
        max_evaluations=args.max_evaluations,
        time_limit=args.time_limit,
        cost_mode=args.cost_mode,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
