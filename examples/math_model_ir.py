"""End-to-end Mathematical Model IR examples solved natively in Rust.

Objective:
- Demonstrate typed, versioned `MathModelIR` formulation, compilation to native Rust
  (`CompiledMathModel`), native `RKO(..., engine="rust")` portfolio search, and
  independent verification via `MathModelOracle` across two distinct mathematical families:
  1. Capacitated Facility Location (binary/MIP, verifying single-count activation cost).
  2. Multi-Resource Production Planning (mixed-integer linear program with continuous
     production quantities and binary setup indicators).

Technical approach:
- Build each model declaratively with `MathModel` indexed variables, parameters, affine
  expressions, and linear constraints.
- Compile once to Rust through `CompiledMathModel` (reusing `CompiledLinearModel`), solve
  natively, and verify the returned incumbent with `MathModelOracle`.

Flow (pseudocode):
1. Construct the Facility Location MIP and solve with `RKO(..., engine="rust")`.
2. Construct the Production Planning MILP and solve with `RKO(..., engine="rust")`.
3. Verify both incumbents independently with `MathModelOracle` and print summary evidence.

Important criteria:
- No Python callbacks execute inside the native search loop.
- Every reported objective and feasibility status is checked by the independent oracle.

Inputs/Outputs:
- Input: Deterministic instance parameters embedded in the example builders.
- Output: Verified `(RKOResult, MathModelEvaluation, MathOracleReport)` tuples.
"""

from __future__ import annotations

from collections.abc import Mapping
from rko_solver import RKO
from rko_solver import CompiledMathModel
from rko_solver import MathModel
from rko_solver import MathModelEvaluation
from rko_solver import MathOracleReport
from rko_solver import RKOResult
from rko_solver import solve_compiled
from typing import Any

_IndexKey = str | int | tuple[str | int, ...]
_ParamTable = dict[_IndexKey, float]


def _facility_parameters(
    model: MathModel,
) -> tuple[_ParamTable, _ParamTable, _ParamTable, _ParamTable]:
    """Register facility opening, capacity, customer demand, and shipping parameter tables.

    Args:
        model (MathModel): Target mathematical model builder.

    Returns:
        tuple[_ParamTable, _ParamTable, _ParamTable, _ParamTable]:
            `(open_cost, capacity, demand, ship_cost)` validated parameter tables.
    """
    open_cost = model.add_parameter_table("open_cost", {"F0": 20.0, "F1": 15.0, "F2": 25.0})
    capacity = model.add_parameter_table("capacity", {"F0": 5.0, "F1": 4.0, "F2": 6.0})
    demand = model.add_parameter_table("demand", {"C0": 2.0, "C1": 2.0, "C2": 1.0, "C3": 2.0})
    ship_cost = model.add_parameter_table(
        "ship_cost",
        {
            ("C0", "F0"): 2.0,
            ("C0", "F1"): 4.0,
            ("C0", "F2"): 5.0,
            ("C1", "F0"): 3.0,
            ("C1", "F1"): 2.0,
            ("C1", "F2"): 4.0,
            ("C2", "F0"): 4.0,
            ("C2", "F1"): 1.0,
            ("C2", "F2"): 3.0,
            ("C3", "F0"): 5.0,
            ("C3", "F1"): 3.0,
            ("C3", "F2"): 2.0,
        },
    )
    return open_cost, capacity, demand, ship_cost


def _add_facility_constraints(
    model: MathModel,
    y: Mapping[_IndexKey, Any],
    x: Mapping[_IndexKey, Any],
    tables: tuple[_ParamTable, _ParamTable],
) -> None:
    """Attach customer demand equalities and facility capacity inequalities.

    Args:
        model (MathModel): Target mathematical model builder.
        y (Mapping[_IndexKey, Any]): Binary facility-opening variable handles.
        x (Mapping[_IndexKey, Any]): Binary customer-facility assignment handles.
        tables (tuple[_ParamTable, _ParamTable]): `(demand, capacity)` parameter tables.
    """
    demand, capacity = tables
    facilities = ("F0", "F1", "F2")
    customers = ("C0", "C1", "C2", "C3")
    for c in customers:
        model.add_eq(f"demand_{c}", model.sum(x[(c, f)] for f in facilities), 1.0)
    for f in facilities:
        model.add_le(
            f"cap_{f}",
            model.sum(demand[c] * x[(c, f)] for c in customers),
            capacity[f] * y[f],
        )


def build_facility_location_model() -> MathModel:
    """Build a small capacitated facility location MIP with opening and shipping costs.

    Returns:
        MathModel: Declarative MIP model with binary opening and assignment variables.
    """
    facilities = ("F0", "F1", "F2")
    customers = ("C0", "C1", "C2", "C3")

    model = MathModel(name="capacitated_facility_location")
    open_cost, capacity, demand, ship_cost = _facility_parameters(model)

    y = model.add_vars("open", facilities, domain="binary")
    x = model.add_vars(
        "assign",
        [(c, f) for c in customers for f in facilities],
        domain="binary",
    )

    model.minimize(
        model.sum(open_cost[f] * y[f] for f in facilities)
        + model.sum(ship_cost[(c, f)] * x[(c, f)] for c in customers for f in facilities)
    )
    _add_facility_constraints(model, y, x, (demand, capacity))
    return model


def build_production_planning_model() -> MathModel:
    """Build a mixed-integer production planning model with continuous and binary variables.

    Returns:
        MathModel: Declarative MILP maximizing net profit under resource capacities.
    """
    products = ("P0", "P1", "P2")
    model = MathModel(name="production_planning_milp")
    profit = model.add_parameter_table("unit_profit", {"P0": 12.0, "P1": 18.0, "P2": 15.0})
    setup_cost = model.add_parameter_table("setup_cost", {"P0": 10.0, "P1": 16.0, "P2": 12.0})
    max_qty = model.add_parameter_table("max_qty", {"P0": 6.0, "P1": 5.0, "P2": 6.0})
    machine_hrs = model.add_parameter_table("machine_hrs", {"P0": 2.0, "P1": 3.0, "P2": 2.5})
    labor_hrs = model.add_parameter_table("labor_hrs", {"P0": 1.5, "P1": 2.0, "P2": 2.5})
    machine_budget = model.add_parameter("machine_budget", 16.0)
    labor_budget = model.add_parameter("labor_budget", 14.0)
    min_total_output = model.add_parameter("min_total_output", 4.0)

    setup = model.add_vars("setup", products, domain="binary")
    qty = {
        p: model.add_var(f"qty[{p}]", domain="continuous", lower=0.0, upper=max_qty[p])
        for p in products
    }

    model.maximize(model.sum(profit[p] * qty[p] - setup_cost[p] * setup[p] for p in products))

    model.add_le(
        "machine_capacity",
        model.sum(machine_hrs[p] * qty[p] for p in products),
        machine_budget,
    )
    model.add_le(
        "labor_capacity",
        model.sum(labor_hrs[p] * qty[p] for p in products),
        labor_budget,
    )
    model.add_ge(
        "min_output",
        model.sum(qty[p] for p in products),
        min_total_output,
    )
    for p in products:
        model.add_le(f"setup_link_{p}", qty[p], max_qty[p] * setup[p])

    return model


def solve_and_verify(
    model: MathModel,
    *,
    max_evaluations: int = 2000,
    seed: int = 42,
) -> tuple[RKOResult, MathModelEvaluation, MathOracleReport]:
    """Compile `model` to Rust, run `RKO(..., engine="rust")`, and verify independently.

    Args:
        model (MathModel): Declarative mathematical model builder.
        max_evaluations (int): Evaluation cap per search algorithm.
        seed (int): Deterministic random seed.

    Returns:
        tuple[RKOResult, MathModelEvaluation, MathOracleReport]: Search result, native
            decoded witness, and independent oracle report.
    """
    compiled: CompiledMathModel = model.compile(target="rust", scoring="feasibility_first")
    result = RKO(
        compiled,
        engine="rust",
        algorithms=["SA", "ILS"],
        random_state=seed,
        max_evaluations=max_evaluations,
    ).solve(5)
    decoded = compiled.decode(result.keys)
    report = compiled.verify(result.keys)
    return result, decoded, report


def build_quadratic_models() -> tuple[MathModel, MathModel]:
    """Build bounded quadratic minimization and maximization `MathModel` examples.

    Returns:
        tuple[MathModel, MathModel]: Minimization and maximization quadratic models.
    """
    qp_min = MathModel(name="quadratic_allocation_min")
    x = qp_min.add_var("x", domain="continuous", lower=0.0, upper=4.0)
    y = qp_min.add_var("y", domain="continuous", lower=0.0, upper=4.0)
    qp_min.add_ge("min_alloc", x + y, 3.0)
    qp_min.minimize_quadratic(x + y, [(x, x, 1.0), (y, y, 2.0), (x, y, -0.5)])

    qp_max = MathModel(name="quadratic_binary_max")
    u = qp_max.add_var("u", domain="binary")
    v = qp_max.add_var("v", domain="binary")
    qp_max.add_le("cap_uv", u + v, 2.0)
    qp_max.maximize_quadratic(2.0 * u + v, [(u, v, 3.0)])
    return qp_min, qp_max


def main() -> None:
    """Run linear and quadratic Mathematical Model IR examples with verified summaries."""
    for builder in (build_facility_location_model, build_production_planning_model):
        model = builder()
        result, decoded, report = solve_and_verify(model)
        print(
            f"{model.name}: engine={result.engine} feasible={report.feasible} "
            f"objective={report.objective:.4f} native_obj={decoded.objective:.4f} "
            f"max_viol={report.max_violation:.2e}"
        )
    for qmodel in build_quadratic_models():
        outcome = solve_compiled(qmodel, max_evaluations=800, random_state=42)
        print(
            f"{qmodel.name}: spec_kind={outcome.spec_kind} feasible={outcome.feasible} "
            f"objective={outcome.objective:.4f} verified={outcome.oracle_verified}"
        )


if __name__ == "__main__":
    main()
