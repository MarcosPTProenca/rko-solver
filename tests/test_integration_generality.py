"""Integration and generality test suite (PR 6) across diverse optimization families.

Objective:
- Prove that `compile_problem` and `solve_compiled` unify `MathModel`, `MathModelIR`,
  `CompiledLinearModel`, `DecoderProgramBuilder`, `DecoderProgramIR`, and declarative
  `Decoder` into native Rust solves without custom Python callbacks.

Technical approach:
- Exercise four distinct problem families not built into `rko-core`:
  1. Generalized Assignment Problem (GAP) via `MathModel`.
  2. Multi-Period Lot-Sizing with binary setup and continuous production via `MathModel`.
  3. Two-Machine Permutation Flow-Shop Makespan via `DecoderProgramBuilder`.
  4. Weighted Set Cover with explicit feasibility violation tracking via `DecoderProgramBuilder`.
- Verify `CompiledLinearModel` bridging into `CompiledMathModel` and strict rejection of
  raw Python callables (no silent fallback).

Flow (pseudocode):
1. Build each problem family using only the general IRs.
2. Solve natively via `solve_compiled(..., verify_oracle=True)` with `n_jobs=2`.
3. Assert native Rust execution, feasibility, and exact independent-oracle parity.

Important criteria:
- Zero domain-specific Rust kernels or Python callbacks are used.

Inputs/Outputs:
- Input: four diverse combinatorial/MILP problem instances and invalid callback inputs.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from rko_solver import CompiledDecoderProgram
from rko_solver import CompiledMathModel
from rko_solver import CompiledProgram
from rko_solver import CompiledSolveOutcome
from rko_solver import DecodedProgramResult
from rko_solver import Decoder
from rko_solver import DecoderData
from rko_solver import DecoderProgramBuilder
from rko_solver import MathModel
from rko_solver import MathOracleReport
from rko_solver import compile_problem
from rko_solver import solve_compiled
from rko_solver.modeling import DecoderProgramOracle
from rko_solver.modeling import MathModelEvaluation
from rko_solver.modeling import MathModelOracle
from rko_solver.modeling.integration import _decode_and_verify
from threading import Barrier
from typing import Any

LOT_SIZING_DEMANDS = (4.0, 6.0, 5.0)


def _build_gap_model() -> MathModel:
    """Build a Generalized Assignment Problem (3 agents, 5 jobs) in `MathModel`.

    Returns:
        MathModel: Binary GAP formulation with assignment equalities and agent capacities.
    """
    m = MathModel("gap_3x5")
    agents = range(3)
    jobs = range(5)
    costs = [
        [10.0, 14.0, 12.0, 9.0, 11.0],
        [12.0, 8.0, 15.0, 11.0, 10.0],
        [9.0, 13.0, 7.0, 14.0, 8.0],
    ]
    weights = [
        [4.0, 5.0, 3.0, 4.0, 3.0],
        [5.0, 3.0, 4.0, 3.0, 4.0],
        [3.0, 4.0, 5.0, 4.0, 3.0],
    ]
    caps = [9.0, 9.0, 9.0]
    x = m.add_vars("x", [(a, j) for a in agents for j in jobs], domain="binary")
    for j in jobs:
        m.add_constraint(f"assign_job_{j}", sum(x[a, j] for a in agents), lower=1.0, upper=1.0)
    for a in agents:
        m.add_constraint(
            f"cap_agent_{a}",
            sum(weights[a][j] * x[a, j] for j in jobs),
            upper=caps[a],
        )
    m.minimize(sum(costs[a][j] * x[a, j] for a in agents for j in jobs))
    return m


def _build_lot_sizing_model(*, eliminate_inventory: bool = False) -> MathModel:
    """Build the original or algebraically equivalent three-period lot-sizing model.

    Args:
        eliminate_inventory (bool): Substitute cumulative production minus cumulative demand
            for inventory, preserving its bounds and contribution to the objective.

    Returns:
        MathModel: Mixed-integer linear model with binary setups and continuous production.
    """
    m = MathModel("lot_sizing_3p")
    periods = range(len(LOT_SIZING_DEMANDS))
    setup_cost = [20.0, 18.0, 22.0]
    prod_cost = [2.0, 2.5, 2.0]
    hold_cost = [0.5, 0.5, 0.5]
    cap = 10.0

    y = m.add_vars("setup", periods, domain="binary")
    p = m.add_vars("prod", periods, domain="continuous", lower=0.0, upper=cap)
    storage = cap * len(periods)
    if eliminate_inventory:
        reduced_inventory = [
            sum(p[j] - LOT_SIZING_DEMANDS[j] for j in range(t + 1)) for t in periods
        ]
        for t in periods:
            m.add_constraint(f"stock_{t}", reduced_inventory[t], lower=0.0, upper=storage)
        inventory = reduced_inventory
    else:
        stock = m.add_vars("inventory", periods, lower=0.0, upper=storage)
        inventory = [stock[t] for t in periods]
        for t, demand in enumerate(LOT_SIZING_DEMANDS):
            previous = inventory[t - 1] if t else 0.0
            m.add_constraint(
                f"balance_{t}", previous + p[t] - inventory[t], lower=demand, upper=demand
            )

    for t in periods:
        m.add_constraint(f"cap_{t}", p[t] - cap * y[t], upper=0.0)

    m.minimize(
        sum(
            setup_cost[t] * y[t] + prod_cost[t] * p[t] + hold_cost[t] * inventory[t]
            for t in periods
        )
    )
    return m


def _build_flowshop_program(deadline: float | None = None) -> DecoderProgramBuilder:
    """Build a two-machine permutation flow-shop decoder.

    Args:
        deadline (float | None): Optional upper bound on makespan.

    Returns:
        DecoderProgramBuilder: General permutation flow-shop makespan decoder.
    """
    p1 = [3.0, 6.0, 2.0, 7.0, 4.0]
    p2 = [5.0, 2.0, 6.0, 3.0, 5.0]
    n = len(p1)

    b = DecoderProgramBuilder(key_dimension=n, max_fuel=10_000, infeasibility_penalty=1_000.0)
    d1 = b.data_f64("p1", p1)
    d2 = b.data_f64("p2", p2)
    order = b.scratch_i64("order", n)
    b.set_output_i64(order)

    idx = b.var_i64("idx")
    job = b.var_i64("job")
    c1 = b.var_f64("c1")
    c2 = b.var_f64("c2")

    b.sort_key_indices(0, n, order)
    b.set_f64(c1, 0.0)
    b.set_f64(c2, 0.0)
    with b.for_range(idx, 0, n, max_steps=n):
        b.set_i64(job, order.at_i64(idx.expr_i64()))
        b.set_f64(c1, c1.expr_f64() + d1.at_f64(job.expr_i64()))
        b.set_f64(c2, c1.expr_f64().max(c2.expr_f64()) + d2.at_f64(job.expr_i64()))
    if deadline is not None:
        with b.if_then(c2.expr_f64() > deadline):
            b.record_violation(c2.expr_f64() - deadline)
    b.set_objective(c2.expr_f64())
    return b


def _build_set_cover_program() -> DecoderProgramBuilder:
    """Build a weighted Set Cover decoder with explicit coverage violation recording.

    Returns:
        DecoderProgramBuilder: General set-cover decoder over 4 subsets and 4 elements.
    """
    n_sets = 4
    n_elems = 4
    costs = [5.0, 6.0, 4.0, 3.0]
    covers = [
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        1,
    ]
    b = DecoderProgramBuilder(key_dimension=n_sets, max_fuel=10_000, infeasibility_penalty=100.0)
    set_cost = b.data_f64("costs", costs)
    cov_mat = b.data_i64("covers", covers)
    chosen = b.scratch_i64("chosen", n_sets)
    covered = b.scratch_i64("covered", n_elems)
    b.set_output_i64(chosen)

    s_var = b.var_i64("s")
    e_var = b.var_i64("e")
    total_cost = b.var_f64("total_cost")

    b.set_f64(total_cost, 0.0)
    with b.for_range(s_var, 0, n_sets, max_steps=n_sets):
        with b.if_then(b.key_at(s_var.expr_i64()) >= 0.5):
            b.scratch_set_i64(chosen, s_var.expr_i64(), 1)
            b.set_f64(total_cost, total_cost.expr_f64() + set_cost.at_f64(s_var.expr_i64()))
            with b.for_range(e_var, 0, n_elems, max_steps=n_elems):
                entry = cov_mat.at_i64(s_var.expr_i64() * n_elems + e_var.expr_i64())
                with b.if_then(entry > 0):
                    b.scratch_set_i64(covered, e_var.expr_i64(), 1)

    with b.for_range(e_var, 0, n_elems, max_steps=n_elems):
        with b.if_then(covered.at_i64(e_var.expr_i64()).eq(0)):
            b.record_violation(1.0)

    b.set_objective(total_cost.expr_f64())
    return b


def test_generality_across_four_unrelated_problem_families() -> None:
    """Verify GAP, Lot-Sizing, Flow-Shop, and Set Cover all solve natively with oracle parity."""
    cases = [
        ("math_model", _build_gap_model(), 1200, True),
        ("math_model", _build_lot_sizing_model(), 1500, False),
        ("decoder_program", _build_flowshop_program(), 600, True),
        ("decoder_program", _build_set_cover_program(), 600, True),
    ]
    for expected_kind, spec, budget, require_feasible_incumbent in cases:
        outcome: CompiledSolveOutcome = solve_compiled(
            spec,
            time_limit=5.0,
            algorithms=("SA", "ILS"),
            n_jobs=2,
            random_state=17,
            max_evaluations=budget,
            verify_oracle=True,
        )
        assert outcome.spec_kind == expected_kind
        assert outcome.result.engine == "rust"
        assert outcome.result.n_workers == 2
        assert outcome.oracle_verified is True
        assert len(outcome.digest) == 64
        if require_feasible_incumbent:
            assert outcome.feasible is True
        assert math.isfinite(outcome.objective)


def test_generalized_assignment_ties_and_missing_jobs() -> None:
    """Check equal costs of 10+14+7+11+10 and 10+8+12+14+8.

    The agent loads are (9, 7, 5) and (7, 3, 7), below or at capacity 9.
    Removing the first job from the first assignment subtracts 10 in cost and
    leaves one unit of shortage, reduced by the native row tolerance of 1e-6.
    """
    model = _build_gap_model()
    compiled = model.compile()
    oracle = MathModelOracle(model.to_ir())
    for agents in ((0, 0, 2, 1, 1), (0, 1, 0, 2, 2), (-1, 0, 2, 1, 1)):
        values = {f"x[{a},{j}]": float(a == agents[j]) for a in range(3) for j in range(5)}
        native = compiled.evaluate_assignment(values)
        independent = oracle.verify(values)
        missing = agents[0] == -1
        assert native.feasible is independent.feasible is (not missing)
        assert native.objective == independent.objective == (42.0 if missing else 52.0)
        assert native.total_violation == pytest.approx(independent.total_violation)
        expected_violation = 1.0 - 1e-6 if missing else 0.0
        assert native.total_violation == pytest.approx(expected_violation)


def test_decoder_family_ties_and_infeasible_witnesses() -> None:
    """Verify distinct feasible ties and explicit infeasible outcomes.

    The second machine finishes jobs at (8, 11, 17, 21, 27) in index order,
    and at (8, 11, 18, 24, 27) in the alternate order. A deadline of 26 is
    missed by one. Sets (0, 2) and (1, 3) both cover all four elements and cost
    5+4 and 6+3, respectively. The empty selection leaves all four uncovered.
    """
    cases = (
        (_build_flowshop_program(), [0.5] * 5, (0, 1, 2, 3, 4), 27.0, 0.0),
        (_build_flowshop_program(), [0.0, 0.1, 0.3, 0.4, 0.2], (0, 1, 4, 2, 3), 27.0, 0.0),
        (_build_flowshop_program(26.0), [0.5] * 5, (0, 1, 2, 3, 4), 27.0, 1.0),
        (_build_set_cover_program(), [0.5, 0.0, 0.5, 0.0], (1, 0, 1, 0), 9.0, 0.0),
        (_build_set_cover_program(), [0.0, 0.5, 0.0, 0.5], (0, 1, 0, 1), 9.0, 0.0),
        (_build_set_cover_program(), [0.0] * 4, (0, 0, 0, 0), 0.0, 4.0),
    )
    for builder, keys, output, objective, violation in cases:
        program = builder.build()
        native = program.compile().decode(keys)
        independent = DecoderProgramOracle(program).decode(keys)
        assert tuple(native.output_i64) == tuple(independent.output_i64) == output
        assert native.objective == independent.objective == objective
        assert native.total_violation == independent.total_violation == violation
        assert native.feasible is independent.feasible is (violation == 0.0)


def test_lot_sizing_inventory_balance_requires_equality() -> None:
    """Check inventory conservation and a tie from shifting one unit of production.

    The base plan has balances (6-2, 2+4, 5) = (4, 6, 5). Both deviations
    break the final balance by one unit. All setups cost 60; production costs
    32 and holding costs 1. Moving one unit from period 0 to 1 increases
    production cost by 0.5 and reduces holding cost by 0.5.
    """
    model = _build_lot_sizing_model()
    compiled = model.compile()
    oracle = MathModelOracle(model.to_ir())
    start = {
        "setup[0]": 1.0,
        "setup[1]": 1.0,
        "setup[2]": 1.0,
        "prod[0]": 6.0,
        "prod[1]": 4.0,
        "prod[2]": 5.0,
        "inventory[0]": 2.0,
        "inventory[1]": 0.0,
        "inventory[2]": 0.0,
    }
    for deviation in (0.0, -1.0, 1.0):
        assignment = {**start, "prod[2]": 5.0 + deviation}
        native = compiled.evaluate_assignment(assignment)
        independent = oracle.verify(assignment)
        assert native.feasible is independent.feasible is (deviation == 0.0)
        assert native.total_violation == pytest.approx(independent.total_violation)
        assert native.objective == pytest.approx(independent.objective)
    tied = {**start, "prod[0]": 5.0, "prod[1]": 5.0, "inventory[0]": 1.0}
    for assignment in (start, tied):
        native = compiled.evaluate_assignment(assignment)
        independent = oracle.verify(assignment)
        assert native.feasible is independent.feasible is True
        assert native.objective == independent.objective == 93.0


@pytest.mark.parametrize("seed", range(5))
def test_lot_sizing_search_with_inventory_elimination(seed: int) -> None:
    """Solve an equivalent model and verify the returned plan against the original rows.

    Args:
        seed (int): Deterministic search seed; no feasible candidate is supplied.
    """
    outcome = solve_compiled(
        _build_lot_sizing_model(eliminate_inventory=True),
        time_limit=5.0,
        algorithms=("SA", "ILS"),
        n_jobs=2,
        random_state=seed,
        max_evaluations=1500,
        verify_oracle=True,
    )
    assert outcome.result.engine == "rust"
    assert outcome.feasible and outcome.oracle_verified is True
    assert isinstance(outcome.witness, MathModelEvaluation)
    values = dict(outcome.witness.values)
    for t, demand in enumerate(LOT_SIZING_DEMANDS):
        prior_stock = values[f"inventory[{t - 1}]"] if t else 0.0
        values[f"inventory[{t}]"] = prior_stock + values[f"prod[{t}]"] - demand
    independent = MathModelOracle(_build_lot_sizing_model().to_ir()).verify(values)
    assert independent.feasible and independent.total_violation == 0.0
    assert independent.objective == pytest.approx(outcome.objective)


def test_compiled_linear_model_bridge_and_no_silent_callback_fallback() -> None:
    """Verify `CompiledLinearModel` lowers to Rust and raw Python callbacks fail explicitly."""
    gap = _build_gap_model()
    linear = gap.to_ir().to_compiled_linear_model()
    snapshot = linear.native_linear_data()
    assert len(snapshot["row_offsets"]) == len(linear.rows) + 1
    assert snapshot["row_offsets"][-1] == len(snapshot["row_cols"]) == len(snapshot["row_coeffs"])
    assert len(snapshot["obj_coeffs"]) == len(linear.variables)
    snapshot["obj_coeffs"][0] += 100.0
    assert snapshot["obj_coeffs"] != linear.native_linear_data()["obj_coeffs"]
    bridged = compile_problem(linear)
    outcome = solve_compiled(
        bridged,
        time_limit=5.0,
        algorithms=("SA",),
        n_jobs=1,
        random_state=5,
        max_evaluations=600,
        verify_oracle=True,
    )
    assert outcome.spec_kind == "math_model"
    assert outcome.result.engine == "rust"
    assert outcome.oracle_verified is True

    with pytest.raises(TypeError, match="arbitrary Python callbacks are not silently wrapped"):
        compile_problem(lambda keys: sum(keys))  # type: ignore[arg-type]


def test_declarative_solve_reports_infeasible_witness_and_unpenalized_objective() -> None:
    """Report one unassigned entity without treating its penalty as objective cost.

    Both entities demand one unit from a single resource of capacity one. Exactly one
    entity is assigned at cost seven. The unassigned penalty of eleven makes the score eighteen.
    """
    decoder = Decoder.define(key_layout={"priority": 2})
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
            assignments, "costs", mode="per_assignment", infeasibility_penalty=11.0
        )
    )
    data = DecoderData.from_arrays(
        demands=[1, 1],
        capacities=[1],
        eligibility_offsets=[0, 1, 2],
        eligibility_ids=[0, 0],
        costs=[7.0],
    )
    compiled = compile_problem(decoder, decoder_data=data)
    outcome = solve_compiled(compiled, max_evaluations=16, n_jobs=1)

    assert outcome.feasible is False
    assert outcome.objective == 7.0
    assert outcome.result.cost == 18.0
    assert outcome.oracle_verified is False


def test_solve_compiled_unknown_keyword_and_dispatch_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise unknown-kwarg guard, dispatch, declarative bridge, and mismatch checks.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    gap = _build_gap_model()
    bad_options: dict[str, Any] = {"seed": 42}
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        solve_compiled(gap, **bad_options)

    compiled_gap = compile_problem(gap.to_ir())
    assert isinstance(compiled_gap, CompiledMathModel)
    assert compile_problem(compiled_gap) is compiled_gap

    unverified = solve_compiled(gap, verify_oracle=False, max_evaluations=64, random_state=7)
    assert unverified.spec_kind == "math_model"
    assert unverified.oracle_verified is False

    flow_ir = _build_flowshop_program()
    compiled_flow = compile_problem(flow_ir)
    assert isinstance(compiled_flow, CompiledDecoderProgram)
    assert compile_problem(compiled_flow) is compiled_flow
    flow_outcome = solve_compiled(compiled_flow, max_evaluations=64, n_jobs=1, random_state=7)
    assert flow_outcome.spec_kind == "decoder_program"
    assert flow_outcome.oracle_verified is True

    decl = Decoder.define(key_layout={"priority": 3})
    order = decl.sort("entities", by=decl.keys("priority"))
    assignments = decl.assign(
        order,
        candidates="eligibility",
        policy="first_feasible",
        capacity="capacities",
        demand="demands",
    )
    decl.minimize(decl.assignment_cost(assignments, "costs", mode="per_assignment"))
    with pytest.raises(ValueError, match="decoder_data"):
        compile_problem(decl)
    decl_data = DecoderData.from_arrays(
        demands=[1, 1, 1],
        capacities=[2, 1],
        eligibility_offsets=[0, 2, 3, 4],
        eligibility_ids=[1, 0, 1, 0],
        costs=[10.0, 25.0],
    )
    compiled_decl = compile_problem(decl, decoder_data=decl_data)
    assert isinstance(compiled_decl, CompiledProgram)
    assert compile_problem(compiled_decl) is compiled_decl
    decl_outcome = solve_compiled(compiled_decl, max_evaluations=64, n_jobs=1, random_state=7)
    assert decl_outcome.spec_kind == "declarative_decoder"
    assert decl_outcome.oracle_verified is False

    orig_math_verify = MathModelOracle.verify

    def _skewed_math_verify(
        self: MathModelOracle, assignment: Mapping[str, float] | Sequence[float]
    ) -> MathOracleReport:
        report = orig_math_verify(self, assignment)
        return replace(report, objective=report.objective + 100.0)

    monkeypatch.setattr(MathModelOracle, "verify", _skewed_math_verify)
    with pytest.raises(RuntimeError, match="MathModelOracle mismatch"):
        _decode_and_verify(compiled_gap, unverified.result, verify_oracle=True)

    orig_prog_decode = DecoderProgramOracle.decode

    def _skewed_prog_decode(
        self: DecoderProgramOracle, keys: Sequence[float]
    ) -> DecodedProgramResult:
        out = orig_prog_decode(self, keys)
        return replace(out, objective=out.objective + 50.0)

    monkeypatch.setattr(DecoderProgramOracle, "decode", _skewed_prog_decode)
    with pytest.raises(RuntimeError, match="DecoderProgramOracle mismatch"):
        _decode_and_verify(compiled_flow, flow_outcome.result, verify_oracle=True)


@pytest.mark.parametrize("workers", [1, 2, 4])
@pytest.mark.parametrize("path", ["math_model", "decoder_program"])
def test_shared_compiled_problem_scores_match_oracle_across_threads(
    path: str, workers: int
) -> None:
    """Evaluate one compiled object from several threads and compare each score to the oracle.

    Args:
        path (str): Compiled path under test, either a model or a decoder program.
        workers (int): Number of threads sharing the compiled object.
    """
    spec = _build_gap_model() if path == "math_model" else _build_flowshop_program()
    compiled = compile_problem(spec)
    rng = np.random.default_rng(31)
    batches = [rng.random((40, compiled.dimension)).tolist() for _ in range(workers)]
    expected = [[compiled.evaluate(keys) for keys in batch] for batch in batches]
    barrier = Barrier(workers)

    def run(batch: list[list[float]]) -> list[float]:
        barrier.wait()
        return [compiled.evaluate(keys) for _ in range(5) for keys in batch][-len(batch) :]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        observed = list(pool.map(run, batches))
    for got, want in zip(observed, expected, strict=True):
        assert got == pytest.approx(want, rel=0, abs=0)
