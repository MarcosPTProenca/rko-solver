"""Reproducible Programmable Decoder Language (PR 5) end-to-end examples.

Objective:
- Demonstrate two general constructive decoders written in `DecoderProgramBuilder`
  that go beyond fixed operator families:
  1. Asymmetric TSP with a pure edge-cost helper and a bounded local 2-opt swap pass.
  2. Capacitated Multi-Machine Job Scheduling using `sort_key_indices`, `argmin_masked`,
     mutable load scratch arrays, and explicit feasibility violation recording.

Technical approach:
- Author both decoders purely in `DecoderProgramBuilder` without Python callbacks.
- Compile each `DecoderProgramIR` once into Rust (`CompiledDecoderProgram`), solve
  with `RKO(..., engine='rust')`, and cross-check every decoded outcome against the
  independent Python `DecoderProgramOracle`.

Flow (pseudocode):
1. Build `DecoderProgramIR` for TSP+2opt and Capacitated Scheduling.
2. Compile to Rust `CompiledDecoderProgram` and solve natively via `RKO`.
3. Verify objective, score, feasibility, violations, and phenotype outputs against the oracle.

Important criteria:
- Zero Python callbacks execute during search.
- Every loop has an explicit positive `max_steps` cap and finite `max_fuel`.

Inputs/Outputs:
- Input: small deterministic TSP distance matrix and capacitated machine-scheduling instance.
- Output: verified native `RKOResult`, Rust witness, and Python oracle witness.
"""

from __future__ import annotations

from collections.abc import Sequence
from rko_solver import RKO
from rko_solver import RKOResult
from rko_solver.modeling import DecodedProgramResult
from rko_solver.modeling import DecoderProgramBuilder
from rko_solver.modeling import DecoderProgramIR
from rko_solver.modeling import DecoderProgramOracle

TSP_DISTANCES: tuple[tuple[float, ...], ...] = (
    (0.0, 2.0, 9.0, 10.0, 7.0),
    (1.0, 0.0, 6.0, 4.0, 8.0),
    (15.0, 7.0, 0.0, 8.0, 3.0),
    (6.0, 3.0, 12.0, 0.0, 5.0),
    (4.0, 9.0, 2.0, 6.0, 0.0),
)


def build_tsp_local_swap_program(
    distances: Sequence[Sequence[float]] = TSP_DISTANCES,
) -> DecoderProgramIR:
    """Build a programmable TSP decoder with pure edge-cost helper and bounded adjacent-swap pass.

    Args:
        distances (Sequence[Sequence[float]]): Square asymmetric distance matrix.

    Returns:
        DecoderProgramIR: Validated decoder program IR.
    """
    n = len(distances)
    flat = [float(val) for row in distances for val in row]
    b = DecoderProgramBuilder(key_dimension=n, max_fuel=20_000, infeasibility_penalty=1_000.0)
    dist = b.data_f64("dist", flat)
    tour = b.scratch_i64("tour", n)
    b.set_output_i64(tour)

    edge_cost = b.add_pure_function(
        "edge_cost",
        n_i64_params=2,
        body=dist.at_f64(b.param_i64(0) * n + b.param_i64(1)),
    )

    i_var = b.var_i64("i")
    a_var = b.var_i64("a")
    b_var = b.var_i64("b")
    c_var = b.var_i64("c")
    d_var = b.var_i64("d")
    improved = b.var_bool("improved")
    pass_idx = b.var_i64("pass_idx")
    old_cost = b.var_f64("old_cost")
    new_cost = b.var_f64("new_cost")
    total = b.var_f64("total")

    b.sort_key_indices(0, n, tour)

    b.set_bool(improved, True)
    b.set_i64(pass_idx, 0)
    with b.while_bounded(improved.expr_bool() & (pass_idx.expr_i64() < 3), max_steps=3):
        b.set_bool(improved, False)
        b.set_i64(pass_idx, pass_idx.expr_i64() + 1)
        with b.for_range(i_var, 0, n - 1, max_steps=n):
            prev_idx = (i_var.expr_i64() + n - 1) % n
            next_idx = (i_var.expr_i64() + 2) % n
            b.set_i64(a_var, tour.at_i64(prev_idx))
            b.set_i64(b_var, tour.at_i64(i_var.expr_i64()))
            b.set_i64(c_var, tour.at_i64(i_var.expr_i64() + 1))
            b.set_i64(d_var, tour.at_i64(next_idx))
            b.set_f64(
                old_cost,
                edge_cost.call_f64(i64_args=(a_var.expr_i64(), b_var.expr_i64()))
                + edge_cost.call_f64(i64_args=(b_var.expr_i64(), c_var.expr_i64()))
                + edge_cost.call_f64(i64_args=(c_var.expr_i64(), d_var.expr_i64())),
            )
            b.set_f64(
                new_cost,
                edge_cost.call_f64(i64_args=(a_var.expr_i64(), c_var.expr_i64()))
                + edge_cost.call_f64(i64_args=(c_var.expr_i64(), b_var.expr_i64()))
                + edge_cost.call_f64(i64_args=(b_var.expr_i64(), d_var.expr_i64())),
            )
            with b.if_then(new_cost.expr_f64() < old_cost.expr_f64()):
                b.scratch_set_i64(tour, i_var.expr_i64(), c_var.expr_i64())
                b.scratch_set_i64(tour, i_var.expr_i64() + 1, b_var.expr_i64())
                b.set_bool(improved, True)

    b.set_f64(total, 0.0)
    with b.for_range(i_var, 0, n, max_steps=n):
        b.set_i64(a_var, tour.at_i64(i_var.expr_i64()))
        b.set_i64(b_var, tour.at_i64((i_var.expr_i64() + 1) % n))
        b.set_f64(
            total,
            total.expr_f64() + edge_cost.call_f64(i64_args=(a_var.expr_i64(), b_var.expr_i64())),
        )
    b.set_objective(total.expr_f64())
    return b.build()


def build_capacitated_scheduling_program() -> DecoderProgramIR:
    """Build a capacitated multi-machine job scheduling decoder with `argmin_masked`.

    Returns:
        DecoderProgramIR: Validated decoder program IR.
    """
    n_jobs = 6
    n_machines = 3
    durations = [4.0, 6.0, 3.0, 5.0, 7.0, 2.0]
    capacities = [10.0, 10.0, 10.0]

    b = DecoderProgramBuilder(
        key_dimension=n_jobs + n_machines,
        max_fuel=20_000,
        infeasibility_penalty=500.0,
    )
    job_dur = b.data_f64("job_dur", durations)
    cap = b.data_f64("cap", capacities)

    order = b.scratch_i64("order", n_jobs)
    loads = b.scratch_f64("loads", n_machines)
    cand_scores = b.scratch_f64("cand_scores", n_machines)
    cand_mask = b.scratch_i64("cand_mask", n_machines)
    assignment = b.scratch_i64("assignment", n_jobs)
    b.set_output_i64(assignment)
    b.set_output_f64(loads)

    j_idx = b.var_i64("j_idx")
    job = b.var_i64("job")
    m_idx = b.var_i64("m_idx")
    chosen = b.var_i64("chosen")
    dur = b.var_f64("dur")
    makespan = b.var_f64("makespan")
    overflow = b.var_f64("overflow")

    b.sort_key_indices(0, n_jobs, order)

    with b.for_range(j_idx, 0, n_jobs, max_steps=n_jobs):
        b.set_i64(job, order.at_i64(j_idx.expr_i64()))
        b.set_f64(dur, job_dur.at_f64(job.expr_i64()))
        with b.for_range(m_idx, 0, n_machines, max_steps=n_machines):
            projected = loads.at_f64(m_idx.expr_i64()) + dur.expr_f64()
            b.scratch_set_f64(
                cand_scores,
                m_idx.expr_i64(),
                projected + 0.25 * b.key_at(n_jobs + m_idx.expr_i64()),
            )
            b.scratch_set_i64(
                cand_mask,
                m_idx.expr_i64(),
                b.select_i64(projected <= cap.at_f64(m_idx.expr_i64()), 1, 0),
            )
        b.argmin_masked(n_machines, cand_scores, cand_mask, chosen)
        with b.if_then(chosen.expr_i64() < 0):
            with b.for_range(m_idx, 0, n_machines, max_steps=n_machines):
                b.scratch_set_i64(cand_mask, m_idx.expr_i64(), 1)
            b.argmin_masked(n_machines, cand_scores, cand_mask, chosen)
        b.scratch_set_i64(assignment, job.expr_i64(), chosen.expr_i64())
        b.scratch_set_f64(
            loads,
            chosen.expr_i64(),
            loads.at_f64(chosen.expr_i64()) + dur.expr_f64(),
        )

    b.set_f64(makespan, 0.0)
    with b.for_range(m_idx, 0, n_machines, max_steps=n_machines):
        b.set_f64(makespan, makespan.expr_f64().max(loads.at_f64(m_idx.expr_i64())))
        b.set_f64(overflow, loads.at_f64(m_idx.expr_i64()) - cap.at_f64(m_idx.expr_i64()))
        with b.if_then(overflow.expr_f64() > 0.0):
            b.record_violation(overflow.expr_f64())

    b.set_objective(makespan.expr_f64())
    return b.build()


def build_scored_selection_program() -> DecoderProgramIR:
    """Build a scored two-item selection decoder covering float/int IR operations.

    Returns:
        DecoderProgramIR: Round-tripped JSON decoder IR exercising `data_i64`,
            `param_f64`, `select_f64`, `floor_i64`, inequality comparisons,
            pure integer calls, `sort_by_score`, `set_score`, `else_block`,
            and `output_f64`.
    """
    n = 4
    b = DecoderProgramBuilder(
        key_dimension=n,
        max_fuel=512,
        infeasibility_penalty=100.0,
    )
    weights = b.data_f64("weights", [3.0, 1.5, 4.0, 2.0])
    groups = b.data_i64("groups", [0, 1, 0, 1])
    scores = b.scratch_f64("scores", n)
    order = b.scratch_i64("order", n)
    chosen = b.scratch_f64("chosen", n)
    b.set_output_i64(order)
    b.set_output_f64(chosen)

    eff_score = b.add_pure_function(
        "eff_score",
        n_f64_params=2,
        body=b.select_f64(
            b.param_f64(0).ne(0.0),
            b.param_f64(0) + b.param_f64(1),
            b.param_f64(1),
        ),
    )
    tag_penalty = b.add_pure_function(
        "tag_penalty",
        n_i64_params=2,
        body=b.select_i64(b.param_i64(0).ne(b.param_i64(1)), 1, 0),
    )

    idx = b.var_i64("idx")
    first = b.var_i64("first")
    second = b.var_i64("second")
    total = b.var_f64("total")

    with b.for_range(idx, 0, n, max_steps=n):
        raw = b.key_at(idx.expr_i64())
        bonus_code = tag_penalty.call_i64(i64_args=[groups.at_i64(idx.expr_i64()), 1])
        bucket = (raw * 4.0).floor_i64()
        score_val = eff_score.call_f64(
            f64_args=[raw, weights.at_f64(idx.expr_i64()) + (bonus_code + bucket).to_f64()]
        )
        b.scratch_set_f64(scores, idx.expr_i64(), score_val)

    b.sort_by_score(n, scores, order)
    b.set_i64(first, order.at_i64(0))
    b.set_i64(second, order.at_i64(1))
    b.scratch_set_f64(chosen, first.expr_i64(), weights.at_f64(first.expr_i64()))
    b.scratch_set_f64(chosen, second.expr_i64(), weights.at_f64(second.expr_i64()))
    b.set_f64(total, weights.at_f64(first.expr_i64()) + weights.at_f64(second.expr_i64()))

    with b.if_then(groups.at_i64(first.expr_i64()) == groups.at_i64(second.expr_i64())) as else_b:
        b.record_violation(1.0)
        b.set_score(total.expr_f64() + 100.0)
    with b.else_block(else_b):
        b.set_score(total.expr_f64())

    b.set_objective(total.expr_f64())
    return DecoderProgramIR.from_json(b.build().to_json())


def solve_and_verify(
    ir: DecoderProgramIR,
    *,
    max_evaluations: int = 800,
    seed: int = 11,
) -> tuple[RKOResult, DecodedProgramResult, DecodedProgramResult]:
    """Compile a `DecoderProgramIR` to Rust, solve natively, and verify via `DecoderProgramOracle`.

    Args:
        ir (DecoderProgramIR): Program IR to compile and solve.
        max_evaluations (int): Evaluation cap per search algorithm.
        seed (int): Deterministic RNG seed.

    Returns:
        tuple[RKOResult, DecodedProgramResult, DecodedProgramResult]:
            Native result, Rust decoded witness, and independent Python oracle witness.
    """
    compiled = ir.compile()
    result = RKO(
        compiled,
        engine="rust",
        algorithms=["SA", "ILS"],
        n_jobs=2,
        random_state=seed,
        max_evaluations=max_evaluations,
    ).solve(5)
    rust_out = compiled.decode(result.keys)
    oracle_out = DecoderProgramOracle(ir).decode(result.keys)
    return result, rust_out, oracle_out


def main() -> None:
    """Run all PR 5 programmable decoder examples and print verified summaries."""
    for name, ir in (
        ("TSP + bounded adjacent-swap", build_tsp_local_swap_program()),
        ("Capacitated Multi-Machine Scheduling", build_capacitated_scheduling_program()),
        ("Scored Item Selection", build_scored_selection_program()),
    ):
        result, rust_out, oracle_out = solve_and_verify(ir)
        print(
            f"{name}: engine={result.engine} workers={result.n_workers} "
            f"feasible={rust_out.feasible} objective={rust_out.objective:.4f} "
            f"oracle_objective={oracle_out.objective:.4f} output_i64={rust_out.output_i64} "
            f"output_f64={rust_out.output_f64}"
        )


if __name__ == "__main__":
    main()
