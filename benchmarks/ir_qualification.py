"""Reproducible end-to-end qualification benchmark for MathModelIR and DecoderProgramIR.

Objective:
- Measure real evaluation throughput (evals/sec), native Rust speedup over Python callbacks,
  multi-worker scaling (`n_jobs=1` vs `n_jobs=2`), and independent oracle parity across
  `CompiledMathModel` and `CompiledDecoderProgram`.

Technical approach:
- Compare lock-free Rust IR execution (`RKO(compiled, engine='rust')`) against equivalent
  Python-callback execution (`RKO(decoder, cost, n_variables, engine='python')`)
  using identical fixed evaluation budgets (`max_evaluations`) and deterministic seeds.
- Verify every incumbent solution against `MathModelOracle` or `DecoderProgramOracle`.

Flow (pseudocode):
1. Build benchmark workloads for `MathModel` (Facility Location) and `DecoderProgramBuilder`
   (TSP + adjacent swap, Capacitated Multi-Machine Scheduling).
2. Run timed fixed-evaluation solves for Python callback, Rust 1-worker, and Rust 2-worker.
3. Compute throughput, speedup, scaling ratio, and oracle verification status.

Important criteria:
- Report all measurements honestly, including compile overhead and any scaling losses.

Inputs/Outputs:
- Input: optional evaluation budget and seed arguments.
- Output: list of `QualificationRow` records and formatted summary table on stdout.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from examples.math_model_ir import build_facility_location_model
from examples.programmable_decoder import build_capacitated_scheduling_program
from examples.programmable_decoder import build_tsp_local_swap_program
from rko_solver import RKO
from rko_solver.modeling import CompiledDecoderProgram
from rko_solver.modeling import CompiledMathModel
from rko_solver.modeling import DecoderProgramOracle
from rko_solver.modeling import MathModelOracle
from rko_solver.modeling import compile_problem


@dataclass(frozen=True)
class QualificationRow:
    """Measured throughput, speedup, scaling, and oracle parity for one workload.

    Responsibilities:
    - Hold reproducible benchmark numbers for reporting and qualification tests.

    Attributes:
        workload (str): Benchmark name.
        ir_kind (str): Either `'math_model'` or `'decoder_program'`.
        compile_ms (float): One-time IR compilation time in milliseconds.
        python_evals_per_sec (float): Python callback throughput (evals/sec).
        rust_1w_evals_per_sec (float): Native Rust 1-worker throughput (evals/sec).
        rust_2w_evals_per_sec (float): Native Rust 2-worker throughput (evals/sec).
        speedup_vs_python (float): Ratio `rust_1w_evals_per_sec / python_evals_per_sec`.
        scaling_2w_vs_1w (float): Ratio `rust_2w_evals_per_sec / rust_1w_evals_per_sec`.
        rust_feasible (bool): Whether the 2-worker native incumbent is feasible.
        oracle_verified (bool): True iff Rust and independent Python oracle agree.
    """

    workload: str
    ir_kind: str
    compile_ms: float
    python_evals_per_sec: float
    rust_1w_evals_per_sec: float
    rust_2w_evals_per_sec: float
    speedup_vs_python: float
    scaling_2w_vs_1w: float
    rust_feasible: bool
    oracle_verified: bool


def _total_evals(result: object) -> int:
    """Sum completed evaluations across all searches in an `RKOResult`.

    Args:
        result (object): Completed `RKOResult`.

    Returns:
        int: Total completed evaluations.
    """
    searches = getattr(result, "searches", ())
    return sum(int(s.n_evaluations) for s in searches)


def _measure_math_workload(
    name: str,
    *,
    max_evaluations: int,
    seed: int,
) -> QualificationRow:
    """Measure Python callback vs Rust 1w/2w native execution on a `MathModel` workload.

    Args:
        name (str): Workload label.
        max_evaluations (int): Evaluation cap per search algorithm.
        seed (int): Deterministic RNG seed.

    Returns:
        QualificationRow: Measured throughput, speedup, scaling, and oracle parity.
    """
    model = build_facility_location_model()
    t0 = time.perf_counter()
    compiled = compile_problem(model)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    assert isinstance(compiled, CompiledMathModel)
    linear = compiled.linear_model

    t_py0 = time.perf_counter()
    py_res = RKO(
        linear.decode,
        linear.cost,
        linear.n_keys,
        engine="python",
        execution="sequential",
        algorithms=["SA"],
        random_state=seed,
        max_evaluations=max_evaluations,
    ).solve(10)
    t_py = max(time.perf_counter() - t_py0, 1e-9)
    py_rate = _total_evals(py_res) / t_py

    t_r1_0 = time.perf_counter()
    r1_res = RKO(
        compiled,
        engine="rust",
        algorithms=["SA"],
        n_jobs=1,
        random_state=seed,
        max_evaluations=max_evaluations,
    ).solve(10)
    t_r1 = max(time.perf_counter() - t_r1_0, 1e-9)
    r1_rate = _total_evals(r1_res) / t_r1

    t_r2_0 = time.perf_counter()
    r2_res = RKO(
        compiled,
        engine="rust",
        algorithms=["SA", "ILS"],
        n_jobs=2,
        random_state=seed,
        max_evaluations=max_evaluations,
    ).solve(10)
    t_r2 = max(time.perf_counter() - t_r2_0, 1e-9)
    r2_rate = _total_evals(r2_res) / t_r2

    witness = compiled.decode(r2_res.keys)
    report = MathModelOracle(compiled.ir).verify(witness.values)
    verified = report.feasible == witness.feasible and math.isclose(
        report.objective, witness.objective, rel_tol=1e-9, abs_tol=1e-9
    )
    return QualificationRow(
        workload=name,
        ir_kind="math_model",
        compile_ms=compile_ms,
        python_evals_per_sec=py_rate,
        rust_1w_evals_per_sec=r1_rate,
        rust_2w_evals_per_sec=r2_rate,
        speedup_vs_python=r1_rate / max(py_rate, 1e-9),
        scaling_2w_vs_1w=r2_rate / max(r1_rate, 1e-9),
        rust_feasible=witness.feasible,
        oracle_verified=verified,
    )


def _measure_program_workload(
    name: str,
    ir: object,
    *,
    max_evaluations: int,
    seed: int,
) -> QualificationRow:
    """Measure Python oracle callback vs Rust 1w/2w native execution on a `DecoderProgramIR`.

    Args:
        name (str): Workload label.
        ir (object): `DecoderProgramIR` instance.
        max_evaluations (int): Evaluation cap per search algorithm.
        seed (int): Deterministic RNG seed.

    Returns:
        QualificationRow: Measured throughput, speedup, scaling, and oracle parity.
    """
    t0 = time.perf_counter()
    compiled = compile_problem(ir)  # type: ignore[arg-type]
    compile_ms = (time.perf_counter() - t0) * 1000.0
    assert isinstance(compiled, CompiledDecoderProgram)
    oracle = DecoderProgramOracle(compiled.ir)

    t_py0 = time.perf_counter()
    py_res = RKO(
        lambda keys: keys,
        oracle.evaluate,
        compiled.dimension,
        engine="python",
        execution="sequential",
        algorithms=["SA"],
        random_state=seed,
        max_evaluations=max_evaluations,
    ).solve(10)
    t_py = max(time.perf_counter() - t_py0, 1e-9)
    py_rate = _total_evals(py_res) / t_py

    t_r1_0 = time.perf_counter()
    r1_res = RKO(
        compiled,
        engine="rust",
        algorithms=["SA"],
        n_jobs=1,
        random_state=seed,
        max_evaluations=max_evaluations,
    ).solve(10)
    t_r1 = max(time.perf_counter() - t_r1_0, 1e-9)
    r1_rate = _total_evals(r1_res) / t_r1

    t_r2_0 = time.perf_counter()
    r2_res = RKO(
        compiled,
        engine="rust",
        algorithms=["SA", "ILS"],
        n_jobs=2,
        random_state=seed,
        max_evaluations=max_evaluations,
    ).solve(10)
    t_r2 = max(time.perf_counter() - t_r2_0, 1e-9)
    r2_rate = _total_evals(r2_res) / t_r2

    witness = compiled.decode(r2_res.keys)
    oracle_out = oracle.decode(r2_res.keys)
    verified = (
        oracle_out.feasible == witness.feasible
        and oracle_out.output_i64 == witness.output_i64
        and math.isclose(oracle_out.objective, witness.objective, rel_tol=1e-9, abs_tol=1e-9)
    )
    return QualificationRow(
        workload=name,
        ir_kind="decoder_program",
        compile_ms=compile_ms,
        python_evals_per_sec=py_rate,
        rust_1w_evals_per_sec=r1_rate,
        rust_2w_evals_per_sec=r2_rate,
        speedup_vs_python=r1_rate / max(py_rate, 1e-9),
        scaling_2w_vs_1w=r2_rate / max(r1_rate, 1e-9),
        rust_feasible=witness.feasible,
        oracle_verified=verified,
    )


def run_qualification(
    *,
    max_evaluations: int = 2000,
    seed: int = 208,
) -> list[QualificationRow]:
    """Execute the full PR 7 qualification benchmark suite.

    Args:
        max_evaluations (int): Evaluation cap per search algorithm.
        seed (int): Deterministic RNG seed.

    Returns:
        list[QualificationRow]: Measured rows for all benchmark workloads.
    """
    return [
        _measure_math_workload(
            "Facility Location (MathModelIR)",
            max_evaluations=max_evaluations,
            seed=seed,
        ),
        _measure_program_workload(
            "TSP + Adjacent Swap (DecoderProgramIR)",
            build_tsp_local_swap_program(),
            max_evaluations=max_evaluations,
            seed=seed,
        ),
        _measure_program_workload(
            "Capacitated Scheduling (DecoderProgramIR)",
            build_capacitated_scheduling_program(),
            max_evaluations=max_evaluations,
            seed=seed,
        ),
    ]


def main() -> None:
    """Run the qualification suite and print a Markdown summary table."""
    rows = run_qualification(max_evaluations=3000, seed=208)
    print(
        "| Workload | IR | Compile (ms) | Py (eval/s) | Rust 1w (eval/s) | "
        "Rust 2w (eval/s) | Speedup (1w/Py) | Scaling (2w/1w) | Feasible | Oracle |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|")
    for r in rows:
        print(
            f"| {r.workload} | {r.ir_kind} | {r.compile_ms:.2f} | "
            f"{r.python_evals_per_sec:,.0f} | {r.rust_1w_evals_per_sec:,.0f} | "
            f"{r.rust_2w_evals_per_sec:,.0f} | {r.speedup_vs_python:.1f}x | "
            f"{r.scaling_2w_vs_1w:.2f}x | {r.rust_feasible} | {r.oracle_verified} |"
        )


if __name__ == "__main__":
    main()
