"""Reproducible end-to-end qualification benchmark for MathModelIR and DecoderProgramIR.

Objective:
- Measure real evaluation throughput (evals/sec), native Rust speedup over Python callbacks,
  multi-worker scaling (`n_jobs=1` vs `n_jobs=2`), and independent oracle parity across
  `CompiledMathModel` and `CompiledDecoderProgram`.

Technical approach:
- Compare native Rust IR execution (`RKO(compiled, engine='rust')`) against equivalent
  Python-callback execution (`RKO(decoder, cost, n_variables, engine='python')`)
  with either a shared evaluation cap or a shared search time limit.
- Verify every incumbent solution against `MathModelOracle` or `DecoderProgramOracle`.

Flow (pseudocode):
1. Build benchmark workloads for `MathModel` (Facility Location) and `DecoderProgramBuilder`
   (TSP + adjacent swap, Capacitated Multi-Machine Scheduling).
2. Run timed solves for Python callback, Rust 1-worker, and Rust 2-worker.
3. Compute throughput, speedup, scaling ratio, and oracle verification status.

Important criteria:
- Report all measurements honestly, including compile overhead and any scaling losses.

Inputs/Outputs:
- Input: Optional evaluation cap, time limit, and seed.
- Output: list of `QualificationRow` records and formatted summary table on stdout.
"""

from __future__ import annotations

import argparse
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
        oracle_verified (bool): Whether Rust and the independent checker agree.
        time_limit (float): Search time limit per algorithm, in seconds.
        python_evaluations (int): Completed evaluations on the Python arm.
        rust_1w_evaluations (int): Completed evaluations on the one-worker Rust arm.
        rust_2w_evaluations (int): Completed evaluations on the two-worker Rust arm.
        python_seconds (float): End-to-end Python solve duration.
        rust_1w_seconds (float): End-to-end one-worker Rust solve duration.
        rust_2w_seconds (float): End-to-end two-worker Rust solve duration.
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
    time_limit: float
    python_evaluations: int
    rust_1w_evaluations: int
    rust_2w_evaluations: int
    python_seconds: float
    rust_1w_seconds: float
    rust_2w_seconds: float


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
    max_evaluations: int | None,
    time_limit: float,
    seed: int,
) -> QualificationRow:
    """Measure Python callback vs Rust 1w/2w native execution on a `MathModel` workload.

    Args:
        name (str): Workload label.
        max_evaluations (int | None): Evaluation cap per algorithm, or no work cap.
        time_limit (float): Search time limit per algorithm, in seconds.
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
    ).solve(time_limit)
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
    ).solve(time_limit)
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
    ).solve(time_limit)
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
        time_limit=time_limit,
        python_evaluations=_total_evals(py_res),
        rust_1w_evaluations=_total_evals(r1_res),
        rust_2w_evaluations=_total_evals(r2_res),
        python_seconds=t_py,
        rust_1w_seconds=t_r1,
        rust_2w_seconds=t_r2,
    )


def _measure_program_workload(
    name: str,
    ir: object,
    *,
    max_evaluations: int | None,
    time_limit: float,
    seed: int,
) -> QualificationRow:
    """Measure Python oracle callback vs Rust 1w/2w native execution on a `DecoderProgramIR`.

    Args:
        name (str): Workload label.
        ir (object): `DecoderProgramIR` instance.
        max_evaluations (int | None): Evaluation cap per algorithm, or no work cap.
        time_limit (float): Search time limit per algorithm, in seconds.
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
    ).solve(time_limit)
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
    ).solve(time_limit)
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
    ).solve(time_limit)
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
        time_limit=time_limit,
        python_evaluations=_total_evals(py_res),
        rust_1w_evaluations=_total_evals(r1_res),
        rust_2w_evaluations=_total_evals(r2_res),
        python_seconds=t_py,
        rust_1w_seconds=t_r1,
        rust_2w_seconds=t_r2,
    )


def run_qualification(
    *,
    max_evaluations: int | None = 2000,
    time_limit: float = 10.0,
    seed: int = 208,
) -> list[QualificationRow]:
    """Execute the full PR 7 qualification benchmark suite.

    Args:
        max_evaluations (int | None): Evaluation cap per algorithm, or no work cap.
        time_limit (float): Search time limit per algorithm, in seconds.
        seed (int): Deterministic RNG seed.

    Returns:
        list[QualificationRow]: Measured rows for all benchmark workloads.
    """
    return [
        _measure_math_workload(
            "Facility Location (MathModelIR)",
            max_evaluations=max_evaluations,
            time_limit=time_limit,
            seed=seed,
        ),
        _measure_program_workload(
            "TSP + Adjacent Swap (DecoderProgramIR)",
            build_tsp_local_swap_program(),
            max_evaluations=max_evaluations,
            time_limit=time_limit,
            seed=seed,
        ),
        _measure_program_workload(
            "Capacitated Scheduling (DecoderProgramIR)",
            build_capacitated_scheduling_program(),
            max_evaluations=max_evaluations,
            time_limit=time_limit,
            seed=seed,
        ),
    ]


def main() -> None:
    """Run the qualification suite and print a Markdown summary table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("equal-work", "equal-time"), default="equal-work")
    parser.add_argument("--evaluations", type=int, default=3000)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=208)
    args = parser.parse_args()
    rows = run_qualification(
        max_evaluations=args.evaluations if args.mode == "equal-work" else None,
        time_limit=args.seconds,
        seed=args.seed,
    )
    print(f"Mode: {args.mode}; seed: {args.seed}; seconds per arm: {args.seconds:g}")
    print(
        "| Workload | Compile ms | Python evaluations / s | Rust 1w evaluations / s | "
        "Rust 2w evaluations / s | Feasible | Checker agrees |"
    )
    print("|---|---:|---:|---:|---:|:---:|:---:|")
    for row in rows:
        print(
            f"| {row.workload} | {row.compile_ms:.2f} | "
            f"{row.python_evaluations} / {row.python_seconds:.3f} | "
            f"{row.rust_1w_evaluations} / {row.rust_1w_seconds:.3f} | "
            f"{row.rust_2w_evaluations} / {row.rust_2w_seconds:.3f} | "
            f"{row.rust_feasible} | {row.oracle_verified} |"
        )
    if args.mode == "equal-work" and any(
        row.python_evaluations != args.evaluations or row.rust_1w_evaluations != args.evaluations
        for row in rows
    ):
        parser.exit(1, "The time guard prevented at least one arm from completing equal work.\n")


if __name__ == "__main__":
    main()
