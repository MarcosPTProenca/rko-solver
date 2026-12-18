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
from collections.abc import Sequence
from dataclasses import dataclass
from examples.math_model_ir import build_facility_location_model
from examples.programmable_decoder import build_capacitated_scheduling_program
from examples.programmable_decoder import build_tsp_local_swap_program
from rko_solver import RKO
from rko_solver import Callbacks
from rko_solver import RKOResult
from rko_solver.modeling import CompiledDecoderProgram
from rko_solver.modeling import CompiledMathModel
from rko_solver.modeling import DecoderProgramIR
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


@dataclass(frozen=True)
class _QualificationBudget:
    """Execution budget shared across all arms of one qualification workload.

    Responsibilities:
    - Group evaluation cap, wall-clock guard, and seed into one parameter object.

    Attributes:
        max_evaluations (int | None): Evaluation cap per algorithm, or None.
        time_limit (float): Search time limit per algorithm, in seconds.
        seed (int): Deterministic RNG seed.
    """

    max_evaluations: int | None
    time_limit: float
    seed: int


@dataclass(frozen=True)
class _ArmStats:
    """Completed solver run and measured wall-clock throughput for one arm.

    Responsibilities:
    - Pair the finished `RKOResult` with its measured duration and throughput.

    Attributes:
        result (RKOResult): Completed search outcome.
        seconds (float): End-to-end solve duration in seconds.
        evaluations (int): Total completed evaluations.
        rate (float): Evaluations completed per second.
    """

    result: RKOResult
    seconds: float
    evaluations: int
    rate: float


def _total_evals(result: object) -> int:
    """Sum completed evaluations across all searches in an `RKOResult`.

    Args:
        result (object): Completed `RKOResult`.

    Returns:
        int: Total completed evaluations.
    """
    searches = getattr(result, "searches", ())
    return sum(int(s.n_evaluations) for s in searches)


def _time_solve(solver: RKO, time_limit: float) -> _ArmStats:
    """Run one configured solver arm and compute evaluation throughput.

    Args:
        solver (RKO): Configured solver instance.
        time_limit (float): Search time limit per algorithm, in seconds.

    Returns:
        _ArmStats: Finished result, duration, evaluations, and throughput.
    """
    t0 = time.perf_counter()
    result = solver.solve(time_limit)
    seconds = max(time.perf_counter() - t0, 1e-9)
    evaluations = _total_evals(result)
    return _ArmStats(
        result=result,
        seconds=seconds,
        evaluations=evaluations,
        rate=evaluations / seconds,
    )


def _measure_arms(
    python_problem: Callbacks,
    compiled: CompiledMathModel | CompiledDecoderProgram,
    budget: _QualificationBudget,
) -> tuple[_ArmStats, _ArmStats, _ArmStats]:
    """Run Python 1w, Rust 1w, and supplementary Rust 2w arms for one problem.

    Args:
        python_problem (Callbacks): Equivalent Python callback problem.
        compiled (CompiledMathModel | CompiledDecoderProgram): Compiled native problem.
        budget (_QualificationBudget): Evaluation cap, time limit, and seed.

    Returns:
        tuple[_ArmStats, _ArmStats, _ArmStats]: Python, Rust 1w, and Rust 2w stats.
    """
    py_arm = _time_solve(
        RKO(
            python_problem,
            engine="python",
            execution="sequential",
            algorithms=["SA"],
            random_state=budget.seed,
            max_evaluations=budget.max_evaluations,
        ),
        budget.time_limit,
    )
    r1_arm = _time_solve(
        RKO(
            compiled,
            engine="rust",
            algorithms=["SA"],
            n_jobs=1,
            random_state=budget.seed,
            max_evaluations=budget.max_evaluations,
        ),
        budget.time_limit,
    )
    r2_arm = _time_solve(
        RKO(
            compiled,
            engine="rust",
            algorithms=["SA", "ILS"],
            n_jobs=2,
            random_state=budget.seed,
            max_evaluations=budget.max_evaluations,
        ),
        budget.time_limit,
    )
    return py_arm, r1_arm, r2_arm


def _build_row(
    name: str,
    ir_kind: str,
    arms: tuple[_ArmStats, _ArmStats, _ArmStats],
    compile_ms: float,
    checks: tuple[float, bool, bool],
) -> QualificationRow:
    """Assemble one `QualificationRow` from arm measurements and checker flags.

    Args:
        name (str): Workload label.
        ir_kind (str): Either `'math_model'` or `'decoder_program'`.
        arms (tuple[_ArmStats, _ArmStats, _ArmStats]): Measured Python, Rust 1w, and Rust 2w stats.
        compile_ms (float): One-time compilation latency in milliseconds.
        checks (tuple[float, bool, bool]): `(time_limit, rust_feasible, oracle_verified)`.

    Returns:
        QualificationRow: Structured measurement record.
    """
    py_arm, r1_arm, r2_arm = arms
    time_limit, rust_feasible, oracle_verified = checks
    return QualificationRow(
        workload=name,
        ir_kind=ir_kind,
        compile_ms=compile_ms,
        python_evals_per_sec=py_arm.rate,
        rust_1w_evals_per_sec=r1_arm.rate,
        rust_2w_evals_per_sec=r2_arm.rate,
        speedup_vs_python=r1_arm.rate / max(py_arm.rate, 1e-9),
        scaling_2w_vs_1w=r2_arm.rate / max(r1_arm.rate, 1e-9),
        rust_feasible=rust_feasible,
        oracle_verified=oracle_verified,
        time_limit=time_limit,
        python_evaluations=py_arm.evaluations,
        rust_1w_evaluations=r1_arm.evaluations,
        rust_2w_evaluations=r2_arm.evaluations,
        python_seconds=py_arm.seconds,
        rust_1w_seconds=r1_arm.seconds,
        rust_2w_seconds=r2_arm.seconds,
    )


def _verify_math_keys(
    compiled: CompiledMathModel,
    oracle: MathModelOracle,
    keys: Sequence[float],
) -> tuple[bool, bool]:
    """Decode Rust math keys and verify objective/feasibility against `MathModelOracle`.

    Args:
        compiled (CompiledMathModel): Native compiled math model.
        oracle (MathModelOracle): Independent Python checker.
        keys (Sequence[float]): Incumbent random keys from a Rust search.

    Returns:
        tuple[bool, bool]: `(witness_feasible, oracle_agrees)`.
    """
    witness = compiled.decode(keys)
    report = oracle.verify(witness.values)
    agreed = report.feasible == witness.feasible and math.isclose(
        report.objective, witness.objective, rel_tol=1e-9, abs_tol=1e-9
    )
    return witness.feasible, agreed


def _verify_program_keys(
    compiled: CompiledDecoderProgram,
    oracle: DecoderProgramOracle,
    keys: Sequence[float],
) -> tuple[bool, bool]:
    """Decode Rust program keys and verify against `DecoderProgramOracle`.

    Args:
        compiled (CompiledDecoderProgram): Native compiled decoder program.
        oracle (DecoderProgramOracle): Independent Python interpreter.
        keys (Sequence[float]): Incumbent random keys from a Rust search.

    Returns:
        tuple[bool, bool]: `(witness_feasible, oracle_agrees)`.
    """
    witness = compiled.decode(keys)
    oracle_out = oracle.decode(keys)
    agreed = (
        oracle_out.feasible == witness.feasible
        and oracle_out.output_i64 == witness.output_i64
        and math.isclose(oracle_out.objective, witness.objective, rel_tol=1e-9, abs_tol=1e-9)
    )
    return witness.feasible, agreed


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
    oracle = MathModelOracle(compiled.ir)
    budget = _QualificationBudget(max_evaluations=max_evaluations, time_limit=time_limit, seed=seed)
    arms = _measure_arms(
        Callbacks(linear.decode, linear.cost, linear.n_keys),
        compiled,
        budget,
    )
    _, r1_ok = _verify_math_keys(compiled, oracle, arms[1].result.keys)
    r2_feasible, r2_ok = _verify_math_keys(compiled, oracle, arms[2].result.keys)
    return _build_row(
        name,
        "math_model",
        arms,
        compile_ms,
        (time_limit, r2_feasible, r1_ok and r2_ok),
    )


def _measure_program_workload(
    name: str,
    ir: DecoderProgramIR,
    *,
    max_evaluations: int | None,
    time_limit: float,
    seed: int,
) -> QualificationRow:
    """Measure Python oracle callback vs Rust 1w/2w native execution on a `DecoderProgramIR`.

    Args:
        name (str): Workload label.
        ir (DecoderProgramIR): Decoder program intermediate representation.
        max_evaluations (int | None): Evaluation cap per algorithm, or no work cap.
        time_limit (float): Search time limit per algorithm, in seconds.
        seed (int): Deterministic RNG seed.

    Returns:
        QualificationRow: Measured throughput, speedup, scaling, and oracle parity.
    """
    t0 = time.perf_counter()
    compiled = compile_problem(ir)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    assert isinstance(compiled, CompiledDecoderProgram)
    oracle = DecoderProgramOracle(compiled.ir)
    budget = _QualificationBudget(max_evaluations=max_evaluations, time_limit=time_limit, seed=seed)
    arms = _measure_arms(
        Callbacks(lambda keys: keys, oracle.evaluate, compiled.dimension),
        compiled,
        budget,
    )
    _, r1_ok = _verify_program_keys(compiled, oracle, arms[1].result.keys)
    r2_feasible, r2_ok = _verify_program_keys(compiled, oracle, arms[2].result.keys)
    return _build_row(
        name,
        "decoder_program",
        arms,
        compile_ms,
        (time_limit, r2_feasible, r1_ok and r2_ok),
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
    print(
        f"Mode: {args.mode}; seed: {args.seed}; seconds per arm: {args.seconds:g} "
        "(rust_2w runs a supplementary SA+ILS portfolio)"
    )
    print(
        "| Workload | IR Kind | Compile ms | Budget s | Python evals (s) | Python eval/s | "
        "Rust 1w evals (s) | Rust 1w eval/s | Rust 2w* evals (s) | Rust 2w* eval/s | "
        "1w vs Py | 2w* vs 1w | Feasible | Checker agrees |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|")
    for row in rows:
        print(
            f"| {row.workload} | {row.ir_kind} | {row.compile_ms:.2f} | {row.time_limit:g} | "
            f"{row.python_evaluations} ({row.python_seconds:.3f}) | "
            f"{row.python_evals_per_sec:.1f} | "
            f"{row.rust_1w_evaluations} ({row.rust_1w_seconds:.3f}) | "
            f"{row.rust_1w_evals_per_sec:.1f} | "
            f"{row.rust_2w_evaluations} ({row.rust_2w_seconds:.3f}) | "
            f"{row.rust_2w_evals_per_sec:.1f} | "
            f"{row.speedup_vs_python:.2f}x | {row.scaling_2w_vs_1w:.2f}x | "
            f"{row.rust_feasible} | {row.oracle_verified} |"
        )
    if args.mode == "equal-work" and any(
        row.python_evaluations != args.evaluations or row.rust_1w_evaluations != args.evaluations
        for row in rows
    ):
        parser.exit(1, "The time guard prevented at least one arm from completing equal work.\n")


if __name__ == "__main__":
    main()
