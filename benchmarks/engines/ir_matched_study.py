"""Paired Python-versus-Rust study of compiled mathematical models and decoder programs.

Objective:
- Compare, per workload and seed, the Python reference path with the native compiled path at equal
  search work and at equal wall time, keeping every row, including failed and contaminated ones.

Technical approach:
- Run each arm in a fresh process pinned to one logical CPU, so peak memory and startup are
  per-arm. Alternate arm order by pair to cancel order effects.
- Tag a row as contaminated when CPU pressure, the sibling hardware thread's utilization or the
  solve's CPU-to-wall ratio exceeds a recorded threshold. Contaminated rows stay in the raw file
  and are excluded from timing medians by the summary.
- Verify every incumbent with an independent oracle after timing, never inside the timed region.

Flow (pseudocode):
1. Sample machine pressure for five seconds and refuse to start above the thresholds.
2. Shuffle (seed, workload, mode) pairs with a fixed seed.
3. For each pair run the Python arm and the Rust arm in child processes, snapshotting load.
4. Append one JSON row per arm. `summary` groups clean pairs and reports medians and ranges.

Important criteria:
- Fixed-work pairs must complete the same evaluation count to be timed; unmatched pairs are counted.
- Fixed-time pairs compare completed search evaluations, not solution quality.
- Results describe one worker, small fixtures and Python reference paths only. They are not a claim
  about the C++ backend, other hosts or larger instances.

Inputs/Outputs:
- Input: `run CPU SIBLING OUTPUT.jsonl`, `arm NAME MODE ENGINE SEED CPU` or `summary FILE...`
  (the summary lives in `ir_matched_summary`).
- Output: JSONL rows with a sidecar `.meta.json`, or one JSON summary line per workload and mode.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import resource
import subprocess
import sys
import time
from benchmarks.engines.ir_matched_summary import summarize
from collections.abc import Callable
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

WORKLOADS = ("facility", "tsp_fixture", "tsp_independent", "scheduling")
SEEDS = range(10)
CAP = 2000
GUARD = 8.0
SECONDS = 0.6
THRESHOLDS = {
    "pressure_fraction": 0.08,
    "sibling_busy_fraction": 0.15,
    "target_busy_fraction": 0.10,
    "solve_cpu_ratio_minimum": 0.90,
}
if TYPE_CHECKING:
    from rko_solver import CompiledDecoderProgram
    from rko_solver import CompiledMathModel
    from rko_solver import DecodedProgramResult
    from rko_solver import DecoderProgramBuilder
    from rko_solver import MathModel
    from rko_solver import MathModelEvaluation
    from rko_solver import MathOracleReport
    from rko_solver import RKOResult
    from rko_solver.modeling import MathModelOracle
    from rko_solver.modeling.linear import CompiledLinearModel

Snapshot = tuple[float, int, dict[int, tuple[int, int]]]


def snapshot() -> Snapshot:
    """Capture time, aggregate CPU pressure and per-CPU busy and total ticks.

    Returns:
        Snapshot: Monotonic time, cumulative pressure microseconds and per-CPU tick pairs.

    Raises:
        OSError: If `/proc/pressure/cpu` or `/proc/stat` cannot be read.
    """
    pressure = int(Path("/proc/pressure/cpu").read_text().splitlines()[0].split("total=")[1])
    ticks: dict[int, tuple[int, int]] = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and not line.startswith("cpu "):
            cpu, *values = line.split()
            times = [int(value) for value in values[:8]]
            ticks[int(cpu[3:])] = (sum(times) - times[3] - times[4], sum(times))
    return time.monotonic(), pressure, ticks


def conditions(start: Snapshot, end: Snapshot, sibling: int) -> dict[str, float]:
    """Compute CPU pressure and sibling utilization over a measured interval.

    Args:
        start (Snapshot): Snapshot taken before the interval.
        end (Snapshot): Snapshot taken after the interval.
        sibling (int): Logical CPU sharing a core with the pinned CPU.

    Returns:
        dict[str, float]: Pressure fraction and sibling busy fraction.
    """
    duration = end[0] - start[0]
    before, after = start[2][sibling], end[2][sibling]
    return {
        "pressure_fraction": (end[1] - start[1]) / 1e6 / duration,
        "sibling_busy_fraction": (after[0] - before[0]) / max(1, after[1] - before[1]),
    }


def build_source(name: str) -> MathModel | DecoderProgramBuilder:
    """Build the model or decoder program for one named workload.

    Args:
        name (str): One of `WORKLOADS`.

    Returns:
        MathModel | DecoderProgramBuilder: A specification ready to compile.
    """
    from examples.math_model_ir import build_facility_location_model
    from examples.programmable_decoder import build_capacitated_scheduling_program
    from examples.programmable_decoder import build_tsp_local_swap_program

    if name == "facility":
        return build_facility_location_model()
    if name == "scheduling":
        return build_capacitated_scheduling_program()
    if name == "tsp_fixture":
        return build_tsp_local_swap_program()
    generator = random.Random(93071)
    matrix = [
        [0.0 if i == j else float(generator.randrange(4, 97)) for j in range(8)] for i in range(8)
    ]
    return build_tsp_local_swap_program(matrix)


def score_linear(linear: CompiledLinearModel, keys: Sequence[float]) -> float:
    """Score keys through the Python decoder and cost of a linear model view.

    Args:
        linear (CompiledLinearModel): Linear model view exposing `decode` and `cost`.
        keys (Sequence[float]): Random-key candidate.

    Returns:
        float: Python-path cost of the candidate.
    """
    return float(linear.cost(linear.decode(keys)))


def verify_linear(checker: MathModelOracle, keys: Sequence[float]) -> MathOracleReport:
    """Verify keys with the independent mathematical-model oracle.

    Args:
        checker (MathModelOracle): Oracle for the compiled model.
        keys (Sequence[float]): Random-key candidate.

    Returns:
        MathOracleReport: Oracle report with objective, violations and feasibility.
    """
    return checker.verify(checker.decode_keys(keys))


def build_views(
    name: str, compiled: CompiledMathModel | CompiledDecoderProgram
) -> tuple[Any, Callable[[Sequence[float]], float], Callable[[Sequence[float]], Any]]:
    """Build the Python callback arm, its scorer and the independent verifier of a workload.

    Args:
        name (str): Workload name.
        compiled (CompiledMathModel | CompiledDecoderProgram): Compiled workload.

    Returns:
        tuple[Any, Callable[[Sequence[float]], float], Callable[[Sequence[float]], Any]]: Python
            callbacks, Python-path scorer and independent verification function.
    """
    from rko_solver import Callbacks
    from rko_solver.modeling import DecoderProgramOracle
    from rko_solver.modeling import MathModelOracle

    if name == "facility":
        linear = compiled.linear_model
        callbacks = Callbacks(linear.decode, linear.cost, linear.n_keys)
        return (
            callbacks,
            partial(score_linear, linear),
            partial(verify_linear, MathModelOracle(compiled.ir)),
        )
    checker = DecoderProgramOracle(compiled.ir)
    return (
        Callbacks(lambda keys: keys, checker.evaluate, compiled.dimension),
        checker.evaluate,
        (checker.decode),
    )


def is_equivalent(
    name: str,
    result: RKOResult,
    native: MathModelEvaluation | DecodedProgramResult,
    independent: MathOracleReport | DecodedProgramResult,
    python_score: Callable[[Sequence[float]], float],
) -> bool:
    """Check that the search, native, Python and independent views agree on the incumbent.

    Args:
        name (str): Workload name.
        result (RKOResult): Solver result.
        native (MathModelEvaluation | DecodedProgramResult): Native decode of the incumbent.
        independent (MathOracleReport | DecodedProgramResult): Independent oracle report.
        python_score (Callable[[Sequence[float]], float]): Python-path scorer.

    Returns:
        bool: True when scores, objective, violation, feasibility and decoded output agree.
    """
    pairs = (
        (result.cost, native.score),
        (python_score(result.keys), native.score),
        (native.objective, independent.objective),
        (native.total_violation, independent.total_violation),
    )
    agree = all(math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-9) for a, b in pairs)
    agree = agree and native.feasible == independent.feasible
    if name != "facility":
        agree = agree and native.output_i64 == independent.output_i64
    return agree


def failure_message(equivalent: bool, cap: int | None, work: int) -> str | None:
    """Describe why an arm failed, or return None when it is sound.

    Args:
        equivalent (bool): Whether all scoring views agreed on the incumbent.
        cap (int | None): Required evaluation count, or None at fixed time.
        work (int): Evaluations the search completed.

    Returns:
        str | None: Failure text, or None when the arm passed.
    """
    if equivalent and (cap is None or work == cap):
        return None
    return "oracle/score mismatch or work cap not reached"


def run_arm(name: str, mode: str, engine: str, seed: int, cpu: int) -> dict[str, Any]:
    """Build both problem views and measure one solve, verifying its witness after timing.

    Args:
        name (str): Workload name.
        mode (str): `work` for a fixed evaluation count or `time` for a fixed time budget.
        engine (str): `python` or `rust`.
        seed (int): Search seed.
        cpu (int): Logical CPU to pin the process to.

    Returns:
        dict[str, Any]: Row with timings, work, feasibility and verification status.
    """
    os.sched_setaffinity(0, {cpu})
    t0 = time.perf_counter()
    from rko_solver import RKO
    from rko_solver.modeling import compile_problem

    import_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    source = build_source(name)
    data_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    compiled = compile_problem(source)
    compile_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    python, python_score, verify = build_views(name, compiled)
    setup_seconds = time.perf_counter() - t0
    count = CAP if mode == "work" else None
    budget = GUARD if mode == "work" else SECONDS
    initial = [[random.Random(seed + 2008 + i).random() for i in range(compiled.dimension)]]
    t0 = time.perf_counter()
    options: dict[str, Any] = {"execution": "sequential"} if engine == "python" else {"n_jobs": 1}
    solver = RKO(
        python if engine == "python" else compiled,
        engine=engine,
        algorithms=["SA"],
        random_state=seed,
        max_evaluations=count,
        initial_keys=initial,
        **options,
    )
    solver_setup_seconds = time.perf_counter() - t0
    start_cpu = time.process_time()
    t0 = time.perf_counter()
    result = solver.solve(time_limit=budget)
    wall = time.perf_counter() - t0
    cpu_seconds = time.process_time() - start_cpu
    native = compiled.decode(result.keys)
    equivalent = is_equivalent(name, result, native, verify(result.keys), python_score)
    work = sum(search.n_evaluations for search in result.searches)
    return {
        "name": name,
        "mode": mode,
        "engine": engine,
        "seed": seed,
        "algorithm": "simulated annealing",
        "workers": result.n_workers,
        "cpu": cpu,
        "cap": count,
        "time_budget": budget,
        "search_evaluations": work,
        "total_evaluations": result.n_evaluations,
        "initial_keys": initial,
        "stop_reason": result.stop_reason,
        "import_seconds": import_seconds,
        "data_seconds": data_seconds,
        "compile_seconds": compile_seconds,
        "setup_seconds": setup_seconds,
        "solver_setup_seconds": solver_setup_seconds,
        "solve_wall_seconds": wall,
        "solver_elapsed_seconds": result.elapsed_seconds,
        "solve_process_cpu_seconds": cpu_seconds,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "feasible": native.feasible,
        "objective": native.objective,
        "total_violation": native.total_violation,
        "verified": equivalent,
        "failure": failure_message(equivalent, count, work),
    }


def run_child(name: str, mode: str, engine: str, seed: int, cpu: int) -> dict[str, Any]:
    """Run one arm in a fresh process and convert any failure into a row.

    Args:
        name (str): Workload name.
        mode (str): `work` or `time`.
        engine (str): `python` or `rust`.
        seed (int): Search seed.
        cpu (int): Logical CPU to pin the child to.

    Returns:
        dict[str, Any]: The arm row, or a failure row carrying the error text.
    """
    command = [
        sys.executable,
        "-m",
        "benchmarks.engines.ir_matched_study",
        "arm",
        name,
        mode,
        engine,
        str(seed),
        str(cpu),
    ]
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path.cwd()),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    try:
        done = subprocess.run(
            command, env=environment, text=True, capture_output=True, check=True, timeout=20
        )
        return json.loads(done.stdout)
    except (subprocess.SubprocessError, ValueError) as error:
        message = str(getattr(error, "stderr", None) or error)
        return {"name": name, "mode": mode, "engine": engine, "seed": seed, "failure": message}


def is_contaminated(measured: dict[str, float], cpu_ratio: float) -> bool:
    """Tell whether host pressure or a low CPU-to-wall ratio taints one arm.

    Args:
        measured (dict[str, float]): Pressure and sibling busy fractions of the arm interval.
        cpu_ratio (float): Solve process CPU seconds divided by solve wall seconds.

    Returns:
        bool: True when any recorded threshold is exceeded.
    """
    over = any(measured[key] > THRESHOLDS[key] for key in measured)
    return over or cpu_ratio < THRESHOLDS["solve_cpu_ratio_minimum"]


def study_meta(commit: str, cpu: int, sibling: int, baseline: dict[str, float]) -> dict[str, Any]:
    """Build the sidecar metadata that records host, thresholds and the quiet-window baseline.

    Args:
        commit (str): Commit hash under test.
        cpu (int): Logical CPU pinned for every arm.
        sibling (int): Hardware-thread sibling observed for contention.
        baseline (dict[str, float]): Pressure and busy fractions measured before the study.

    Returns:
        dict[str, Any]: JSON-serializable metadata.
    """
    return {
        "schema": 1,
        "commit": commit,
        "system": platform.uname()._asdict(),
        "python": sys.version,
        "cpu": cpu,
        "sibling": sibling,
        "baseline": baseline,
        "thresholds": THRESHOLDS,
        "seed_count": len(SEEDS),
        "cap": CAP,
        "time_budget": SECONDS,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": (
            "Single logical CPU pinned; the hardware-thread sibling is observed, not reserved. "
            "Both problem views are built per process, so peak RSS includes verification "
            "infrastructure. Compilation is not charged to search time."
        ),
    }


def measure_arm(
    name: str, mode: str, engine: str, seed: int, cpus: tuple[int, int]
) -> dict[str, Any]:
    """Run one arm in a child process and tag it with host conditions and contamination.

    Args:
        name (str): Workload name.
        mode (str): `work` or `time`.
        engine (str): `python` or `rust`.
        seed (int): Search seed.
        cpus (tuple[int, int]): Pinned logical CPU and its observed hardware-thread sibling.

    Returns:
        dict[str, Any]: Arm row with pressure fractions, CPU ratio and `contaminated`.
    """
    before = snapshot()
    row = run_child(name, mode, engine, seed, cpus[0])
    measured = conditions(before, snapshot(), cpus[1])
    row["cpu_ratio"] = row.get("solve_process_cpu_seconds", 0.0) / max(
        1e-12, row.get("solve_wall_seconds", 1.0)
    )
    row.update(measured)
    row["contaminated"] = is_contaminated(measured, row["cpu_ratio"])
    return row


def run_study(cpu: int, sibling: int, destination: Path) -> int:
    """Check a quiet window, alternate arm order, tag contention and keep raw rows.

    Args:
        cpu (int): Logical CPU pinned for every arm.
        sibling (int): Hardware-thread sibling observed for contention.
        destination (Path): New JSONL file for the rows. A sidecar `.meta.json` is written too.

    Returns:
        int: 0 on completion, 75 when the host is too busy to start.

    Raises:
        FileExistsError: If `destination` already exists.
    """
    start = snapshot()
    time.sleep(5)
    end = snapshot()
    baseline = conditions(start, end, sibling)
    baseline["target_busy_fraction"] = conditions(start, end, cpu)["sibling_busy_fraction"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = study_meta(commit, cpu, sibling, baseline)
    destination.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if any(baseline[key] > THRESHOLDS[key] for key in baseline):
        print("Baseline too busy:", baseline, flush=True)
        return 75
    plan = [(seed, name, mode) for seed in SEEDS for name in WORKLOADS for mode in ("work", "time")]
    random.Random(208).shuffle(plan)
    with destination.open("x") as output:
        for index, (seed, name, mode) in enumerate(plan):
            flip = (seed + WORKLOADS.index(name) + (mode == "time")) % 2 == 0
            for engine in ("python", "rust") if flip else ("rust", "python"):
                row = measure_arm(name, mode, engine, seed, (cpu, sibling))
                row.update(schema=1, commit=commit, pair=index)
                print(json.dumps(row), file=output, flush=True)
            print(f"{index + 1}/{len(plan)} {name}/{mode}/{seed}", flush=True)
    return 0


def main(argv: list[str]) -> int:
    """Dispatch the `run`, `arm` and `summary` subcommands.

    Args:
        argv (list[str]): Command-line arguments after the program name.

    Returns:
        int: Process exit status.

    Raises:
        SystemExit: If the subcommand is unknown.
    """
    if argv[0] == "arm":
        print(json.dumps(run_arm(argv[1], argv[2], argv[3], int(argv[4]), int(argv[5]))))
        return 0
    if argv[0] == "run":
        return run_study(int(argv[1]), int(argv[2]), Path(argv[3]))
    if argv[0] == "summary":
        summarize(argv[1:])
        return 0
    raise SystemExit(f"unknown subcommand {argv[0]!r}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
