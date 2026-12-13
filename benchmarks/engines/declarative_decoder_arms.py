"""Backend arm builders for the #208 Slice 0 reproducible baseline.

Objective:
- Construct and clean up comparable problem adapters across existing RKO evaluation
  paths (`Callbacks`, `Numba`, `NativeObjective`) without introducing new solver APIs.

Technical approach:
- Wrap `ReferenceAssignmentFixture` in Python callbacks (`Callbacks`), an `@numba.njit`
  callable using stable `mergesort` tie-breaking (`Numba`), and a temporary C-ABI shared
  library (`NativeObjective`), recording cold startup/compilation seconds for each.
- Represent unavailable or semantically non-equivalent paths with explicit status records.

Flow (pseudocode):
1. Probe optional native extension, `numba`, and system `cc` compiler availability.
2. Construct active arms and run a single unmeasured warmup check while timing cold setup.
3. Return `PreparedArm` handles (with direct micro-benchmark callables and cleanup hooks)
   or `ArmBaselineResult` skip/non-equivalence records.

Important criteria:
- Zero per-evaluation state mutation or global mutable buffers in compiled arms.
- Temporary shared libraries are removed deterministically via `cleanup` callbacks.

Inputs/Outputs:
- Input: validated `ReferenceAssignmentFixture`.
- Output: `PreparedArm`, `ArmBaselineResult`, and `SeedRunRecord` containers.
"""

from __future__ import annotations

import ctypes
import importlib.util
import numpy as np
import shutil
import subprocess
import tempfile
import time
from benchmarks.engines.declarative_decoder_fixture import COST_PER_ASSIGNMENT
from benchmarks.engines.declarative_decoder_fixture import AssignmentOutcome
from benchmarks.engines.declarative_decoder_fixture import ReferenceAssignmentFixture
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from rko_solver import Callbacks
from rko_solver import NativeObjective
from rko_solver import Numba
from typing import Any


@dataclass(frozen=True, slots=True)
class SeedRunRecord:
    """Observed metrics and independent parity verification for one solver seed.

    Responsibilities:
    - Retain solver cost, independent oracle verification, budget usage, and host load.

    Attributes:
        seed (int): Random state supplied to `RKO`.
        wall_seconds (float): End-to-end `solve` wall time in seconds.
        n_evaluations (int): Reported solver evaluations.
        stop_reason (str): Reported termination reason.
        reported_cost (float): Best scalar cost returned by the solver.
        oracle_cost (float): Score recomputed independently on returned keys.
        oracle_objective (float): Unpenalized objective of returned keys.
        oracle_feasible (bool): Feasibility flag of returned keys.
        parity_ok (bool): Whether `reported_cost` matches `oracle_cost` within `1e-12`.
        evals_per_second (float): Observed `n_evaluations / wall_seconds`.
        load_before (float | None): One-minute host load average before solving.
        load_after (float | None): One-minute host load average after solving.
    """

    seed: int
    wall_seconds: float
    n_evaluations: int
    stop_reason: str
    reported_cost: float
    oracle_cost: float
    oracle_objective: float
    oracle_feasible: bool
    parity_ok: bool
    evals_per_second: float
    load_before: float | None
    load_after: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this seed run record to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary preserving all seed run fields.
        """
        return {
            "seed": self.seed,
            "wall_seconds": self.wall_seconds,
            "n_evaluations": self.n_evaluations,
            "stop_reason": self.stop_reason,
            "reported_cost": self.reported_cost,
            "oracle_cost": self.oracle_cost,
            "oracle_objective": self.oracle_objective,
            "oracle_feasible": self.oracle_feasible,
            "parity_ok": self.parity_ok,
            "evals_per_second": self.evals_per_second,
            "load_before": self.load_before,
            "load_after": self.load_after,
        }


@dataclass(frozen=True, slots=True)
class ArmBaselineResult:
    """Aggregated startup, micro-evaluation, parity, and solver measurements for one arm.

    Responsibilities:
    - Capture availability status, startup/compile time, eval latency, and per-seed runs.

    Attributes:
        arm (str): Stable arm identifier.
        engine (str): Target `RKO` engine (`python`, `rust`, or `none`).
        execution (str | None): Python execution mode when applicable.
        status (str): `ok`, `skipped`, or `not_equivalent`.
        reason (str): Explanation when `status != "ok"`, else `"supported"`.
        startup_seconds (float | None): Cold initialization/compilation seconds.
        eval_us_per_call (float | None): Microseconds per direct evaluation.
        parity_checks (int): Count of verified key vectors matching the oracle.
        max_parity_abs_diff (float | None): Largest absolute score difference observed.
        mean_wall_seconds (float | None): Mean solver wall seconds across seeds.
        mean_evals_per_second (float | None): Mean evaluations per second across seeds.
        all_solves_verified (bool): Whether all seed runs passed oracle parity.
        runs (tuple[SeedRunRecord, ...]): Individual per-seed solver run records.
    """

    arm: str
    engine: str
    execution: str | None
    status: str
    reason: str
    startup_seconds: float | None
    eval_us_per_call: float | None
    parity_checks: int
    max_parity_abs_diff: float | None
    mean_wall_seconds: float | None
    mean_evals_per_second: float | None
    all_solves_verified: bool
    runs: tuple[SeedRunRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this arm baseline summary to a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary preserving arm metrics and serialized seed runs.
        """
        return {
            "arm": self.arm,
            "engine": self.engine,
            "execution": self.execution,
            "status": self.status,
            "reason": self.reason,
            "startup_seconds": self.startup_seconds,
            "eval_us_per_call": self.eval_us_per_call,
            "parity_checks": self.parity_checks,
            "max_parity_abs_diff": self.max_parity_abs_diff,
            "mean_wall_seconds": self.mean_wall_seconds,
            "mean_evals_per_second": self.mean_evals_per_second,
            "all_solves_verified": self.all_solves_verified,
            "runs": [run.to_dict() for run in self.runs],
        }


@dataclass(slots=True)
class PreparedArm:
    """Active evaluation arm prepared for parity checks and timed execution.

    Responsibilities:
    - Hold the `RKO` problem wrapper, direct scalar evaluator, and cleanup hook.

    Attributes:
        arm (str): Stable arm identifier.
        engine (str): Engine name (`python` or `rust`).
        execution (str | None): Execution mode for Python engine.
        problem (Any): Problem instance passed to `RKO`.
        direct_eval (Callable[[np.ndarray], float]): Callable scoring one key array.
        startup_seconds (float): Measured cold setup/compilation seconds.
        cleanup (Callable[[], None] | None): Optional temporary resource cleanup callback.
    """

    arm: str
    engine: str
    execution: str | None
    problem: Any
    direct_eval: Callable[[np.ndarray], float]
    startup_seconds: float
    cleanup: Callable[[], None] | None = None


class BaselineArmFactory:
    """Build active or skipped backend arms for one validated assignment fixture.

    Responsibilities:
    - Probe native extension availability cleanly.
    - Construct `Callbacks`, `Numba`, and C-ABI `NativeObjective` arms with startup timings.

    Attributes:
        fixture (ReferenceAssignmentFixture): Immutable reference fixture.
    """

    def __init__(self, fixture: ReferenceAssignmentFixture) -> None:
        """Bind a validated reference assignment fixture to the factory.

        Args:
            fixture (ReferenceAssignmentFixture): Validated fixture instance.
        """
        self.fixture = fixture

    @staticmethod
    def native_status() -> tuple[bool, bool]:
        """Inspect native extension and C++ backend availability without failing.

        Returns:
            tuple[bool, bool]: `(native_available, cpp_available)`.
        """
        try:
            from rko_solver import _native
        except ImportError:
            return False, False
        return True, bool(_native.cpp_available())

    @staticmethod
    def skipped_arm(
        arm: str,
        engine: str,
        reason: str,
        *,
        status: str = "skipped",
    ) -> ArmBaselineResult:
        """Build an explicit non-executed arm status record.

        Args:
            arm (str): Arm identifier.
            engine (str): Target engine name.
            reason (str): Explicit explanation for skipping or non-equivalence.
            status (str): `skipped` or `not_equivalent`.

        Returns:
            ArmBaselineResult: Empty measurement record carrying the status and reason.
        """
        return ArmBaselineResult(
            arm=arm,
            engine=engine,
            execution=None,
            status=status,
            reason=reason,
            startup_seconds=None,
            eval_us_per_call=None,
            parity_checks=0,
            max_parity_abs_diff=None,
            mean_wall_seconds=None,
            mean_evals_per_second=None,
            all_solves_verified=True,
            runs=(),
        )

    def callbacks_arm(self, engine: str) -> PreparedArm:
        """Create a Python `Callbacks` arm for the selected engine.

        Args:
            engine (str): Target engine (`python` or `rust`).

        Returns:
            PreparedArm: Prepared callback arm with timing and wrapper.
        """
        fixture = self.fixture

        def decode(keys: np.ndarray) -> AssignmentOutcome:
            """Decode keys into an immutable assignment outcome.

            Args:
                keys (np.ndarray): Candidate random-key vector.

            Returns:
                AssignmentOutcome: Deterministic phenotype and score bundle.
            """
            return fixture.evaluate(keys, cost_mode=COST_PER_ASSIGNMENT)

        def cost(outcome: AssignmentOutcome) -> float:
            """Return the penalized scalar minimization score.

            Args:
                outcome (AssignmentOutcome): Decoded assignment outcome.

            Returns:
                float: Scalar score.
            """
            return outcome.score

        started = time.perf_counter()
        problem = Callbacks(decode, cost, fixture.entity_count)
        warmup = np.asarray(fixture.reference_cases()[0].keys, dtype=np.float64)
        _ = cost(decode(warmup))
        elapsed = time.perf_counter() - started
        execution = "sequential" if engine == "python" else None
        return PreparedArm(
            arm=f"python_callbacks_{engine}",
            engine=engine,
            execution=execution,
            problem=problem,
            direct_eval=lambda keys: float(cost(decode(keys))),
            startup_seconds=elapsed,
        )

    def numba_arm(self) -> PreparedArm | ArmBaselineResult:
        """Compile a deterministic Numba objective arm or return a skip record.

        Returns:
            PreparedArm | ArmBaselineResult: Active arm when Numba is present, else skip.
        """
        if importlib.util.find_spec("numba") is None:
            return self.skipped_arm("numba_rust", "rust", "numba is not installed")
        import numba

        arrays = self.fixture.as_arrays()
        demands = arrays["demands"]
        capacities = arrays["capacities"]
        offsets = arrays["offsets"]
        targets = arrays["targets"]
        resource_costs = arrays["resource_costs"]
        penalty = float(self.fixture.infeasibility_penalty)
        started = time.perf_counter()

        @numba.njit
        def compiled(keys: np.ndarray) -> float:
            """Evaluate reference CSR assignment deterministically in compiled machine code.

            Args:
                keys (np.ndarray): Candidate random-key vector.

            Returns:
                float: Penalized per-assignment minimization score.
            """
            n = keys.shape[0]
            order = np.argsort(keys, kind="mergesort")
            remaining = capacities.copy()
            objective = 0.0
            unassigned = 0
            for pos in range(n):
                entity = order[pos]
                assigned = False
                for edge in range(offsets[entity], offsets[entity + 1]):
                    target = targets[edge]
                    if remaining[target] >= demands[entity]:
                        remaining[target] -= demands[entity]
                        objective += resource_costs[target]
                        assigned = True
                        break
                if not assigned:
                    unassigned += 1
            return objective + penalty * unassigned

        problem = Numba(compiled, self.fixture.entity_count)
        warmup = np.asarray(self.fixture.reference_cases()[0].keys, dtype=np.float64)
        _ = float(compiled(warmup))
        elapsed = time.perf_counter() - started
        return PreparedArm(
            arm="numba_rust",
            engine="rust",
            execution=None,
            problem=problem,
            direct_eval=lambda keys: float(compiled(keys)),
            startup_seconds=elapsed,
        )

    def _render_c_source(self) -> str:
        """Render pure C source matching the fixture arrays and deterministic semantics.

        Returns:
            str: Self-contained C source exporting `evaluate_assignment`.
        """
        demands = ", ".join(str(v) for v in self.fixture.demands)
        capacities = ", ".join(str(v) for v in self.fixture.capacities)
        offsets = ", ".join(str(v) for v in self.fixture.eligibility_offsets)
        targets = ", ".join(str(v) for v in self.fixture.eligibility_targets)
        costs = ", ".join(repr(float(v)) for v in self.fixture.resource_costs)
        return (
            "#include <math.h>\n"
            f"#define ENTITY_COUNT {self.fixture.entity_count}\n"
            f"#define RESOURCE_COUNT {self.fixture.resource_count}\n"
            f"static const long long DEMANDS[ENTITY_COUNT] = {{{demands}}};\n"
            f"static const long long CAPACITIES[RESOURCE_COUNT] = {{{capacities}}};\n"
            f"static const int OFFSETS[ENTITY_COUNT + 1] = {{{offsets}}};\n"
            f"static const int TARGETS[{len(self.fixture.eligibility_targets)}] = {{{targets}}};\n"
            f"static const double COSTS[RESOURCE_COUNT] = {{{costs}}};\n"
            f"static const double PENALTY = {float(self.fixture.infeasibility_penalty)!r};\n"
            "double evaluate_assignment(const double *keys, long n) {\n"
            "    if (n != ENTITY_COUNT) { return NAN; }\n"
            "    int order[ENTITY_COUNT];\n"
            "    for (int i = 0; i < ENTITY_COUNT; i++) {\n"
            "        if (!isfinite(keys[i])) { return NAN; }\n"
            "        order[i] = i;\n"
            "    }\n"
            "    for (int i = 1; i < ENTITY_COUNT; i++) {\n"
            "        int cur = order[i];\n"
            "        double cur_key = keys[cur];\n"
            "        int j = i - 1;\n"
            "        while (j >= 0 && (keys[order[j]] > cur_key || "
            "(keys[order[j]] == cur_key && order[j] > cur))) {\n"
            "            order[j + 1] = order[j];\n"
            "            j--;\n"
            "        }\n"
            "        order[j + 1] = cur;\n"
            "    }\n"
            "    long long remaining[RESOURCE_COUNT];\n"
            "    for (int r = 0; r < RESOURCE_COUNT; r++) { remaining[r] = CAPACITIES[r]; }\n"
            "    double objective = 0.0;\n"
            "    int unassigned = 0;\n"
            "    for (int pos = 0; pos < ENTITY_COUNT; pos++) {\n"
            "        int entity = order[pos];\n"
            "        long long demand = DEMANDS[entity];\n"
            "        int assigned = 0;\n"
            "        for (int edge = OFFSETS[entity]; edge < OFFSETS[entity + 1]; edge++) {\n"
            "            int target = TARGETS[edge];\n"
            "            if (remaining[target] >= demand) {\n"
            "                remaining[target] -= demand;\n"
            "                objective += COSTS[target];\n"
            "                assigned = 1;\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "        if (!assigned) { unassigned++; }\n"
            "    }\n"
            "    return objective + PENALTY * (double)unassigned;\n"
            "}\n"
        )

    def native_c_arm(self) -> PreparedArm | ArmBaselineResult:
        """Compile a shared C library via `cc` and wrap it with `NativeObjective`.

        Returns:
            PreparedArm | ArmBaselineResult: Active C-ABI arm or skip record.
        """
        if shutil.which("cc") is None:
            return self.skipped_arm("native_c_objective_rust", "rust", "C compiler not found")
        temp_dir = tempfile.TemporaryDirectory(
            prefix="rko_slice0_c_",
            ignore_cleanup_errors=True,
        )
        root = Path(temp_dir.name)
        source_path = root / "assignment.c"
        library_path = root / "libassignment.so"
        source_path.write_text(self._render_c_source(), encoding="utf-8")
        started = time.perf_counter()
        compiled = subprocess.run(
            ["cc", "-shared", "-fPIC", "-O2", str(source_path), "-o", str(library_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if compiled.returncode != 0:
            temp_dir.cleanup()
            return self.skipped_arm(
                "native_c_objective_rust",
                "rust",
                f"cc build failed: {compiled.stderr.strip()}",
            )
        problem = NativeObjective(library_path, "evaluate_assignment", self.fixture.entity_count)
        handle = ctypes.CDLL(str(library_path))
        c_fn = handle.evaluate_assignment
        c_fn.restype = ctypes.c_double
        c_fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_ssize_t]
        entity_count = self.fixture.entity_count
        warmup = np.asarray(self.fixture.reference_cases()[0].keys, dtype=np.float64)
        _ = float(c_fn(warmup.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), entity_count))
        elapsed = time.perf_counter() - started

        def direct_eval(keys: np.ndarray) -> float:
            """Invoke the compiled C symbol directly on a contiguous float64 buffer.

            Args:
                keys (np.ndarray): Contiguous candidate random-key array.

            Returns:
                float: Penalized minimization score.
            """
            ptr = keys.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            return float(c_fn(ptr, entity_count))

        return PreparedArm(
            arm="native_c_objective_rust",
            engine="rust",
            execution=None,
            problem=problem,
            direct_eval=direct_eval,
            startup_seconds=elapsed,
            cleanup=temp_dir.cleanup,
        )
