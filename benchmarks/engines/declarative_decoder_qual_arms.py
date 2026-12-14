"""Comparable backend arm builders for #208 Slice 3 qualification.

Objective:
- Construct semantically equivalent `Callbacks`, `Numba`, `CompiledProgram` (declarative
  Rust IR), and C-ABI `NativeObjective` arms for any `QualificationInstance` across both
  `per_assignment` and `fixed_activation` cost modes.

Technical approach:
- Share the exact same `ReferenceAssignmentFixture` data buffers, deterministic
  `(key, entity_id)` tie-breaking, capacity checks, and penalty formulas across all arms.
- Measure cold preparation and compilation timings explicitly for every arm, breaking out
  data preparation versus Rust compilation for the declarative arm.

Flow (pseudocode):
1. Accept a validated `QualificationInstance`.
2. Build each requested arm and execute one unmeasured warmup evaluation inside the
   recorded startup/compile window.
3. Return `QualificationArm` handles carrying the `RKO` problem, direct scalar evaluator,
   startup breakdown, and temporary resource cleanup callback.

Important criteria:
- Zero hidden fallbacks: unavailable toolchains (`numba`, `cc`) or non-equivalent engines
  (`cpp_reference`) return explicit `ArmAvailability` records instead of silent skips.
- Temporary C shared libraries are cleaned up deterministically.

Inputs/Outputs:
- Input: `QualificationInstance` and requested arm names.
- Output: `QualificationArm` or `ArmAvailability` status records.
"""

from __future__ import annotations

import ctypes
import importlib.util
import numpy as np
import shutil
import subprocess
import tempfile
import time
from benchmarks.engines.declarative_decoder_fixture import COST_FIXED_ACTIVATION
from benchmarks.engines.declarative_decoder_instances import QualificationInstance
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from rko_solver import Callbacks
from rko_solver import NativeObjective
from rko_solver import Numba
from typing import Any


@dataclass(frozen=True, slots=True)
class StartupBreakdown:
    """Measured cold setup and compilation timings for one backend arm.

    Responsibilities:
    - Separate data preparation from JIT/native compilation and total cold startup cost.

    Attributes:
        data_prep_seconds (float): Time spent preparing immutable input buffers.
        compile_seconds (float): Time spent validating, compiling, or transferring code/IR.
        total_seconds (float): Total cold startup time including first warmup call.
    """

    data_prep_seconds: float
    compile_seconds: float
    total_seconds: float


@dataclass(slots=True)
class QualificationArm:
    """Active backend arm ready for parity checks, profiling, and interleaved solves.

    Responsibilities:
    - Expose the `RKO` problem adapter, direct evaluator, startup breakdown, and cleanup.

    Attributes:
        name (str): Stable arm identifier.
        engine (str): Target `RKO` engine (`python` or `rust`).
        execution (str | None): Python execution mode when `engine == 'python'`.
        problem (Any): Problem object passed to `RKO`.
        direct_eval (Callable[[np.ndarray], float]): Direct single-candidate evaluator.
        startup (StartupBreakdown): Measured cold preparation and compilation costs.
        cleanup (Callable[[], None] | None): Optional cleanup hook for temporary files.
    """

    name: str
    engine: str
    execution: str | None
    problem: Any
    direct_eval: Callable[[np.ndarray], float]
    startup: StartupBreakdown
    cleanup: Callable[[], None] | None = None


@dataclass(frozen=True, slots=True)
class ArmStatusRecord:
    """Explicit record for a skipped or semantically non-equivalent comparison arm.

    Responsibilities:
    - Preserve why an arm was excluded from direct numerical comparison.

    Attributes:
        name (str): Stable arm identifier.
        engine (str): Target engine identifier.
        status (str): `skipped` or `not_equivalent`.
        reason (str): Human-readable explanation.
    """

    name: str
    engine: str
    status: str
    reason: str


class QualificationArmFactory:
    """Construct semantically matched backend arms for one `QualificationInstance`.

    Responsibilities:
    - Build `python_callbacks_python`, `python_callbacks_rust`, `numba_rust`,
      `declarative_rust`, and `native_c_objective_rust` arms with exact cost-mode parity.
    - Emit explicit `not_equivalent` status for the built-in C++ engine.

    Attributes:
        instance (QualificationInstance): Validated qualification instance.
    """

    def __init__(self, instance: QualificationInstance) -> None:
        """Bind a validated qualification instance to the arm factory.

        Args:
            instance (QualificationInstance): Target instance with oracle and cost mode.
        """
        self.instance = instance

    def _warmup_keys(self) -> np.ndarray:
        """Build a deterministic finite key vector for single-call cold warmup.

        Returns:
            np.ndarray: Contiguous 1-D `float64` vector of length `entity_count`.
        """
        count = self.instance.fixture.entity_count
        return np.linspace(0.05, 0.95, count, dtype=np.float64)

    def cpp_reference_status(self) -> ArmStatusRecord:
        """Return explicit non-equivalence status for the built-in C++ reference engine.

        Returns:
            ArmStatusRecord: Non-equivalence explanation for CSR assignment problems.
        """
        return ArmStatusRecord(
            name="cpp_reference",
            engine="cpp",
            status="not_equivalent",
            reason=(
                "Built-in C++ RKO engine ships Knapsack, TSP, and Rastrigin only; "
                "it does not implement sparse CSR capacity assignment."
            ),
        )

    def callbacks_arm(self, engine: str) -> QualificationArm:
        """Build a Python `Callbacks` arm for the selected engine.

        Args:
            engine (str): Target `RKO` engine (`python` or `rust`).

        Returns:
            QualificationArm: Prepared callback arm with measured startup breakdown.
        """
        fixture = self.instance.fixture
        cost_mode = self.instance.cost_mode

        def decode(keys: np.ndarray) -> float:
            """Decode and score one candidate via the independent Python oracle.

            Args:
                keys (np.ndarray): Candidate random-key vector.

            Returns:
                float: Penalized scalar minimization score.
            """
            return fixture.evaluate(keys, cost_mode=cost_mode).score

        def cost(value: float) -> float:
            """Return the scalar minimization score unchanged.

            Args:
                value (float): Decoded scalar score.

            Returns:
                float: Penalized scalar minimization score.
            """
            return value

        started = time.perf_counter()
        problem = Callbacks(decode, cost, fixture.entity_count)
        warmup = self._warmup_keys()
        _ = float(cost(decode(warmup)))
        total = time.perf_counter() - started
        execution = "sequential" if engine == "python" else None
        return QualificationArm(
            name=f"python_callbacks_{engine}",
            engine=engine,
            execution=execution,
            problem=problem,
            direct_eval=lambda keys: float(decode(keys)),
            startup=StartupBreakdown(
                data_prep_seconds=0.0,
                compile_seconds=total,
                total_seconds=total,
            ),
        )

    def declarative_rust_arm(self) -> QualificationArm:
        """Build and compile the declarative IR v1 Rust arm with phase timings.

        Returns:
            QualificationArm: Compiled Rust declarative decoder arm.
        """
        t0 = time.perf_counter()
        data = self.instance.build_decoder_data()
        t1 = time.perf_counter()
        decoder = self.instance.build_decoder()
        program = decoder.compile(data, target="rust")
        t2 = time.perf_counter()
        _ = program.evaluate(self._warmup_keys())
        t3 = time.perf_counter()
        return QualificationArm(
            name="declarative_rust",
            engine="rust",
            execution=None,
            problem=program,
            direct_eval=program.evaluate,
            startup=StartupBreakdown(
                data_prep_seconds=t1 - t0,
                compile_seconds=t2 - t1,
                total_seconds=t3 - t0,
            ),
        )

    def numba_arm(self) -> QualificationArm | ArmStatusRecord:
        """Compile a deterministic `@numba.njit` arm matching the instance cost mode.

        Returns:
            QualificationArm | ArmStatusRecord: Active Numba arm or explicit skip record.
        """
        if importlib.util.find_spec("numba") is None:
            return ArmStatusRecord(
                name="numba_rust",
                engine="rust",
                status="skipped",
                reason="numba is not installed",
            )
        t0 = time.perf_counter()
        arrays = self.instance.fixture.as_arrays()
        t1 = time.perf_counter()
        compiled = self._build_numba_kernel(arrays)
        problem = Numba(compiled, self.instance.fixture.entity_count)
        _ = float(compiled(self._warmup_keys()))
        t2 = time.perf_counter()
        return QualificationArm(
            name="numba_rust",
            engine="rust",
            execution=None,
            problem=problem,
            direct_eval=lambda keys: float(compiled(keys)),
            startup=StartupBreakdown(
                data_prep_seconds=t1 - t0,
                compile_seconds=t2 - t1,
                total_seconds=t2 - t0,
            ),
        )

    def _build_numba_kernel(self, arrays: dict[str, np.ndarray]) -> Callable[[np.ndarray], float]:
        """Compile a specialized `@numba.njit` evaluator for the active cost mode.

        Args:
            arrays (dict[str, np.ndarray]): Read-only NumPy instance arrays.

        Returns:
            Callable[[np.ndarray], float]: Compiled Numba scalar evaluator.
        """
        import numba

        demands = arrays["demands"]
        capacities = arrays["capacities"]
        offsets = arrays["offsets"]
        targets = arrays["targets"]
        resource_costs = arrays["resource_costs"]
        penalty = float(self.instance.fixture.infeasibility_penalty)
        is_fixed = self.instance.cost_mode == COST_FIXED_ACTIVATION

        @numba.njit
        def compiled_fixed(keys: np.ndarray) -> float:
            """Evaluate fixed-activation CSR assignment in compiled Numba machine code.

            Args:
                keys (np.ndarray): Candidate random-key vector.

            Returns:
                float: Penalized fixed-activation minimization score.
            """
            n = keys.shape[0]
            order = np.argsort(keys, kind="mergesort")
            remaining = capacities.copy()
            activated = np.zeros(capacities.shape[0], dtype=np.uint8)
            unassigned = 0
            for pos in range(n):
                entity = order[pos]
                assigned = False
                for edge in range(offsets[entity], offsets[entity + 1]):
                    target = targets[edge]
                    if remaining[target] >= demands[entity]:
                        remaining[target] -= demands[entity]
                        activated[target] = 1
                        assigned = True
                        break
                if not assigned:
                    unassigned += 1
            objective = 0.0
            for res in range(capacities.shape[0]):
                if activated[res] != 0:
                    objective += resource_costs[res]
            return objective + penalty * unassigned

        @numba.njit
        def compiled_linear(keys: np.ndarray) -> float:
            """Evaluate per-assignment CSR assignment in compiled Numba machine code.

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

        return compiled_fixed if is_fixed else compiled_linear

    def native_c_arm(self) -> QualificationArm | ArmStatusRecord:
        """Compile a pure C-ABI shared library via `cc -O2` matching the instance semantics.

        Returns:
            QualificationArm | ArmStatusRecord: Active C-ABI arm or explicit skip record.
        """
        if shutil.which("cc") is None:
            return ArmStatusRecord(
                name="native_c_objective_rust",
                engine="rust",
                status="skipped",
                reason="C compiler not found",
            )
        temp_dir = tempfile.TemporaryDirectory(
            prefix="rko_slice3_c_",
            ignore_cleanup_errors=True,
        )
        root = Path(temp_dir.name)
        source_path = root / "assignment.c"
        library_path = root / "libassignment.so"
        t0 = time.perf_counter()
        source_path.write_text(self._render_c_source(), encoding="utf-8")
        t1 = time.perf_counter()
        compiled = subprocess.run(
            ["cc", "-shared", "-fPIC", "-O2", str(source_path), "-o", str(library_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if compiled.returncode != 0:
            temp_dir.cleanup()
            return ArmStatusRecord(
                name="native_c_objective_rust",
                engine="rust",
                status="skipped",
                reason=f"cc build failed: {compiled.stderr.strip()}",
            )
        problem = NativeObjective(
            library_path, "evaluate_assignment", self.instance.fixture.entity_count
        )
        handle = ctypes.CDLL(str(library_path))
        c_fn = handle.evaluate_assignment
        c_fn.restype = ctypes.c_double
        c_fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_ssize_t]
        entity_count = self.instance.fixture.entity_count
        warmup = self._warmup_keys()
        _ = float(c_fn(warmup.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), entity_count))
        t2 = time.perf_counter()

        def direct_eval(keys: np.ndarray) -> float:
            """Invoke the compiled C symbol directly on a contiguous float64 buffer.

            Args:
                keys (np.ndarray): Contiguous candidate random-key array.

            Returns:
                float: Penalized minimization score.
            """
            ptr = keys.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            return float(c_fn(ptr, entity_count))

        return QualificationArm(
            name="native_c_objective_rust",
            engine="rust",
            execution=None,
            problem=problem,
            direct_eval=direct_eval,
            startup=StartupBreakdown(
                data_prep_seconds=t1 - t0,
                compile_seconds=t2 - t1,
                total_seconds=t2 - t0,
            ),
            cleanup=temp_dir.cleanup,
        )

    def _render_c_source(self) -> str:
        """Render pure C source matching the instance buffers, sort ties, and cost mode.

        Returns:
            str: Self-contained C source exporting `evaluate_assignment`.
        """
        fixture = self.instance.fixture
        demands = ", ".join(str(v) for v in fixture.demands)
        capacities = ", ".join(str(v) for v in fixture.capacities)
        offsets = ", ".join(str(v) for v in fixture.eligibility_offsets)
        targets = ", ".join(str(v) for v in fixture.eligibility_targets)
        costs = ", ".join(repr(float(v)) for v in fixture.resource_costs)
        is_fixed = 1 if self.instance.cost_mode == COST_FIXED_ACTIVATION else 0
        return (
            "#include <math.h>\n"
            "#include <stdlib.h>\n"
            f"#define ENTITY_COUNT {fixture.entity_count}\n"
            f"#define RESOURCE_COUNT {fixture.resource_count}\n"
            f"#define FIXED_ACTIVATION {is_fixed}\n"
            f"static const long long DEMANDS[ENTITY_COUNT] = {{{demands}}};\n"
            f"static const long long CAPACITIES[RESOURCE_COUNT] = {{{capacities}}};\n"
            f"static const int OFFSETS[ENTITY_COUNT + 1] = {{{offsets}}};\n"
            f"static const int TARGETS[{len(fixture.eligibility_targets)}] = {{{targets}}};\n"
            f"static const double COSTS[RESOURCE_COUNT] = {{{costs}}};\n"
            f"static const double PENALTY = {float(fixture.infeasibility_penalty)!r};\n"
            "typedef struct { double key; int id; } Pair;\n"
            "static int cmp_pair(const void *a, const void *b) {\n"
            "    const Pair *pa = (const Pair *)a;\n"
            "    const Pair *pb = (const Pair *)b;\n"
            "    if (pa->key < pb->key) return -1;\n"
            "    if (pa->key > pb->key) return 1;\n"
            "    return (pa->id > pb->id) - (pa->id < pb->id);\n"
            "}\n"
            "double evaluate_assignment(const double *keys, long n) {\n"
            "    if (n != ENTITY_COUNT) { return NAN; }\n"
            "    Pair pairs[ENTITY_COUNT];\n"
            "    for (int i = 0; i < ENTITY_COUNT; i++) {\n"
            "        if (!isfinite(keys[i])) { return NAN; }\n"
            "        pairs[i].key = keys[i];\n"
            "        pairs[i].id = i;\n"
            "    }\n"
            "    qsort(pairs, ENTITY_COUNT, sizeof(Pair), cmp_pair);\n"
            "    long long remaining[RESOURCE_COUNT];\n"
            "    unsigned char activated[RESOURCE_COUNT];\n"
            "    for (int r = 0; r < RESOURCE_COUNT; r++) {\n"
            "        remaining[r] = CAPACITIES[r];\n"
            "        activated[r] = 0;\n"
            "    }\n"
            "    double objective = 0.0;\n"
            "    int unassigned = 0;\n"
            "    for (int pos = 0; pos < ENTITY_COUNT; pos++) {\n"
            "        int entity = pairs[pos].id;\n"
            "        long long demand = DEMANDS[entity];\n"
            "        int assigned = 0;\n"
            "        for (int edge = OFFSETS[entity]; edge < OFFSETS[entity + 1]; edge++) {\n"
            "            int target = TARGETS[edge];\n"
            "            if (remaining[target] >= demand) {\n"
            "                remaining[target] -= demand;\n"
            "                if (FIXED_ACTIVATION) { activated[target] = 1; }\n"
            "                else { objective += COSTS[target]; }\n"
            "                assigned = 1;\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "        if (!assigned) { unassigned++; }\n"
            "    }\n"
            "    if (FIXED_ACTIVATION) {\n"
            "        for (int r = 0; r < RESOURCE_COUNT; r++) {\n"
            "            if (activated[r]) { objective += COSTS[r]; }\n"
            "        }\n"
            "    }\n"
            "    return objective + PENALTY * (double)unassigned;\n"
            "}\n"
        )
