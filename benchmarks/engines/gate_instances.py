"""Instance selection and construction for the non-inferiority gate.

Objective:
- Draw calibration, test and disjoint confirmation instances from fixed seeds, each with an
  independent scoring closure, so the gate can score solver output without trusting the solver.

Technical approach:
- `GateInstance` is a frozen record of a problem, its reference value and a scorer.
- `GateInstances` chooses KPLIB (type, id) pairs round-robin and writes shifted Rastrigin inputs,
  caching downloads and verifying each file by hash.

Flow (pseudocode):
1. Choose per-family identifiers from the split's seed, excluding calibration ids for the test
   split.
2. For Knapsack, download and hash the KPLIB file and read its exact optimum.
3. For Rastrigin, Ackley and Rosenbrock, write the shifted instance and compile its objective;
   the optimum is zero, and the score is the independent NumPy value for the landscapes.

Important criteria:
- The test and calibration splits never share a KPLIB id.
- Confirmation excludes both historical cohorts for counts up to 100 instances per family.
- A KPLIB file must be 500 items and at most 64 KiB.

Inputs/Outputs:
- Input: cache directory, split name and instance count.
- Output: an iterator of ready `GateInstance` objects per family.
"""

from __future__ import annotations

import hashlib
import numpy as np
import random
import urllib.request
from benchmarks.engines.cpp_python_knapsack import FAMILIES
from benchmarks.engines.cpp_python_knapsack import KPLIB_RAW
from benchmarks.engines.cpp_python_knapsack import KPLIB_REVISION
from benchmarks.engines.gate_support import ConfigOverrides
from benchmarks.problems import combinatorial
from benchmarks.problems.continuous import OPTIMUM
from benchmarks.problems.continuous import ContinuousLandscape
from benchmarks.problems.knapsack_utils import exact_profit
from benchmarks.problems.numeric import rastrigin_objectives
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from examples.run_kp_cpp_instances import read_kp_instance
from pathlib import Path
from rko_solver import Numba
from rko_solver import problems
from typing import Any

CALIBRATION_SEED = 20261120
TEST_SEED = 20261111
CONFIRMATION_SEED = 20261121
CONFIRMATION_POOL = 20
CALIBRATION_POOL = 20
RASTRIGIN_DIMENSIONS = (100, 300)
ACKLEY_DIMENSIONS = (100, 300)
ROSENBROCK_DIMENSIONS = (100, 300)
CONTINUOUS_DIMENSIONS = {
    "rastrigin": RASTRIGIN_DIMENSIONS,
    "ackley": ACKLEY_DIMENSIONS,
    "rosenbrock": ROSENBROCK_DIMENSIONS,
}
SHIFT_RANGES = {"rastrigin": (-2.0, 2.0), "ackley": (-2.0, 2.0), "rosenbrock": (-1.0, 1.0)}
SPLIT_SEEDS = {
    "calibration": CALIBRATION_SEED,
    "test": TEST_SEED,
    "confirmation": CONFIRMATION_SEED,
}
COMBINATORIAL_DEFAULTS = {"tsp": 100, "qap": 20, "mdkp": 250}
COMBINATORIAL_MINIMUM = {"tsp": 3, "qap": 2, "mdkp": 2}
EVALUATION_TIME_CAP = 600.0
EVALUATION_JOBS = 1


@dataclass(frozen=True, slots=True)
class Budget:
    """Describe one search budget.

    Attributes:
        label (str): Short name written to the JSONL file, such as `2s` or `evals`.
        time_limit (float): Wall-clock search seconds handed to the solver.
        max_evaluations (int | None): Per-algorithm evaluation cap, or None for time only.
        n_jobs (int | None): Rust worker threads, or None for the engine default.
    """

    label: str
    time_limit: float
    max_evaluations: int | None
    n_jobs: int | None = None

    def solver_options(self, engine: str) -> dict[str, Any]:
        """Build the budget-dependent keyword arguments of the `RKO` constructor.

        Args:
            engine (str): `rust` or `cpp`; the C++ engine rejects `n_jobs`, so it never gets it.

        Returns:
            dict[str, Any]: `max_evaluations` and, for Rust only, `n_jobs`.
        """
        options: dict[str, Any] = {"max_evaluations": self.max_evaluations}
        if self.n_jobs is not None and engine == "rust":
            options["n_jobs"] = self.n_jobs
        return options


@dataclass(frozen=True, slots=True)
class GateInstance:
    """Hold one benchmark instance with its independent scoring.

    Attributes:
        family (str): Analysis family, such as `knapsack` or `rastrigin-100`.
        name (str): Stable instance identifier.
        sha256 (str): Digest of the instance file.
        reference (float): Reference value: the exact optimum profit or zero.
        problem (Any): Problem object accepted by `RKO`.
        score (Callable[[Sequence[float]], float]): Absolute gap of a key vector to the reference.
    """

    family: str
    name: str
    sha256: str
    reference: float
    problem: Any
    score: Callable[[Sequence[float]], float]


@dataclass(frozen=True, slots=True)
class GateConfig:
    """Hold the run options of one gate invocation.

    Attributes:
        candidate (str): Candidate `engine[/ALGO+ALGO]` spec.
        baseline (str | None): Baseline spec, a JSONL path, or None to only record the candidate.
        families (Sequence[str]): `knapsack`, `rastrigin`, `ackley`, `rosenbrock` (each at its
            configured sizes), `tsp`, `qap`, `mdkp` (default sizes) or a sized family.
        budgets (Sequence[Budget]): Budgets to run.
        replicates (int): Replicates per instance and budget.
        output (Path): JSONL destination.
        candidate_options (Sequence[str]): `KEY=VALUE` overrides for the candidate.
        baseline_options (Sequence[str]): `KEY=VALUE` overrides for a live baseline.
    """

    candidate: str
    baseline: str | None
    families: Sequence[str]
    budgets: Sequence[Budget]
    replicates: int
    output: Path
    candidate_options: Sequence[str] = ()
    baseline_options: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class SideSpec:
    """Hold the engine configuration of one side of a pair.

    Attributes:
        name (str): `candidate` or `baseline`.
        engine (str): `rust` or `cpp`.
        algorithms (tuple[str, ...] | None): Portfolio override, or None for the configured one.
        options (ConfigOverrides): `config.toml` overrides of this side.
        params_dir (Path | None): Parameter directory with the overrides, or None for defaults.
    """

    name: str
    engine: str
    algorithms: tuple[str, ...] | None
    options: ConfigOverrides
    params_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class TrialSpec:
    """Hold the instance, budget and seeding of one trial.

    Attributes:
        instance (GateInstance): Instance to solve.
        budget (Budget): Search budget.
        replicate (int): Replicate number, also used to alternate the run order.
        seed (int): Solver seed shared by both sides of the pair.
    """

    instance: GateInstance
    budget: Budget
    replicate: int
    seed: int


class GateInstances:
    """Select and build the gate instances for one split.

    Responsibilities:
    - Draw fixed calibration and test samples, plus a reserved confirmation cohort.
    - Download and verify-by-hash KPLIB inputs and write shifted Rastrigin inputs.

    Attributes:
        cache_dir (Path): Cache root for KPLIB files and generated Rastrigin shifts.
        split (str): `test`, `calibration` or `confirmation`.
        count (int): Instances per family.
    """

    def __init__(self, cache_dir: Path, split: str, count: int) -> None:
        """Store the selection options without touching the network or the disk.

        Args:
            cache_dir (Path): Cache root for inputs.
            split (str): `test`, `calibration` or `confirmation`.
            count (int): Positive instances per family.

        Raises:
            ValueError: If the split is unknown, count is not positive, or confirmation
                requests more than 100 instances.
        """
        if split not in ("test", "calibration", "confirmation"):
            raise ValueError("split must be 'test', 'calibration' or 'confirmation'.")
        if count < 1:
            raise ValueError("instances must be positive.")
        if split == "confirmation" and count > CONFIRMATION_POOL * len(FAMILIES):
            raise ValueError("confirmation supports at most 100 instances per family.")
        self.cache_dir = cache_dir
        self.split = split
        self.count = count

    def knapsack_ids(self) -> list[tuple[str, int]]:
        """Choose KPLIB (type, id) pairs round-robin over the five types.

        Returns:
            list[tuple[str, int]]: `count` pairs. Test excludes calibration IDs; confirmation
                excludes calibration and historical test selections of up to 100 instances.
        """
        per_type = -(-self.count // len(FAMILIES))
        calibration = sorted(random.Random(CALIBRATION_SEED).sample(range(100), CALIBRATION_POOL))
        if self.split == "calibration":
            ids = calibration[:per_type]
        else:
            pool = [item for item in range(100) if item not in calibration]
            if self.split == "confirmation":
                historical = random.Random(TEST_SEED).sample(pool, CONFIRMATION_POOL)
                pool = sorted(set(pool) - set(historical))
                ids = sorted(random.Random(CONFIRMATION_SEED).sample(pool, CONFIRMATION_POOL))
            else:
                ids = sorted(random.Random(TEST_SEED).sample(pool, per_type))
        return [
            (FAMILIES[position % len(FAMILIES)], ids[position // len(FAMILIES)])
            for position in range(self.count)
        ]

    def build(self, family: str) -> Iterator[GateInstance]:
        """Yield the instances of one family lazily, so compiled objectives are released.

        Args:
            family (str): `knapsack`, a configured `rastrigin`, `ackley` or `rosenbrock` size, or
                a sized `tsp`, `qap` or `mdkp` family.

        Yields:
            GateInstance: One ready instance.

        Raises:
            ValueError: If the family is unknown.
            OSError: If an input cannot be read, written or downloaded.
        """
        if family == "knapsack":
            for kind, item_id in self.knapsack_ids():
                yield self._knapsack(kind, item_id)
            return
        kind, size = _parse_sized(family)
        for index in range(self.count):
            yield self._sized_instance(kind, size, index)

    def _sized_instance(self, kind: str, size: int, index: int) -> GateInstance:
        """Build one instance of a sized family, dispatching on its kind.

        Args:
            kind (str): `rastrigin`, `ackley`, `rosenbrock`, `tsp`, `qap` or `mdkp`.
            size (int): Dimension, cities, facilities or items.
            index (int): Instance number within the family.

        Returns:
            GateInstance: The instance of the requested kind and size.
        """
        if kind == "rastrigin":
            return self._rastrigin(size, index)
        if kind in ("ackley", "rosenbrock"):
            return self._landscape(kind, size, index)
        return self._combinatorial(kind, size, index)

    def _knapsack(self, kind: str, item_id: int) -> GateInstance:
        """Load one KPLIB instance and its exact optimum.

        Args:
            kind (str): KPLIB type directory.
            item_id (int): Instance number.

        Returns:
            GateInstance: Native Knapsack problem scored by shortfall to the optimum.

        Raises:
            OSError: If the file cannot be downloaded or read.
            ValueError: If the file is oversized, malformed or not 500 items.
        """
        filename = f"s{item_id:03d}.kp"
        path = self.cache_dir / "kplib" / kind / filename
        if not path.exists():
            url = f"{KPLIB_RAW}/{KPLIB_REVISION}/{kind}/n00500/R01000/{filename}"
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read(65537)
            if len(data) > 65536:
                raise ValueError(f"Unexpectedly large KPLIB input: {kind}/{filename}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        instance = read_kp_instance(path)
        if instance.n_items != 500:
            raise ValueError(f"KPLIB item-count mismatch for {kind}/{filename}.")
        optimum = exact_profit(instance)
        problem = problems.Knapsack(instance.benefits, instance.weights, instance.capacity)

        def score(keys: Sequence[float]) -> float:
            """Return the penalized profit shortfall of a key vector.

            Args:
                keys (Sequence[float]): Random keys.

            Returns:
                float: Optimum minus profit, plus the infeasibility penalty.
            """
            return float(problem.evaluate(list(keys))) + optimum

        return GateInstance(
            "knapsack",
            f"{kind}/{filename}",
            hashlib.sha256(path.read_bytes()).hexdigest(),
            float(optimum),
            problem,
            score,
        )

    def _write_shifts(self, kind: str, dimension: int, index: int) -> Path:
        """Draw and write the seeded shift vector of one continuous instance.

        Rastrigin keeps its historical seed string so its inputs stay byte-identical; the other
        landscapes include their kind in the seed so their shifts are independent of Rastrigin.

        Args:
            kind (str): `rastrigin`, `ackley` or `rosenbrock`.
            dimension (int): Key count.
            index (int): Instance number within the family.

        Returns:
            Path: File holding the dimension followed by one shift per line.

        Raises:
            OSError: If the instance file cannot be written.
        """
        seed = SPLIT_SEEDS[self.split]
        label = f"{seed}:{dimension}:{index}"
        if kind != "rastrigin":
            label = f"{seed}:{kind}:{dimension}:{index}"
        generator = random.Random(label)
        low, high = SHIFT_RANGES[kind]
        shifts = [round(generator.uniform(low, high), 3) for _ in range(dimension)]
        path = self.cache_dir / f"gate-{kind}" / f"{self.split}-{dimension}-{index:02d}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join([str(dimension), *(repr(shift) for shift in shifts)]) + "\n")
        return path

    def _rastrigin(self, dimension: int, index: int) -> GateInstance:
        """Write one shifted Rastrigin instance and build its compiled problem.

        Args:
            dimension (int): Key count.
            index (int): Instance number within the family.

        Returns:
            GateInstance: Numba problem with optimum zero.

        Raises:
            OSError: If the instance file cannot be written.
        """
        path = self._write_shifts("rastrigin", dimension, index)
        size, compiled, _ = rastrigin_objectives(path)

        def score(keys: Sequence[float]) -> float:
            """Return the shifted Rastrigin value of a key vector.

            Args:
                keys (Sequence[float]): Random keys.

            Returns:
                float: Objective value; the optimum is zero.
            """
            return float(compiled(np.asarray(keys, dtype=np.float64)))

        return GateInstance(
            f"rastrigin-{dimension}",
            path.stem,
            hashlib.sha256(path.read_bytes()).hexdigest(),
            0.0,
            Numba(compiled, size),
            score,
        )

    def _landscape(self, kind: str, dimension: int, index: int) -> GateInstance:
        """Write one shifted Ackley or Rosenbrock instance and build its compiled objective.

        Args:
            kind (str): `ackley` or `rosenbrock`.
            dimension (int): Key count.
            index (int): Instance number within the family.

        Returns:
            GateInstance: Numba problem with optimum zero, scored by the independent NumPy value.

        Raises:
            OSError: If the instance file cannot be written or read.
            ValueError: If the written instance is malformed.
        """
        path = self._write_shifts(kind, dimension, index)
        landscape = ContinuousLandscape.from_file(kind, path)
        return GateInstance(
            f"{kind}-{dimension}",
            path.stem,
            hashlib.sha256(path.read_bytes()).hexdigest(),
            OPTIMUM,
            Numba(landscape.compiled(), dimension),
            landscape.value,
        )

    def _combinatorial(self, kind: str, size: int, index: int) -> GateInstance:
        """Draw one seeded TSP, QAP or MDKP instance and build its compiled objective.

        Args:
            kind (str): `tsp`, `qap` or `mdkp`.
            size (int): Cities, facilities or items.
            index (int): Instance number within the family.

        Returns:
            GateInstance: Numba problem scored as a gap to its valid bound: the tour length minus
                the 1-tree bound, the assignment cost minus the Gilmore-Lawler bound, or the
                penalized cost plus the Lagrangian upper bound.
        """
        seed = {
            "calibration": CALIBRATION_SEED,
            "test": TEST_SEED,
            "confirmation": CONFIRMATION_SEED,
        }[self.split]
        draw = int(hashlib.sha256(f"{seed}:{kind}:{size}:{index}".encode()).hexdigest()[:8], 16)
        family = f"{kind}-{size}"
        name = f"{self.split}-{size}-{index:02d}"
        if kind == "tsp":
            coordinates = combinatorial.tsp_coordinates(size, draw)
            objective = combinatorial.tsp_objective(coordinates)
            reference = combinatorial.tsp_lower_bound(coordinates)
            digest = coordinates.tobytes()

            def score(keys: Sequence[float]) -> float:
                """Return the tour length minus the 1-tree bound.

                Args:
                    keys (Sequence[float]): Random keys.

                Returns:
                    float: Gap to the lower bound, nonnegative for every tour.
                """
                return float(objective(np.asarray(keys, dtype=np.float64))) - reference

        elif kind == "qap":
            flow, dist = combinatorial.qap_matrices(size, draw)
            objective = combinatorial.qap_objective(flow, dist)
            reference = combinatorial.qap_gilmore_lawler(flow, dist)
            digest = flow.tobytes() + dist.tobytes()

            def score(keys: Sequence[float]) -> float:
                """Return the assignment cost minus the Gilmore-Lawler bound.

                Args:
                    keys (Sequence[float]): Random keys.

                Returns:
                    float: Gap to the lower bound, nonnegative for every assignment.
                """
                return float(objective(np.asarray(keys, dtype=np.float64))) - reference

        else:
            profits, weights, capacities = combinatorial.mdkp_data(
                size, combinatorial.MDKP_CONSTRAINTS, draw
            )
            objective = combinatorial.mdkp_objective(profits, weights, capacities)
            reference = combinatorial.mdkp_upper_bound(profits, weights, capacities)
            digest = profits.tobytes() + weights.tobytes() + capacities.tobytes()

            def score(keys: Sequence[float]) -> float:
                """Return the penalized cost plus the Lagrangian upper bound.

                Args:
                    keys (Sequence[float]): Random keys.

                Returns:
                    float: Gap to the upper bound; nonnegative for feasible selections.
                """
                return float(objective(np.asarray(keys, dtype=np.float64))) + reference

        return GateInstance(
            family,
            name,
            hashlib.sha256(digest).hexdigest(),
            float(reference),
            Numba(objective, size),
            score,
        )


def _parse_sized(family: str) -> tuple[str, int]:
    """Split a sized family name into its kind and size.

    Args:
        family (str): `rastrigin-<n>`, `ackley-<n>` or `rosenbrock-<n>` for a configured dimension,
            or `tsp-<n>`, `qap-<n>`, `mdkp-<n>` with a size at or above the kind's minimum.

    Returns:
        tuple[str, int]: Kind and size.

    Raises:
        ValueError: If the name is unknown, the size is missing or not an integer, or the size is
            outside the accepted range for its kind.
    """
    kind, _, size_text = family.partition("-")
    if (
        kind in CONTINUOUS_DIMENSIONS
        and size_text.isdigit()
        and int(size_text) in CONTINUOUS_DIMENSIONS[kind]
    ):
        return kind, int(size_text)
    if (
        kind in COMBINATORIAL_MINIMUM
        and size_text.isdigit()
        and int(size_text) >= COMBINATORIAL_MINIMUM[kind]
    ):
        return kind, int(size_text)
    raise ValueError(f"Unknown family {family!r}.")


def expand_families(families: Sequence[str]) -> tuple[str, ...]:
    """Expand group names into their sized families.

    `rastrigin`, `ackley` and `rosenbrock` expand to one family per configured dimension; `tsp`,
    `qap` and `mdkp` to their default sizes. Sized names pass through unchanged.

    Args:
        families (Sequence[str]): `knapsack`, `rastrigin`, `ackley`, `rosenbrock`, `tsp`, `qap`,
            `mdkp` or a sized name.

    Returns:
        tuple[str, ...]: Analysis families in order.
    """
    expanded: list[str] = []
    for family in families:
        if family in CONTINUOUS_DIMENSIONS:
            expanded.extend(f"{family}-{dimension}" for dimension in CONTINUOUS_DIMENSIONS[family])
        elif family in COMBINATORIAL_DEFAULTS:
            expanded.append(f"{family}-{COMBINATORIAL_DEFAULTS[family]}")
        else:
            expanded.append(family)
    return tuple(expanded)


def parse_budgets(
    text: str, evaluations: int, evals_time_cap: float = EVALUATION_TIME_CAP
) -> list[Budget]:
    """Turn `2,10,evals` into budgets.

    The `evals` budget runs the Rust workers sequentially (`n_jobs=1`) so the pool never
    exchanges elites by timing, and uses a high time cap so `max_evaluations` is the active limit.

    Args:
        text (str): Comma-separated seconds and the token `evals`.
        evaluations (int): Per-algorithm cap used by the `evals` budget.
        evals_time_cap (float): Wall-clock seconds allowed to the `evals` budget.

    Returns:
        list[Budget]: Parsed budgets in order.

    Raises:
        ValueError: If a token is neither a positive number nor `evals`.
    """
    budgets = []
    for token in text.split(","):
        if token == "evals":
            budgets.append(Budget("evals", evals_time_cap, evaluations, EVALUATION_JOBS))
        elif float(token) > 0:
            budgets.append(Budget(f"{float(token):g}s", float(token), None))
        else:
            raise ValueError(f"Invalid budget {token!r}.")
    return budgets
