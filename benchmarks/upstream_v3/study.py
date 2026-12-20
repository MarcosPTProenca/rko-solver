"""Preregistered paired study of the upstream RKO C++ 3.0 against the repository engines.

Objective:
- Execute the four preregistered arms under two regimes, verify every returned solution
  independently, and write the raw rows, the analysis and the provenance manifest of the study.

Technical approach:
- Fixed work: every arm receives the same total evaluation budget. Upstream uses a global budget
  through the instrumented build; the repository binaries use a per-search budget equal to the
  total divided by the worker count, and their summed evaluations are checked against the total.
- Equal time: every arm runs for the same wall-clock limit, startup included, and a run counts only
  when the host load during it was within the preregistered limit.
- Each (instance, seed) pair runs every arm with the same seed; the arm order rotates per seed.
- Decisions, throughput and convergence are computed by `analysis`; builds by `build`; runs by
  `adapter`; constants and the protocol by `protocol`.

Flow (pseudocode):
1. Verify the archive, extract it, and build the native and repository-decoder upstream binaries.
2. Locate the repository benchmark binaries and prepare the verified instances.
3. For each regime and budget, instance and seed, run the arms in rotated order.
4. Verify every returned solution independently and append one raw row per run.
5. Write `raw.csv`, the analysis and `manifest.json`.

Important criteria:
- Rows with a non-zero exit code, an infeasible or inconsistent solution, or an inadmissible
  equal-time load are excluded from ratios and counted, never silently dropped.
- Decoders differ between the native arms, so a ratio compares algorithm-plus-decoder pairs; the
  repository-decoder reference isolates the search from the decoder.

Inputs/Outputs:
- Input: archive path, work folder, repository checkout and optional protocol overrides.
- Output: `raw.csv`, `summary.json`, `convergence.csv` and `manifest.json` in the results folder.
"""

from __future__ import annotations

import csv
import json
from benchmarks.upstream_v3 import adapter
from benchmarks.upstream_v3.analysis import write_analysis
from benchmarks.upstream_v3.archive import EXPECTED_SHA256
from benchmarks.upstream_v3.archive import extract_program
from benchmarks.upstream_v3.archive import sha256_file
from benchmarks.upstream_v3.archive import verify_archive
from benchmarks.upstream_v3.build import Build
from benchmarks.upstream_v3.build import BuildError
from benchmarks.upstream_v3.build import build_upstream
from benchmarks.upstream_v3.instances import TSP_NAMES
from benchmarks.upstream_v3.instances import InstanceSpec
from benchmarks.upstream_v3.instances import prepare_kp
from benchmarks.upstream_v3.instances import prepare_tsp
from benchmarks.upstream_v3.protocol import ARMS
from benchmarks.upstream_v3.protocol import NATIVE_REFERENCE
from benchmarks.upstream_v3.protocol import RAW_FIELDS
from benchmarks.upstream_v3.protocol import UPSTREAM_DECODER
from benchmarks.upstream_v3.protocol import Protocol
from benchmarks.upstream_v3.protocol import arm_position
from benchmarks.upstream_v3.provenance import Context
from benchmarks.upstream_v3.provenance import manifest
from benchmarks.upstream_v3.verify import Verdict
from benchmarks.upstream_v3.verify import distance_matrix
from benchmarks.upstream_v3.verify import parse_knapsack
from benchmarks.upstream_v3.verify import parse_tsplib_coordinates
from benchmarks.upstream_v3.verify import verify_kp_engine
from benchmarks.upstream_v3.verify import verify_kp_upstream
from benchmarks.upstream_v3.verify import verify_tsp_cheapest_insertion
from benchmarks.upstream_v3.verify import verify_tsp_key_order
from dataclasses import dataclass
from pathlib import Path

REGIMES = ("fixed_work", "equal_time")
PROBLEM_FAMILIES = (("tsp", "ProblemTSP"), ("kp", "ProblemKP"))


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Position of one run in the study grid.

    Attributes:
        regime (str): `fixed_work` or `equal_time`.
        budget (int | None): Total evaluation budget for fixed-work runs; None for equal time.
        seed (int): Paired seed.
        arm (str): Arm name, one of `ARMS`.
        position (int): Position of the arm in the pair's rotated order.
    """

    regime: str
    budget: int | None
    seed: int
    arm: str
    position: int

    def label(self, spec: InstanceSpec) -> str:
        """Return the folder name of this run inside the study folder.

        Args:
            spec (InstanceSpec): Instance of the run.

        Returns:
            str: Folder name combining regime, budget, instance, seed and arm.
        """
        return f"{self.regime}-{self.budget or 'time'}-{spec.name}-{self.seed}-{self.arm}"


@dataclass(frozen=True, slots=True)
class Outcome:
    """What one arm returned, before verification.

    Attributes:
        exit_code (int): Process exit status.
        usage (adapter.ResourceUsage): Time and memory of the process.
        evaluations (int | None): Completed evaluations, when the engine reports them.
        refused (int | None): Refused decoder calls, upstream instrumented builds only.
        first (float | None): Time to the first decoder call, upstream instrumented builds only.
        keys (tuple[float, ...]): Returned random keys.
        objective (float): Objective reported by the engine.
        binary_sha256 (str): Digest of the executable that ran.
    """

    exit_code: int
    usage: adapter.ResourceUsage
    evaluations: int | None
    refused: int | None
    first: float | None
    keys: tuple[float, ...]
    objective: float
    binary_sha256: str


def _matrix(spec: InstanceSpec) -> list[list[int]]:
    """Return the rounded distance matrix of a TSP instance.

    Args:
        spec (InstanceSpec): TSP instance whose TSPLIB file gives the coordinates.

    Returns:
        list[list[int]]: Square matrix of rounded distances.
    """
    return distance_matrix(parse_tsplib_coordinates(spec.upstream_path.read_text(encoding="utf-8")))


def _verify(
    spec: InstanceSpec,
    arm: str,
    keys: tuple[float, ...],
    objective: float,
    matrix: list[list[int]] | None,
) -> Verdict:
    """Verify one returned solution with the decoder that matches its engine.

    Args:
        spec (InstanceSpec): Instance the solution belongs to.
        arm (str): Arm that produced the solution.
        keys (tuple[float, ...]): Returned random keys.
        objective (float): Objective reported by the engine.
        matrix (list[list[int]] | None): Distance matrix for TSP instances.

    Returns:
        Verdict: Independent verification outcome.

    Raises:
        ValueError: If a TSP instance has no distance matrix.
    """
    native = arm == NATIVE_REFERENCE
    if spec.family == "tsp":
        if matrix is None:
            raise ValueError("TSP verification needs the distance matrix")
        decode = verify_tsp_cheapest_insertion if native else verify_tsp_key_order
        return decode(keys, objective, matrix)
    data = parse_knapsack(spec.engine_path.read_text(encoding="utf-8"))
    check = verify_kp_upstream if native else verify_kp_engine
    return check(keys, objective, data)


def _run_upstream_arm(
    context: Context, spec: InstanceSpec, plan: RunPlan, protocol: Protocol, folder: Path
) -> Outcome:
    """Run one upstream arm of a plan and return its unverified outcome.

    Args:
        context (Context): Built upstream binaries and the program configuration.
        spec (InstanceSpec): Instance to solve.
        plan (RunPlan): Position of the run in the grid.
        protocol (Protocol): Study parameters.
        folder (Path): Run folder that must not exist.

    Returns:
        Outcome: The parsed upstream run.

    Raises:
        adapter.RunError: If the run fails or its output cannot be parsed.
    """
    build = context.builds[(spec.family, UPSTREAM_DECODER[plan.arm])]
    fixed = plan.regime == "fixed_work"
    request = adapter.UpstreamRequest(
        build=build,
        program_config=context.program_config,
        instance=spec.upstream_path,
        seconds=protocol.guard_seconds if fixed else protocol.seconds,
        seed=plan.seed,
        algorithms=protocol.algorithms,
        budget=plan.budget if fixed else None,
    )
    run = adapter.run_upstream(request, folder)
    return Outcome(
        exit_code=run.exit_code,
        usage=run.usage,
        evaluations=run.evaluations,
        refused=run.refused,
        first=run.first_evaluation_seconds,
        keys=run.keys,
        objective=run.objective,
        binary_sha256=build.binary_sha256,
    )


def _run_repository_arm(
    context: Context, spec: InstanceSpec, plan: RunPlan, protocol: Protocol, folder: Path
) -> Outcome:
    """Run one repository arm of a plan and return its unverified outcome.

    The fixed-work budget is split evenly across the workers, because the repository engine caps
    evaluations per search, not globally.

    Args:
        context (Context): Repository benchmark binaries and their digests.
        spec (InstanceSpec): Instance to solve.
        plan (RunPlan): Position of the run in the grid.
        protocol (Protocol): Study parameters.
        folder (Path): Run folder that must not exist.

    Returns:
        Outcome: The parsed benchmark run.

    Raises:
        adapter.RunError: If the run fails or its output cannot be parsed.
    """
    fixed = plan.regime == "fixed_work"
    per_search = None
    if fixed and plan.budget is not None:
        per_search = plan.budget // len(protocol.algorithms)
    request = adapter.BenchRequest(
        binary=context.bench[plan.arm],
        instance=spec.engine_path,
        problem="tsp" if spec.family == "tsp" else "kp",
        seconds=float(protocol.guard_seconds if fixed else protocol.seconds),
        seed=plan.seed,
        algorithms=protocol.algorithms,
        evaluations=per_search,
    )
    run = adapter.run_bench(request, folder)
    return Outcome(
        exit_code=run.exit_code,
        usage=run.usage,
        evaluations=run.evaluations,
        refused=None,
        first=None,
        keys=run.keys,
        objective=run.objective,
        binary_sha256=context.bench_hash[plan.arm],
    )


def run_one(
    context: Context,
    spec: InstanceSpec,
    plan: RunPlan,
    protocol: Protocol,
    matrix: list[list[int]] | None,
) -> dict[str, object]:
    """Run one arm on one instance and return its verified raw row.

    Args:
        context (Context): Built artifacts and the root folder of outputs.
        spec (InstanceSpec): Instance to solve.
        plan (RunPlan): Position of the run in the grid, including the arm.
        protocol (Protocol): Study parameters.
        matrix (list[list[int]] | None): Distance matrix for TSP instances.

    Returns:
        dict[str, object]: The raw row for this run, keyed by `RAW_FIELDS`.

    Raises:
        ValueError: If the arm or the regime is unknown.
        adapter.RunError: If the run fails or its output cannot be parsed.
    """
    if plan.arm not in ARMS:
        raise ValueError(f"unknown arm: {plan.arm}")
    if plan.regime not in REGIMES:
        raise ValueError(f"unknown regime: {plan.regime}")
    folder = context.folder / plan.label(spec)
    if plan.arm in UPSTREAM_DECODER:
        outcome = _run_upstream_arm(context, spec, plan, protocol, folder)
    else:
        outcome = _run_repository_arm(context, spec, plan, protocol, folder)
    verdict = _verify(spec, plan.arm, outcome.keys, outcome.objective, matrix)
    clean = plan.regime == "fixed_work" or outcome.usage.external_load <= protocol.max_external_load
    return _record(spec, plan, outcome, verdict, clean)


def _record(
    spec: InstanceSpec,
    plan: RunPlan,
    outcome: Outcome,
    verdict: Verdict,
    clean: bool,
) -> dict[str, object]:
    """Build one raw CSV row from a run and its verification.

    Args:
        spec (InstanceSpec): Instance of the run.
        plan (RunPlan): Position of the run in the grid.
        outcome (Outcome): What the arm returned.
        verdict (Verdict): Independent verification outcome.
        clean (bool): Whether the run is admissible under the host-load rule.

    Returns:
        dict[str, object]: One row keyed by `RAW_FIELDS`.
    """
    usage = outcome.usage
    return {
        "family": spec.family,
        "instance": spec.name,
        "size": spec.size,
        "regime": plan.regime,
        "budget": "" if plan.budget is None else plan.budget,
        "seed": plan.seed,
        "arm": plan.arm,
        "position": plan.position,
        "exit_code": outcome.exit_code,
        "wall_seconds": f"{usage.wall_seconds:.6f}",
        "user_seconds": f"{usage.user_seconds:.6f}",
        "system_seconds": f"{usage.system_seconds:.6f}",
        "max_rss_kib": usage.max_rss_kib,
        "host_busy": f"{usage.host_busy:.6f}",
        "external_load": f"{usage.external_load:.6f}",
        "clean": clean,
        "evaluations": _cell(outcome.evaluations),
        "refused": _cell(outcome.refused),
        "first_evaluation_seconds": "" if outcome.first is None else f"{outcome.first:.9f}",
        "objective": f"{outcome.objective:.6f}",
        "quality": f"{verdict.value:.6f}",
        "feasible": verdict.feasible,
        "recomputed": f"{verdict.recomputed:.6f}",
        "consistent": verdict.consistent,
        "binary_sha256": outcome.binary_sha256,
    }


def _cell(value: int | None) -> int | str:
    """Return an optional count as a CSV cell, keeping a missing count empty.

    Args:
        value (int | None): Count, or None when the engine does not report it.

    Returns:
        int | str: The count, or `""` when it is missing.
    """
    return "" if value is None else value


def _execute(
    context: Context,
    instances: list[tuple[InstanceSpec, list[list[int]] | None]],
    protocol: Protocol,
    regimes: tuple[str, ...],
) -> list[dict[str, object]]:
    """Run every regime, budget, instance, seed and arm, with arms in rotated order.

    Args:
        context (Context): Built artifacts and the run folder.
        instances (list[tuple[InstanceSpec, list[list[int]] | None]]): Instances and matrices.
        protocol (Protocol): Study parameters.
        regimes (tuple[str, ...]): Regimes to execute.

    Returns:
        list[dict[str, object]]: One verified raw row per run.

    Raises:
        ValueError: If a regime name is unknown.
    """
    rows: list[dict[str, object]] = []
    for regime, budget in _regime_budgets(protocol, regimes):
        for spec, matrix in instances:
            for seed in protocol.seeds:
                for position, arm in enumerate(arm_position(seed, ARMS)):
                    plan = RunPlan(regime, budget, seed, arm, position)
                    rows.append(run_one(context, spec, plan, protocol, matrix))
    return rows


def _regime_budgets(protocol: Protocol, regimes: tuple[str, ...]) -> list[tuple[str, int | None]]:
    """Return the (regime, budget) grid points in execution order.

    Args:
        protocol (Protocol): Study parameters with the fixed-work budget grid.
        regimes (tuple[str, ...]): Regimes to include.

    Returns:
        list[tuple[str, int | None]]: Budgets for fixed work, and a single `None` for equal time.

    Raises:
        ValueError: If a regime name is unknown.
    """
    points: list[tuple[str, int | None]] = []
    for regime in regimes:
        if regime not in REGIMES:
            raise ValueError(f"unknown regime: {regime}")
        budgets: tuple[int | None, ...] = protocol.budgets if regime == "fixed_work" else (None,)
        points.extend((regime, budget) for budget in budgets)
    return points


def _builds_for(
    program: Path, work: Path, family: str, problem: str
) -> dict[tuple[str, str], Build]:
    """Build the native and repository-decoder instrumented binaries of one family.

    Args:
        program (Path): Upstream `Program/` folder, read but never modified.
        work (Path): Working folder where the scratch trees are created.
        family (str): `tsp` or `kp`.
        problem (str): Upstream problem header, `ProblemTSP` or `ProblemKP`.

    Returns:
        dict[tuple[str, str], Build]: Builds keyed by family and decoder.

    Raises:
        BuildError: If a patch or compilation fails.
    """
    native = build_upstream(program, work / f"instrumented-{problem}", problem, instrumented=True)
    repository = build_upstream(
        program,
        work / f"instrumented-repository-{problem}",
        problem,
        instrumented=True,
        repository_decoder=True,
    )
    return {(family, "native"): native, (family, "repository"): repository}


def _prepare_context(archive: Path, work: Path, repository: Path) -> Context:
    """Extract the archive, build the upstream binaries and locate the repository binaries.

    Args:
        archive (Path): Owner-supplied archive, already verified by the caller.
        work (Path): Working folder for the extraction, builds and runs.
        repository (Path): Repository checkout whose `target/release` holds the benchmarks.

    Returns:
        Context: The built artifacts and digests shared by every run.

    Raises:
        BuildError: If a build fails or a repository binary is missing.
    """
    program = work / "archive" / "Program"
    if not program.is_dir():
        program = extract_program(archive, work / "archive")
    context = Context(program_config=program / "config", folder=work / "runs")
    context.folder.mkdir(parents=True, exist_ok=True)
    for family, problem in PROBLEM_FAMILIES:
        context.builds.update(_builds_for(program, work, family, problem))
    target = repository / "target" / "release"
    context.bench = {"rko_main": target / "rko_bench", "rko_v2_cpp": target / "rko_bench_cpp"}
    for arm, binary in context.bench.items():
        if not binary.is_file():
            raise BuildError(f"missing repository binary: {binary}")
        context.bench_hash[arm] = sha256_file(binary)
    return context


def _prepare_instances(cache: Path) -> list[tuple[InstanceSpec, list[list[int]] | None]]:
    """Prepare the verified TSP and knapsack instances with their TSP distance matrices.

    Args:
        cache (Path): Folder holding the verified instance downloads.

    Returns:
        list[tuple[InstanceSpec, list[list[int]] | None]]: Instances; TSP entries carry their
            matrix, knapsack entries carry `None`.
    """
    instances: list[tuple[InstanceSpec, list[list[int]] | None]] = []
    for name in TSP_NAMES:
        spec = prepare_tsp(name, cache)
        instances.append((spec, _matrix(spec)))
    for spec in prepare_kp(cache):
        instances.append((spec, None))
    return instances


def _write_raw(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the raw rows with the fixed header order.

    Args:
        path (Path): CSV file to create.
        rows (list[dict[str, object]]): Rows keyed by `RAW_FIELDS`.
    """
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_study(
    archive: Path,
    work: Path,
    repository: Path,
    protocol: Protocol | None = None,
    regimes: tuple[str, ...] = REGIMES,
) -> Path:
    """Execute the preregistered study and write its raw rows, summary and manifest.

    Args:
        archive (Path): Owner-supplied `RKO_cpp_v3.0.zip`, verified before use.
        work (Path): Working folder for the extraction, builds, instance cache and runs.
        repository (Path): Repository checkout whose binaries under `target/release` are used.
        protocol (Protocol | None): Study parameters; None selects the preregistered values.
        regimes (tuple[str, ...]): Regimes to execute.

    Returns:
        Path: The results folder containing `raw.csv`, `summary.json`, `convergence.csv` and
            `manifest.json`.

    Raises:
        ArchiveError: If the archive digest does not match the pinned value.
        BuildError: If a build fails or a repository binary is missing.
        adapter.RunError: If a run fails.
        ValueError: If a regime name is unknown.
    """
    protocol = protocol if protocol is not None else Protocol()
    archive, work, repository = archive.resolve(), work.resolve(), repository.resolve()
    work.mkdir(parents=True, exist_ok=True)
    verify_archive(archive, EXPECTED_SHA256)
    context = _prepare_context(archive, work, repository)
    instances = _prepare_instances(work / "cache")
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    rows = _execute(context, instances, protocol, regimes)
    _write_raw(results / "raw.csv", rows)
    write_analysis(results, protocol)
    manifest_data = manifest(context, protocol, archive, repository)
    (results / "manifest.json").write_text(
        json.dumps(manifest_data, indent=2, sort_keys=True), encoding="utf-8"
    )
    return results
