"""Preregistered paired study of the upstream RKO C++ 3.0 against the repository engines.

Objective:
- Measure, under two regimes, whether the repository engines are non-inferior, superior or
  inferior to the upstream RKO C++ 3.0 reference on TSP and knapsack instances, with verified
  solutions and recorded resources.

Technical approach:
- Fixed work: every arm receives the same total evaluation budget. Upstream uses a global budget
  through the instrumented build; the repository binaries use a per-search budget equal to the
  total divided by the worker count, and their summed evaluations are checked against the total.
- Equal time: every arm runs for the same wall-clock limit, startup included.
- Each (instance, seed) pair runs every arm with the same seed; the arm order rotates per pair.
- Quality ratios are paired per (instance, seed). Confidence intervals come from a bootstrap over
  pairs and the decision uses a two-sided exact sign test, both from `benchmarks.measurement`.

Flow (pseudocode):
1. Verify and extract the archive; build the instrumented upstream binaries for both problems.
2. Prepare the verified instances and the repository benchmark binaries.
3. For each regime, instance, budget or time limit and seed, run the arms in rotated order.
4. Verify every returned solution independently and append one raw row per run.
5. Summarize paired ratios, decisions, convergence and throughput from the raw rows.

Important criteria:
- Preregistered: non-inferior if the 95% lower bound of the geometric-mean quality ratio versus
  upstream is at least 1 - margin; superior if that bound exceeds 1 and the sign test gives
  p < alpha; inferior if the upper bound is below 1 - margin; otherwise inconclusive.
- Pairs with an infeasible or inconsistent solution are excluded from ratios and counted.
- Decoders differ between arms (see README), so a ratio compares algorithm-plus-decoder pairs.

Inputs/Outputs:
- Input: archive path, scratch folder, cache folder, results folder and optional protocol overrides.
- Output: `raw.csv`, `summary.json`, `convergence.csv` and `manifest.json` in the results folder.
"""

from __future__ import annotations

import benchmarks.measurement.paired as paired
import csv
import json
import math
import os
import platform
import random
import statistics
import subprocess
from benchmarks.upstream_v3 import adapter
from benchmarks.upstream_v3.archive import EXPECTED_SHA256
from benchmarks.upstream_v3.archive import extract_program
from benchmarks.upstream_v3.archive import sha256_file
from benchmarks.upstream_v3.archive import verify_archive
from benchmarks.upstream_v3.instances import TSP_NAMES
from benchmarks.upstream_v3.instances import InstanceSpec
from benchmarks.upstream_v3.instances import prepare_kp
from benchmarks.upstream_v3.instances import prepare_tsp
from benchmarks.upstream_v3.verify import Verdict
from benchmarks.upstream_v3.verify import distance_matrix
from benchmarks.upstream_v3.verify import parse_knapsack
from benchmarks.upstream_v3.verify import parse_tsplib_coordinates
from benchmarks.upstream_v3.verify import verify_kp_engine
from benchmarks.upstream_v3.verify import verify_kp_upstream
from benchmarks.upstream_v3.verify import verify_tsp_cheapest_insertion
from benchmarks.upstream_v3.verify import verify_tsp_key_order
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

NATIVE_REFERENCE = "upstream_v3"
REPOSITORY_REFERENCE = "upstream_v3_repo_decoder"
ARMS = ("rko_main", "rko_v2_cpp", NATIVE_REFERENCE, REPOSITORY_REFERENCE)
COMPARISONS = (
    ("rko_main", NATIVE_REFERENCE),
    ("rko_v2_cpp", NATIVE_REFERENCE),
    ("rko_main", REPOSITORY_REFERENCE),
    ("rko_v2_cpp", REPOSITORY_REFERENCE),
)
UPSTREAM_DECODER = {NATIVE_REFERENCE: "native", REPOSITORY_REFERENCE: "repository"}
RAW_FIELDS = (
    "family",
    "instance",
    "size",
    "regime",
    "budget",
    "seed",
    "arm",
    "position",
    "exit_code",
    "wall_seconds",
    "user_seconds",
    "system_seconds",
    "max_rss_kib",
    "host_busy",
    "external_load",
    "clean",
    "evaluations",
    "refused",
    "first_evaluation_seconds",
    "objective",
    "quality",
    "feasible",
    "recomputed",
    "consistent",
    "binary_sha256",
)


@dataclass(frozen=True, slots=True)
class Protocol:
    """Frozen parameters of the preregistered study.

    Attributes:
        seeds (tuple[int, ...]): Paired seeds, one run per arm and seed.
        algorithms (tuple[str, ...]): Metaheuristics, one worker each, identical in all arms.
        budgets (tuple[int, ...]): Total evaluation budgets of the fixed-work grid.
        final_budget (int): Budget used for the fixed-work decision; must be in `budgets`.
        seconds (int): Wall-clock limit of the equal-time regime, in whole seconds.
        guard_seconds (int): Safety time limit of fixed-work runs; the budget ends them first.
        max_external_load (float): Largest share of host capacity used by other processes for an
            equal-time run to count; fixed-work runs are not affected by host load.
        margin (float): Non-inferiority tolerance as a fraction of quality.
        alpha (float): Two-sided significance level of the sign test.
        bootstrap_samples (int): Resamples of the bootstrap interval.
        bootstrap_seed (int): Seed of the bootstrap resampling.
    """

    seeds: tuple[int, ...] = tuple(range(1, 11))
    algorithms: tuple[str, ...] = ("BRKGA", "SA", "ILS", "VNS")
    budgets: tuple[int, ...] = (1000, 2000, 5000, 10000, 20000, 50000)
    final_budget: int = 20000
    seconds: int = 2
    guard_seconds: int = 60
    max_external_load: float = 0.25
    margin: float = 0.01
    alpha: float = 0.05
    bootstrap_samples: int = 5000
    bootstrap_seed: int = 230

    def __post_init__(self) -> None:
        """Validate that the protocol is internally consistent.

        Raises:
            ValueError: If the final budget is not part of the grid, the budget is not
                divisible by the worker count, or a parameter is out of range.
        """
        if self.final_budget not in self.budgets:
            raise ValueError("final_budget must belong to budgets")
        if any(budget % len(self.algorithms) for budget in self.budgets):
            raise ValueError("every budget must divide evenly among the workers")
        if len(set(self.seeds)) != len(self.seeds) or 0 in self.seeds:
            raise ValueError("seeds must be distinct and positive")
        if not 0 <= self.max_external_load <= 1:
            raise ValueError("max_external_load must be in [0, 1]")
        if not 0 < self.alpha < 1 or not 0 <= self.margin < 1:
            raise ValueError("alpha must be in (0, 1) and margin in [0, 1)")


@dataclass(slots=True)
class Context:
    """Built artifacts shared by every run of one study.

    Attributes:
        program_config (Path): Upstream `config/` folder.
        builds (dict[tuple[str, str], adapter.Build]): Instrumented upstream build per family and
            decoder (`native` or `repository`).
        bench (dict[str, Path]): Repository benchmark binaries per arm.
        bench_hash (dict[str, str]): SHA-256 of each repository benchmark binary.
        folder (Path): Root folder for per-run outputs.
    """

    program_config: Path
    builds: dict[tuple[str, str], adapter.Build] = field(default_factory=dict)
    bench: dict[str, Path] = field(default_factory=dict)
    bench_hash: dict[str, str] = field(default_factory=dict)
    folder: Path = Path(".")


def arm_position(seed: int, arms: tuple[str, ...]) -> tuple[str, ...]:
    """Return the arm order of one pair, rotated so every arm leads an equal share of pairs.

    Args:
        seed (int): Paired seed; the rotation is `seed % len(arms)`.
        arms (tuple[str, ...]): Arms in their canonical order.

    Returns:
        tuple[str, ...]: The arms rotated to start at the position given by the seed.
    """
    shift = seed % len(arms)
    return arms[shift:] + arms[:shift]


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


def _record(
    spec: InstanceSpec,
    regime: str,
    budget: int | None,
    seed: int,
    arm: str,
    position: int,
    usage: adapter.ResourceUsage,
    evaluations: int | None,
    refused: int | None,
    first: float | None,
    objective: float,
    verdict: Verdict,
    binary_sha256: str,
    exit_code: int,
    clean: bool,
) -> dict[str, object]:
    """Build one raw CSV row from a run and its verification.

    Args:
        spec (InstanceSpec): Instance of the run.
        regime (str): `fixed_work` or `equal_time`.
        budget (int | None): Total evaluation budget, when the regime fixes work.
        seed (int): Paired seed.
        arm (str): Arm name.
        position (int): Position of the arm in the rotated order of the pair.
        usage (adapter.ResourceUsage): Resources of the process.
        evaluations (int | None): Completed evaluations, when known.
        refused (int | None): Refused decoder calls, upstream only.
        first (float | None): Time to the first decoder call, upstream only.
        objective (float): Objective reported by the engine.
        verdict (Verdict): Independent verification outcome.
        binary_sha256 (str): Digest of the executable that ran.
        exit_code (int): Process exit status.
        clean (bool): Whether the run is admissible under the host-load rule.

    Returns:
        dict[str, object]: One row keyed by `RAW_FIELDS`.
    """
    return {
        "family": spec.family,
        "instance": spec.name,
        "size": spec.size,
        "regime": regime,
        "budget": "" if budget is None else budget,
        "seed": seed,
        "arm": arm,
        "position": position,
        "exit_code": exit_code,
        "wall_seconds": f"{usage.wall_seconds:.6f}",
        "user_seconds": f"{usage.user_seconds:.6f}",
        "system_seconds": f"{usage.system_seconds:.6f}",
        "max_rss_kib": usage.max_rss_kib,
        "host_busy": f"{usage.host_busy:.6f}",
        "external_load": f"{usage.external_load:.6f}",
        "clean": clean,
        "evaluations": "" if evaluations is None else evaluations,
        "refused": "" if refused is None else refused,
        "first_evaluation_seconds": "" if first is None else f"{first:.9f}",
        "objective": f"{objective:.6f}",
        "quality": f"{verdict.value:.6f}",
        "feasible": verdict.feasible,
        "recomputed": f"{verdict.recomputed:.6f}",
        "consistent": verdict.consistent,
        "binary_sha256": binary_sha256,
    }


def run_one(
    context: Context,
    spec: InstanceSpec,
    arm: str,
    regime: str,
    budget: int | None,
    seed: int,
    position: int,
    protocol: Protocol,
    matrix: list[list[int]] | None,
    label: str,
) -> dict[str, object]:
    """Run one arm on one instance and return its verified raw row.

    Args:
        context (Context): Built artifacts and the root folder of outputs.
        spec (InstanceSpec): Instance to solve.
        arm (str): One of `ARMS`.
        regime (str): `fixed_work` or `equal_time`.
        budget (int | None): Total evaluation budget for fixed-work runs.
        seed (int): Paired seed.
        position (int): Position of the arm in the pair's rotated order.
        protocol (Protocol): Study parameters.
        matrix (list[list[int]] | None): Distance matrix for TSP instances.
        label (str): Folder name of this run inside the context folder.

    Returns:
        dict[str, object]: The raw row for this run.

    Raises:
        ValueError: If the arm is unknown or the regime is unknown.
        adapter.RunError: If the run fails or its output cannot be parsed.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if regime not in ("fixed_work", "equal_time"):
        raise ValueError(f"unknown regime: {regime}")
    folder = context.folder / label
    fixed = regime == "fixed_work"
    if arm in UPSTREAM_DECODER:
        build = context.builds[(spec.family, UPSTREAM_DECODER[arm])]
        run = adapter.run_upstream(
            build,
            context.program_config,
            spec.upstream_path,
            protocol.guard_seconds if fixed else protocol.seconds,
            seed,
            protocol.algorithms,
            folder,
            budget=budget if fixed else None,
        )
        evaluations, refused, first = run.evaluations, run.refused, run.first_evaluation_seconds
        binary_hash = build.binary_sha256
        keys, objective, usage, code = run.keys, run.objective, run.usage, run.exit_code
    else:
        per_search = None if not fixed else budget // len(protocol.algorithms)
        run = adapter.run_bench(
            context.bench[arm],
            spec.engine_path,
            "tsp" if spec.family == "tsp" else "kp",
            protocol.guard_seconds if fixed else float(protocol.seconds),
            seed,
            protocol.algorithms,
            folder,
            evaluations=per_search,
        )
        evaluations, refused, first = run.evaluations, None, None
        binary_hash = context.bench_hash[arm]
        keys, objective, usage, code = run.keys, run.objective, run.usage, run.exit_code
    verdict = _verify(spec, arm, keys, objective, matrix)
    clean = fixed or usage.external_load <= protocol.max_external_load
    return _record(
        spec,
        regime,
        budget,
        seed,
        arm,
        position,
        usage,
        evaluations,
        refused,
        first,
        objective,
        verdict,
        binary_hash,
        code,
        clean,
    )


def paired_quality_ratio(family: str, arm_quality: float, reference_quality: float) -> float:
    """Return the arm-over-reference quality ratio, where values above one favour the arm.

    Args:
        family (str): `tsp` (quality is tour length, lower is better) or `kp` (profit).
        arm_quality (float): Quality of the arm's solution.
        reference_quality (float): Quality of the reference solution on the same instance and seed.

    Returns:
        float: Positive ratio; above one when the arm is better.

    Raises:
        ValueError: If a quality is not positive, so the ratio is undefined.
    """
    if arm_quality <= 0 or reference_quality <= 0:
        raise ValueError("quality ratios need positive qualities")
    if family == "tsp":
        return reference_quality / arm_quality
    return arm_quality / reference_quality


def decide(ratios: list[float], protocol: Protocol) -> dict[str, object]:
    """Apply the preregistered decision rule to paired quality ratios.

    Args:
        ratios (list[float]): Paired ratios where values above one favour the arm.
        protocol (Protocol): Study parameters with the margin, alpha and bootstrap settings.

    Returns:
        dict[str, object]: Pair count, geometric-mean ratio, 95% bounds, sign-test wins and
            losses, p-value and the decision label.

    Raises:
        ValueError: If no ratio is given.
    """
    if not ratios:
        raise ValueError("no paired ratios to decide on")
    rng = random.Random(protocol.bootstrap_seed)
    centre, low, high = paired.bootstrap_ratio_ci(ratios, rng, protocol.bootstrap_samples)
    wins = sum(1 for value in ratios if value > 1.0)
    losses = sum(1 for value in ratios if value < 1.0)
    p_value = paired.sign_test_p(wins, losses)
    if low >= 1.0 and p_value < protocol.alpha:
        label = "superior"
    elif low >= 1.0 - protocol.margin:
        label = "non-inferior"
    elif high < 1.0 - protocol.margin:
        label = "inferior"
    else:
        label = "inconclusive"
    return {
        "pairs": len(ratios),
        "geomean_ratio": centre,
        "ci_low": low,
        "ci_high": high,
        "wins": wins,
        "losses": losses,
        "sign_p": p_value,
        "decision": label,
    }


def pair_rows(
    rows: list[dict[str, object]], arm: str, reference: str, regime: str, budget: str
) -> list[tuple[str, int, float]]:
    """Pair an arm's verified rows with the reference rows of the same instance and seed.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        arm (str): Arm whose quality is compared with the reference.
        reference (str): Reference arm of the comparison.
        regime (str): Regime to select.
        budget (str): Budget to select, as written in the raw row (`""` for equal time).

    Returns:
        list[tuple[str, int, float]]: Per pair: family, instance and seed, with the paired ratio
            stored as the third element.

    Raises:
        ValueError: If a pair is missing its reference row.
    """
    if not any(row["arm"] == reference for row in rows):
        return []
    index = {
        (row["instance"], row["seed"], row["arm"]): row
        for row in rows
        if row["regime"] == regime and str(row["budget"]) == budget
    }
    pairs: list[tuple[str, int, float]] = []
    for (instance, seed, name), row in index.items():
        if name != arm:
            continue
        baseline = index.get((instance, seed, reference))
        if baseline is None:
            raise ValueError(f"missing reference row for {instance} seed {seed}")
        if not (_valid(row) and _valid(baseline)):
            continue
        ratio = paired_quality_ratio(
            row["family"], float(row["quality"]), float(baseline["quality"])
        )
        pairs.append((instance, int(seed), ratio))
    return pairs


def _valid(row: dict[str, object]) -> bool:
    """Tell whether a raw row is a verified, consistent and feasible solution.

    Args:
        row (dict[str, object]): One raw row.

    Returns:
        bool: True when the run exited cleanly and its solution is feasible and consistent.
    """
    return (
        row["exit_code"] == 0
        and row["feasible"] is True
        and row["consistent"] is True
        and row["clean"] is True
    )


def summarize(rows: list[dict[str, object]], protocol: Protocol) -> dict[str, object]:
    """Summarize the study: decisions per family and regime, plus exclusions and throughput.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        protocol (Protocol): Study parameters.

    Returns:
        dict[str, object]: Nested summary keyed by comparison, family and regime.
    """
    summary: dict[str, object] = {"decisions": {}, "exclusions": {}, "throughput": {}}
    budget_key = str(protocol.final_budget)
    for arm, reference in COMPARISONS:
        for regime, budget in (("fixed_work", budget_key), ("equal_time", "")):
            for family in ("tsp", "kp"):
                pooled = [
                    item
                    for item in pair_rows(rows, arm, reference, regime, budget)
                    if _family_of(rows, item[0]) == family
                ]
                key = f"{arm}|{reference}|{regime}|{family}"
                if pooled:
                    summary["decisions"][key] = decide([value for _, _, value in pooled], protocol)
                summary["exclusions"][key] = _exclusions(
                    rows, (arm, reference), regime, budget, family
                )
    instances = sorted({str(row["instance"]) for row in rows})
    for arm, reference in COMPARISONS:
        for regime, budget in (("fixed_work", budget_key), ("equal_time", "")):
            for instance in instances:
                single = [
                    item
                    for item in pair_rows(rows, arm, reference, regime, budget)
                    if item[0] == instance
                ]
                if single:
                    key = f"{arm}|{reference}|{regime}|instance:{instance}"
                    summary["decisions"][key] = decide([value for _, _, value in single], protocol)
    for arm in ARMS:
        summary["throughput"][arm] = _throughput(rows, arm)
    return summary


def _family_of(rows: list[dict[str, object]], instance: str) -> str:
    """Return the family of an instance name found in the raw rows.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        instance (str): Instance name.

    Returns:
        str: `tsp` or `kp`.

    Raises:
        ValueError: If the instance is not in the rows.
    """
    for row in rows:
        if row["instance"] == instance:
            return str(row["family"])
    raise ValueError(f"instance not found: {instance}")


def _exclusions(
    rows: list[dict[str, object]], arms: tuple[str, str], regime: str, budget: str, family: str
) -> int:
    """Count raw rows excluded because they failed verification.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        arms (tuple[str, str]): Arm under comparison and its reference.
        regime (str): Regime to select.
        budget (str): Budget to select.
        family (str): Family to select.

    Returns:
        int: Number of invalid rows of those arms and family.
    """
    return sum(
        1
        for row in rows
        if row["arm"] in arms
        and row["regime"] == regime
        and str(row["budget"]) == budget
        and row["family"] == family
        and not _valid(row)
    )


def _throughput(rows: list[dict[str, object]], arm: str) -> dict[str, float]:
    """Summarize evaluations per wall-clock second at the largest fixed budget for one arm.

    The largest budget keeps the process startup share of the wall time small.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study.
        arm (str): Arm to summarize.

    Returns:
        dict[str, float]: Median evaluations per second and median peak memory in MiB.
    """
    fixed = [row for row in rows if row["regime"] == "fixed_work" and row["evaluations"] != ""]
    largest = max((int(row["budget"]) for row in fixed), default=0)
    selected = [row for row in fixed if row["arm"] == arm and int(row["budget"]) == largest]
    rates = [float(row["evaluations"]) / float(row["wall_seconds"]) for row in selected]
    memory = [int(row["max_rss_kib"]) / 1024.0 for row in selected]
    if not rates:
        return {"median_evaluations_per_second": math.nan, "median_peak_mib": math.nan}
    return {
        "median_evaluations_per_second": statistics.median(rates),
        "median_peak_mib": statistics.median(memory),
    }


def manifest(
    context: Context, protocol: Protocol, archive: Path, repository: Path
) -> dict[str, object]:
    """Record the provenance needed to reproduce a study.

    Args:
        context (Context): Built artifacts of the study.
        protocol (Protocol): Study parameters.
        archive (Path): Owner-supplied archive that was verified.
        repository (Path): Repository checkout that produced the repository binaries.

    Returns:
        dict[str, object]: Digests, compiler lines, commands, protocol and host description.
    """
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=True
    ).stdout.strip()
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    return {
        "repository_commit": commit,
        "archive": {"path_name": archive.name, "sha256": verify_archive(archive, EXPECTED_SHA256)},
        "protocol": asdict(protocol),
        "builds": {
            f"{family}-{decoder}": {
                "variant": build.variant,
                "compiler": build.compiler,
                "command": list(build.command),
                "binary_sha256": build.binary_sha256,
                "patch_sha256": build.patch_sha256,
            }
            for (family, decoder), build in context.builds.items()
        },
        "repository_binaries": context.bench_hash,
        "host": {
            "python": platform.python_version(),
            "system": platform.platform(),
            "cpu": cpu,
            "logical_cpus": os.cpu_count(),
        },
    }


def run_study(
    archive: Path,
    work: Path,
    repository: Path,
    protocol: Protocol | None = None,
    regimes: tuple[str, ...] = ("fixed_work", "equal_time"),
) -> Path:
    """Execute the preregistered study and write its raw rows, summary and manifest.

    Args:
        archive (Path): Owner-supplied `RKO_cpp_v3.0.zip`, verified before use.
        work (Path): Working folder for the extraction, builds, instance cache and runs.
        repository (Path): Repository checkout whose binaries under `target/release` are used.
        protocol (Protocol): Study parameters; the defaults are the preregistered values.
        regimes (tuple[str, ...]): Regimes to execute.

    Returns:
        Path: The results folder containing `raw.csv`, `summary.json`, `convergence.csv` and
            `manifest.json`.

    Raises:
        adapter.BuildError: If a build fails.
        adapter.RunError: If a run fails.
        ValueError: If a regime name is unknown.
    """
    protocol = protocol if protocol is not None else Protocol()
    archive, work, repository = archive.resolve(), work.resolve(), repository.resolve()
    work.mkdir(parents=True, exist_ok=True)
    verify_archive(archive, EXPECTED_SHA256)
    program = work / "archive" / "Program"
    if not program.is_dir():
        program = extract_program(archive, work / "archive")
    context = Context(program_config=program / "config", folder=work / "runs")
    context.folder.mkdir(parents=True, exist_ok=True)
    for family, problem in (("tsp", "ProblemTSP"), ("kp", "ProblemKP")):
        context.builds[(family, "native")] = adapter.build_upstream(
            program, work / f"instrumented-{problem}", problem, instrumented=True
        )
        context.builds[(family, "repository")] = adapter.build_upstream(
            program,
            work / f"instrumented-repository-{problem}",
            problem,
            instrumented=True,
            repository_decoder=True,
        )
    target = repository / "target" / "release"
    context.bench = {"rko_main": target / "rko_bench", "rko_v2_cpp": target / "rko_bench_cpp"}
    for arm, binary in context.bench.items():
        if not binary.is_file():
            raise adapter.BuildError(f"missing repository binary: {binary}")
        context.bench_hash[arm] = sha256_file(binary)
    cache = work / "cache"
    instances: list[tuple[InstanceSpec, list[list[int]] | None]] = []
    for name in TSP_NAMES:
        spec = prepare_tsp(name, cache)
        instances.append((spec, _matrix(spec)))
    for spec in prepare_kp(cache):
        instances.append((spec, None))
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    rows = _execute(context, instances, protocol, regimes)
    with (results / "raw.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_analysis(results, protocol)
    (results / "manifest.json").write_text(
        json.dumps(manifest(context, protocol, archive, repository), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return results


def _execute(
    context: Context,
    instances: list[tuple[InstanceSpec, list[list[int]] | None]],
    protocol: Protocol,
    regimes: tuple[str, ...],
) -> list[dict[str, object]]:
    """Run every regime, instance, budget and seed, with arms in rotated order.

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
    for regime in regimes:
        if regime not in ("fixed_work", "equal_time"):
            raise ValueError(f"unknown regime: {regime}")
        budgets = protocol.budgets if regime == "fixed_work" else (None,)
        for budget in budgets:
            for spec, matrix in instances:
                for seed in protocol.seeds:
                    for position, arm in enumerate(arm_position(seed, ARMS)):
                        label = f"{regime}-{budget or 'time'}-{spec.name}-{seed}-{arm}"
                        rows.append(
                            run_one(
                                context,
                                spec,
                                arm,
                                regime,
                                budget,
                                seed,
                                position,
                                protocol,
                                matrix,
                                label,
                            )
                        )
    return rows


def convergence(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return mean normalized quality per arm, family and budget for the convergence plot.

    Quality is normalized per instance by the best objective observed over all arms and budgets,
    so 1.0 marks the best solution seen; the mean is taken over seeds.

    Args:
        rows (list[dict[str, object]]): Raw rows of the study, including the fixed-work grid.

    Returns:
        list[dict[str, object]]: Rows with family, arm, budget, mean normalized quality and count.
    """
    fixed = [row for row in rows if row["regime"] == "fixed_work" and _valid(row)]
    best: dict[str, float] = {}
    for row in fixed:
        value = float(row["quality"])
        if row["family"] == "tsp":
            best[row["instance"]] = min(best.get(row["instance"], math.inf), value)
        else:
            best[row["instance"]] = max(best.get(row["instance"], -math.inf), value)
    groups: dict[tuple[str, str, int], list[float]] = {}
    for row in fixed:
        value = float(row["quality"])
        ratio = (
            best[row["instance"]] / value
            if row["family"] == "tsp"
            else value / best[row["instance"]]
        )
        groups.setdefault((row["family"], row["arm"], int(row["budget"])), []).append(ratio)
    return [
        {
            "family": family,
            "arm": arm,
            "budget": budget,
            "mean_normalized": statistics.fmean(values),
            "n": len(values),
        }
        for (family, arm, budget), values in sorted(groups.items())
    ]


INTEGER_FIELDS = ("size", "seed", "position", "exit_code", "max_rss_kib")
COUNT_FIELDS = ("evaluations", "refused", "budget")
FLOAT_FIELDS = (
    "wall_seconds",
    "user_seconds",
    "system_seconds",
    "host_busy",
    "external_load",
    "first_evaluation_seconds",
    "objective",
    "quality",
    "recomputed",
)
BOOLEAN_FIELDS = ("feasible", "consistent", "clean")


def read_raw(path: Path) -> list[dict[str, object]]:
    """Read `raw.csv` and restore the field types used by the analysis.

    Args:
        path (Path): Raw CSV written by `run_study`.

    Returns:
        list[dict[str, object]]: Rows with integers, floats and booleans restored; empty counts
            stay the empty string.

    Raises:
        ValueError: If a boolean or count cell holds an unexpected value.
    """
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, object] = dict(raw)
            for name in INTEGER_FIELDS:
                row[name] = int(raw[name])
            for name in COUNT_FIELDS:
                row[name] = int(raw[name]) if raw[name] != "" else ""
            for name in FLOAT_FIELDS:
                row[name] = float(raw[name]) if raw[name] != "" else ""
            for name in BOOLEAN_FIELDS:
                if raw[name] not in ("True", "False"):
                    raise ValueError(f"unexpected boolean in {name}: {raw[name]!r}")
                row[name] = raw[name] == "True"
            rows.append(row)
    return rows


def write_analysis(results: Path, protocol: Protocol) -> None:
    """Write `summary.json` and `convergence.csv` from the raw rows of a study folder.

    Args:
        results (Path): Folder containing `raw.csv`.
        protocol (Protocol): Study parameters used for the decisions.

    Raises:
        FileNotFoundError: If `raw.csv` is missing.
    """
    rows = read_raw(results / "raw.csv")
    summary = summarize(rows, protocol)
    (results / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    with (results / "convergence.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("family", "arm", "budget", "mean_normalized", "n")
        )
        writer.writeheader()
        writer.writerows(convergence(rows))


def merge_results(sources: list[Path], output: Path) -> Path:
    """Concatenate the raw rows of several study folders and re-run the analysis on them.

    The regimes of one study may run in separate sessions, for example when the equal-time regime
    must wait for a quiet host. Every source must share the raw header and the protocol manifest's
    archive digest, so that rows from different builds never mix silently.

    Args:
        sources (list[Path]): Result folders written by `run_study`, each with `raw.csv`.
        output (Path): Folder to create; it must not exist.

    Returns:
        Path: The output folder with merged `raw.csv`, `summary.json`, `convergence.csv` and
            `manifest.json` that lists its sources.

    Raises:
        ValueError: If no source is given, a header differs, or archive digests differ.
        FileExistsError: If the output folder already exists.
    """
    if not sources:
        raise ValueError("at least one source folder is required")
    if output.exists():
        raise FileExistsError(f"output folder already exists: {output}")
    manifests = [
        json.loads((source / "manifest.json").read_text(encoding="utf-8")) for source in sources
    ]
    digests = {manifest["archive"]["sha256"] for manifest in manifests}
    if len(digests) != 1:
        raise ValueError("sources were built from different archives")
    output.mkdir(parents=True)
    header: list[str] | None = None
    rows: list[list[str]] = []
    for source in sources:
        with (source / "raw.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            current = next(reader)
            if header is None:
                header = current
            elif current != header:
                raise ValueError(f"raw header differs in {source}")
            rows.extend(list(reader))
    with (output / "raw.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    merged = dict(manifests[0])
    merged["merged_from"] = [str(source) for source in sources]
    (output / "manifest.json").write_text(
        json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8"
    )
    write_analysis(output, Protocol())
    return output
