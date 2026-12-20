"""Run the upstream RKO C++ 3.0 and repository reference binaries under one measurement contract.

Objective:
- Execute every arm with the same instance, seed, worker list and time or evaluation limit, and
  record wall time, CPU time, peak memory, host load and the parsed solution.

Technical approach:
- Each run gets a fresh configuration and results folder. The child process is started under GNU
  time, which writes its peak resident set size; `os.wait4` supplies wall time and CPU time.
  Peak memory is taken from GNU time because a child's `wait4` counter inherits its parent's memory.
- Host load is read from `/proc/stat` before and after the run, minus the child's own CPU time.
- Outputs are parsed: the upstream solution file, its results row and the instrumentation line, or
  the repository benchmark's JSON lines. A missing field raises instead of defaulting to zero.

Flow (pseudocode):
1. Validate the request and refuse platforms without Linux and GNU time.
2. Write the configuration folder for the request.
3. Start the process under GNU time, wait with `os.wait4`, and collect the resources.
4. Check the exit status, then parse the outputs of the arm.

Important criteria:
- Runs never share configuration or results folders.
- Peak memory, host load and time come only from the measured child, never from the Python parent.
- An evaluation budget is accepted only by the instrumented upstream build.

Inputs/Outputs:
- Input: request dataclasses, a run folder and the arm's binary.
- Output: `UpstreamRun` or `BenchRun` records with parsed solutions and resource usage.
"""

from __future__ import annotations

import benchmarks.measurement.paired as paired
import json
import os
import shutil
import subprocess
import sys
import time
from benchmarks.upstream_v3.build import Build
from dataclasses import dataclass
from pathlib import Path

TIME_BINARY = Path("/usr/bin/time")
PARAMETER_FILES = ("ParametersOffline.txt", "ParametersOnline.txt")
CONFIG_TEMPLATE = """{algorithms}
MAXRUNS 1
debug 0
control 1
strategy 1
restart 1.0
sizePool 20
tauMinNM 0.005
tauMaxNM 0.2
seed {seed}
qtableLoad 0
qtableSave 0
credit 0
"""


class RunError(RuntimeError):
    """Raised when a run exits abnormally or its output cannot be parsed."""


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    """Resources consumed by one child process.

    Attributes:
        wall_seconds (float): Elapsed time from spawn to reaping, including process startup.
        user_seconds (float): User CPU time of the child.
        system_seconds (float): System CPU time of the child.
        max_rss_kib (int): Peak resident set size in KiB, from GNU time.
        host_busy (float): Share of host CPU time that was busy during the run, NaN if unknown.
        external_load (float): Share of host capacity used by processes other than this child,
            NaN if unknown.
    """

    wall_seconds: float
    user_seconds: float
    system_seconds: float
    max_rss_kib: int
    host_busy: float
    external_load: float


@dataclass(frozen=True, slots=True)
class UpstreamRequest:
    """Everything that defines one upstream run except its folder.

    Attributes:
        build (Build): Compiled upstream binary.
        program_config (Path): Upstream `config/` folder with the parameter files.
        instance (Path): Instance file in the upstream format.
        seconds (int): `MAXTIME` of the run; upstream accepts whole seconds only.
        seed (int): Explicit seed of the run.
        algorithms (tuple[str, ...]): Upstream metaheuristics, one worker each.
        budget (int | None): Evaluation budget via `RKO_EVAL_BUDGET`, instrumented builds only.
    """

    build: Build
    program_config: Path
    instance: Path
    seconds: int
    seed: int
    algorithms: tuple[str, ...]
    budget: int | None = None


@dataclass(frozen=True, slots=True)
class UpstreamRun:
    """Parsed outcome of one upstream RKO C++ 3.0 run.

    Attributes:
        exit_code (int): Process exit status.
        usage (ResourceUsage): Time and memory of the process.
        budget (int | None): Evaluation budget set through `RKO_EVAL_BUDGET`, if any.
        evaluations (int | None): Completed decoder calls; None for the pristine build.
        refused (int | None): Decoder calls refused after the budget; None for the pristine build.
        first_evaluation_seconds (float | None): Time from process start to the first decoder
            call; None for the pristine build.
        keys (tuple[float, ...]): Best random-key vector, at full precision.
        objective (float): Best objective reported in `Solutions_RKO.txt`.
        reported_seed (int): Seed written by the upstream program.
        best_time (float): Upstream-reported time to the best solution, in seconds.
    """

    exit_code: int
    usage: ResourceUsage
    budget: int | None
    evaluations: int | None
    refused: int | None
    first_evaluation_seconds: float | None
    keys: tuple[float, ...]
    objective: float
    reported_seed: int
    best_time: float


@dataclass(frozen=True, slots=True)
class BenchRequest:
    """Everything that defines one run of a repository benchmark binary except its folder.

    Attributes:
        binary (Path): Compiled benchmark executable.
        instance (Path): Instance file in the repository text format.
        problem (str): `tsp` or `kp`, as accepted by the benchmark driver.
        seconds (float): Wall-time limit of the search in seconds.
        seed (int): Seed of the search.
        algorithms (tuple[str, ...]): Algorithm names, one worker each.
        evaluations (int | None): Per-search evaluation limit passed as `--evaluations`.
    """

    binary: Path
    instance: Path
    problem: str
    seconds: float
    seed: int
    algorithms: tuple[str, ...]
    evaluations: int | None = None


@dataclass(frozen=True, slots=True)
class BenchRun:
    """Parsed outcome of one run of a repository benchmark binary.

    Attributes:
        exit_code (int): Process exit status.
        usage (ResourceUsage): Time and memory of the process.
        keys (tuple[float, ...]): Best random-key vector.
        objective (float): Best objective returned by the engine.
        evaluations (int): Decoder calls counted by the engine.
        workers (int): Worker threads used by the engine.
        stops (tuple[str, ...]): Stop reason of each worker.
    """

    exit_code: int
    usage: ResourceUsage
    keys: tuple[float, ...]
    objective: float
    evaluations: int
    workers: int
    stops: tuple[str, ...]


def run_upstream(request: UpstreamRequest, folder: Path) -> UpstreamRun:
    """Run one upstream build on one instance and parse its outputs.

    Args:
        request (UpstreamRequest): The build, instance, limits and seed of the run.
        folder (Path): Run folder that must not exist; it receives the configuration, results
            and logs.

    Returns:
        UpstreamRun: Exit status, resources, instrumentation counters and parsed solution.

    Raises:
        RunError: If the process fails or its outputs cannot be parsed.
        ValueError: If `seconds` is not positive, or a budget is set on the pristine build.
    """
    _check_upstream_request(request)
    folder = folder.resolve()
    write_config(
        folder / "config", request.program_config.resolve(), request.algorithms, request.seed
    )
    results = folder / "results"
    results.mkdir()
    command = [
        str(request.build.binary.resolve()),
        str(request.instance.resolve()),
        str(request.seconds),
        str(folder / "config"),
        str(results),
    ]
    code, usage = _run_measured(
        command, folder, _upstream_env(request.budget), folder, _read_host()
    )
    stderr = (folder / "stderr.txt").read_text(encoding="utf-8")
    if code != 0:
        raise RunError(f"upstream exited with {code}:\n{stderr}")
    return _upstream_result(request, folder, code, usage, stderr)


def _check_upstream_request(request: UpstreamRequest) -> None:
    """Reject upstream requests with a non-positive time limit or a misplaced budget.

    Args:
        request (UpstreamRequest): The request to check.

    Raises:
        ValueError: If `seconds` is not positive, or a budget is set on the pristine build.
    """
    if request.seconds <= 0:
        raise ValueError("seconds must be a positive integer for upstream")
    if request.budget is not None and request.build.variant != "instrumented":
        raise ValueError("an evaluation budget requires the instrumented build")


def _upstream_env(budget: int | None) -> dict[str, str]:
    """Return the child environment, with `RKO_EVAL_BUDGET` set only when a budget is given.

    Args:
        budget (int | None): Evaluation budget of the run, or None for no budget.

    Returns:
        dict[str, str]: Copy of the environment without any inherited `RKO_EVAL_BUDGET`.
    """
    env = {key: value for key, value in os.environ.items() if key != "RKO_EVAL_BUDGET"}
    if budget is not None:
        env["RKO_EVAL_BUDGET"] = str(budget)
    return env


def _upstream_result(
    request: UpstreamRequest, folder: Path, code: int, usage: ResourceUsage, stderr: str
) -> UpstreamRun:
    """Assemble an `UpstreamRun` from the outputs of a finished upstream process.

    Args:
        request (UpstreamRequest): The request that produced the run.
        folder (Path): Run folder holding the `results` subfolder.
        code (int): Exit status of the process.
        usage (ResourceUsage): Resources of the process.
        stderr (str): Standard error, which carries the instrumentation line when instrumented.

    Returns:
        UpstreamRun: The parsed run.

    Raises:
        RunError: If a required output file or line is missing or malformed.
    """
    evaluations = refused = first = None
    if request.build.variant == "instrumented":
        evaluations, refused, first = parse_instrument_line(stderr)
    results = folder / "results"
    keys, objective, reported_seed = parse_solution_file(
        (results / "Solutions_RKO.txt").read_text(encoding="utf-8")
    )
    _, best_time = parse_result_row((results / "Results_RKO.csv").read_text(encoding="utf-8"))
    return UpstreamRun(
        exit_code=code,
        usage=usage,
        budget=request.budget,
        evaluations=evaluations,
        refused=refused,
        first_evaluation_seconds=first,
        keys=keys,
        objective=objective,
        reported_seed=reported_seed,
        best_time=best_time,
    )


def run_bench(request: BenchRequest, folder: Path) -> BenchRun:
    """Run a repository benchmark binary (`rko_bench` or `rko_bench_cpp`) and parse its JSON.

    Args:
        request (BenchRequest): The binary, instance, limits and seed of the run.
        folder (Path): Run folder that must not exist; it receives the captured logs.

    Returns:
        BenchRun: Exit status, resources and the parsed result.

    Raises:
        RunError: If the process fails or its output has no result line.
    """
    folder = folder.resolve()
    folder.mkdir(parents=True)
    command = [
        str(request.binary.resolve()),
        str(request.instance.resolve()),
        f"{request.seconds:.6f}",
        "--problem",
        request.problem,
        "--algo",
        ",".join(request.algorithms),
        "--seed",
        str(request.seed),
    ]
    if request.evaluations is not None:
        command.extend(["--evaluations", str(request.evaluations)])
    code, usage = _run_measured(command, folder, dict(os.environ), folder, _read_host())
    stdout = (folder / "stdout.txt").read_text(encoding="utf-8")
    if code != 0:
        stderr = (folder / "stderr.txt").read_text(encoding="utf-8")
        raise RunError(f"benchmark exited with {code}:\n{stderr}")
    return _parse_bench_output(stdout, code, usage)


def _read_host() -> str:
    """Return `/proc/stat` text, or an empty string where it is unavailable.

    Returns:
        str: Kernel CPU counters, or empty when the file does not exist.
    """
    path = Path("/proc/stat")
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _require_linux_with_gnu_time() -> None:
    """Refuse to measure on platforms without `/proc/stat` and GNU time.

    Peak memory comes from GNU time's `-o` and `-f` options, and host load from `/proc/stat`;
    BSD `time` on macOS and any Windows host lack both, so measurements there would be silently
    wrong. The check runs before every measured process.

    Raises:
        RunError: If the platform is not Linux, GNU time is missing, or `time` is not GNU time.
    """
    if sys.platform != "linux":
        raise RunError(f"upstream measurements need Linux, not {sys.platform}")
    if not TIME_BINARY.is_file():
        raise RunError(f"GNU time is required for peak memory measurements: {TIME_BINARY}")
    version = subprocess.run(
        [str(TIME_BINARY), "--version"], capture_output=True, text=True, check=False
    )
    if "GNU" not in version.stdout + version.stderr:
        raise RunError(f"{TIME_BINARY} is not GNU time; peak memory cannot be measured")


def _run_measured(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    folder: Path,
    host_before: str,
) -> tuple[int, ResourceUsage]:
    """Run a command under GNU time, writing its output to `stdout.txt` and `stderr.txt`.

    Args:
        command (list[str]): Executable and arguments.
        cwd (Path): Working directory of the child.
        env (dict[str, str]): Environment of the child.
        folder (Path): Folder receiving the captured standard output and error.
        host_before (str): `/proc/stat` text read before the run, for host load.

    Returns:
        tuple[int, ResourceUsage]: Exit code and resource usage of the child.

    Raises:
        RunError: If GNU time is unavailable or the peak memory record is missing.
        OSError: If the process cannot be started.
    """
    _require_linux_with_gnu_time()
    peak_file = folder / "peak.txt"
    wrapped = [str(TIME_BINARY), "-o", str(peak_file), "-f", "%M", *command]
    with (folder / "stdout.txt").open("wb") as out, (folder / "stderr.txt").open("wb") as err:
        started = time.perf_counter()
        process = subprocess.Popen(wrapped, cwd=cwd, env=env, stdout=out, stderr=err)
        _, status, usage = os.wait4(process.pid, 0)
        wall = time.perf_counter() - started
    process.returncode = os.waitstatus_to_exitcode(status)
    host_after = _read_host()
    host_busy = paired.busy_fraction(host_before, host_after) if host_before else float("nan")
    cores = os.cpu_count() or 1
    child_cpu = usage.ru_utime + usage.ru_stime
    external = max(0.0, host_busy * cores * wall - child_cpu) / (cores * wall)
    return process.returncode, ResourceUsage(
        wall_seconds=wall,
        user_seconds=usage.ru_utime,
        system_seconds=usage.ru_stime,
        max_rss_kib=_peak_kib(peak_file),
        host_busy=host_busy,
        external_load=external,
    )


def _peak_kib(path: Path) -> int:
    """Read the peak resident set size that GNU time recorded for the measured process.

    The value is read from GNU time rather than from `wait4`, because a child's peak inherits the
    counter of the Python parent that forked it, so `wait4` would report the parent's memory.

    Args:
        path (Path): File written by `time -o`.

    Returns:
        int: Peak resident set size in KiB.

    Raises:
        RunError: If the file is missing or does not hold an integer.
    """
    if not path.is_file():
        raise RunError(f"GNU time wrote no peak memory record: {path}")
    text = path.read_text(encoding="utf-8").strip().splitlines()
    try:
        return int(text[-1])
    except (IndexError, ValueError) as malformed:
        raise RunError(f"malformed peak memory record in {path}") from malformed


def write_config(
    folder: Path, program_config: Path, algorithms: tuple[str, ...], seed: int
) -> None:
    """Write a complete upstream configuration folder for one run.

    Args:
        folder (Path): Configuration folder to create; it must not exist.
        program_config (Path): Upstream `config/` folder with the parameter files.
        algorithms (tuple[str, ...]): Upstream metaheuristic names, one worker each.
        seed (int): Explicit seed written to `config_tests.conf`; zero would read the clock.

    Raises:
        ValueError: If an algorithm name is empty or the seed is zero.
    """
    if any(not name for name in algorithms):
        raise ValueError("algorithm names must not be empty")
    if seed == 0:
        raise ValueError("seed 0 makes upstream read the clock; use a positive seed")
    folder.mkdir(parents=True)
    for name in PARAMETER_FILES:
        shutil.copyfile(program_config / name, folder / name)
    lines = "\n".join(f"{name} 1" for name in algorithms)
    (folder / "config_tests.conf").write_text(
        CONFIG_TEMPLATE.format(algorithms=lines, seed=seed), encoding="utf-8"
    )


def parse_solution_file(text: str) -> tuple[tuple[float, ...], float, int]:
    """Parse the keys, objective and seed from an upstream `Solutions_RKO.txt`.

    Args:
        text (str): Full text of the solution file.

    Returns:
        tuple[tuple[float, ...], float, int]: Best keys, objective and reported seed.

    Raises:
        RunError: If the `Sol:`, `ofv:` or `Seed:` line is missing or malformed.
    """
    fields: dict[str, str] = {}
    for line in text.splitlines():
        for key in ("Sol:", "ofv:", "Seed:"):
            if line.startswith(key):
                fields[key] = line[len(key) :].strip()
    try:
        keys = tuple(float(value) for value in fields["Sol:"].split())
        objective = float(fields["ofv:"])
        seed = int(fields["Seed:"])
    except KeyError as missing:
        raise RunError(f"solution file has no {missing.args[0]} line") from missing
    if not keys:
        raise RunError("solution file has an empty key vector")
    return keys, objective, seed


def parse_instrument_line(text: str) -> tuple[int, int, float]:
    """Parse the evaluation counters printed by the instrumented build.

    Args:
        text (str): Standard error of an instrumented run.

    Returns:
        tuple[int, int, float]: Completed evaluations, refused calls and first evaluation time.

    Raises:
        RunError: If the `RKO_INSTRUMENT` line is missing.
    """
    for line in text.splitlines():
        if line.startswith("RKO_INSTRUMENT "):
            values = dict(item.split("=", 1) for item in line.split()[1:])
            return (
                int(values["evaluations"]),
                int(values["refused"]),
                float(values["first_evaluation_seconds"]),
            )
    raise RunError("instrumented run printed no RKO_INSTRUMENT line")


def parse_result_row(text: str) -> tuple[float, float]:
    """Return the best upstream objective and best-time from `Results_RKO.csv`.

    Args:
        text (str): Full text of the tab-separated results file.

    Returns:
        tuple[float, float]: Best objective and time to the best solution, in seconds.

    Raises:
        RunError: If the file has no data row.
    """
    rows = [line.split("\t") for line in text.splitlines()[1:] if line.strip()]
    if not rows:
        raise RunError("results file has no data row")
    row = rows[-1]
    return float(row[-4]), float(row[-2])


def _parse_bench_output(stdout: str, code: int, usage: ResourceUsage) -> BenchRun:
    """Parse the two result lines printed by a benchmark binary.

    Args:
        stdout (str): Standard output of the benchmark.
        code (int): Exit status of the process.
        usage (ResourceUsage): Resources of the process.

    Returns:
        BenchRun: The parsed run.

    Raises:
        RunError: If either result line is missing or is not valid JSON.
    """
    result_line, summary_line = _bench_lines(stdout)
    result = json.loads(result_line.removeprefix("RKO_BENCH_RESULT "))
    summary = json.loads(summary_line)
    return BenchRun(
        exit_code=code,
        usage=usage,
        keys=tuple(float(value) for value in result["keys"]),
        objective=float(result["objective"]),
        evaluations=int(summary["evaluations"]),
        workers=int(summary["workers"]),
        stops=tuple(summary["stops"]),
    )


def _bench_lines(stdout: str) -> tuple[str, str]:
    """Locate the result line and the summary line in a benchmark's standard output.

    Args:
        stdout (str): Standard output of the benchmark.

    Returns:
        tuple[str, str]: The `RKO_BENCH_RESULT` line and the JSON summary line.

    Raises:
        RunError: If either line is missing.
    """
    lines = stdout.splitlines()
    result_line = next((line for line in lines if line.startswith("RKO_BENCH_RESULT ")), None)
    summary_line = next((line for line in lines if line.startswith('{"algorithms"')), None)
    if result_line is None or summary_line is None:
        raise RunError("benchmark printed no RKO_BENCH_RESULT or summary line")
    return result_line, summary_line
