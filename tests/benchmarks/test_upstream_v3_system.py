"""System tests of the upstream RKO C++ 3.0 reference against the real binaries.

Objective:
- Exercise the reference end to end: the archive is verified, the instrumented build is compiled,
  global and per-search evaluation budgets are exact, cancellation by time limit returns promptly,
  returned solutions verify independently, and a single-worker seeded run is reproduced.

Technical approach:
- A session-scoped fixture builds the instrumented TSP binary once from the owner's archive, in a
  temporary folder. The repository binaries are used from `target/release`, so they must be built.
- Every test is skipped unless `RKO_V3_ARCHIVE` names the archive and the binaries exist, so CI
  and machines without the private archive run only the unit tests.

Flow (pseudocode):
1. Skip unless the archive and the repository binaries are available.
2. Build the instrumented TSP binary once for the session.
3. Run each scenario and assert its budget, time or verification outcome.

Important criteria:
- Budget checks are exact equalities on the counted evaluations, not bounds.
- Reproducibility is checked with one worker, where the search has no cross-worker timing.

Inputs/Outputs:
- Input: `RKO_V3_ARCHIVE` environment variable and the repository's release binaries.
- Output: assertions on counts, verdicts and reproducibility.
"""

import os
import pytest
import sys
from benchmarks.upstream_v3 import adapter
from benchmarks.upstream_v3.archive import extract_program
from benchmarks.upstream_v3.archive import verify_archive
from benchmarks.upstream_v3.build import Build
from benchmarks.upstream_v3.build import build_upstream
from benchmarks.upstream_v3.instances import prepare_tsp
from benchmarks.upstream_v3.verify import distance_matrix
from benchmarks.upstream_v3.verify import parse_tsplib_coordinates
from benchmarks.upstream_v3.verify import verify_tsp_cheapest_insertion
from benchmarks.upstream_v3.verify import verify_tsp_key_order
from pathlib import Path

UpstreamPair = tuple[Path, Build]
BerlinData = tuple[Path, Path, list[list[int]]]
REPOSITORY = Path(__file__).resolve().parents[2]
ARCHIVE = os.environ.get("RKO_V3_ARCHIVE")
BENCH = REPOSITORY / "target" / "release" / "rko_bench"
ALGORITHMS = ("BRKGA", "SA", "ILS", "VNS")

pytestmark = pytest.mark.skipif(
    not ARCHIVE
    or not Path(ARCHIVE).is_file()
    or not BENCH.is_file()
    or sys.platform != "linux"
    or not Path("/usr/bin/time").is_file(),
    reason="needs RKO_V3_ARCHIVE, target/release/rko_bench, Linux and GNU time",
)


@pytest.fixture(scope="session")
def upstream(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Build]:
    """Verify and extract the archive, then build the instrumented TSP binary once.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Session-scoped temporary folders.

    Returns:
        tuple[Path, Build]: Upstream `Program/` folder and the instrumented TSP build.
    """
    root = tmp_path_factory.mktemp("upstream")
    archive = Path(ARCHIVE)
    verify_archive(archive)
    program = extract_program(archive, root / "archive")
    build = build_upstream(program, root / "instrumented", "ProblemTSP", instrumented=True)
    return program, build


@pytest.fixture(scope="session")
def berlin(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, list[list[int]]]:
    """Fetch the verified berlin52 instance and its repository text file.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Session-scoped temporary folders.

    Returns:
        tuple[Path, Path, list[list[int]]]: Upstream file, engine file and distance matrix.
    """
    spec = prepare_tsp("berlin52", tmp_path_factory.mktemp("cache"))
    matrix = distance_matrix(
        parse_tsplib_coordinates(spec.upstream_path.read_text(encoding="utf-8"))
    )
    return spec.upstream_path, spec.engine_path, matrix


def test_global_budget_is_exact_and_refusals_follow(
    upstream: UpstreamPair, berlin: BerlinData, tmp_path: Path
) -> None:
    """Upstream completes exactly the global budget and refuses the calls after it."""
    program, build = upstream
    request = adapter.UpstreamRequest(build, program / "config", berlin[0], 60, 5, ALGORITHMS, 3000)
    run = adapter.run_upstream(request, tmp_path / "budget")
    assert run.evaluations == 3000
    assert run.refused is not None and run.refused > 0
    assert run.exit_code == 0
    assert run.usage.wall_seconds < 60


def test_budget_requires_the_instrumented_build(
    upstream: UpstreamPair, berlin: BerlinData, tmp_path: Path
) -> None:
    """A budget on the pristine build is refused rather than silently ignored."""
    program, build = upstream
    pristine = Build(build.binary, "pristine", "ProblemTSP", "", (), build.binary_sha256, None)
    request = adapter.UpstreamRequest(pristine, program / "config", berlin[0], 2, 5, ALGORITHMS, 10)
    with pytest.raises(ValueError, match="instrumented"):
        adapter.run_upstream(request, tmp_path / "x")


def test_upstream_solution_verifies_independently(
    upstream: UpstreamPair, berlin: BerlinData, tmp_path: Path
) -> None:
    """The keys returned by upstream decode to the reported tour length in Python."""
    program, build = upstream
    request = adapter.UpstreamRequest(build, program / "config", berlin[0], 2, 7, ALGORITHMS)
    run = adapter.run_upstream(request, tmp_path / "verify")
    verdict = verify_tsp_cheapest_insertion(run.keys, run.objective, berlin[2])
    assert verdict.feasible
    assert verdict.consistent, (verdict.recomputed, verdict.reported)


def test_repository_solution_verifies_independently(berlin: BerlinData, tmp_path: Path) -> None:
    """The repository binary's keys decode, by key order, to the reported tour length."""
    request = adapter.BenchRequest(BENCH, berlin[1], "tsp", 2.0, 7, ALGORITHMS)
    run = adapter.run_bench(request, tmp_path / "bench")
    verdict = verify_tsp_key_order(run.keys, run.objective, berlin[2])
    assert verdict.feasible
    assert verdict.consistent, (verdict.recomputed, run.objective)


def test_repository_per_search_budget_sums_exactly(berlin: BerlinData, tmp_path: Path) -> None:
    """Each worker stops at its own budget, so the total is workers times the per-search limit."""
    request = adapter.BenchRequest(BENCH, berlin[1], "tsp", 60.0, 7, ALGORITHMS, 1000)
    run = adapter.run_bench(request, tmp_path / "nested")
    assert run.workers == len(ALGORITHMS)
    assert run.evaluations == 1000 * len(ALGORITHMS)
    assert set(run.stops) == {"max_evaluations"}


def test_time_limit_cancels_the_search_promptly(berlin: BerlinData, tmp_path: Path) -> None:
    """A one-second limit ends the repository search within a small margin of that limit."""
    request = adapter.BenchRequest(BENCH, berlin[1], "tsp", 1.0, 7, ALGORITHMS)
    run = adapter.run_bench(request, tmp_path / "cancel")
    assert run.exit_code == 0
    assert run.usage.wall_seconds < 3.0


@pytest.fixture(scope="session")
def repository_build(upstream: UpstreamPair, tmp_path_factory: pytest.TempPathFactory) -> Build:
    """Build the decoder-matched control: upstream search with the repository decoder.

    Args:
        upstream (tuple[Path, Build]): Upstream `Program/` folder and native build.
        tmp_path_factory (pytest.TempPathFactory): Session-scoped temporary folders.

    Returns:
        Build: The instrumented TSP build with `RKO_DECODER_REPOSITORY`.
    """
    program, _ = upstream
    return build_upstream(
        program,
        tmp_path_factory.mktemp("repository") / "build",
        "ProblemTSP",
        instrumented=True,
        repository_decoder=True,
    )


def test_repository_decoder_control_verifies_with_key_order(
    upstream: UpstreamPair, repository_build: Build, berlin: BerlinData, tmp_path: Path
) -> None:
    """The decoder-matched control returns keys whose key-order length is the reported objective."""
    program, _ = upstream
    request = adapter.UpstreamRequest(
        repository_build, program / "config", berlin[0], 60, 7, ALGORITHMS, 3000
    )
    run = adapter.run_upstream(request, tmp_path / "control")
    assert run.evaluations == 3000
    verdict = verify_tsp_key_order(run.keys, run.objective, berlin[2])
    assert verdict.feasible
    assert verdict.consistent, (verdict.recomputed, run.objective)


def test_single_worker_seeded_run_is_reproducible(
    upstream: UpstreamPair, berlin: BerlinData, tmp_path: Path
) -> None:
    """Two single-worker runs with the same seed and budget return identical keys and objective."""
    program, build = upstream
    request = adapter.UpstreamRequest(build, program / "config", berlin[0], 60, 9, ("BRKGA",), 2000)
    first = adapter.run_upstream(request, tmp_path / "r1")
    second = adapter.run_upstream(request, tmp_path / "r2")
    assert first.objective == second.objective
    assert first.keys == second.keys
