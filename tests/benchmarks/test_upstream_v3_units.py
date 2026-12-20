"""Deterministic contract tests for the upstream RKO C++ 3.0 reference adapter.

Objective:
- Pin the behaviour that does not need the private archive: digest and member checks, the
  independent decoders on hand-computed instances, the parsers of upstream and engine outputs,
  the preregistered decision rule and the report rendering.

Technical approach:
- Use tiny constructed instances and synthetic output text, so every expected value can be
  computed by hand and no compiler or network access is needed.

Flow (pseudocode):
1. Check archive verification and unsafe member names on temporary zip files.
2. Check the independent TSP and KP decoders and objectives on small instances.
3. Check the output parsers and the protocol validation.
4. Check the decision rule, pair ratios and the rendered LaTeX fragments.

Important criteria:
- A mismatched digest must raise before any extraction.
- A reported objective that differs from the recomputed one must be flagged, not accepted.

Inputs/Outputs:
- Input: temporary files and constructed instances.
- Output: assertions on verdicts, parsed values, decisions and LaTeX fragments.
"""

import hashlib
import pytest
import subprocess
import sys
import zipfile
from benchmarks.upstream_v3 import adapter
from benchmarks.upstream_v3.analysis import decide
from benchmarks.upstream_v3.analysis import paired_quality_ratio
from benchmarks.upstream_v3.analysis import read_raw
from benchmarks.upstream_v3.analysis import write_analysis
from benchmarks.upstream_v3.archive import EXPECTED_SHA256
from benchmarks.upstream_v3.archive import ArchiveError
from benchmarks.upstream_v3.archive import extract_program
from benchmarks.upstream_v3.archive import sha256_file
from benchmarks.upstream_v3.archive import verify_archive
from benchmarks.upstream_v3.build import build_upstream
from benchmarks.upstream_v3.protocol import ARMS
from benchmarks.upstream_v3.protocol import Protocol
from benchmarks.upstream_v3.protocol import arm_position
from benchmarks.upstream_v3.report import escape
from benchmarks.upstream_v3.report import gaps_table
from benchmarks.upstream_v3.report import render_document
from benchmarks.upstream_v3.verify import KnapsackData
from benchmarks.upstream_v3.verify import decode_cheapest_insertion
from benchmarks.upstream_v3.verify import decode_key_order
from benchmarks.upstream_v3.verify import distance_matrix
from benchmarks.upstream_v3.verify import parse_knapsack
from benchmarks.upstream_v3.verify import parse_tsplib_coordinates
from benchmarks.upstream_v3.verify import tour_length
from benchmarks.upstream_v3.verify import verify_kp_engine
from benchmarks.upstream_v3.verify import verify_kp_upstream
from benchmarks.upstream_v3.verify import verify_tsp_cheapest_insertion
from benchmarks.upstream_v3.verify import verify_tsp_key_order
from pathlib import Path

SQUARE = [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)]


def _linux_with_gnu_time() -> bool:
    """Tell whether this host can run the measured upstream pipeline.

    Returns:
        bool: True on Linux when `/usr/bin/time` is GNU time.
    """
    if sys.platform != "linux" or not Path("/usr/bin/time").is_file():
        return False
    version = subprocess.run(
        ["/usr/bin/time", "--version"], capture_output=True, text=True, check=False
    )
    return "GNU" in version.stdout + version.stderr


def _zip(path: Path, members: dict[str, str]) -> Path:
    """Write a zip archive with the given text members.

    Args:
        path (Path): Destination zip file.
        members (dict[str, str]): Member name to text content.

    Returns:
        Path: The written archive.
    """
    with zipfile.ZipFile(path, "w") as bundle:
        for name, text in members.items():
            bundle.writestr(name, text)
    return path


def test_digest_mismatch_raises_before_extraction(tmp_path: Path) -> None:
    """A wrong digest is refused and nothing is extracted."""
    archive = _zip(tmp_path / "a.zip", {"Program/config/x.txt": "x"})
    with pytest.raises(ArchiveError, match="SHA-256 mismatch"):
        verify_archive(archive, "0" * 64)
    assert not (tmp_path / "out").exists()


def test_missing_archive_is_reported(tmp_path: Path) -> None:
    """A missing archive raises a clear error."""
    with pytest.raises(ArchiveError, match="not found"):
        verify_archive(tmp_path / "absent.zip")


def test_extraction_returns_program_folder_for_matching_digest(tmp_path: Path) -> None:
    """A matching archive is extracted and its Program folder is returned."""
    archive = _zip(tmp_path / "a.zip", {"Program/src/main/main.cpp": "int main(){}"})
    digest = sha256_file(archive)
    program = extract_program(archive, tmp_path / "out", expected=digest)
    assert program == tmp_path / "out" / "Program"
    assert (program / "src" / "main" / "main.cpp").read_text(encoding="utf-8") == "int main(){}"


def test_extraction_rejects_parent_directory_members(tmp_path: Path) -> None:
    """Members that escape the destination are refused before writing."""
    archive = _zip(tmp_path / "a.zip", {"Program/../escape.txt": "x", "Program/ok.txt": "y"})
    with pytest.raises(ArchiveError, match="unsafe"):
        extract_program(archive, tmp_path / "out", expected=sha256_file(archive))
    assert not (tmp_path / "escape.txt").exists()


def test_extraction_refuses_non_empty_destination(tmp_path: Path) -> None:
    """Extraction never mixes with existing files."""
    archive = _zip(tmp_path / "a.zip", {"Program/ok.txt": "y"})
    destination = tmp_path / "out"
    destination.mkdir()
    (destination / "old.txt").write_text("old", encoding="utf-8")
    with pytest.raises(ArchiveError, match="not empty"):
        extract_program(archive, destination, expected=sha256_file(archive))


def test_repository_decoder_control_requires_the_instrumented_build(tmp_path: Path) -> None:
    """The decoder-matched control is refused without the instrumentation patch."""
    with pytest.raises(ValueError, match="instrumented"):
        build_upstream(
            tmp_path,
            tmp_path / "scratch",
            "ProblemTSP",
            instrumented=False,
            repository_decoder=True,
        )


def test_pinned_digest_is_a_sha256() -> None:
    """The pinned digest is a 64-character lowercase hexadecimal string."""
    assert len(EXPECTED_SHA256) == 64
    assert set(EXPECTED_SHA256) <= set("0123456789abcdef")
    assert hashlib.sha256(b"").hexdigest() != EXPECTED_SHA256


def test_rounded_distance_matrix_matches_tsplib_rounding() -> None:
    """Distances round to the nearest integer with halves upwards."""
    matrix = distance_matrix([(0.0, 0.0), (3.0, 4.0), (0.0, 1.0)])
    assert matrix[0][1] == 5
    assert matrix[0][2] == 1
    assert matrix[1][1] == 0


def test_tsplib_coordinates_stop_at_eof() -> None:
    """Coordinates are read from NODE_COORD_SECTION up to EOF and nothing after it."""
    text = "NAME: t\nNODE_COORD_SECTION\n1 0 0\n2 3 4\nEOF\n9 9 9\n"
    assert parse_tsplib_coordinates(text) == [(0.0, 0.0), (3.0, 4.0)]


def test_tsplib_without_section_is_rejected() -> None:
    """A file without NODE_COORD_SECTION is an error."""
    with pytest.raises(ValueError, match="NODE_COORD_SECTION"):
        parse_tsplib_coordinates("NAME: t\n")


def test_key_order_decoder_sorts_by_key_then_index() -> None:
    """Cities are visited in increasing key order, ties broken by index."""
    assert decode_key_order((0.5, 0.1, 0.5, 0.0)) == [3, 1, 0, 2]


def test_cheapest_insertion_on_square_is_optimal() -> None:
    """Cheapest insertion finds the perimeter of the square and reports its length."""
    matrix = distance_matrix(SQUARE)
    tour = decode_cheapest_insertion((0.1, 0.2, 0.3, 0.4), matrix)
    assert sorted(tour) == [0, 1, 2, 3]
    assert tour_length(tour, matrix) == 40


def test_cheapest_insertion_needs_three_cities() -> None:
    """The upstream decoder rejects instances with fewer than three cities."""
    with pytest.raises(ValueError, match="three"):
        decode_cheapest_insertion((0.1, 0.2), distance_matrix(SQUARE[:2]))


def test_tsp_verdict_flags_a_wrong_reported_objective() -> None:
    """An inconsistent reported objective is marked, not accepted."""
    matrix = distance_matrix(SQUARE)
    good = verify_tsp_cheapest_insertion((0.1, 0.2, 0.3, 0.4), 40.0, matrix)
    bad = verify_tsp_cheapest_insertion((0.1, 0.2, 0.3, 0.4), 41.0, matrix)
    assert good.feasible and good.consistent and good.value == 40.0
    assert bad.feasible and not bad.consistent


def test_repository_tsp_verdict_uses_key_order() -> None:
    """The repository verdict decodes by key order, which differs from insertion."""
    matrix = distance_matrix(SQUARE)
    verdict = verify_tsp_key_order((0.0, 0.3, 0.1, 0.2), 40.0, matrix)
    assert verdict.feasible
    assert verdict.recomputed == tour_length(decode_key_order((0.0, 0.3, 0.1, 0.2)), matrix)


KP = KnapsackData(profits=(10, 6, 4), weights=(5, 4, 3), capacity=8)


def test_knapsack_parser_reads_header_then_pairs() -> None:
    """The shared text layout yields profits, weights and capacity."""
    assert parse_knapsack("3 8\n10 5\n6 4\n4 3\n") == KP


def test_knapsack_parser_rejects_truncated_input() -> None:
    """A missing item pair is an error rather than a silent truncation."""
    with pytest.raises(ValueError, match="expected"):
        parse_knapsack("3 8\n10 5\n6 4\n")


def test_upstream_kp_objective_adds_penalties_when_infeasible() -> None:
    """Feasible selections cost minus their profit; infeasible ones add the penalties."""
    feasible = verify_kp_upstream((0.9, 0.1, 0.9), -14.0, KP)
    assert feasible.feasible and feasible.consistent and feasible.value == 14.0
    infeasible = verify_kp_upstream((0.9, 0.9, 0.9), 0.0, KP)
    penalty = (10 + 6 + 4 + 1) + (12 - 8)
    assert not infeasible.feasible
    assert infeasible.recomputed == -20 + penalty
    assert not infeasible.consistent


def test_engine_kp_objective_uses_repository_penalty() -> None:
    """The repository objective adds 100000 per unit of excess weight."""
    verdict = verify_kp_engine((0.9, 0.9, 0.9), -200000.0 + 20, KP)
    assert not verdict.feasible
    assert verdict.recomputed == 100000 * 4 - 20
    assert verdict.consistent is False


def test_parse_solution_file_reads_keys_objective_and_seed() -> None:
    """The upstream solution file yields full-precision keys, the objective and the seed."""
    text = (
        "\n\nInstance: x\nRKO: BRKGA | \nSeed: 42\nBest MH: BRKGA\nSol: 0.5 0.25\nofv: 7.000000\n"
    )
    keys, objective, seed = adapter.parse_solution_file(text)
    assert keys == (0.5, 0.25)
    assert objective == 7.0
    assert seed == 42


def test_parse_solution_file_rejects_missing_objective() -> None:
    """A solution file without an objective line is an error."""
    with pytest.raises(adapter.RunError, match="ofv"):
        adapter.parse_solution_file("Sol: 0.5\nSeed: 1\n")


def test_parse_instrument_line_reads_counters() -> None:
    """The instrumentation line yields completed evaluations, refusals and first-call time."""
    line = (
        "RKO_INSTRUMENT evaluations=20000 refused=40 budget=20000 first_evaluation_seconds=0.000289"
    )
    text = f"noise\n{line}\n"
    assert adapter.parse_instrument_line(text) == (20000, 40, 0.000289)


def test_parse_instrument_line_requires_the_line() -> None:
    """An instrumented run without its counter line is an error, not zero evaluations."""
    with pytest.raises(adapter.RunError, match="RKO_INSTRUMENT"):
        adapter.parse_instrument_line("no counters here\n")


def test_parse_result_row_reads_best_objective_and_time() -> None:
    """The result row exposes the best objective and time to the best solution."""
    header = (
        "instance\tmetaheuristics\tseed\truns\tofv of each run...\tbest ofv\taverage ofv\t"
        "best time\ttotal time"
    )
    row = "x\tBRKGA | \t7\t1\t7542.0\t7542.0\t7542.0\t0.015\t2.018"
    assert adapter.parse_result_row(f"{header}\n{row}\n") == (7542.0, 0.015)


def test_bench_output_parser_reads_both_result_lines() -> None:
    """The repository benchmark JSON lines yield keys, objective, evaluations and workers."""
    stdout = (
        'RKO_BENCH_RESULT {"keys":[0.25,0.5],"objective":-3.0}\n'
        '{"algorithms":"BRKGA","seed":1,"cost":-3,"evaluations":8,"elapsed":0.1,'
        '"workers":2,"stops":["max_evaluations","max_evaluations"]}\n'
    )
    usage = adapter.ResourceUsage(0.2, 0.1, 0.0, 1000, float("nan"), float("nan"))
    run = adapter._parse_bench_output(stdout, 0, usage)
    assert run.keys == (0.25, 0.5)
    assert run.objective == -3.0
    assert run.evaluations == 8
    assert run.workers == 2


def test_bench_output_parser_requires_both_lines() -> None:
    """Missing result lines raise instead of returning a partial run."""
    usage = adapter.ResourceUsage(0.0, 0.0, 0.0, 0, float("nan"), float("nan"))
    with pytest.raises(adapter.RunError, match="no RKO_BENCH_RESULT"):
        adapter._parse_bench_output("nothing\n", 0, usage)


def test_write_config_writes_one_worker_per_algorithm(tmp_path: Path) -> None:
    """The configuration lists one worker per algorithm and a positive explicit seed."""
    program_config = tmp_path / "config"
    program_config.mkdir()
    for name in adapter.PARAMETER_FILES:
        (program_config / name).write_text("", encoding="utf-8")
    folder = tmp_path / "run"
    adapter.write_config(folder, program_config, ("BRKGA", "SA"), 9)
    text = (folder / "config_tests.conf").read_text(encoding="utf-8")
    assert "BRKGA 1\nSA 1\n" in text
    assert "seed 9\n" in text
    assert "qtableSave 0" in text and "credit 0" in text


def test_write_config_rejects_seed_zero(tmp_path: Path) -> None:
    """Seed zero would make upstream read the clock, so it is refused."""
    program_config = tmp_path / "config"
    program_config.mkdir()
    with pytest.raises(ValueError, match="seed 0"):
        adapter.write_config(tmp_path / "run", program_config, ("BRKGA",), 0)


def test_protocol_rejects_budgets_not_divisible_by_workers() -> None:
    """Every budget must split evenly among the workers so the per-search limit is exact."""
    with pytest.raises(ValueError, match="divide evenly"):
        Protocol(budgets=(1001,), final_budget=1001)


def test_protocol_rejects_final_budget_outside_grid() -> None:
    """The decision budget must be one of the grid budgets."""
    with pytest.raises(ValueError, match="final_budget"):
        Protocol(budgets=(1000,), final_budget=2000)


def test_protocol_defaults_match_the_preregistration() -> None:
    """The defaults are the preregistered values: ten seeds, four workers, 2 s, 1 % margin."""
    protocol = Protocol()
    assert len(protocol.seeds) == 10
    assert len(protocol.algorithms) == 4
    assert protocol.final_budget in protocol.budgets
    assert protocol.seconds == 2
    assert protocol.margin == 0.01


def test_arm_order_rotates_so_each_arm_leads_equally() -> None:
    """Over as many consecutive seeds as arms, every arm leads exactly once."""
    leaders = [arm_position(seed, ARMS)[0] for seed in range(1, len(ARMS) + 1)]
    assert sorted(leaders) == sorted(ARMS)
    assert arm_position(1, ARMS) == ARMS[1:] + ARMS[:1]


def test_paired_ratio_is_above_one_when_the_arm_is_better() -> None:
    """Shorter tours and higher profits both give ratios above one for a better arm."""
    assert paired_quality_ratio("tsp", 90.0, 100.0) > 1.0
    assert paired_quality_ratio("kp", 110.0, 100.0) > 1.0
    assert paired_quality_ratio("tsp", 110.0, 100.0) < 1.0


def test_paired_ratio_rejects_non_positive_quality() -> None:
    """A zero quality makes the ratio undefined and is refused."""
    with pytest.raises(ValueError, match="positive"):
        paired_quality_ratio("kp", 0.0, 1.0)


def test_decision_is_superior_only_with_bound_above_one_and_significance() -> None:
    """A consistent win across all pairs is superior; a mixed result is inconclusive."""
    protocol = Protocol(bootstrap_samples=500)
    superior = decide([1.05] * 10, protocol)
    assert superior["decision"] == "superior"
    assert superior["sign_p"] < 0.05
    mixed = decide([1.02, 0.98] * 5, protocol)
    assert mixed["decision"] in ("non-inferior", "inconclusive")
    assert mixed["sign_p"] == 1.0


def test_decision_marks_clear_inferiority() -> None:
    """A consistently worse arm beyond the margin is labelled inferior."""
    protocol = Protocol(bootstrap_samples=500)
    assert decide([0.9] * 10, protocol)["decision"] == "inferior"


def test_decision_needs_pairs() -> None:
    """An empty set of pairs cannot be decided."""
    with pytest.raises(ValueError, match="no paired"):
        decide([], Protocol())


def _raw_row(**overrides: object) -> dict[str, object]:
    """Build a raw CSV row with valid defaults for analysis tests.

    Args:
        **overrides (object): Field values replacing the defaults.

    Returns:
        dict[str, object]: One raw row restored to analysis types.
    """
    row: dict[str, object] = {
        "family": "tsp",
        "instance": "berlin52",
        "size": 52,
        "regime": "fixed_work",
        "budget": 20000,
        "seed": 1,
        "arm": "upstream_v3",
        "position": 0,
        "exit_code": 0,
        "wall_seconds": 1.0,
        "user_seconds": 1.0,
        "system_seconds": 0.0,
        "max_rss_kib": 1024,
        "host_busy": 0.5,
        "external_load": 0.0,
        "clean": True,
        "evaluations": 20000,
        "refused": 0,
        "first_evaluation_seconds": 0.001,
        "objective": 100.0,
        "quality": 100.0,
        "feasible": True,
        "recomputed": 100.0,
        "consistent": True,
        "binary_sha256": "abc",
    }
    row.update(overrides)
    return row


def test_read_raw_restores_types_and_rejects_bad_booleans(tmp_path: Path) -> None:
    """Raw CSV cells come back as integers, floats and booleans; a bad boolean is refused."""
    import csv
    from benchmarks.upstream_v3.protocol import RAW_FIELDS

    path = tmp_path / "raw.csv"
    row = {name: "" for name in RAW_FIELDS}
    row.update(
        family="kp",
        instance="kp50",
        size=50,
        regime="equal_time",
        budget="",
        seed=3,
        arm="rko_main",
        position=1,
        exit_code=0,
        wall_seconds="2.0",
        user_seconds="1",
        system_seconds="0",
        max_rss_kib=10,
        host_busy="0.5",
        evaluations="",
        refused="",
        first_evaluation_seconds="",
        objective="-5",
        quality="5",
        feasible="True",
        recomputed="-5",
        consistent="True",
        clean="True",
        binary_sha256="x",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerow(row)
    restored = read_raw(path)[0]
    assert restored["seed"] == 3 and restored["feasible"] is True and restored["budget"] == ""
    assert restored["quality"] == 5.0
    row["feasible"] = "yes"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="boolean"):
        read_raw(path)


def test_write_analysis_reproduces_summary_from_raw(tmp_path: Path) -> None:
    """Summaries are rebuilt from the raw CSV alone, and exclusions are counted."""
    import csv
    from benchmarks.upstream_v3.protocol import RAW_FIELDS

    rows = []
    for seed in range(1, 11):
        rows.append(_raw_row(seed=seed, arm="upstream_v3", quality=100.0))
        rows.append(_raw_row(seed=seed, arm="rko_main", quality=99.0 - seed * 0.01))
    rows.append(_raw_row(seed=11, arm="rko_main", quality=90.0, feasible=False))
    rows.append(_raw_row(seed=11, arm="upstream_v3", quality=100.0))
    with (tmp_path / "raw.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for item in rows:
            writer.writerow({name: item.get(name, "") for name in RAW_FIELDS})
    write_analysis(tmp_path, Protocol(bootstrap_samples=200))
    import json

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    decision = summary["decisions"]["rko_main|upstream_v3|fixed_work|tsp"]
    assert decision["pairs"] == 10
    assert decision["decision"] == "superior"
    assert summary["exclusions"]["rko_main|upstream_v3|fixed_work|tsp"] == 1
    assert (tmp_path / "convergence.csv").read_text(encoding="utf-8").splitlines()[0] == (
        "family,arm,budget,mean_normalized,n"
    )


def test_escape_covers_latex_specials() -> None:
    """Special characters of manifest values are escaped for LaTeX."""
    assert escape("a_b & 50%") == r"a\_b \& 50\%"
    assert escape("{x}#") == r"\{x\}\#"


def test_gap_table_lists_unsupported_families() -> None:
    """MDKP and QAP appear as explicit gaps, not as silent omissions."""
    table = gaps_table()
    assert "MDKP" in table and "QAP" in table


def test_report_renders_from_a_results_folder(tmp_path: Path) -> None:
    """A complete results folder renders a LaTeX document containing the decision table."""
    import csv
    import json
    from benchmarks.upstream_v3.protocol import RAW_FIELDS

    rows = []
    for family, instance in (("tsp", "berlin52"), ("kp", "kp50")):
        for seed in range(1, 4):
            for arm, quality in (
                ("upstream_v3", 100.0),
                ("rko_main", 100.0 + seed),
                ("rko_v2_cpp", 99.0),
            ):
                rows.append(
                    _raw_row(family=family, instance=instance, seed=seed, arm=arm, quality=quality)
                )
    with (tmp_path / "raw.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for item in rows:
            writer.writerow({name: item.get(name, "") for name in RAW_FIELDS})
    protocol = Protocol(
        seeds=(1, 2, 3), budgets=(20000,), final_budget=20000, bootstrap_samples=100
    )
    write_analysis(tmp_path, protocol)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "repository_commit": "abc",
                "archive": {"sha256": "f" * 64},
                "protocol": {"final_budget": 20000},
                "builds": {
                    "ProblemTSP": {"compiler": "g++ 15", "binary_sha256": "1", "patch_sha256": "2"}
                },
                "repository_binaries": {"rko_main": "3"},
                "host": {"cpu": "Test CPU", "logical_cpus": 6},
            }
        ),
        encoding="utf-8",
    )
    document = render_document(tmp_path)
    assert document.startswith(r"\documentclass")
    assert r"\begin{tabular}" in document and r"\end{document}" in document
    assert "repository (Rust)" in document
    assert "MDKP" in document


def test_loaded_runs_are_inadmissible_even_when_the_solution_verifies() -> None:
    """An equal-time run over the host-load limit is excluded from every pair."""
    from benchmarks.upstream_v3.analysis import is_valid as _valid

    assert _valid(_raw_row(regime="equal_time", budget="", clean=True)) is True
    assert _valid(_raw_row(regime="equal_time", budget="", clean=False)) is False


@pytest.mark.skipif(not _linux_with_gnu_time(), reason="needs Linux with GNU time")
def test_relative_binary_paths_are_resolved_before_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative binary path is resolved against the caller's folder, not the run folder."""
    script = tmp_path / "fake_bench"
    script.write_text(
        "#!/bin/sh\n"
        'echo \'RKO_BENCH_RESULT {"keys":[0.5],"objective":1.0}\'\n'
        'echo \'{"algorithms":"BRKGA","seed":1,"cost":1,"evaluations":4,"elapsed":0.1,'
        '"workers":1,"stops":["max_evaluations"]}\'\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    (tmp_path / "inst.txt").write_text("1\n0 0\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    request = adapter.BenchRequest(Path("fake_bench"), Path("inst.txt"), "tsp", 1.0, 1, ("BRKGA",))
    run = adapter.run_bench(request, tmp_path / "runs" / "r1")
    assert run.objective == 1.0
    assert run.evaluations == 4
    assert 0 < run.usage.max_rss_kib < 200_000


def test_peak_memory_is_read_from_gnu_time_record(tmp_path: Path) -> None:
    """Peak memory comes from the GNU time record; a missing or malformed record is an error."""
    record = tmp_path / "peak.txt"
    record.write_text("12345\n", encoding="utf-8")
    assert adapter._peak_kib(record) == 12345
    record.write_text("not a number\n", encoding="utf-8")
    with pytest.raises(adapter.RunError, match="malformed"):
        adapter._peak_kib(record)
    with pytest.raises(adapter.RunError, match="no peak"):
        adapter._peak_kib(tmp_path / "absent.txt")
