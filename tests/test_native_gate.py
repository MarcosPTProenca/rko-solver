"""Tests for the #115 native multi-family non-inferiority promotion gate.

Objective:
- Verify family selection, the bootstrap, margin and Holm rules, and that the end-to-end command
  passes identical arms, fails a degraded candidate and aborts on any untrusted run.

Technical approach:
- Compiles `benchmarks/gate` and `benchmarks/paper_set` once per module into temporary target
  directories and runs `benchmarks.gate.run.main` with small fixed budgets.
- Tampered candidates are small scripts that run the real binary and alter its JSON document.
- The public-family path uses a locally written instance pinned by its own digest, so no download
  is needed.

Flow (pseudocode):
1. Check the statistics on constructed differences.
2. Run the gate with identical arms, a degraded arm and tampered arms.
3. Run it on a local `paper-tsp` instance.

Important criteria:
- Zero network calls; zero dependency on the retired Python `rko_solver`.

Inputs/Outputs:
- Input: repository root and temporary directories.
- Output: pytest assertions.
"""

from __future__ import annotations

import hashlib
import json
import pytest
import subprocess
import sys
from benchmarks.gate import run
from benchmarks.gate import solvers
from benchmarks.gate.non_inferiority import ALL_FAMILIES
from benchmarks.gate.non_inferiority import DEFAULT_FAMILIES
from benchmarks.gate.non_inferiority import evaluate_non_inferiority
from benchmarks.gate.non_inferiority import freeze_margin
from benchmarks.gate.non_inferiority import resolve_families
from benchmarks.paper_set import catalog
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _build(tmp_path_factory: pytest.TempPathFactory, crate: str, name: str) -> Path:
    """Compile a standalone benchmark crate into an isolated target directory.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Pytest temporary directory factory.
        crate (str): Directory under `benchmarks/`.
        name (str): Binary name.

    Returns:
        Path: Compiled executable.
    """
    target = tmp_path_factory.mktemp(name)
    manifest = str(ROOT / "benchmarks" / crate / "Cargo.toml")
    done = subprocess.run(
        ["cargo", "build", "--locked", "--manifest-path", manifest, "--target-dir", str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return target / "debug" / name


@pytest.fixture(scope="module")
def gate_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile `rko-gate` once per module.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Pytest temporary directory factory.

    Returns:
        Path: Compiled executable.
    """
    return _build(tmp_path_factory, "gate", "rko-gate")


def _tampered(directory: Path, binary: Path, statement: str) -> Path:
    """Write a candidate that alters the solve document of the real binary.

    Args:
        directory (Path): Where to write the script.
        binary (Path): Real `rko-gate`.
        statement (str): Python statement that modifies `document`.

    Returns:
        Path: Executable script.
    """
    script = directory / "rko-gate-tampered"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json\nimport subprocess\nimport sys\n"
        f"done = subprocess.run([{str(binary)!r}, *sys.argv[1:]], capture_output=True, text=True)\n"
        "document = json.loads(done.stdout)\n"
        f"{statement}\n"
        "print(json.dumps(document))\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _gate(tmp_path: Path, baseline: Path, candidate: Path, *extra: str) -> tuple[int, list]:
    """Run the gate command and read its rows.

    Args:
        tmp_path (Path): Test directory.
        baseline (Path): Baseline executable.
        candidate (Path): Candidate executable.
        *extra (str): Further arguments.

    Returns:
        tuple[int, list]: Exit status and JSONL rows.
    """
    output = tmp_path / "rows.jsonl"
    status = run.main(
        ["--baseline", str(baseline), "--candidate", str(candidate), "--output", str(output)]
        + list(extra)
    )
    return status, [json.loads(line) for line in output.read_text().splitlines()]


def test_family_selection_keeps_the_default() -> None:
    """Default stays knapsack and rastrigin; other families are opt-in and never repeated."""
    assert resolve_families(None) == DEFAULT_FAMILIES
    assert resolve_families("all") == ALL_FAMILIES
    assert resolve_families("tsp,paper-mdkp") == ("tsp", "paper-mdkp")
    for bad in ("knapsack,nonexistent", "tsp,tsp"):
        with pytest.raises(ValueError):
            resolve_families(bad)


def test_margin_uses_the_absolute_median_and_the_floor() -> None:
    """Negative and near-zero medians still give a positive margin."""
    assert freeze_margin([-200.0, -100.0, -300.0], 0.02, 0.05) == pytest.approx(4.0)
    assert freeze_margin([0.0, 0.0, 1e-9], 0.02, 0.05) == 0.05
    with pytest.raises(ValueError):
        freeze_margin([1.0], 0.02, 0.0)


def test_non_inferiority_passes_parity_and_fails_at_the_margin_or_above() -> None:
    """Identical arms pass, a difference equal to the margin fails, one family fails the gate."""
    margins = {"knapsack": 2.0, "tsp": 10.0}
    parity = {"knapsack": [0.0] * 15, "tsp": [0.0] * 15}
    assert evaluate_non_inferiority(parity, margins).passed
    verdict = evaluate_non_inferiority(parity | {"tsp": [10.0] * 15}, margins)
    assert not verdict.passed
    assert [item.passed for item in verdict.families] == [True, False]
    with pytest.raises(ValueError, match="positive margin"):
        evaluate_non_inferiority(parity, margins | {"tsp": 0.0})


def test_holm_stops_at_the_first_family_that_is_not_rejected() -> None:
    """A family after the first failure fails even when its p-value is under its own level."""
    noisy = [-1.0] * 14 + [13.5]
    margins = {"knapsack": 1.0, "tsp": 1.0, "qap": 1.0}
    alone = evaluate_non_inferiority({"tsp": noisy}, {"tsp": 1.0}, alpha=0.5).families[0]
    alpha = alone.p_value * 1.5
    assert evaluate_non_inferiority({"tsp": noisy}, {"tsp": 1.0}, alpha=alpha).passed
    verdict = evaluate_non_inferiority(
        {"knapsack": [0.0] * 15, "tsp": noisy, "qap": noisy}, margins, alpha=alpha
    )
    by_name = {item.family: item for item in verdict.families}
    assert by_name["knapsack"].passed
    assert not by_name["tsp"].passed
    assert not by_name["qap"].passed
    assert max(by_name["tsp"].p_value, by_name["qap"].p_value) <= max(
        by_name["tsp"].holm_threshold, by_name["qap"].holm_threshold
    )


def test_identical_arms_pass_every_family_with_margins_written_first(
    gate_binary: Path, tmp_path: Path
) -> None:
    """The null case passes on all seven families and qualifies with 15 instances."""
    status, rows = _gate(
        tmp_path, gate_binary, gate_binary, "--families", "all", "--evaluations", "100"
    )
    assert status == 0
    assert [row["type"] for row in rows[:3]] == ["plan", "margins", "pair"]
    assert rows[-1]["qualifying"] is True
    pairs = [row for row in rows if row["type"] == "pair"]
    assert len(pairs) == len(ALL_FAMILIES) * 15
    assert len({row["baseline"]["fingerprint"] for row in pairs}) == len(pairs)
    assert all(row["difference"] == 0.0 for row in pairs)


def test_degraded_candidate_fails_and_smoke_is_non_qualifying(
    gate_binary: Path, tmp_path: Path
) -> None:
    """A candidate reduced to random multistart fails with exit status 1."""
    status, rows = _gate(
        tmp_path,
        gate_binary,
        gate_binary,
        "--candidate-mode",
        "multistart",
        "--instances",
        "8",
        "--smoke",
        "--evaluations",
        "2000",
    )
    assert status == 1
    assert rows[-1]["passed"] is False
    assert rows[-1]["qualifying"] is False


def test_too_few_instances_are_refused_without_smoke(gate_binary: Path, tmp_path: Path) -> None:
    """The sample rule aborts before any trial."""
    status, rows = _gate(
        tmp_path, gate_binary, gate_binary, "--instances", "14", "--evaluations", "100"
    )
    assert status == 2
    assert [row["type"] for row in rows] == ["plan", "error"]


@pytest.mark.parametrize(
    "statement",
    [
        'document["evaluations"]["total"] -= 1',
        'document["fingerprint"] = "0" * 16',
        'document["best_cost"] -= 1.0',
        'document["index"] += 1',
    ],
)
def test_untrusted_candidate_run_aborts(gate_binary: Path, tmp_path: Path, statement: str) -> None:
    """Unequal work, another instance or an unverifiable cost fail closed."""
    candidate = _tampered(tmp_path, gate_binary, statement)
    status, rows = _gate(
        tmp_path, gate_binary, candidate, "--instances", "2", "--smoke", "--evaluations", "100"
    )
    assert status == 2
    assert rows[-1]["type"] == "error"


def test_public_family_runs_through_the_paper_set_binary(
    gate_binary: Path,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A digest-pinned TSPLIB file is solved by both arms and compared in relative terms."""
    cities = "".join(f"{i + 1} {i * 7 % 11} {i * 3 % 13}\n" for i in range(9))
    text = (
        "NAME: tiny9\nTYPE: TSP\nDIMENSION: 9\nEDGE_WEIGHT_TYPE: EUC_2D\n"
        f"NODE_COORD_SECTION\n{cities}EOF\n"
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "tiny9.tsp").write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    source = catalog.PaperSource("tsp", "tiny9", "tiny9.tsp", "file:///unused", digest)
    monkeypatch.setattr(catalog, "all_sources", lambda families: (source,))
    paper = _build(tmp_path_factory, "paper_set", "rko-paper-set")
    status, rows = _gate(
        tmp_path,
        gate_binary,
        gate_binary,
        "--baseline-paper-set",
        str(paper),
        "--candidate-paper-set",
        str(paper),
        "--families",
        "paper-tsp",
        "--paper-cache",
        str(cache),
        "--evaluations",
        "100",
        "--replicates",
        "2",
        "--smoke",
    )
    assert status == 0
    assert rows[1]["margins"] == {"paper-tsp": 0.02}
    assert rows[-1]["families"][0]["pairs"] == 1
    assert [row["instance"] for row in rows[2:-1]] == [
        solvers.paper_instances("paper-tsp", cache)[0].name
    ] * 2


def test_paper_mdkp_skips_reference_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A pinned reference file listed with the MDKP sources is not solved as an instance.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the catalog with offline stand-ins.
        tmp_path (Path): Stand-in cache directory.
    """
    sources = tuple(
        solvers.catalog.PaperSource("mdkp", name, name, "https://example.invalid", "0" * 64)
        for name in ("mknap1.txt", "mkcbres.txt")
    )
    monkeypatch.setattr(solvers.catalog, "all_sources", lambda families: sources)
    monkeypatch.setattr(solvers.catalog, "verify_or_fetch", lambda source, cache: tmp_path)
    found = solvers.paper_instances("paper-mdkp", tmp_path)
    assert len(found) == solvers.MDKP_FILES["mknap1.txt"]
    assert all("mkcbres" not in instance.name for instance in found)
