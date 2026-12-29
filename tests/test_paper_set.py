"""Tests for the #178 native Rust paper-set benchmark suite and digest catalog.

Objective:
- Verify the pinned digest catalog, corrupt-cache rejection, absence of committed instance files,
  and end-to-end native `rko-paper-set` solving and independent verification on TSP, MDKP and QAP.

Technical approach:
- Builds `benchmarks/paper_set/Cargo.toml` once per test module and runs `rko-paper-set solve`
  on small synthetic TSPLIB, OR-Library MDKP and QAPLIB fixtures under `tmp_path`.

Flow (pseudocode):
1. Check `all_sources()` coverage, digest format and `REFERENCE_VALUES` provenance.
2. Confirm `verify_or_fetch()` deletes a corrupt cached file and raises `ValueError`.
3. Run `rko-paper-set` on synthetic TSP, MDKP and QAP instances for both `default` and `multistart`
   modes at equal total evaluations and assert exact budget, feasibility and independent checks.

Important criteria:
- Tests run completely offline with zero network calls.
- No benchmark instance files are tracked under `benchmarks/paper_set/`.

Inputs/Outputs:
- Input: repository root and temporary fixture files.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import hashlib
import pytest
import subprocess
from benchmarks.paper_set.catalog import REFERENCE_VALUES
from benchmarks.paper_set.catalog import PaperSource
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import relative_gap
from benchmarks.paper_set.catalog import run_native_solve
from benchmarks.paper_set.catalog import verify_or_fetch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks" / "paper_set" / "Cargo.toml"

TINY_TSP = (
    "NAME: tiny4\n"
    "TYPE: TSP\n"
    "DIMENSION: 4\n"
    "EDGE_WEIGHT_TYPE: EUC_2D\n"
    "NODE_COORD_SECTION\n"
    "1 0 0\n"
    "2 0 10\n"
    "3 10 10\n"
    "4 10 0\n"
    "EOF\n"
)

TINY_MDKP = "1\n4 2 50\n10 20 30 40\n2 4 6 8\n3 1 5 4\n10 8\n"

TINY_QAP = "3 -10 12\n0 2 1\n2 0 3\n1 3 0\n0 1 2\n1 0 1\n2 1 0\n"


@pytest.fixture(scope="module")
def paper_set_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile `rko-paper-set` into an isolated target directory once per module.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Pytest temporary directory factory.

    Returns:
        Path: Compiled `rko-paper-set` executable path.
    """
    target_dir = tmp_path_factory.mktemp("paper-set-target")
    done = subprocess.run(
        [
            "cargo",
            "build",
            "--manifest-path",
            str(MANIFEST),
            "--target-dir",
            str(target_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    binary = target_dir / "debug" / "rko-paper-set"
    assert binary.is_file()
    return binary


def test_catalog_pins_all_three_families_and_commits_no_instances() -> None:
    """Confirm TSP, MDKP and QAP digests and provenance exist with zero committed instances."""
    sources = all_sources()
    families = {src.family for src in sources}
    assert families == {"tsp", "mdkp", "qap"}
    for src in sources:
        assert len(src.sha256) == 64
        int(src.sha256, 16)
    for family in ("tsp", "mdkp", "qap"):
        assert REFERENCE_VALUES[family]
        for entry in REFERENCE_VALUES[family].values():
            assert entry["value"] > 0
            assert entry["source"]
    paper_dir = ROOT / "benchmarks" / "paper_set"
    committed_instances = [
        p for p in paper_dir.rglob("*") if p.suffix in {".tsp", ".qap", ".dat", ".txt"}
    ]
    assert committed_instances == []


def test_verify_or_fetch_rejects_and_removes_corrupt_cache(tmp_path: Path) -> None:
    """Verify a digest mismatch deletes the corrupt cached copy and raises ValueError."""
    good = b"valid payload"
    digest = hashlib.sha256(good).hexdigest()
    source = PaperSource("tsp", "demo", "demo.tsp", "https://example.invalid/demo.tsp", digest)
    cached = tmp_path / "demo.tsp"
    cached.write_bytes(good)
    assert verify_or_fetch(source, tmp_path) == cached
    cached.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Digest mismatch"):
        verify_or_fetch(source, tmp_path)
    assert not cached.exists()


def test_relative_gap_directions() -> None:
    """Verify gap direction for minimization (TSP/QAP) and maximization (MDKP)."""
    assert relative_gap("tsp", 110.0, 100.0) == pytest.approx(0.10)
    assert relative_gap("qap", 100.0, 100.0) == pytest.approx(0.0)
    assert relative_gap("mdkp", 90.0, 100.0) == pytest.approx(0.10)


@pytest.mark.parametrize(
    ("family", "content", "filename"),
    [
        ("tsp", TINY_TSP, "tiny.tsp"),
        ("mdkp", TINY_MDKP, "tiny.txt"),
        ("qap", TINY_QAP, "tiny.qap"),
    ],
)
def test_native_paper_set_solves_and_verifies_equal_work_arms(
    paper_set_binary: Path,
    tmp_path: Path,
    family: str,
    content: str,
    filename: str,
) -> None:
    """Run default and multistart arms at equal total evaluations and check independent witness."""
    inst_path = tmp_path / filename
    inst_path.write_text(content, encoding="utf-8")
    budget = 200
    default_doc = run_native_solve(paper_set_binary, family, inst_path, "default", budget, seed=7)
    multi_doc = run_native_solve(paper_set_binary, family, inst_path, "multistart", budget, seed=7)
    assert default_doc["verified"] is True
    assert multi_doc["verified"] is True
    assert default_doc["feasible"] is True
    assert multi_doc["feasible"] is True
    assert default_doc["evaluations"]["total"] == budget
    assert multi_doc["evaluations"]["total"] == budget
