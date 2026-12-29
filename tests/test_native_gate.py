"""Tests for the #115 native Rust multi-family non-inferiority promotion gate.

Objective:
- Verify default family preservation (`knapsack,rastrigin`), extended family selection (TSP, MDKP,
  QAP, Ackley, Rosenbrock), strict cohort disjointness, Holm-corrected bootstrap non-inferiority,
  and end-to-end native `rko-gate` execution with independent verification.

Technical approach:
- Compiles `benchmarks/gate/Cargo.toml` once per module into a temporary target directory.
- Runs unit tests on `resolve_families` / `evaluate_non_inferiority` and executes `rko-gate solve`
  across all seven families and disjoint cohorts.

Flow (pseudocode):
1. Check `resolve_families` default and extended selection rules.
2. Check Holm-Bonferroni paired bootstrap pass on parity and fail on single-family regression.
3. Run `rko-gate` on all 7 families, verify cohort fingerprint disjointness and independent checks.

Important criteria:
- Zero network calls; zero dependency on retired Python `rko_solver`.

Inputs/Outputs:
- Input: repository root and temporary build directory.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import pytest
import subprocess
from benchmarks.gate.non_inferiority import ALL_FAMILIES
from benchmarks.gate.non_inferiority import DEFAULT_FAMILIES
from benchmarks.gate.non_inferiority import evaluate_non_inferiority
from benchmarks.gate.non_inferiority import resolve_families
from benchmarks.gate.non_inferiority import run_gate_cell
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks" / "gate" / "Cargo.toml"


@pytest.fixture(scope="module")
def gate_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile `rko-gate` into an isolated target directory once per module.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Pytest temporary directory factory.

    Returns:
        Path: Compiled `rko-gate` executable path.
    """
    target_dir = tmp_path_factory.mktemp("rko-gate-target")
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
    binary = target_dir / "debug" / "rko-gate"
    assert binary.is_file()
    return binary


def test_resolve_families_preserves_default_and_accepts_extended() -> None:
    """Default stays knapsack+rastrigin; extended families and `all` are opt-in."""
    assert resolve_families(None) == DEFAULT_FAMILIES
    assert resolve_families("all") == ALL_FAMILIES
    assert resolve_families("tsp,mdkp,ackley") == ("tsp", "mdkp", "ackley")
    with pytest.raises(ValueError, match="unknown gate families"):
        resolve_families("knapsack,nonexistent")


def test_holm_non_inferiority_passes_on_parity_and_blocks_single_family_regression() -> None:
    """Parity passes every family; a material regression in one family fails the whole gate."""
    parity = {
        "knapsack": [(100.0, 100.0)] * 15,
        "tsp": [(500.0, 500.0)] * 15,
        "mdkp": [(-200.0, -200.0)] * 15,
        "ackley": [(1.0, 1.0)] * 15,
    }
    verdict_ok = evaluate_non_inferiority(parity, margin=0.02, alpha=0.05)
    assert verdict_ok.passed is True
    assert all(item.passed for item in verdict_ok.families)

    regressed = dict(parity)
    regressed["tsp"] = [(560.0, 500.0)] * 15
    verdict_fail = evaluate_non_inferiority(regressed, margin=0.02, alpha=0.05)
    assert verdict_fail.passed is False
    by_name = {item.family: item for item in verdict_fail.families}
    assert by_name["tsp"].passed is False
    assert by_name["knapsack"].passed is True


def test_native_gate_runs_all_seven_families_with_disjoint_cohorts(gate_binary: Path) -> None:
    """Run all 7 native families, verify independent witnesses, equal work, and disjoint cohorts."""
    for family in ALL_FAMILIES:
        fingerprints = set()
        for cohort in ("calibration", "test", "confirmation"):
            doc = run_gate_cell(
                gate_binary,
                family=family,
                cohort=cohort,
                index=0,
                mode="brkga_ils",
                evaluations=100,
                seed=11,
            )
            assert doc["verified"] is True
            assert doc["evaluations"]["total"] == 100
            fingerprints.add(doc["fingerprint"])
        assert len(fingerprints) == 3, f"cohort collision in {family}"
