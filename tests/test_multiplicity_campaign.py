"""Offline unit tests for the #279 / #244 multiplicity qualification harness.

Objective:
- Verify CLI argument construction, paired relative-gain and bootstrap CI math, preregistered
  classification rules, SVG/LaTeX rendering (including exact 10-column tabular structure), and
  end-to-end `repeat:brkga:4` and `subset:brkga,sa,ils,vns` execution on synthetic fixtures.

Technical approach:
- Exercise `benchmarks.multiplicity.run_campaign` and `benchmarks.multiplicity.report`
  completely offline with zero network calls.
- Compile `rko-paper-set` once per module into `tmp_path_factory` to test `repeat:` and
  `subset:` modes with independent verification.

Flow (pseudocode):
1. Check `build_command` flags for all four contrasts and both budget regimes.
2. Verify `relative_gain`, `bootstrap_ci`, `classify_cell`, and `contrast_decision`.
3. Render SVG and LaTeX from synthetic summary rows and verify exact column counts and escaping.
4. Execute `rko-paper-set` with `repeat:brkga:4` and `subset:brkga,sa,ils,vns` on a tiny TSP
   instance and verify worker counts, exact evaluation budget, and independent verification.

Important criteria:
- Zero network calls; deterministic across platforms.

Inputs/Outputs:
- Input: Synthetic fixtures and compiled `rko-paper-set` binary.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import json
import pytest
import subprocess
from benchmarks.multiplicity.report import contrast_decision
from benchmarks.multiplicity.report import escape_tex
from benchmarks.multiplicity.report import render_latex
from benchmarks.multiplicity.report import render_svg
from benchmarks.multiplicity.run_campaign import ARMS
from benchmarks.multiplicity.run_campaign import CONTRASTS
from benchmarks.multiplicity.run_campaign import INSTANCES
from benchmarks.multiplicity.run_campaign import InstanceSpec
from benchmarks.multiplicity.run_campaign import RunSpec
from benchmarks.multiplicity.run_campaign import bootstrap_ci
from benchmarks.multiplicity.run_campaign import build_command
from benchmarks.multiplicity.run_campaign import classify_cell
from benchmarks.multiplicity.run_campaign import relative_gain
from benchmarks.multiplicity.run_campaign import summarize_rows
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


@pytest.fixture(scope="module")
def paper_set_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile `rko-paper-set` into an isolated target directory once per module.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Pytest temporary directory factory.

    Returns:
        Path: Compiled `rko-paper-set` executable path.
    """
    target_dir = tmp_path_factory.mktemp("multiplicity-target")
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


def test_build_command_and_arm_definitions() -> None:
    """Verify all preregistered arms and contrasts build valid CLI commands."""
    assert len(INSTANCES) == 9
    assert len(CONTRASTS) == 4
    spec = InstanceSpec("tsp", "eil51", "eil51")
    for arm, (mode, threads) in ARMS.items():
        cmd_eval = build_command(RunSpec(Path("bin"), Path("a.tsp"), spec, "fixed_eval", arm, 3))
        assert "--mode" in cmd_eval and cmd_eval[cmd_eval.index("--mode") + 1] == mode
        assert "--threads" in cmd_eval and cmd_eval[cmd_eval.index("--threads") + 1] == str(threads)
        assert "--total-evaluations" in cmd_eval
        cmd_wall = build_command(RunSpec(Path("bin"), Path("a.tsp"), spec, "equal_wall", arm, 3))
        assert "--time-limit" in cmd_wall
        assert "--total-evaluations" not in cmd_wall


def test_statistics_and_decision_rules() -> None:
    """Verify paired relative gain, bootstrap CI determinism, and decision thresholds."""
    assert relative_gain(100.0, 95.0) == pytest.approx(0.05)
    assert relative_gain(-100.0, -105.0) == pytest.approx(0.05)
    assert relative_gain(100.0, 105.0) == pytest.approx(-0.05)
    lo1, hi1 = bootstrap_ci([0.02, 0.03, 0.025, 0.04, 0.015], resamples=500, seed=244)
    lo2, hi2 = bootstrap_ci([0.02, 0.03, 0.025, 0.04, 0.015], resamples=500, seed=244)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 > 0.01
    assert classify_cell(0.01, 0.03, 0.01) == "superior"
    assert classify_cell(-0.03, -0.01, 0.01) == "regression"
    assert classify_cell(-0.002, 0.01, 0.02) == "inconclusive"
    assert classify_cell(0.01, 0.03, 0.20) == "inconclusive"
    sup = [{"contrast": "repeat4_vs_single_1t", "verdict": "superior"}]
    assert contrast_decision(sup, "repeat4_vs_single_1t")[0] == "Supported"
    reg = [
        {"contrast": "repeat4_vs_single_1t", "verdict": "superior"},
        {"contrast": "repeat4_vs_single_1t", "verdict": "regression"},
    ]
    assert contrast_decision(reg, "repeat4_vs_single_1t")[0] == "Not supported"
    inc = [{"contrast": "repeat4_vs_single_1t", "verdict": "inconclusive"}]
    assert contrast_decision(inc, "repeat4_vs_single_1t")[0] == "Inconclusive"


def test_svg_and_latex_rendering_and_column_count() -> None:
    """Verify SVG/LaTeX rendering, character escaping, and exact 10-column tabular rows."""
    assert escape_tex("a_b#1%2") == r"a\_b\#1\%2"
    raw_rows = [
        {
            "regime": "fixed_eval",
            "contrast": "repeat4_vs_single_1t",
            "family": "tsp",
            "instance": "eil51",
            "seed": idx,
            "order": "AB",
            "cost_a": 100.0,
            "cost_b": 99.0,
            "objective_a": 100.0,
            "objective_b": 99.0,
            "rel_gain": 0.01,
            "evals_a": 10000,
            "evals_b": 10000,
            "workers_a": 1,
            "workers_b": 4,
            "elapsed_a": 0.02,
            "elapsed_b": 0.02,
            "feasible_a": True,
            "feasible_b": True,
            "verified_both": True,
            "load_1m_a": 0.1,
            "load_1m_b": 0.1,
            "busy_a": 0.1,
            "busy_b": 0.1,
            "load_flagged": False,
        }
        for idx in range(10)
    ]
    summaries = summarize_rows(raw_rows)
    assert len(summaries) == 1
    svg = render_svg(summaries)
    assert svg.startswith("<svg ") and "</svg>" in svg
    tex = render_latex(
        summaries,
        raw_rows,
        {"machine": "x86_64", "cpu_count": 6, "kernel": "test_kernel"},
        "aecafde",
    )
    assert r"\begin{tabular}{@{}lllrrrrrrl@{}}" in tex
    data_lines = [ln for ln in tex.splitlines() if ln.startswith(r"fixed\_eval & ")]
    assert len(data_lines) == 1
    assert data_lines[0].count("&") == 9


def test_repeat_and_subset_modes_end_to_end(paper_set_bin: Path, tmp_path: Path) -> None:
    """Verify `repeat:brkga:4` and `subset:brkga,sa,ils,vns` execute and verify cleanly."""
    tsp_path = tmp_path / "tiny4.tsp"
    tsp_path.write_text(TINY_TSP, encoding="utf-8")
    for mode, expected_workers in (("repeat:brkga:4", 4), ("subset:brkga,sa,ils,vns", 4)):
        done = subprocess.run(
            [
                str(paper_set_bin),
                "solve",
                "--family",
                "tsp",
                "--instance",
                str(tsp_path),
                "--mode",
                mode,
                "--total-evaluations",
                "400",
                "--seed",
                "7",
                "--threads",
                "2",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        payload = json.loads(done.stdout)
        assert payload["verified"] is True
        assert payload["feasible"] is True
        assert payload["evaluations"]["total"] == 400
        assert len(payload["searches"]) == expected_workers
