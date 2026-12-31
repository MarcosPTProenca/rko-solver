"""Offline unit tests for the #279 / #238 blend crossover qualification harness.

Objective:
- Verify command construction, relative-gain math, statistical classification, SVG
  generation, and LaTeX escaping without invoking the native solver or network.

Technical approach:
- Exercise `benchmarks.blend_crossover.run_campaign` and `benchmarks.blend_crossover.report`
  on synthetic fixtures covering superior, regression, and inconclusive regimes.

Flow (pseudocode):
1. Verify CLI argument generation for all four arms and both budget regimes.
2. Verify relative-gain signs, bootstrap CI stability, and verdict classification.
3. Verify SVG and LaTeX artifact rendering and special-character escaping.

Important criteria:
- Tests are strictly offline, deterministic, and fast.
- Zero external dependencies beyond `pytest`.

Inputs/Outputs:
- Input: Synthetic summary and raw-pair records.
- Output: Pytest pass/fail status.
"""

from __future__ import annotations

import pytest
from benchmarks.blend_crossover.report import contrast_decision
from benchmarks.blend_crossover.report import escape_tex
from benchmarks.blend_crossover.report import write_artifacts
from benchmarks.blend_crossover.run_campaign import INSTANCES
from benchmarks.blend_crossover.run_campaign import InstanceSpec
from benchmarks.blend_crossover.run_campaign import RunSpec
from benchmarks.blend_crossover.run_campaign import bootstrap_mean_ci
from benchmarks.blend_crossover.run_campaign import build_command
from benchmarks.blend_crossover.run_campaign import classify_verdict
from benchmarks.blend_crossover.run_campaign import paired_relative_gain
from benchmarks.blend_crossover.run_campaign import summarize_pairs
from pathlib import Path


def test_build_command_for_all_arms_and_regimes() -> None:
    """Verify CLI flags emitted for each blend arm and both budget regimes."""
    spec = InstanceSpec("tsp", "a280", "a280")
    cmd_fixed = build_command(
        RunSpec(Path("bin"), Path("a280.tsp"), spec, "fixed_eval", "sparse_p01", 3)
    )
    assert "--blend-kernel" in cmd_fixed
    assert cmd_fixed[cmd_fixed.index("--blend-kernel") + 1] == "sparse"
    assert cmd_fixed[cmd_fixed.index("--blend-mutation-rate") + 1] == "0.01"
    assert "--total-evaluations" in cmd_fixed
    assert "--time-limit" not in cmd_fixed

    cmd_wall = build_command(
        RunSpec(Path("bin"), Path("a280.tsp"), spec, "equal_wall", "legacy", 7)
    )
    assert cmd_wall[cmd_wall.index("--blend-kernel") + 1] == "dense"
    assert cmd_wall[cmd_wall.index("--blend-mutation-rate") + 1] == "0.02"
    assert "--time-limit" in cmd_wall
    assert "--total-evaluations" not in cmd_wall


def test_build_command_rejects_unknown_arm_or_regime() -> None:
    """Reject unknown blend arm names and unknown budget regimes."""
    spec = InstanceSpec("qap", "nug12", "nug12")
    with pytest.raises(ValueError, match="unknown blend arm"):
        build_command(RunSpec(Path("bin"), Path("nug12.dat"), spec, "fixed_eval", "bogus", 0))
    with pytest.raises(ValueError, match="unknown regime"):
        build_command(RunSpec(Path("bin"), Path("nug12.dat"), spec, "unknown", "legacy", 0))


def test_instances_cover_small_and_large_dimensions_across_families() -> None:
    """Ensure all three families include small and larger preregistered instances."""
    labels = {inst.label for inst in INSTANCES}
    assert len(INSTANCES) == 12
    assert {"eil51", "a280", "mknap1:0", "mknapcb1:0", "nug12", "nug20"} <= labels


def test_gain_bootstrap_and_verdict_classification() -> None:
    """Verify paired gain sign, deterministic bootstrap CI, and verdict thresholds."""
    assert paired_relative_gain(100.0, 95.0) == pytest.approx(0.05)
    assert paired_relative_gain(-100.0, -105.0) == pytest.approx(0.05)
    assert paired_relative_gain(100.0, 102.0) == pytest.approx(-0.02)

    lo, hi = bootstrap_mean_ci([0.02, 0.03, 0.01, 0.025, 0.015])
    assert 0.01 <= lo <= hi <= 0.03
    assert classify_verdict(0.006, 0.02, 0.01) == "superior"
    assert classify_verdict(-0.03, -0.006, 0.01) == "regression"
    assert classify_verdict(-0.002, 0.008, 0.01) == "inconclusive"
    assert classify_verdict(0.006, 0.02, 0.25) == "inconclusive"


def test_contrast_decision_and_artifact_generation(tmp_path: Path) -> None:
    """Verify contrast decision logic, TeX escaping, and SVG/LaTeX file generation."""
    assert escape_tex(r"a_b#1%2\c") == r"a\_b\#1\%2\textbackslash{}c"
    raw_pairs = [
        {
            "regime": "fixed_eval",
            "contrast": "sparse_vs_dense_p02",
            "family": "tsp",
            "instance": "eil51",
            "seed": idx,
            "order": "AB",
            "arm_a": "legacy",
            "arm_b": "sparse_p02",
            "cost_a": 100.0,
            "cost_b": 100.0,
            "rel_gain": 0.0,
            "evals_a": 10000,
            "evals_b": 10000,
            "eval_ratio": 1.0,
            "elapsed_a": 0.05,
            "elapsed_b": 0.045,
            "time_ratio": 0.9,
            "feasible_a": True,
            "feasible_b": True,
            "verified_a": True,
            "verified_b": True,
            "busy_a": 0.1,
            "busy_b": 0.1,
            "load_1m_a": 0.2,
            "load_1m_b": 0.2,
            "load_flagged": False,
        }
        for idx in range(10)
    ]
    summaries = summarize_pairs(raw_pairs)
    assert len(summaries) == 1
    assert summaries[0]["verdict"] == "inconclusive"
    status, _ = contrast_decision(summaries, "sparse_vs_dense_p02")
    assert status == "Inconclusive"

    svg_path, tex_path = write_artifacts(
        tmp_path,
        summaries,
        raw_pairs,
        {"machine": "Test_CPU", "cpu_count": 2, "kernel": "6.1_test"},
        "edb8703",
    )
    svg_text = svg_path.read_text(encoding="utf-8")
    tex_text = tex_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text and "sparse_vs_dense_p02" in svg_text
    assert r"Test\_CPU" in tex_text
    assert r"6.1\_test" in tex_text
    assert "edb8703" in tex_text
