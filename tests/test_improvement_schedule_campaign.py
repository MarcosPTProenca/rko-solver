"""Offline unit tests for the #279 / #242 improvement-schedule campaign harness.

Objective:
- Verify CLI command generation, relative-gain math, verdict classification, contrast
  decisions, SVG/LaTeX rendering, and unverified-run handling without invoking the solver.

Technical approach:
- Exercise `benchmarks.improvement_schedule.run_campaign` and `report` on synthetic inputs.

Flow (pseudocode):
1. Check `build_command` flags for both budget regimes and all contrast arms.
2. Check `relative_improvement`, `bootstrap_ci`, `classify_verdict`, and `contrast_decision`.
3. Check `render_svg` and `render_latex` escaping and tabular column parity.

Important criteria:
- Tests run fast, deterministically, and offline.

Inputs/Outputs:
- Input: Synthetic summary and raw pair fixtures.
- Output: Pytest pass/fail status.
"""

from __future__ import annotations

import pytest
from benchmarks.improvement_schedule.report import CONTRAST_ORDER
from benchmarks.improvement_schedule.report import contrast_decision
from benchmarks.improvement_schedule.report import escape_tex
from benchmarks.improvement_schedule.report import render_latex
from benchmarks.improvement_schedule.report import render_svg
from benchmarks.improvement_schedule.run_campaign import CONTRASTS
from benchmarks.improvement_schedule.run_campaign import INSTANCES
from benchmarks.improvement_schedule.run_campaign import RunSpec
from benchmarks.improvement_schedule.run_campaign import bootstrap_ci
from benchmarks.improvement_schedule.run_campaign import build_command
from benchmarks.improvement_schedule.run_campaign import classify_verdict
from benchmarks.improvement_schedule.run_campaign import relative_improvement
from benchmarks.improvement_schedule.run_campaign import summarize_rows
from pathlib import Path
from typing import Any


def test_build_command_flags() -> None:
    """Verify `build_command` emits the expected schedule and regime flags."""
    contrast = CONTRASTS[1]
    spec = INSTANCES[0]
    cmd_eval = build_command(
        RunSpec(
            Path("bin/rko-paper-set"), Path("data/eil51.tsp"), spec, "fixed_eval", contrast.arm_a, 3
        )
    )
    assert "--progress-schedule" in cmd_eval
    assert cmd_eval[cmd_eval.index("--progress-schedule") + 1] == "on"
    assert cmd_eval[cmd_eval.index("--improvement-schedule") + 1] == "off"
    assert "--total-evaluations" in cmd_eval
    assert "--time-limit" not in cmd_eval

    cmd_wall = build_command(
        RunSpec(
            Path("bin/rko-paper-set"), Path("data/eil51.tsp"), spec, "equal_wall", contrast.arm_b, 4
        )
    )
    assert cmd_wall[cmd_wall.index("--progress-schedule") + 1] == "off"
    assert cmd_wall[cmd_wall.index("--improvement-schedule") + 1] == "on"
    assert "--time-limit" in cmd_wall
    assert "--total-evaluations" not in cmd_wall

    with pytest.raises(ValueError, match="unknown regime"):
        build_command(
            RunSpec(
                Path("bin/rko-paper-set"),
                Path("data/eil51.tsp"),
                spec,
                "invalid",
                contrast.arm_b,
                0,
            )
        )


def test_relative_improvement_and_verdict_rules() -> None:
    """Verify relative gain sign, bootstrap CI determinism, and preregistered verdict rules."""
    assert relative_improvement(100.0, 95.0) == pytest.approx(0.05)
    assert relative_improvement(-100.0, -105.0) == pytest.approx(0.05)
    assert relative_improvement(100.0, 105.0) == pytest.approx(-0.05)

    ci1 = bootstrap_ci([0.01, 0.02, 0.03, 0.015, 0.025])
    ci2 = bootstrap_ci([0.01, 0.02, 0.03, 0.015, 0.025])
    assert ci1 == ci2
    assert ci1[0] > 0.005

    assert classify_verdict(0.01, 0.03, 0.01, all_verified=True) == "superior"
    assert classify_verdict(0.01, 0.03, 0.01, all_verified=False) == "inconclusive"
    assert classify_verdict(-0.03, -0.01, 0.01, all_verified=True) == "regression"
    assert classify_verdict(-0.03, -0.01, 0.20, all_verified=True) == "inconclusive"
    assert classify_verdict(-0.002, 0.01, 0.01, all_verified=True) == "inconclusive"


def _synthetic_raw_rows() -> list[dict[str, Any]]:
    """Build deterministic synthetic raw rows covering all regimes, contrasts, and families.

    Returns:
        list[dict[str, Any]]: Synthetic raw pair rows.
    """
    rows: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRAST_ORDER:
            for spec in INSTANCES:
                rows.append(
                    {
                        "regime": regime,
                        "contrast": contrast,
                        "family": spec.family,
                        "instance": spec.label,
                        "seed": 0,
                        "order": "AB",
                        "cost_a": 100.0,
                        "cost_b": 100.0,
                        "obj_a": 100.0,
                        "obj_b": 100.0,
                        "rel_gain": 0.0,
                        "feasible_a": True,
                        "feasible_b": True,
                        "verified_a": True,
                        "verified_b": True,
                        "evals_a": 10000,
                        "evals_b": 10000,
                        "eval_ratio": 1.0,
                        "elapsed_a": 0.05,
                        "elapsed_b": 0.05,
                        "time_ratio": 1.0,
                        "host_busy_a": 0.20,
                        "host_busy_b": 0.25,
                        "host_busy_max": 0.25,
                        "load1_a": 0.5,
                        "load1_b": 0.5,
                        "load_flagged": False,
                    }
                )
    return rows


def test_summary_svg_and_latex_rendering() -> None:
    """Verify summary aggregation, contrast decision, SVG structure, and LaTeX escaping."""
    raw = _synthetic_raw_rows()
    summaries = summarize_rows(raw)
    assert len(summaries) == 18
    for contrast in CONTRAST_ORDER:
        status, _ = contrast_decision(summaries, contrast)
        assert status == "Inconclusive"

    svg = render_svg(summaries)
    assert svg.startswith("<svg ")
    assert "Improvement Schedule" in svg

    tex = render_latex(
        summaries,
        raw,
        {"machine": "x86_64", "cpu_count": 6, "kernel": "6.18.0_test"},
        "38e01d4",
    )
    assert r"\_" in tex
    assert r"\#" in tex
    assert "38e01d4" in tex
    assert "Limitations and Confounds" in tex
    assert escape_tex("a_b#c%d") == r"a\_b\#c\%d"
    summary_lines = [
        line
        for line in tex.splitlines()
        if line.endswith(r"\\") and line.startswith(("fixed\\_eval", "equal\\_wall"))
    ]
    assert len(summary_lines) == 18
    for line in summary_lines:
        assert line.count("&") == 10
    instance_headers = [
        line for line in tex.splitlines() if line.endswith(r"\\") and line.startswith("Instance &")
    ]
    assert len(instance_headers) == 2
    for line in instance_headers:
        assert line.count("&") == 3
