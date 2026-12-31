"""Offline unit tests for the #279 / #236 ChaosLS qualification harness.

Objective:
- Verify command construction, summary aggregation, decision classification, and SVG/LaTeX
  artifact rendering without invoking network downloads or external binaries.

Technical approach:
- Exercise `build_command`, `bootstrap_ci`, `classify_cell`, `summarize_rows`, `contrast_decision`,
  `render_svg`, and `render_latex` on synthetic paired rows.

Flow (pseudocode):
1. Check fixed-eval and equal-wall CLI flags for ChaosLS on/off and adaptive/fixed modes.
2. Check bootstrap determinism, cell classification thresholds, and contrast decisions.
3. Check SVG and LaTeX output escaping and required sections.

Important criteria:
- Tests run completely offline and deterministically in milliseconds.

Inputs/Outputs:
- Input: synthetic `RunSpec`, raw pair dictionaries, and summary rows.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

from benchmarks.chaos_local_search.report import contrast_decision
from benchmarks.chaos_local_search.report import escape_tex
from benchmarks.chaos_local_search.report import render_latex
from benchmarks.chaos_local_search.report import render_svg
from benchmarks.chaos_local_search.run_campaign import INSTANCES
from benchmarks.chaos_local_search.run_campaign import RunSpec
from benchmarks.chaos_local_search.run_campaign import bootstrap_ci
from benchmarks.chaos_local_search.run_campaign import build_command
from benchmarks.chaos_local_search.run_campaign import classify_cell
from benchmarks.chaos_local_search.run_campaign import minimization_cost
from benchmarks.chaos_local_search.run_campaign import summarize_rows
from pathlib import Path
from typing import Any


def test_build_command_fixed_and_wall() -> None:
    """Verify CLI flags for fixed-evaluation and equal-wall ChaosLS runs."""
    spec = INSTANCES[0]
    fixed_on = build_command(
        RunSpec(Path("bin"), Path("eil51.tsp"), spec, "fixed_eval", "adaptive", True, 3)
    )
    assert "--chaos-local-search" in fixed_on
    assert fixed_on[fixed_on.index("--chaos-local-search") + 1] == "on"
    assert fixed_on[fixed_on.index("--adaptation") + 1] == "adaptive"
    assert "--total-evaluations" in fixed_on
    assert "--time-limit" not in fixed_on

    wall_off = build_command(
        RunSpec(Path("bin"), Path("eil51.tsp"), spec, "equal_wall", "fixed", False, 7)
    )
    assert wall_off[wall_off.index("--chaos-local-search") + 1] == "off"
    assert wall_off[wall_off.index("--adaptation") + 1] == "fixed"
    assert "--time-limit" in wall_off
    assert "--total-evaluations" not in wall_off


def test_minimization_cost_and_classification() -> None:
    """Verify MDKP sign inversion and preregistered decision thresholds."""
    assert minimization_cost("mdkp", 3800.0) == -3800.0
    assert minimization_cost("tsp", 426.0) == 426.0
    assert classify_cell(0.008, 0.015, 0.01) == "superior"
    assert classify_cell(0.008, 0.015, 0.20) == "inconclusive"
    assert classify_cell(-0.020, -0.006, 0.01) == "regression"
    assert classify_cell(-0.002, 0.004, 0.50) == "inconclusive"


def test_bootstrap_ci_is_deterministic() -> None:
    """Verify bootstrap CI returns identical bounds for the same seed."""
    sample = [0.01, -0.005, 0.002, 0.008, -0.001, 0.004]
    assert bootstrap_ci(sample) == bootstrap_ci(sample)


def test_summarize_and_render_artifacts() -> None:
    """Verify summary aggregation, contrast decision, SVG plot, and LaTeX escaping."""
    raw: list[dict[str, Any]] = [
        {
            "regime": "fixed_eval",
            "contrast": "chaos_vs_off_adaptive",
            "adaptation": "adaptive",
            "arm_a": "off",
            "arm_b": "on",
            "family": "tsp",
            "instance": "eil51",
            "seed": seed,
            "order": "AB",
            "cost_a": 500.0,
            "cost_b": 499.0,
            "rel_gain": 0.002,
            "evals_a": 10_000,
            "evals_b": 10_000,
            "elapsed_a": 0.02,
            "elapsed_b": 0.022,
            "feasible_a": True,
            "feasible_b": True,
            "verified_a": True,
            "verified_b": True,
            "busy_a": 0.12,
            "busy_b": 0.14,
            "load_flagged": False,
        }
        for seed in range(5)
    ]
    summaries = summarize_rows(raw)
    assert len(summaries) == 1
    assert summaries[0]["wins"] == 5
    assert summaries[0]["verdict"] == "inconclusive"
    assert contrast_decision(summaries, "chaos_vs_off_adaptive")[0] == "Inconclusive"
    assert (
        contrast_decision(
            [{"contrast": "chaos_vs_off_fixed", "verdict": "regression"}],
            "chaos_vs_off_fixed",
        )[0]
        == "Not supported"
    )
    assert (
        contrast_decision(
            [{"contrast": "chaos_vs_off_fixed", "verdict": "superior"}],
            "chaos_vs_off_fixed",
        )[0]
        == "Supported"
    )
    svg = render_svg(summaries)
    assert svg.startswith("<svg ")
    assert "ChaosLS" in svg
    tex = render_latex(summaries, raw, {"cpu": "x86_64", "platform": "linux_test"}, "dcf965e")
    assert r"\#236" in tex
    assert r"\#87" in tex
    assert escape_tex("a_b#c\\d") == r"a\_b\#c\textbackslash{}d"
