"""Offline unit tests for the #279 / #239 reflected-boundary qualification harness.

Objective:
- Verify command generation, boundary-mass calculation, relative-gain math, verdict
  classification, SVG generation, and LaTeX escaping without invoking the solver binary.

Technical approach:
- Exercise pure functions in `benchmarks.reflected_boundary.run_campaign` and
  `benchmarks.reflected_boundary.report` on small synthetic fixtures.

Flow (pseudocode):
1. Check `build_command` flags for both regimes and all contrasts.
2. Check `boundary_mass`, `relative_improvement`, and `classify_verdict` edge cases.
3. Check `contrast_decision`, `escape_tex`, `render_svg`, and `render_latex` outputs.

Important criteria:
- Tests run completely offline with zero network or subprocess dependency.

Inputs/Outputs:
- Input: Synthetic fixtures constructed in each test.
- Output: pytest pass/fail status.
"""

from __future__ import annotations

from benchmarks.reflected_boundary.report import contrast_decision
from benchmarks.reflected_boundary.report import escape_tex
from benchmarks.reflected_boundary.report import render_latex
from benchmarks.reflected_boundary.report import render_svg
from benchmarks.reflected_boundary.run_campaign import CONTRASTS
from benchmarks.reflected_boundary.run_campaign import INSTANCES
from benchmarks.reflected_boundary.run_campaign import RunSpec
from benchmarks.reflected_boundary.run_campaign import boundary_mass
from benchmarks.reflected_boundary.run_campaign import build_command
from benchmarks.reflected_boundary.run_campaign import classify_verdict
from benchmarks.reflected_boundary.run_campaign import relative_improvement
from pathlib import Path


def test_build_command_fixed_and_wall() -> None:
    """Verify CLI flags for fixed-eval and equal-wall modes."""
    fixed_run = RunSpec(
        binary=Path("rko-paper-set"),
        instance_path=Path("eil51.tsp"),
        spec=INSTANCES[0],
        regime="fixed_eval",
        arm=CONTRASTS[0].arm_b,
        seed=3,
    )
    fixed_cmd = build_command(fixed_run)
    assert "--mode" in fixed_cmd
    assert fixed_cmd[fixed_cmd.index("--mode") + 1] == "pso"
    assert fixed_cmd[fixed_cmd.index("--boundary") + 1] == "reflect"
    assert "--total-evaluations" in fixed_cmd
    assert "--time-limit" not in fixed_cmd

    wall_run = RunSpec(
        binary=Path("rko-paper-set"),
        instance_path=Path("eil51.tsp"),
        spec=INSTANCES[0],
        regime="equal_wall",
        arm=CONTRASTS[2].arm_a,
        seed=7,
    )
    wall_cmd = build_command(wall_run)
    assert wall_cmd[wall_cmd.index("--mode") + 1] == "default"
    assert wall_cmd[wall_cmd.index("--boundary") + 1] == "reject"
    assert "--time-limit" in wall_cmd
    assert "--total-evaluations" not in wall_cmd


def test_boundary_mass_and_relative_improvement() -> None:
    """Verify boundary-mass edge counting and relative gain signs."""
    assert boundary_mass([]) == 0.0
    assert boundary_mass([0.01, 0.5, 0.97, 0.25]) == 0.5
    assert relative_improvement(100.0, 95.0) == 0.05
    assert relative_improvement(-100.0, -105.0) == 0.05
    assert relative_improvement(100.0, 105.0) == -0.05


def test_verdict_and_contrast_decision() -> None:
    """Verify preregistered superiority, regression, and inconclusive rules."""
    assert classify_verdict(0.01, 0.03, 0.01) == "superior"
    assert classify_verdict(0.01, 0.03, 0.12) == "inconclusive"
    assert classify_verdict(-0.03, -0.01, 0.01) == "regression"
    assert classify_verdict(-0.002, 0.004, 0.5) == "inconclusive"

    summaries = [
        {"contrast": "reflect_vs_reject_pso_adaptive", "verdict": "superior"},
        {"contrast": "reflect_vs_reject_pso_adaptive", "verdict": "inconclusive"},
        {"contrast": "reflect_vs_reject_pso_fixed", "verdict": "regression"},
        {"contrast": "reflect_vs_reject_portfolio", "verdict": "inconclusive"},
    ]
    assert contrast_decision(summaries, "reflect_vs_reject_pso_adaptive")[0] == "Supported"
    assert contrast_decision(summaries, "reflect_vs_reject_pso_fixed")[0] == "Not supported"
    assert contrast_decision(summaries, "reflect_vs_reject_portfolio")[0] == "Inconclusive"


def test_escape_tex_svg_and_latex_render() -> None:
    """Verify LaTeX escaping and SVG/LaTeX artifact generation."""
    assert escape_tex(r"a_b#1 50% \x") == r"a\_b\#1 50\% \textbackslash{}x"
    sample_summary = [
        {
            "regime": "fixed_eval",
            "contrast": "reflect_vs_reject_pso_adaptive",
            "family": "tsp",
            "pairs": 30,
            "verified_pairs": 30,
            "wins": 15,
            "ties": 5,
            "losses": 10,
            "median_rel_gain": 0.002,
            "mean_rel_gain": 0.003,
            "ci_low": -0.001,
            "ci_high": 0.007,
            "sign_p": 0.42,
            "median_time_ratio": 1.01,
            "median_eval_ratio": 1.0,
            "median_bmass_a": 0.10,
            "median_bmass_b": 0.11,
            "load_flagged": 0,
            "verdict": "inconclusive",
        }
    ]
    sample_raw = [
        {
            "verified_a": True,
            "verified_b": True,
            "load_flagged": False,
            "host_busy_max": 0.12,
        }
    ]
    svg = render_svg(sample_summary)
    tex = render_latex(
        sample_summary, sample_raw, {"cpu": "x86_64", "platform": "linux"}, "7760b0a"
    )
    assert svg.startswith("<svg ")
    assert "Reflected Boundary" in svg
    assert r"\begin{tabular}" in tex
    assert "7760b0a" in tex
