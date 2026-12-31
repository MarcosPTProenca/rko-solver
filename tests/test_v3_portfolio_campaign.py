"""Offline unit tests for the #268 integrated RKO v3-capable portfolio campaign.

Objective:
- Verify contrast definitions, cost normalization, margin classification, decision rules,
  pinned #230 upstream reference loading, and SVG/LaTeX rendering without running the solver.

Technical approach:
- Exercise `benchmarks.v3_portfolio.run_campaign` and `benchmarks.v3_portfolio.report`
  on synthetic summary rows and the committed `benchmarks/references/upstream-v3-230/summary.json`.

Flow (pseudocode):
1. Check that `build_contrasts()` defines all 15 preregistered `(regime, contrast)` blocks.
2. Check cost normalization, relative gain, and decision thresholds.
3. Check pinned #230 reference loading and SVG/LaTeX output structure.

Important criteria:
- Tests run completely offline with zero network calls or solver invocations.

Inputs/Outputs:
- Input: Synthetic records and committed `#230` reference JSON.
- Output: pytest pass/fail status.
"""

from __future__ import annotations

from benchmarks.v3_portfolio.report import integrated_decision
from benchmarks.v3_portfolio.report import load_upstream_reference
from benchmarks.v3_portfolio.report import render_latex
from benchmarks.v3_portfolio.report import render_svg
from benchmarks.v3_portfolio.run_campaign import build_contrasts
from benchmarks.v3_portfolio.run_campaign import classify_group
from benchmarks.v3_portfolio.run_campaign import minimization_cost
from benchmarks.v3_portfolio.run_campaign import relative_gain
from pathlib import Path
from typing import Any


def _sample_summary(contrast: str, verdict: str, regime: str = "fixed_eval") -> dict[str, Any]:
    """Build one synthetic summary row for decision and rendering tests.

    Args:
        contrast (str): Contrast identifier.
        verdict (str): Group verdict (`superior`, `regression`, or `inconclusive`).
        regime (str): Budget regime label.

    Returns:
        dict[str, Any]: Synthetic summary row mapping.
    """
    return {
        "regime": regime,
        "contrast": contrast,
        "family": "tsp",
        "pairs": 30,
        "wins": 15,
        "ties": 5,
        "losses": 10,
        "median_rel_gain": 0.002,
        "mean_rel_gain": 0.003,
        "ci_low": -0.002,
        "ci_high": 0.008,
        "sign_p": 0.42,
        "median_time_ratio": 1.0,
        "median_cpu_ratio": 1.0,
        "median_eval_ratio": 1.0,
        "verified_pairs": 30,
        "high_load_pairs": 0,
        "verdict": verdict,
    }


def test_build_contrasts_covers_loco_baselines_and_multicore() -> None:
    """Confirm all 15 preregistered contrasts and thread counts are present."""
    contrasts = build_contrasts()
    assert len(contrasts) == 15
    regimes = {c.regime for c in contrasts}
    assert regimes == {"fixed_eval", "equal_wall_1t", "equal_wall_4t"}
    names = {c.name for c in contrasts}
    assert {
        "integrated_vs_default",
        "loco_no_v3_profile",
        "loco_no_rank_cosine",
        "loco_no_pool20",
        "loco_no_online_ipr",
        "v3_vs_fixed_default",
        "v3_vs_single_brkga",
    } == names
    four_t = [c for c in contrasts if c.regime == "equal_wall_4t"]
    assert len(four_t) == 1
    assert four_t[0].threads == 4


def test_cost_normalization_and_margin_classification() -> None:
    """Confirm MDKP profit negation, relative gain sign, and margin verdicts."""
    assert minimization_cost("mdkp", 3800.0) == -3800.0
    assert minimization_cost("tsp", 426.0) == 426.0
    assert relative_gain(100.0, 95.0) == 0.05
    assert relative_gain(-100.0, -105.0) == 0.05
    assert classify_group(0.006, 0.02, 0.01) == "superior"
    assert classify_group(0.006, 0.02, 0.20) == "inconclusive"
    assert classify_group(-0.03, -0.006, 0.50) == "regression"
    assert classify_group(-0.004, 0.004, 0.50) == "inconclusive"


def test_integrated_decision_rules() -> None:
    """Confirm regression blocks promotion and overrides superiority."""
    status, _ = integrated_decision(
        [
            _sample_summary("integrated_vs_default", "superior", "fixed_eval"),
            _sample_summary("integrated_vs_default", "regression", "equal_wall_1t"),
        ]
    )
    assert status == "Not supported"
    status_ok, _ = integrated_decision(
        [
            _sample_summary("integrated_vs_default", "superior", "fixed_eval"),
            _sample_summary("loco_no_pool20", "regression", "fixed_eval"),
        ]
    )
    assert status_ok == "Supported"
    status_inc, _ = integrated_decision(
        [_sample_summary("integrated_vs_default", "inconclusive", "fixed_eval")]
    )
    assert status_inc == "Inconclusive"


def test_load_upstream_reference_and_render_outputs() -> None:
    """Confirm pinned #230 JSON loads cleanly and SVG/LaTeX include key sections."""
    ref_path = Path("benchmarks/references/upstream-v3-230/summary.json")
    upstream = load_upstream_reference(ref_path)
    assert len(upstream) == 4
    summaries = [_sample_summary("integrated_vs_default", "inconclusive")]
    raw_rows = [
        {
            "verified_a": True,
            "verified_b": True,
            "high_load": False,
            "busy_mean": 0.2,
            "cpu_ratio": 1.0,
        }
    ]
    svg = render_svg(summaries)
    tex = render_latex(
        summaries, raw_rows, {"cpu_model": "test", "cpu_count": 4}, "72e27dd", upstream
    )
    assert "<svg" in svg
    assert "integrated_vs_default" in svg
    assert "72e27dd" in tex
    assert "upstream\\_v3\\_repo\\_decoder" in tex
