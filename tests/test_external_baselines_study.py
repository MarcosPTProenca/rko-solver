"""Offline unit tests for the #191 external baselines and ablation study.

Objective:
- Verify the external specialized solvers (TSP 2-opt, QAP RoTS) and MDKP parser/verifier
  on synthetic fixtures, verify disjoint calibration/confirmation cohorts, and verify SVG
  and LaTeX report rendering without network access.

Technical approach:
- Construct tiny deterministic fixtures in `tmp_path` and assert independent verification,
  exact cohort disjointness, go/no-go decision rules, and valid SVG/LaTeX output.

Flow (pseudocode):
1. Test TSP 2-opt, QAP RoTS, and MDKP parsing/verification on synthetic fixtures.
2. Test cohort disjointness and divisibility of `FIXED_EVALUATIONS`.
3. Test `go_nogo_decision`, `render_forest_svg`, `render_anytime_svg`, and `render_latex`.

Important criteria:
- Zero network calls; zero comments; complete type hints and docstrings.

Inputs/Outputs:
- Input: pytest `tmp_path` fixture.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

from benchmarks.external_baselines.report import go_nogo_decision
from benchmarks.external_baselines.report import render_anytime_svg
from benchmarks.external_baselines.report import render_forest_svg
from benchmarks.external_baselines.report import render_latex
from benchmarks.external_baselines.run_study import CALIBRATION_INSTANCES
from benchmarks.external_baselines.run_study import CONFIRMATION_INSTANCES
from benchmarks.external_baselines.run_study import FIXED_EVALUATIONS
from benchmarks.external_baselines.run_study import classify_group
from benchmarks.external_baselines.solvers import parse_orlib_mdkp
from benchmarks.external_baselines.solvers import solve_qap_rots
from benchmarks.external_baselines.solvers import solve_tsp_2opt
from benchmarks.external_baselines.solvers import verify_mdkp_selection
from pathlib import Path
from typing import Any


def test_disjoint_cohorts_and_budget_divisibility() -> None:
    """Confirm calibration and confirmation cohorts are disjoint and budget divides cleanly."""
    cal_labels = {spec.label for spec in CALIBRATION_INSTANCES}
    conf_labels = {spec.label for spec in CONFIRMATION_INSTANCES}
    assert cal_labels.isdisjoint(conf_labels)
    assert len(cal_labels) == 6
    assert len(conf_labels) == 9
    assert FIXED_EVALUATIONS % 10 == 0
    assert FIXED_EVALUATIONS % 9 == 0


def test_external_tsp_qap_and_mdkp_verifiers(tmp_path: Path) -> None:
    """Verify TSP 2-opt, QAP RoTS, and MDKP parser/verifier on tiny exact fixtures."""
    tsp_file = tmp_path / "square.tsp"
    tsp_file.write_text(
        "NAME: square\nTYPE: TSP\nDIMENSION: 4\nEDGE_WEIGHT_TYPE: EUC_2D\n"
        "NODE_COORD_SECTION\n1 0 0\n2 0 10\n3 10 10\n4 10 0\nEOF\n",
        encoding="utf-8",
    )
    tsp_res = solve_tsp_2opt(tsp_file, seed=0, time_limit=0.02)
    assert tsp_res["verified"] is True
    assert tsp_res["feasible"] is True
    assert tsp_res["objective"] == 40.0

    qap_file = tmp_path / "tiny.dat"
    qap_file.write_text(
        "3\n0 1 2\n1 0 3\n2 3 0\n0 5 1\n5 0 2\n1 2 0\n",
        encoding="utf-8",
    )
    qap_res = solve_qap_rots(qap_file, seed=0, time_limit=0.02)
    assert qap_res["verified"] is True
    assert qap_res["feasible"] is True
    assert qap_res["objective"] == 24.0

    mdkp_file = tmp_path / "tiny_mdkp.txt"
    mdkp_file.write_text(
        "1\n4 2 15\n5 6 7 8\n2 3 4 5\n1 2 3 4\n6 5\n",
        encoding="utf-8",
    )
    profits, weights, caps, opt = parse_orlib_mdkp(mdkp_file, 0)
    assert opt == 15.0
    assert verify_mdkp_selection(profits, weights, caps, [1, 0, 1, 0]) == (True, 12.0)
    assert verify_mdkp_selection(profits, weights, caps, [1, 1, 1, 1]) == (False, 0.0)


def _sample_summary(contrast: str, verdict: str) -> dict[str, Any]:
    """Build one synthetic confirmation summary row for unit tests.

    Args:
        contrast (str): Contrast identifier.
        verdict (str): Verdict label.

    Returns:
        dict[str, Any]: Synthetic summary dictionary.
    """
    return {
        "regime": "fixed_eval",
        "contrast": contrast,
        "family": "tsp",
        "pairs": 30,
        "wins": 20,
        "ties": 5,
        "losses": 5,
        "median_rel_gain": 0.01,
        "mean_rel_gain": 0.01,
        "ci_low": 0.006,
        "ci_high": 0.015,
        "sign_p": 0.01,
        "verified_pairs": 30,
        "high_load_pairs": 0,
        "verdict": verdict,
    }


def test_decision_and_report_rendering() -> None:
    """Confirm go/no-go decision logic and SVG/LaTeX output rendering."""
    assert classify_group(0.01, 0.02, 0.01) == "superior"
    assert classify_group(-0.02, -0.01, 0.01) == "regression"
    assert classify_group(-0.002, 0.002, 0.5) == "inconclusive"

    summaries = [_sample_summary("best_single_vs_coop", "superior")]
    verdict, _ = go_nogo_decision(summaries)
    assert verdict.startswith("GO for #121")

    anytime = [
        {"family": "tsp", "arm": "cooperative", "eval_bin": 1000, "median_gap": 0.15},
        {"family": "tsp", "arm": "cooperative", "eval_bin": 9990, "median_gap": 0.08},
    ]
    svg_forest = render_forest_svg(summaries)
    svg_any = render_anytime_svg(anytime)
    tex = render_latex(
        {
            "summaries": summaries,
            "calibration": [
                {
                    "regime": "fixed_eval",
                    "family": "tsp",
                    "selected_algo": "ils",
                    "mean_gap": 0.05,
                }
            ],
            "external_rows": [
                {
                    "family": "tsp",
                    "instance": "st70",
                    "solver": "tsp_nn_2opt",
                    "median_gap": 0.02,
                    "coop_wall_gap": 0.10,
                    "median_elapsed_s": 0.10,
                    "status": "restarts=10",
                }
            ],
            "raw_rows": [
                {
                    "verified_a": True,
                    "verified_b": True,
                    "high_load": False,
                    "busy_mean": 0.2,
                    "startup_ms_a": 2.0,
                }
            ],
            "anytime_rows": anytime,
            "provenance": {"cpu_model": "test", "cpu_count": 4},
            "protocol_commit": "f3ff26a",
            "upstream_rows": [
                {
                    "label": "rko_main vs upstream_v3 (TSP)",
                    "ratio": 0.57,
                    "ci_low": 0.50,
                    "ci_high": 0.65,
                    "decision": "inferior",
                }
            ],
        }
    )
    assert "<svg" in svg_forest
    assert "<svg" in svg_any
    assert r"\documentclass" in tex
    assert "f3ff26a" in tex
