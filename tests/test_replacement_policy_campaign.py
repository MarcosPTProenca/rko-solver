"""Tests for the #274 replacement-policy qualification campaign harness and artifacts.

Objective:
- Verify the minimization cost conversion, group statistical summarization, decision rules,
  SVG/LaTeX rendering, and committed #274 campaign artifacts.

Technical approach:
- Exercise `benchmarks.replacement_policy.run_campaign` and `benchmarks.replacement_policy.report`
  on deterministic synthetic fixtures and inspect the committed summary CSV and LaTeX report.

Flow (pseudocode):
1. Check `minimization_cost` sign semantics across families.
2. Check `summarize_group` and `policy_decision` under superior, regression, and inconclusive cases.
3. Verify the committed `summary.csv`, `paired_differences.svg`, and `report.tex` exist and pass
   structural checks.

Important criteria:
- Zero network calls or long solver runs during unit tests.

Inputs/Outputs:
- Input: synthetic paired records and committed campaign artifact paths.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import csv
import random
from benchmarks.replacement_policy.report import policy_decision
from benchmarks.replacement_policy.report import render_latex
from benchmarks.replacement_policy.report import render_svg
from benchmarks.replacement_policy.run_campaign import minimization_cost
from benchmarks.replacement_policy.run_campaign import summarize_group
from pathlib import Path

CAMPAIGN_DIR = Path("benchmarks/replacement_policy")


def _row(rel_gain: float, verified: bool = True) -> dict[str, object]:
    """Build one synthetic paired record for statistical unit tests.

    Args:
        rel_gain (float): Paired relative improvement of candidate over baseline.
        verified (bool): Whether both arms passed independent verification.

    Returns:
        dict[str, object]: Minimal paired record accepted by `summarize_group`.
    """
    return {
        "rel_gain": rel_gain,
        "time_ratio": 1.0,
        "eval_ratio": 1.0,
        "evals_a": 10_000,
        "evals_b": 10_000,
        "verified_a": verified,
        "verified_b": verified,
        "high_load": False,
        "load_1m_max": 0.5,
    }


def test_minimization_cost_negates_mdkp_only() -> None:
    """MDKP maximization profits are negated; TSP and QAP costs remain positive."""
    assert minimization_cost("mdkp", 3800.0) == -3800.0
    assert minimization_cost("tsp", 426.0) == 426.0
    assert minimization_cost("qap", 578.0) == 578.0


def test_summarize_group_and_policy_decision_outcomes() -> None:
    """Verify superior, regression, and inconclusive classifications."""
    rng = random.Random(7)
    superior = summarize_group([_row(0.02) for _ in range(10)], rng)
    assert superior["verdict"] == "superior"
    regression = summarize_group([_row(-0.02) for _ in range(10)], rng)
    assert regression["verdict"] == "regression"
    tied = summarize_group([_row(0.0) for _ in range(10)], rng)
    assert tied["verdict"] == "inconclusive"

    status_sup, _ = policy_decision([{"contrast": "rank", **superior}], "rank")
    assert status_sup == "Supported"
    status_reg, _ = policy_decision([{"contrast": "rank", **regression}], "rank")
    assert status_reg == "Not supported"
    status_inc, _ = policy_decision([{"contrast": "rank", **tied}], "rank")
    assert status_inc == "Inconclusive"


def test_committed_artifacts_present_and_complete() -> None:
    """Committed #274 campaign artifacts cover all 24 regime/capacity/contrast/family cells."""
    summary_path = CAMPAIGN_DIR / "summary.csv"
    assert (CAMPAIGN_DIR / "protocol.md").is_file()
    assert summary_path.is_file()
    assert (CAMPAIGN_DIR / "paired_differences.svg").is_file()
    assert (CAMPAIGN_DIR / "report.tex").is_file()

    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    assert all(int(row["verified_pairs"]) == int(row["pairs"]) == 30 for row in rows)
    svg = render_svg(rows)
    assert "<svg" in svg and "</svg>" in svg
    tex = render_latex(rows, [_row(0.0)], {"git_commit": "abc1234", "kernel": "linux"}, "839d1c2")
    assert "Cosine similarity caveat" in tex
