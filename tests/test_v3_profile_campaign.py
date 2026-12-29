"""Tests for the #267 RKO v3 parameter-profile campaign harness and artifacts.

Objective:
- Verify minimization cost sign conversion, group summarization, decision classification,
  SVG/LaTeX rendering, and committed #267 campaign artifacts.

Technical approach:
- Run pure unit checks on synthetic paired records and inspect committed `summary.csv`,
  `paired_differences.svg`, and `report.tex`.

Flow (pseudocode):
1. Verify `minimization_cost` across TSP, MDKP, and QAP.
2. Verify `summarize_group` and `profile_decision` for superior, regression, and inconclusive data.
3. Verify all 12 regime/adaptation/family cells exist in `summary.csv` with 100% verification.

Important criteria:
- Zero network calls or long solver runs during unit tests.

Inputs/Outputs:
- Input: synthetic paired records and committed artifact paths.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import csv
import random
from benchmarks.v3_profile.report import profile_decision
from benchmarks.v3_profile.report import render_latex
from benchmarks.v3_profile.report import render_svg
from benchmarks.v3_profile.run_campaign import minimization_cost
from benchmarks.v3_profile.run_campaign import summarize_group
from pathlib import Path

CAMPAIGN_DIR = Path("benchmarks/v3_profile")


def _row(rel_gain: float) -> dict[str, object]:
    """Build one synthetic paired record for statistical unit tests.

    Args:
        rel_gain (float): Paired relative improvement of V3 over Default.

    Returns:
        dict[str, object]: Minimal paired record accepted by `summarize_group`.
    """
    return {
        "rel_gain": rel_gain,
        "time_ratio": 1.0,
        "eval_ratio": 1.0,
        "evals_a": 10_000,
        "evals_b": 10_000,
        "verified_a": True,
        "verified_b": True,
        "high_load": False,
        "load_1m_max": 0.4,
    }


def test_minimization_cost_negates_mdkp_only() -> None:
    """MDKP profits are negated while TSP and QAP costs remain positive."""
    assert minimization_cost("mdkp", 3800.0) == -3800.0
    assert minimization_cost("tsp", 426.0) == 426.0
    assert minimization_cost("qap", 578.0) == 578.0


def test_summarize_group_and_profile_decision() -> None:
    """Verify superior, regression, and inconclusive profile decisions."""
    rng = random.Random(11)
    sup = summarize_group([_row(0.02) for _ in range(10)], rng)
    reg = summarize_group([_row(-0.02) for _ in range(10)], rng)
    inc = summarize_group([_row(0.0) for _ in range(10)], rng)
    assert profile_decision([{"adaptation": "adaptive", **sup}], "adaptive")[0] == "Supported"
    assert profile_decision([{"adaptation": "adaptive", **reg}], "adaptive")[0] == "Not supported"
    assert profile_decision([{"adaptation": "adaptive", **inc}], "adaptive")[0] == "Inconclusive"


def test_committed_v3_profile_artifacts_complete() -> None:
    """Committed #267 artifacts cover all 12 regime/adaptation/family cells."""
    summary_path = CAMPAIGN_DIR / "summary.csv"
    assert (CAMPAIGN_DIR / "protocol.md").is_file()
    assert summary_path.is_file()
    assert (CAMPAIGN_DIR / "paired_differences.svg").is_file()
    assert (CAMPAIGN_DIR / "report.tex").is_file()

    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert all(int(row["verified_pairs"]) == int(row["pairs"]) == 30 for row in rows)
    assert "<svg" in render_svg(rows)
    tex = render_latex(rows, [_row(0.0)], {"git_commit": "abc1234", "kernel": "linux"}, "621c270")
    assert "ParameterProfile::V3" in tex
