"""Offline unit tests for the #279 / #246 NM exchange qualification harness.

Objective:
- Verify sign conventions for minimization and maximization families, preregistered cell and
  contrast decision logic, failed-run retention, AB/BA order balance, catalog lookup consistency,
  and LaTeX/SVG report rendering without invoking external networks or long solver sweeps.

Technical approach:
- Uses hand-computed synthetic fixtures and `tmp_path` output directories to test
  `benchmarks.nm_exchange.report` and `benchmarks.nm_exchange.run_campaign`.

Flow (pseudocode):
1. Check `relative_gain` on known TSP/QAP (min) and MDKP (max) values.
2. Verify `classify_cell` and `contrast_decision` including overhead breaches.
3. Verify `run_single` retains failed exits without raising, and `make_pair_row` handles NaN.
4. Confirm every `COHORT` source key exists in `benchmarks.paper_set.catalog.all_sources`.
5. Render SVG and LaTeX from synthetic pairs and verify column counts and escaping.

Important criteria:
- Zero network calls and zero dependence on committed benchmark outputs.

Inputs/Outputs:
- Input: synthetic paired rows and temporary directories.
- Output: pytest assertions.
"""

from __future__ import annotations

import math
import random
from benchmarks.measurement.paired import randomized_order
from benchmarks.nm_exchange.report import classify_cell
from benchmarks.nm_exchange.report import contrast_decision
from benchmarks.nm_exchange.report import relative_gain
from benchmarks.nm_exchange.report import summarize_rows
from benchmarks.nm_exchange.report import write_artifacts
from benchmarks.nm_exchange.run_campaign import COHORT
from benchmarks.nm_exchange.run_campaign import ArmOutcome
from benchmarks.nm_exchange.run_campaign import ArmSpec
from benchmarks.nm_exchange.run_campaign import ResolvedInstance
from benchmarks.nm_exchange.run_campaign import build_command
from benchmarks.nm_exchange.run_campaign import make_pair_row
from benchmarks.nm_exchange.run_campaign import run_single
from benchmarks.paper_set.catalog import all_sources
from pathlib import Path
from typing import Any


def test_relative_gain_sign_conventions_hand_computed() -> None:
    """Verify positive gain favors Arm B for both minimization and maximization families."""
    assert math.isclose(relative_gain("tsp", 100.0, 90.0), 0.10, rel_tol=1e-12)
    assert math.isclose(relative_gain("qap", 100.0, 110.0), -0.10, rel_tol=1e-12)
    assert math.isclose(relative_gain("mdkp", 100.0, 110.0), 0.10, rel_tol=1e-12)
    assert math.isclose(relative_gain("mdkp", 100.0, 90.0), -0.10, rel_tol=1e-12)
    assert math.isnan(relative_gain("tsp", math.nan, 90.0))


def test_cell_and_contrast_decisions_cover_overhead_and_regression() -> None:
    """Verify preregistered cell classification and contrast-level decision rules."""
    assert classify_cell(0.01, 0.03, 0.01) == "superior"
    assert classify_cell(-0.03, -0.01, 0.01) == "regression"
    assert classify_cell(-0.002, 0.01, 0.01) == "inconclusive"
    assert classify_cell(0.01, 0.03, 0.20) == "inconclusive"

    inc_ok = [
        {
            "regime": "fixed_eval",
            "verdict": "inconclusive",
            "median_time_ratio": 1.01,
            "median_eval_ratio": 1.0,
        },
        {
            "regime": "equal_wall",
            "verdict": "inconclusive",
            "median_time_ratio": 1.0,
            "median_eval_ratio": 0.99,
        },
    ]
    assert contrast_decision("gated_vs_current_1t", inc_ok)[0] == "Inconclusive"

    inc_slow = [
        {
            "regime": "fixed_eval",
            "verdict": "inconclusive",
            "median_time_ratio": 1.08,
            "median_eval_ratio": 1.0,
        },
    ]
    assert contrast_decision("gated_vs_current_1t", inc_slow)[0] == "Not supported"
    assert contrast_decision("gated_vs_independent_1t", inc_slow)[0] == "Inconclusive"

    sup_ok = [
        {
            "regime": "fixed_eval",
            "verdict": "superior",
            "median_time_ratio": 1.02,
            "median_eval_ratio": 1.0,
        },
    ]
    assert contrast_decision("gated_vs_current_1t", sup_ok)[0] == "Supported"

    reg = [
        {
            "regime": "fixed_eval",
            "verdict": "superior",
            "median_time_ratio": 1.0,
            "median_eval_ratio": 1.0,
        },
        {
            "regime": "equal_wall",
            "verdict": "regression",
            "median_time_ratio": 1.0,
            "median_eval_ratio": 1.0,
        },
    ]
    assert contrast_decision("gated_vs_current_1t", reg)[0] == "Not supported"


def test_cohort_sources_exist_in_catalog_and_schedule_is_balanced() -> None:
    """Confirm every COHORT entry maps to a pinned catalog source and AB/BA order is balanced."""
    source_keys = {(src.family, src.name) for src in all_sources(("tsp", "mdkp", "qap"))}
    for family, _label, src_name, _index in COHORT:
        assert (family, src_name) in source_keys

    schedule = randomized_order(10, random.Random(246279))
    orders = [f"{schedule[i][0]}{schedule[i + 1][0]}" for i in range(0, len(schedule), 2)]
    assert orders.count("AB") == 5
    assert orders.count("BA") == 5


def test_failed_run_is_recorded_and_never_dropped() -> None:
    """Verify non-zero subprocess exits return an unverified ArmOutcome instead of raising."""
    outcome = run_single(["python3", "-c", "import sys; sys.exit(2)"])
    assert outcome.verified is False
    assert outcome.feasible is False
    assert math.isnan(outcome.objective)
    inst = ResolvedInstance("tsp", "eil51", Path("eil51.tsp"), 0)
    ok = ArmOutcome(450.0, 0.05, 10000, True, True, 0.20)
    row = make_pair_row(("fixed_eval", "gated_vs_current_1t", inst, 0, "AB"), ok, outcome)
    assert row["verified_a"] is True
    assert row["verified_b"] is False
    assert math.isnan(row["rel_gain"])


def test_build_command_wires_nm_exchange_and_regime() -> None:
    """Verify CLI flags for fixed-work and equal-wall regimes."""
    inst = ResolvedInstance("mdkp", "mknapcb1:0", Path("mknapcb1.txt"), 0)
    arm = ArmSpec("default", "adaptive", "on")
    cmd_eval = build_command(Path("rko-paper-set"), inst, arm, "fixed_eval", 3)
    assert "--nm-exchange" in cmd_eval and cmd_eval[cmd_eval.index("--nm-exchange") + 1] == "on"
    assert "--total-evaluations" in cmd_eval
    cmd_wall = build_command(Path("rko-paper-set"), inst, arm, "equal_wall", 3)
    assert "--time-limit" in cmd_wall


def test_report_artifacts_have_valid_latex_columns_and_no_text_macro(tmp_path: Path) -> None:
    """Render synthetic artifacts and check LaTeX column counts, escaping, and SVG output."""
    inst = ResolvedInstance("tsp", "eil51", Path("eil51.tsp"), 0)
    raw: list[dict[str, Any]] = []
    for seed in range(10):
        out_a = ArmOutcome(500.0, 0.04, 10000, True, True, 0.30)
        out_b = ArmOutcome(495.0, 0.041, 10000, True, True, 0.35)
        raw.append(
            make_pair_row(("fixed_eval", "gated_vs_current_1t", inst, seed, "AB"), out_a, out_b)
        )
    summaries = summarize_rows(raw)
    host = {"machine": "x86_64", "cpu_count": 6, "kernel": "test_kernel"}
    write_artifacts(tmp_path, summaries, raw, host, "89e0688")

    tex = (tmp_path / "report.tex").read_text(encoding="utf-8")
    svg = (tmp_path / "paired_differences.svg").read_text(encoding="utf-8")
    assert "<svg " in svg and "</svg>" in svg
    assert r"\text{" not in tex
    assert "10/10 independently verified" in tex
    for line in tex.splitlines():
        if line.startswith("fixed\\_eval &"):
            assert line.count(" & ") == 9
