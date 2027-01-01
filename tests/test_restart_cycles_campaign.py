"""Offline unit tests for the #279 / #247 restart-cycle qualification harness.

Objective:
- Check the gain sign per family, cell and contrast decisions, the parity rule, failed-run
  retention, command wiring per regime, AB/BA balance, catalog coverage and report rendering.

Technical approach:
- Hand-computed fixtures and `tmp_path` directories; no network and no solver runs, except a
  deliberately failing subprocess that proves failures become rows.

Flow (pseudocode):
1. Compare `relative_gain` with hand-computed TSP, QAP and MDKP values.
2. Feed synthetic summary rows into `contrast_decision` and raw rows into `parity_decision`.
3. Run `run_single` on a failing command and build rows from failed outcomes.
4. Render the report and count table cells against the column specification.

Important criteria:
- No dependence on committed campaign outputs.

Inputs/Outputs:
- Input: synthetic rows and temporary directories.
- Output: pytest assertions.
"""

from __future__ import annotations

import math
import random
import sys
from benchmarks.measurement.paired import randomized_order
from benchmarks.paper_set.catalog import all_sources
from benchmarks.restart_cycles.report import contrast_decision
from benchmarks.restart_cycles.report import parity_decision
from benchmarks.restart_cycles.report import relative_gain
from benchmarks.restart_cycles.report import summarize_rows
from benchmarks.restart_cycles.report import write_artifacts
from benchmarks.restart_cycles.run_campaign import COHORT
from benchmarks.restart_cycles.run_campaign import ArmOutcome
from benchmarks.restart_cycles.run_campaign import ResolvedInstance
from benchmarks.restart_cycles.run_campaign import build_command
from benchmarks.restart_cycles.run_campaign import make_pair_row
from benchmarks.restart_cycles.run_campaign import run_single
from pathlib import Path
from typing import Any

TSP = ResolvedInstance("tsp", "eil51", Path("eil51.tsp"), 0)


def _outcome(objective: float, cycles: int) -> ArmOutcome:
    """Build a verified outcome with fixed timing.

    Args:
        objective (float): Objective value.
        cycles (int): Executed cycles.

    Returns:
        ArmOutcome: Verified, feasible outcome.
    """
    return ArmOutcome(objective, 0.1, 10_000, cycles, True, True, 0.1)


def _summary(verdict: str, admissible: int = 30) -> dict[str, Any]:
    """Build a minimal summary row for decision tests.

    Args:
        verdict (str): Cell verdict.
        admissible (int): Admissible pairs out of 30.

    Returns:
        dict[str, Any]: Summary row with the fields `contrast_decision` reads.
    """
    return {"verdict": verdict, "pairs": 30, "admissible_pairs": admissible}


def test_relative_gain_matches_hand_computed_values() -> None:
    """Minimization gains favor lower B; maximization gains favor higher B."""
    assert math.isclose(relative_gain("tsp", 400.0, 380.0), 0.05)
    assert math.isclose(relative_gain("qap", 100.0, 110.0), -0.10)
    assert math.isclose(relative_gain("mdkp", 200.0, 210.0), 0.05)
    assert math.isnan(relative_gain("tsp", math.nan, 1.0))


def test_contrast_decision_applies_preregistered_rule() -> None:
    """Regression dominates, superiority needs admissibility, otherwise inconclusive."""
    assert contrast_decision([_summary("superior"), _summary("regression")])[0] == "Not supported"
    assert contrast_decision([_summary("superior"), _summary("inconclusive")])[0] == "Supported"
    loaded = [_summary("superior", 10), _summary("inconclusive", 10)]
    assert contrast_decision(loaded)[0] == "Supported, not admissible"
    assert contrast_decision([_summary("inconclusive")])[0] == "Inconclusive"


def test_parity_requires_exact_ties_and_one_cycle() -> None:
    """A tie with two executed cycles, or any gain, violates parity."""
    context = ("fixed_eval", "half_vs_single", TSP, 0, "AB")
    tie = make_pair_row(context, _outcome(426.0, 1), _outcome(426.0, 1))
    assert parity_decision([tie]) == ("Holds", "1/1 pairs tie exactly with one executed cycle")
    restarted = make_pair_row(context, _outcome(426.0, 1), _outcome(426.0, 2))
    assert parity_decision([tie, restarted])[0] == "Violated"
    better = make_pair_row(context, _outcome(426.0, 1), _outcome(420.0, 1))
    assert parity_decision([better])[0] == "Violated"


def test_failed_run_becomes_a_row_and_never_raises() -> None:
    """A non-zero exit yields NaN fields and stays in the summary pair count."""
    failed = run_single([sys.executable, "-c", "raise SystemExit(3)"])
    assert not failed.verified and math.isnan(failed.objective) and failed.cycles == 0
    row = make_pair_row(("capped", "half_vs_single", TSP, 1, "BA"), _outcome(426.0, 1), failed)
    assert math.isnan(row["rel_gain"]) and math.isnan(row["time_ratio"])
    summary = summarize_rows([row])[0]
    assert summary["pairs"] == 1 and summary["verified_pairs"] == 0
    assert summary["wins"] + summary["ties"] + summary["losses"] == 0


def test_build_command_wires_fraction_and_regime_budgets() -> None:
    """Each regime sets exactly its preregistered budget flags."""
    fixed = build_command(Path("bin"), TSP, 0.5, "fixed_eval", 3)
    capped = build_command(Path("bin"), TSP, 0.25, "capped", 3)
    wall = build_command(Path("bin"), TSP, 1.0, "equal_wall", 3)
    assert fixed[fixed.index("--restart-fraction") + 1] == "0.5"
    assert "--total-evaluations" in fixed and "--time-limit" not in fixed
    assert "--total-evaluations" in capped and capped[capped.index("--time-limit") + 1] == "0.32"
    assert "--total-evaluations" not in wall and "--time-limit" in wall


def test_cohort_is_in_catalog_and_order_is_balanced() -> None:
    """Every cohort source resolves and ten pairs split five AB and five BA."""
    names = {(src.family, src.name) for src in all_sources(("tsp", "mdkp", "qap"))}
    assert all((family, name) in names for family, _, name, _ in COHORT)
    schedule = randomized_order(10, random.Random(247279))
    firsts = [arm for arm, _ in schedule[::2]]
    assert firsts.count("A") == 5 and firsts.count("B") == 5
    assert sorted(index for _, index in schedule[::2]) == list(range(10))


def test_report_table_rows_match_column_spec(tmp_path: Path) -> None:
    """Every table row has eleven cells and the text is escaped for LaTeX."""
    context = ("equal_wall", "quarter_vs_single", TSP, 0, "AB")
    rows = [make_pair_row(context, _outcome(430.0, 1), _outcome(420.0, 4))]
    host = {"kernel": "6.1", "machine": "x86_64", "cpu_count": 6}
    write_artifacts(tmp_path, rows, host, "abc1234")
    tex = (tmp_path / "report.tex").read_text(encoding="utf-8")
    assert "{@{}lllrrrrrrrl@{}}" in tex
    body = tex.split("\\midrule\n", 1)[1].split("\\bottomrule", 1)[0]
    table_rows = [line for line in body.splitlines() if line.endswith("\\\\")]
    assert table_rows and all(line.count("&") == 10 for line in table_rows)
    assert "quarter\\_vs\\_single" in tex and "\\text{" not in tex
    assert "x86\\_64, 6 CPUs" in tex
    assert "fixed\\_eval" in tex and "fixed_eval" not in tex
    assert (tmp_path / "summary.csv").read_text(encoding="utf-8").startswith("regime,")
