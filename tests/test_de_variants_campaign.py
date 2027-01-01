"""Offline unit tests for the #279 / #248 differential evolution qualification harness.

Objective:
- Check the gain sign per family, the contrast decision per regime, failed-run retention, arm
  and budget wiring, AB/BA balance, catalog coverage and report rendering.

Technical approach:
- Hand-computed fixtures and `tmp_path` directories; no network and no solver runs, except a
  deliberately failing subprocess that proves failures become rows.

Flow (pseudocode):
1. Compare `relative_gain` with hand-computed TSP, QAP and MDKP values.
2. Feed synthetic summary rows into `contrast_decision` for both regimes.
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
from benchmarks.de_variants.report import contrast_decision
from benchmarks.de_variants.report import relative_gain
from benchmarks.de_variants.report import summarize_rows
from benchmarks.de_variants.report import write_artifacts
from benchmarks.de_variants.run_campaign import COHORT
from benchmarks.de_variants.run_campaign import CONTRASTS
from benchmarks.de_variants.run_campaign import ArmOutcome
from benchmarks.de_variants.run_campaign import ResolvedInstance
from benchmarks.de_variants.run_campaign import build_command
from benchmarks.de_variants.run_campaign import make_pair_row
from benchmarks.de_variants.run_campaign import run_single
from benchmarks.measurement.paired import randomized_order
from benchmarks.paper_set.catalog import all_sources
from pathlib import Path
from typing import Any

TSP = ResolvedInstance("tsp", "eil51", Path("eil51.tsp"), 0)


def _outcome(objective: float) -> ArmOutcome:
    """Build a verified outcome with fixed timing.

    Args:
        objective (float): Objective value.

    Returns:
        ArmOutcome: Verified, feasible outcome.
    """
    return ArmOutcome(objective, 0.1, 10_000, True, True, 0.1)


def _summary(regime: str, verdict: str, admissible: int = 30) -> dict[str, Any]:
    """Build a minimal summary row for decision tests.

    Args:
        regime (str): `fixed_eval` or `equal_wall`.
        verdict (str): Cell verdict.
        admissible (int): Admissible pairs out of 30.

    Returns:
        dict[str, Any]: Summary row with the fields `contrast_decision` reads.
    """
    return {"regime": regime, "verdict": verdict, "pairs": 30, "admissible_pairs": admissible}


def test_relative_gain_matches_hand_computed_values() -> None:
    """Minimization gains favor lower B; maximization gains favor higher B."""
    assert math.isclose(relative_gain("tsp", 400.0, 380.0), 0.05)
    assert math.isclose(relative_gain("qap", 100.0, 110.0), -0.10)
    assert math.isclose(relative_gain("mdkp", 200.0, 210.0), 0.05)
    assert math.isnan(relative_gain("tsp", math.nan, 1.0))


def test_contrast_decision_gates_admissibility_only_for_equal_wall() -> None:
    """Regression dominates; a loaded host blocks promotion only under equal wall time."""
    mixed = [_summary("fixed_eval", "superior"), _summary("fixed_eval", "regression")]
    assert contrast_decision(mixed)[0] == "Not supported"
    loaded_eval = [_summary("fixed_eval", "superior", 0), _summary("fixed_eval", "inconclusive", 0)]
    assert contrast_decision(loaded_eval) == (
        "Supported",
        "superior family and no regression; 60 pairs",
    )
    loaded_wall = [
        _summary("equal_wall", "superior", 10),
        _summary("equal_wall", "inconclusive", 10),
    ]
    assert contrast_decision(loaded_wall)[0] == "Supported, not admissible"
    assert contrast_decision([_summary("equal_wall", "inconclusive")])[0] == "Inconclusive"


def test_failed_run_becomes_a_row_and_never_raises() -> None:
    """A non-zero exit yields NaN fields and stays in the summary pair count."""
    failed = run_single([sys.executable, "-c", "raise SystemExit(3)"])
    assert not failed.verified and math.isnan(failed.objective)
    row = make_pair_row(("equal_wall", "de_vs_pso", TSP, 1, "BA"), _outcome(426.0), failed)
    assert math.isnan(row["rel_gain"]) and math.isnan(row["time_ratio"])
    summary = summarize_rows([row])[0]
    assert summary["pairs"] == 1 and summary["verified_pairs"] == 0
    assert summary["wins"] + summary["ties"] + summary["losses"] == 0


def test_build_command_wires_arm_flags_and_regime_budget() -> None:
    """Arm flags follow the mode, and each regime sets exactly one budget flag."""
    arms = {name: (arm_a, arm_b) for name, arm_a, arm_b in CONTRASTS}
    assert arms["de_vs_brkga"] == (("single:brkga",), ("single:de",))
    metropolis = build_command(Path("bin"), TSP, arms["metropolis_vs_greedy"][1], "fixed_eval", 3)
    mode = metropolis.index("--mode")
    assert metropolis[mode + 1 : mode + 4] == ["single:de", "--de-metropolis", "on"]
    assert "--total-evaluations" in metropolis and "--time-limit" not in metropolis
    wall = build_command(Path("bin"), TSP, ("single:pso",), "equal_wall", 3)
    assert wall[wall.index("--time-limit") + 1] == "0.1" and "--total-evaluations" not in wall


def test_cohort_is_in_catalog_and_order_is_balanced() -> None:
    """Every cohort source resolves and ten pairs split five AB and five BA."""
    names = {(src.family, src.name) for src in all_sources(("tsp", "mdkp", "qap"))}
    assert all((family, name) in names for family, _, name, _ in COHORT)
    schedule = randomized_order(10, random.Random(248279))
    firsts = [arm for arm, _ in schedule[::2]]
    assert firsts.count("A") == 5 and firsts.count("B") == 5
    assert sorted(index for _, index in schedule[::2]) == list(range(10))


def test_report_table_rows_match_column_spec(tmp_path: Path) -> None:
    """Every table row has ten cells and the text is escaped for LaTeX."""
    rows = [
        make_pair_row(("fixed_eval", "de_vs_brkga", TSP, 0, "AB"), _outcome(430.0), _outcome(420.0))
    ]
    host = {"kernel": "6.1", "machine": "x86_64", "cpu_count": 6}
    write_artifacts(tmp_path, rows, host, "abc1234")
    tex = (tmp_path / "report.tex").read_text(encoding="utf-8")
    assert "{@{}lllrrrrrrl@{}}" in tex
    body = tex.split("\\midrule\n", 1)[1].split("\\bottomrule", 1)[0]
    table_rows = [line for line in body.splitlines() if line.endswith("\\\\")]
    assert table_rows and all(line.count("&") == 9 for line in table_rows)
    assert "de\\_vs\\_brkga" in tex and "fixed\\_eval" in tex and "fixed_eval" not in tex
    assert "x86\\_64, 6 CPUs" in tex
    assert (tmp_path / "summary.csv").read_text(encoding="utf-8").startswith("regime,")
