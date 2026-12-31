"""Offline unit tests for the #279 / #237 RVND orchestration qualification harness.

Objective:
- Verify CLI command assembly, minimization sign convention, bootstrap CI determinism,
  preregistered decision classification, and SVG/LaTeX rendering without running the solver.

Technical approach:
- Exercise `run_campaign.py` and `report.py` directly on synthetic paired rows.

Flow (pseudocode):
1. Check command vectors for every arm and both budget regimes.
2. Check minimization cost conversion, bootstrap determinism, and cell/contrast verdicts.
3. Check SVG and LaTeX output integrity (including LaTeX escaping of `#` and `_`).

Important criteria:
- Zero network calls and zero solver invocations; fast deterministic execution.

Inputs/Outputs:
- Input: synthetic `RunSpec` and summary/raw row dictionaries.
- Output: pytest assertions.
"""

from __future__ import annotations

from benchmarks.rvnd_orchestration.report import contrast_decision
from benchmarks.rvnd_orchestration.report import escape_tex
from benchmarks.rvnd_orchestration.report import render_latex
from benchmarks.rvnd_orchestration.report import render_svg
from benchmarks.rvnd_orchestration.run_campaign import ARMS
from benchmarks.rvnd_orchestration.run_campaign import INSTANCES
from benchmarks.rvnd_orchestration.run_campaign import RunSpec
from benchmarks.rvnd_orchestration.run_campaign import bootstrap_ci
from benchmarks.rvnd_orchestration.run_campaign import build_command
from benchmarks.rvnd_orchestration.run_campaign import classify_cell
from benchmarks.rvnd_orchestration.run_campaign import minimization_cost
from benchmarks.rvnd_orchestration.run_campaign import summarize_rows
from pathlib import Path
from typing import Any


def test_build_command_encodes_rvnd_arms_and_regimes() -> None:
    """Verify CLI flags for each RVND arm across fixed-eval and equal-wall regimes."""
    spec = INSTANCES[0]
    for arm, (order, sweeps, inline_nm) in ARMS.items():
        fixed_cmd = build_command(
            RunSpec(Path("/bin/rko"), Path("/tmp/a.tsp"), spec, "fixed_eval", arm, 3)
        )
        assert fixed_cmd[fixed_cmd.index("--rvnd-order") + 1] == order
        assert fixed_cmd[fixed_cmd.index("--rvnd-max-sweeps") + 1] == sweeps
        assert fixed_cmd[fixed_cmd.index("--rvnd-inline-nm") + 1] == inline_nm
        assert "--total-evaluations" in fixed_cmd
        assert "--time-limit" not in fixed_cmd

        wall_cmd = build_command(
            RunSpec(Path("/bin/rko"), Path("/tmp/a.tsp"), spec, "equal_wall", arm, 3)
        )
        assert "--time-limit" in wall_cmd
        assert "--total-evaluations" not in wall_cmd


def test_minimization_cost_flips_only_mdkp() -> None:
    """Verify MDKP profit is negated while TSP and QAP keep raw minimization costs."""
    assert minimization_cost("mdkp", 3800.0) == -3800.0
    assert minimization_cost("tsp", 426.0) == 426.0
    assert minimization_cost("qap", 578.0) == 578.0


def test_bootstrap_ci_is_deterministic_and_ordered() -> None:
    """Verify bootstrap CI is reproducible for a fixed seed and preserves low <= high."""
    sample = [0.01, -0.002, 0.004, 0.008, 0.0, 0.003, -0.001, 0.005, 0.002, 0.006]
    first = bootstrap_ci(sample, seed=237, resamples=500)
    second = bootstrap_ci(sample, seed=237, resamples=500)
    assert first == second
    assert first[0] <= first[1]


def test_classify_cell_and_contrast_decision_follow_preregistered_rules() -> None:
    """Verify superiority, regression, and inconclusive classifications."""
    assert classify_cell(0.006, 0.015, 0.01) == "superior"
    assert classify_cell(0.006, 0.015, 0.20) == "inconclusive"
    assert classify_cell(-0.02, -0.006, 0.01) == "regression"
    assert classify_cell(-0.002, 0.004, 0.50) == "inconclusive"

    reg = [{"contrast": "random_vs_legacy", "verdict": "regression"}]
    sup = [{"contrast": "random_vs_legacy", "verdict": "superior"}]
    inc = [{"contrast": "random_vs_legacy", "verdict": "inconclusive"}]
    assert contrast_decision(reg, "random_vs_legacy")[0] == "Not supported"
    assert contrast_decision(sup, "random_vs_legacy")[0] == "Supported"
    assert contrast_decision(inc, "random_vs_legacy")[0] == "Inconclusive"


def test_summarize_and_render_artifacts_escape_latex_cleanly() -> None:
    """Verify summary aggregation, SVG rendering, and escaped LaTeX output."""
    raw_rows: list[dict[str, Any]] = [
        {
            "regime": "fixed_eval",
            "contrast": "random_vs_legacy",
            "arm_a": "legacy",
            "arm_b": "random",
            "family": "tsp",
            "instance": "eil51",
            "seed": seed,
            "order": "AB",
            "cost_a": 500.0,
            "cost_b": 495.0,
            "rel_gain": 0.01,
            "evals_a": 10000,
            "evals_b": 10000,
            "elapsed_a": 0.05,
            "elapsed_b": 0.052,
            "feasible_a": True,
            "feasible_b": True,
            "verified_a": True,
            "verified_b": True,
            "busy_a": 0.1,
            "busy_b": 0.12,
            "load_flagged": False,
        }
        for seed in range(10)
    ]
    summaries = summarize_rows(raw_rows)
    assert len(summaries) == 1
    assert summaries[0]["verdict"] == "superior"

    svg = render_svg(summaries)
    assert svg.startswith("<svg ")
    assert "random_vs_legacy" in svg

    host = {"machine": "test_cpu", "cpu_count": 6, "kernel": "linux"}
    tex = render_latex(summaries, raw_rows, host, "422b196")
    assert r"\#279 / \#237" in tex
    assert r"test\_cpu" in tex
    assert escape_tex("a_b#c") == r"a\_b\#c"
