"""Offline unit tests for the #279 / #235 swap-neighborhood qualification harness.

Objective:
- Verify command construction, bootstrap CI determinism, cell verdicts, contrast decisions,
  LaTeX escaping, and SVG/TeX generation without executing solver binaries.

Technical approach:
- Exercise pure helper functions in `benchmarks.swap_neighborhood.run_campaign` and
  `benchmarks.swap_neighborhood.report` with synthetic paired rows.

Flow (pseudocode):
1. Verify CLI commands for `fixed_eval` and `equal_wall` across both `ls_strategy` values.
2. Verify bootstrap CI determinism and practical-margin classification rules.
3. Verify contrast decision rules require active-family superiority and reject any regression.
4. Verify SVG and LaTeX rendering escape `#` and `_` cleanly and report QAP parity counts.

Important criteria:
- Tests run completely offline with zero network or subprocess dependency.

Inputs/Outputs:
- Input: Synthetic paired rows and run jobs.
- Output: Pytest pass/fail status.
"""

from __future__ import annotations

from benchmarks.swap_neighborhood.report import build_latex
from benchmarks.swap_neighborhood.report import build_svg
from benchmarks.swap_neighborhood.report import evaluate_contrast
from benchmarks.swap_neighborhood.report import tex_escape
from benchmarks.swap_neighborhood.run_campaign import INSTANCES
from benchmarks.swap_neighborhood.run_campaign import RunJob
from benchmarks.swap_neighborhood.run_campaign import aggregate_campaign
from benchmarks.swap_neighborhood.run_campaign import assemble_command
from benchmarks.swap_neighborhood.run_campaign import compute_bootstrap_ci
from benchmarks.swap_neighborhood.run_campaign import to_minimization_cost
from benchmarks.swap_neighborhood.run_campaign import verdict_for_cell
from pathlib import Path


def test_assemble_command_sets_swap_neighborhood_and_ls_strategy() -> None:
    """Ensure CLI flags wire `--swap-neighborhood`, `--ls-strategy`, and regime budgets."""
    item = INSTANCES[0]
    cmd_fixed = assemble_command(
        RunJob(Path("/bin/rko"), Path("/tmp/eil51.tsp"), item, "fixed_eval", "sampled_s2", 3)
    )
    assert "--swap-neighborhood" in cmd_fixed
    assert cmd_fixed[cmd_fixed.index("--swap-neighborhood") + 1] == "sampled"
    assert cmd_fixed[cmd_fixed.index("--ls-strategy") + 1] == "2"
    assert cmd_fixed[cmd_fixed.index("--total-evaluations") + 1] == "10000"
    assert "--time-limit" not in cmd_fixed

    cmd_wall = assemble_command(
        RunJob(Path("/bin/rko"), Path("/tmp/eil51.tsp"), item, "equal_wall", "exhaustive_s1", 4)
    )
    assert cmd_wall[cmd_wall.index("--swap-neighborhood") + 1] == "exhaustive"
    assert cmd_wall[cmd_wall.index("--ls-strategy") + 1] == "1"
    assert cmd_wall[cmd_wall.index("--time-limit") + 1] == "0.1"
    assert "--total-evaluations" not in cmd_wall


def test_minimization_cost_flips_mdkp_only() -> None:
    """Ensure MDKP maximization profits are negated while TSP and QAP keep sign."""
    assert to_minimization_cost("mdkp", 24000.0) == -24000.0
    assert to_minimization_cost("tsp", 426.0) == 426.0
    assert to_minimization_cost("qap", 578.0) == 578.0


def test_bootstrap_ci_and_verdict_classification() -> None:
    """Ensure bootstrap intervals are deterministic and respect +/-0.5% margins."""
    gains = [0.012, 0.015, 0.009, 0.011, 0.014, 0.010, 0.013, 0.016, 0.008, 0.012]
    assert compute_bootstrap_ci(gains) == compute_bootstrap_ci(gains)
    lo, hi = compute_bootstrap_ci(gains)
    assert lo > 0.005
    assert verdict_for_cell(lo, hi, 0.002) == "superior"
    assert verdict_for_cell(lo, hi, 0.10) == "inconclusive"
    assert verdict_for_cell(-0.02, -0.006, 0.5) == "regression"
    assert verdict_for_cell(-0.002, 0.003, 0.5) == "inconclusive"


def test_evaluate_contrast_enforces_active_families_and_regression_veto() -> None:
    """Verify Supported requires active family (`tsp`/`mdkp`) and any regression vetoes."""
    rows_sup = [
        {"contrast": "sampled_vs_exhaustive_s1", "family": "tsp", "verdict": "superior"},
        {"contrast": "sampled_vs_exhaustive_s1", "family": "mdkp", "verdict": "inconclusive"},
        {"contrast": "sampled_vs_exhaustive_s1", "family": "qap", "verdict": "inconclusive"},
    ]
    assert evaluate_contrast(rows_sup, "sampled_vs_exhaustive_s1")[0] == "Supported"

    rows_veto = [
        {"contrast": "sampled_vs_exhaustive_s1", "family": "tsp", "verdict": "superior"},
        {"contrast": "sampled_vs_exhaustive_s1", "family": "mdkp", "verdict": "regression"},
    ]
    assert evaluate_contrast(rows_veto, "sampled_vs_exhaustive_s1")[0] == "Not supported"

    rows_qap_only = [
        {"contrast": "sampled_vs_exhaustive_s1", "family": "qap", "verdict": "superior"},
        {"contrast": "sampled_vs_exhaustive_s1", "family": "tsp", "verdict": "inconclusive"},
    ]
    assert evaluate_contrast(rows_qap_only, "sampled_vs_exhaustive_s1")[0] == "Inconclusive"


def test_aggregate_and_render_svg_and_latex() -> None:
    """Verify summary aggregation, LaTeX escaping, QAP parity count, and SVG output."""
    raw = [
        {
            "regime": "fixed_eval",
            "contrast": "sampled_vs_exhaustive_s1",
            "family": "tsp",
            "cost_a": 100.0,
            "cost_b": 100.0,
            "rel_gain": 0.0,
            "evals_a": 10000,
            "evals_b": 10000,
            "elapsed_a": 0.05,
            "elapsed_b": 0.04,
            "feasible_a": True,
            "feasible_b": True,
            "verified_a": True,
            "verified_b": True,
            "busy_a": 0.1,
            "busy_b": 0.1,
            "load_flagged": False,
        },
        {
            "regime": "fixed_eval",
            "contrast": "sampled_vs_exhaustive_s1",
            "family": "qap",
            "cost_a": 578.0,
            "cost_b": 578.0,
            "rel_gain": 0.0,
            "evals_a": 10000,
            "evals_b": 10000,
            "elapsed_a": 0.01,
            "elapsed_b": 0.01,
            "feasible_a": True,
            "feasible_b": True,
            "verified_a": True,
            "verified_b": True,
            "busy_a": 0.1,
            "busy_b": 0.1,
            "load_flagged": False,
        },
    ]
    summaries = aggregate_campaign(raw)
    assert len(summaries) == 2
    svg = build_svg(summaries)
    assert svg.startswith("<svg ")
    assert "Sampled Swap Neighborhood" in svg
    tex = build_latex(
        summaries, raw, {"kernel": "1_k", "machine": "x86#64", "cpu_count": 6}, "31ae468"
    )
    assert r"x86\#64, 6 CPUs, kernel 1\_k" in tex
    assert "1/1 pairs bit-for-bit identical" in tex
    assert r"\section{Limitations}" in tex
    assert tex_escape("a_b#c") == r"a\_b\#c"
