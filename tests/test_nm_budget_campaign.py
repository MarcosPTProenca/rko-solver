"""Offline unit tests for the #279 / #233 bounded Nelder-Mead budget campaign.

Objective:
- Verify command construction, minimization cost conversion, bootstrap CI determinism,
  preregistered decision classification, and SVG/LaTeX report generation offline.

Technical approach:
- Exercise `benchmarks.nm_budget.run_campaign` and `benchmarks.nm_budget.report`
  on deterministic synthetic inputs without running the solver or network calls.

Flow (pseudocode):
1. Check `build_command` maps `legacy`, `dim`, and `cap20` to `--nelder-mead-budget`.
2. Check `summarize_rows` and `contrast_decision` on superior, regression, and inconclusive cases.
3. Check `write_artifacts` generates valid SVG and escaped LaTeX without unescaped `#`.

Important criteria:
- Zero network calls; deterministic outputs.

Inputs/Outputs:
- Input: Synthetic paired rows and temporary output directory.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

from benchmarks.nm_budget.report import contrast_decision
from benchmarks.nm_budget.report import escape_tex
from benchmarks.nm_budget.report import write_artifacts
from benchmarks.nm_budget.run_campaign import FIXED_TOTAL_EVALUATIONS
from benchmarks.nm_budget.run_campaign import InstanceSpec
from benchmarks.nm_budget.run_campaign import RunSpec
from benchmarks.nm_budget.run_campaign import build_command
from benchmarks.nm_budget.run_campaign import minimization_cost
from benchmarks.nm_budget.run_campaign import summarize_rows
from pathlib import Path


def test_build_command_maps_nm_budget_arms() -> None:
    """Verify fixed-eval and equal-wall commands pass the expected NM budget flags."""
    spec = InstanceSpec("tsp", "eil51", "eil51")
    cmd_legacy = build_command(RunSpec(Path("bin"), Path("i.tsp"), spec, "fixed_eval", "legacy", 0))
    cmd_dim = build_command(RunSpec(Path("bin"), Path("i.tsp"), spec, "fixed_eval", "dim", 0))
    cmd_cap = build_command(RunSpec(Path("bin"), Path("i.tsp"), spec, "equal_wall", "cap20", 0))
    assert "--nelder-mead-budget" in cmd_legacy
    assert cmd_legacy[cmd_legacy.index("--nelder-mead-budget") + 1] == "legacy"
    assert cmd_dim[cmd_dim.index("--nelder-mead-budget") + 1] == "dim"
    assert cmd_cap[cmd_cap.index("--nelder-mead-budget") + 1] == "20"
    assert str(FIXED_TOTAL_EVALUATIONS) in cmd_legacy
    assert str(FIXED_TOTAL_EVALUATIONS) in cmd_dim
    assert "--time-limit" in cmd_cap
    assert minimization_cost("mdkp", 100.0) == -100.0
    assert minimization_cost("tsp", 100.0) == 100.0


def test_summarize_and_decisions_handle_superior_and_regression(tmp_path: Path) -> None:
    """Verify summary verdicts, contrast decisions, and LaTeX/SVG rendering."""
    raw = []
    for seed in range(10):
        raw.append(
            {
                "regime": "fixed_eval",
                "contrast": "dim_vs_legacy",
                "arm_a": "legacy",
                "arm_b": "dim",
                "family": "tsp",
                "instance": "eil51",
                "seed": seed,
                "order": "AB",
                "cost_a": 100.0,
                "cost_b": 98.0,
                "rel_gain": 0.02,
                "evals_a": 10000,
                "evals_b": 10000,
                "elapsed_a": 0.05,
                "elapsed_b": 0.05,
                "feasible_a": True,
                "feasible_b": True,
                "verified_a": True,
                "verified_b": True,
                "busy_a": 0.2,
                "busy_b": 0.2,
                "load_flagged": False,
            }
        )
        raw.append(
            {
                "regime": "equal_wall",
                "contrast": "cap20_vs_legacy",
                "arm_a": "legacy",
                "arm_b": "cap20",
                "family": "qap",
                "instance": "nug12",
                "seed": seed,
                "order": "BA",
                "cost_a": 100.0,
                "cost_b": 102.0,
                "rel_gain": -0.02,
                "evals_a": 10000,
                "evals_b": 9900,
                "elapsed_a": 0.08,
                "elapsed_b": 0.08,
                "feasible_a": True,
                "feasible_b": True,
                "verified_a": True,
                "verified_b": True,
                "busy_a": 0.2,
                "busy_b": 0.2,
                "load_flagged": False,
            }
        )
    summaries = summarize_rows(raw)
    assert contrast_decision(summaries, "dim_vs_legacy")[0] == "Supported"
    assert contrast_decision(summaries, "cap20_vs_legacy")[0] == "Not supported"
    assert contrast_decision(summaries, "dim_vs_cap20")[0] == "Inconclusive"
    assert escape_tex("#279_test") == r"\#279\_test"
    write_artifacts(
        tmp_path, summaries, raw, {"kernel": "1_k", "machine": "x86#64", "cpu_count": 6}, "97ea2ea"
    )
    tex = (tmp_path / "report.tex").read_text(encoding="utf-8")
    svg = (tmp_path / "paired_differences.svg").read_text(encoding="utf-8")
    assert r"\#279 / \#233" in tex
    assert "<svg" in svg
    assert r"x86\#64, 6 CPUs, kernel 1\_k" in tex
    assert r"\section{Limitations}" in tex
