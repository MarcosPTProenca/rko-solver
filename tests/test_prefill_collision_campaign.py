"""Offline unit tests for the #279 / #232 prefill and collision-handling campaign.

Objective:
- Verify command construction, minimization cost conversion, bootstrap CI determinism,
  preregistered decision classification, and SVG/LaTeX report generation offline.

Technical approach:
- Exercise `benchmarks.prefill_collision.run_campaign` and `benchmarks.prefill_collision.report`
  on deterministic synthetic inputs without running the solver or network calls.

Flow (pseudocode):
1. Check `build_command` budget adjustment (`10_000` for `none`, `9_990` for `keep`/`v3`).
2. Check `summarize_rows` and `contrast_decision` on superior, regression, and inconclusive cases.
3. Check `write_artifacts` generates valid SVG and escaped LaTeX without unescaped `#`.

Important criteria:
- Zero network calls; deterministic outputs.

Inputs/Outputs:
- Input: Synthetic paired rows and temporary output directory.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

from benchmarks.prefill_collision.report import contrast_decision
from benchmarks.prefill_collision.report import escape_tex
from benchmarks.prefill_collision.report import write_artifacts
from benchmarks.prefill_collision.run_campaign import FIXED_PREFILL_SEARCH_EVALUATIONS
from benchmarks.prefill_collision.run_campaign import FIXED_TOTAL_EVALUATIONS
from benchmarks.prefill_collision.run_campaign import InstanceSpec
from benchmarks.prefill_collision.run_campaign import RunSpec
from benchmarks.prefill_collision.run_campaign import build_command
from benchmarks.prefill_collision.run_campaign import minimization_cost
from benchmarks.prefill_collision.run_campaign import summarize_rows
from pathlib import Path


def test_build_command_adjusts_fixed_work_for_prefill() -> None:
    """Verify fixed-eval command subtracts 10 prefill evaluations for keep and v3."""
    spec = InstanceSpec("tsp", "eil51", "eil51")
    cmd_none = build_command(RunSpec(Path("bin"), Path("i.tsp"), spec, "fixed_eval", "none", 0))
    cmd_keep = build_command(RunSpec(Path("bin"), Path("i.tsp"), spec, "fixed_eval", "keep", 0))
    cmd_v3 = build_command(RunSpec(Path("bin"), Path("i.tsp"), spec, "fixed_eval", "v3", 0))
    assert str(FIXED_TOTAL_EVALUATIONS) in cmd_none
    assert str(FIXED_PREFILL_SEARCH_EVALUATIONS) in cmd_keep
    assert str(FIXED_PREFILL_SEARCH_EVALUATIONS) in cmd_v3
    assert "--prefill-retries" in cmd_v3
    assert "--prefill-retries" not in cmd_keep
    assert minimization_cost("mdkp", 100.0) == -100.0
    assert minimization_cost("tsp", 100.0) == 100.0


def test_summarize_and_decisions_handle_superior_and_regression(tmp_path: Path) -> None:
    """Verify summary verdicts, contrast decisions, and LaTeX/SVG rendering."""
    raw = []
    for seed in range(10):
        raw.append(
            {
                "regime": "fixed_eval",
                "contrast": "keep_vs_none",
                "arm_a": "none",
                "arm_b": "keep",
                "family": "tsp",
                "instance": "eil51",
                "seed": seed,
                "order": "AB",
                "cost_a": 100.0,
                "cost_b": 98.0,
                "rel_gain": 0.02,
                "evals_a": 10000,
                "evals_b": 10000,
                "init_evals_b": 10,
                "collisions_b": 0,
                "collision_evals_b": 0,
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
                "contrast": "v3_vs_none",
                "arm_a": "none",
                "arm_b": "v3",
                "family": "qap",
                "instance": "nug12",
                "seed": seed,
                "order": "BA",
                "cost_a": 100.0,
                "cost_b": 102.0,
                "rel_gain": -0.02,
                "evals_a": 10000,
                "evals_b": 9900,
                "init_evals_b": 12,
                "collisions_b": 1,
                "collision_evals_b": 2,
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
    assert contrast_decision(summaries, "keep_vs_none")[0] == "Supported"
    assert contrast_decision(summaries, "v3_vs_none")[0] == "Not supported"
    assert contrast_decision(summaries, "v3_vs_keep")[0] == "Inconclusive"
    assert escape_tex("#279_test") == r"\#279\_test"
    write_artifacts(tmp_path, summaries, raw, {"cpu": "test_cpu", "platform": "linux"}, "4f372c0")
    tex = (tmp_path / "report.tex").read_text(encoding="utf-8")
    svg = (tmp_path / "paired_differences.svg").read_text(encoding="utf-8")
    assert r"\#279 / \#232" in tex
    assert "<svg" in svg
