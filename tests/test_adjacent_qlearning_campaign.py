"""Offline unit tests for the #279 / #240 adjacent Q-learning campaign harness.

Objective:
- Verify CLI command assembly, relative-gain sign convention, bootstrap CI determinism,
  decision classification, graph-stats flattening, and SVG/LaTeX escaping without running
  external solver campaigns.

Technical approach:
- Exercise pure helper functions in `benchmarks.adjacent_qlearning.run_campaign` and
  `benchmarks.adjacent_qlearning.report` using synthetic fixture rows.

Flow (pseudocode):
1. Check `build_command` flags for both regimes and action-space / progress-schedule options.
2. Check `relative_gain`, `classify_verdict`, and `contrast_decision` on boundary fixtures.
3. Check `flatten_graph_stats`, `escape_tex`, `render_svg`, and `render_latex` output.

Important criteria:
- Zero network calls and zero solver execution.

Inputs/Outputs:
- Input: Synthetic `RunSpec` and summary dictionaries.
- Output: Pytest pass/fail status.
"""

from __future__ import annotations

from benchmarks.adjacent_qlearning.report import contrast_decision
from benchmarks.adjacent_qlearning.report import escape_tex
from benchmarks.adjacent_qlearning.report import render_latex
from benchmarks.adjacent_qlearning.report import render_svg
from benchmarks.adjacent_qlearning.run_campaign import InstanceSpec
from benchmarks.adjacent_qlearning.run_campaign import RunSpec
from benchmarks.adjacent_qlearning.run_campaign import bootstrap_mean_ci
from benchmarks.adjacent_qlearning.run_campaign import build_command
from benchmarks.adjacent_qlearning.run_campaign import classify_verdict
from benchmarks.adjacent_qlearning.run_campaign import flatten_graph_stats
from benchmarks.adjacent_qlearning.run_campaign import relative_gain
from pathlib import Path


def test_build_command_sets_action_space_and_schedule() -> None:
    """Verify fixed-eval and equal-wall CLI commands expose the expected flags."""
    spec = InstanceSpec("tsp", "eil51", "eil51")
    fixed = build_command(
        RunSpec(Path("bin"), Path("eil51.tsp"), spec, "fixed_eval", "adjacent", "on", 3)
    )
    assert "--action-space" in fixed
    assert fixed[fixed.index("--action-space") + 1] == "adjacent"
    assert fixed[fixed.index("--progress-schedule") + 1] == "on"
    assert "--total-evaluations" in fixed
    assert "--time-limit" not in fixed

    wall = build_command(
        RunSpec(Path("bin"), Path("eil51.tsp"), spec, "equal_wall", "unrestricted", "off", 3)
    )
    assert wall[wall.index("--action-space") + 1] == "unrestricted"
    assert wall[wall.index("--progress-schedule") + 1] == "off"
    assert "--time-limit" in wall
    assert "--total-evaluations" not in wall


def test_relative_gain_and_classification() -> None:
    """Verify relative gain sign convention and preregistered decision thresholds."""
    assert relative_gain(100.0, 95.0) == 0.05
    assert relative_gain(-100.0, -105.0) == 0.05
    assert classify_verdict(0.01, 0.02, 0.01) == "superior"
    assert classify_verdict(-0.02, -0.01, 0.2) == "regression"
    assert classify_verdict(-0.002, 0.008, 0.01) == "inconclusive"
    lo1, hi1 = bootstrap_mean_ci([0.01, 0.02, 0.03], seed=240, resamples=200)
    lo2, hi2 = bootstrap_mean_ci([0.01, 0.02, 0.03], seed=240, resamples=200)
    assert (lo1, hi1) == (lo2, hi2)


def test_contrast_decision_and_report_rendering() -> None:
    """Verify contrast decision logic, LaTeX escaping, and SVG/LaTeX rendering."""
    summaries = [
        {
            "regime": "fixed_eval",
            "contrast": "adjacent_vs_unrestricted_legacy_sched",
            "family": "tsp",
            "wins": 5,
            "ties": 0,
            "losses": 5,
            "median_rel_gain": 0.0,
            "mean_rel_gain": 0.0,
            "ci_low": -0.003,
            "ci_high": 0.003,
            "sign_test_p": 1.0,
            "median_time_ratio": 1.0,
            "median_eval_ratio": 1.0,
            "verdict": "inconclusive",
        },
        {
            "regime": "equal_wall",
            "contrast": "adjacent_vs_unrestricted_progress_sched",
            "family": "qap",
            "wins": 9,
            "ties": 0,
            "losses": 1,
            "median_rel_gain": 0.02,
            "mean_rel_gain": 0.02,
            "ci_low": 0.01,
            "ci_high": 0.03,
            "sign_test_p": 0.02,
            "median_time_ratio": 1.0,
            "median_eval_ratio": 1.0,
            "verdict": "superior",
        },
    ]
    assert (
        contrast_decision(summaries, "adjacent_vs_unrestricted_legacy_sched")[0] == "Inconclusive"
    )
    assert contrast_decision(summaries, "adjacent_vs_unrestricted_progress_sched")[0] == "Supported"
    assert escape_tex("a_b#1%c") == r"a\_b\#1\%c"

    graph_rows = [
        {
            "algorithm": "SA",
            "states": 324,
            "unrestricted": {
                "actions": 3888,
                "max_actions": 12,
                "isolated": 0,
                "components": 1,
                "bytes": 80000,
                "median_us": 200.0,
            },
            "adjacent": {
                "actions": 2500,
                "max_actions": 11,
                "isolated": 0,
                "components": 1,
                "bytes": 50000,
                "median_us": 100.0,
            },
        }
    ]
    flat = flatten_graph_stats(graph_rows)
    assert flat[0]["algorithm"] == "SA"
    assert flat[0]["bytes_ratio"] == 50000 / 80000

    svg = render_svg(summaries)
    assert svg.startswith("<svg ")
    assert "RKO #279/#240 Adjacent Q-Learning" in svg

    tex = render_latex(
        summaries=summaries,
        raw_rows=[
            {
                "verified_a": True,
                "verified_b": True,
                "load_flagged": False,
                "busy_a": 0.2,
                "busy_b": 0.3,
            }
        ],
        graph_rows=graph_rows,
        provenance={"machine": "test_cpu", "cpu_count": 4, "kernel": "6.0"},
        protocol_commit="fa4f26a",
    )
    assert r"\documentclass" in tex
    assert r"fa4f26a" in tex
    assert r"test\_cpu, 4 CPUs, kernel 6.0" in tex
    assert "Limitations and Unfavorable Results" in tex
