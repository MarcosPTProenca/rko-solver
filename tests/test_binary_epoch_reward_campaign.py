"""Offline unit tests for the #279 / #241 binary epoch-reward qualification campaign.

Objective:
- Verify CLI command construction, verdict classification, policy agreement and stability
  metrics, SVG/LaTeX rendering, and protocol escaping without network access or live runs.

Technical approach:
- Exercise pure helper functions in `benchmarks.binary_epoch_reward.run_campaign` and
  `benchmarks.binary_epoch_reward.report` on synthetic deterministic fixtures.

Flow (pseudocode):
1. Verify `build_command` emits the expected flags for adaptive and fixed arms.
2. Verify `classify_verdict` and `contrast_decision` on superior, regression, and
   inconclusive fixtures.
3. Verify `policy_agreement` and `seed_stability` on identical, disjoint, and partial matches.
4. Verify `render_svg` and `render_latex` emit valid markup and escaped `#`/`_`/`%` tokens.

Important criteria:
- Zero network calls, zero subprocess invocations, deterministic across runs.

Inputs/Outputs:
- Input: Synthetic fixture data.
- Output: Pytest pass/fail assertions.
"""

from __future__ import annotations

from benchmarks.binary_epoch_reward.report import contrast_decision
from benchmarks.binary_epoch_reward.report import escape_tex
from benchmarks.binary_epoch_reward.report import render_latex
from benchmarks.binary_epoch_reward.report import render_svg
from benchmarks.binary_epoch_reward.run_campaign import CONTRASTS
from benchmarks.binary_epoch_reward.run_campaign import INSTANCES
from benchmarks.binary_epoch_reward.run_campaign import build_command
from benchmarks.binary_epoch_reward.run_campaign import classify_verdict
from benchmarks.binary_epoch_reward.run_campaign import policy_agreement
from benchmarks.binary_epoch_reward.run_campaign import relative_gain
from benchmarks.binary_epoch_reward.run_campaign import seed_stability
from pathlib import Path


def test_build_command_flags_for_adaptive_and_fixed_arms() -> None:
    """Verify CLI flags for binary-reward adaptive and fixed baseline arms."""
    fixed_contrast = CONTRASTS[2]
    cmd_fixed = build_command(
        Path("rko-paper-set"),
        Path("eil51.tsp"),
        INSTANCES[0],
        fixed_contrast.arm_a,
        "fixed_eval",
        3,
    )
    assert "--adaptation" in cmd_fixed
    assert cmd_fixed[cmd_fixed.index("--adaptation") + 1] == "fixed"
    assert cmd_fixed[cmd_fixed.index("--binary-epoch-reward") + 1] == "off"
    assert cmd_fixed[cmd_fixed.index("--qtable-summary") + 1] == "off"
    assert "--total-evaluations" in cmd_fixed

    cmd_bin = build_command(
        Path("rko-paper-set"),
        Path("eil51.tsp"),
        INSTANCES[0],
        fixed_contrast.arm_b,
        "equal_wall",
        3,
    )
    assert cmd_bin[cmd_bin.index("--adaptation") + 1] == "adaptive"
    assert cmd_bin[cmd_bin.index("--binary-epoch-reward") + 1] == "on"
    assert cmd_bin[cmd_bin.index("--qtable-summary") + 1] == "on"
    assert "--total-evaluations" not in cmd_bin
    assert "--time-limit" in cmd_bin


def test_verdict_and_contrast_decisions() -> None:
    """Verify preregistered cell classification and per-contrast decision rules."""
    assert relative_gain(100.0, 95.0) == 0.05
    assert classify_verdict(0.01, 0.03, 0.01) == "superior"
    assert classify_verdict(-0.03, -0.01, 0.02) == "regression"
    assert classify_verdict(-0.01, 0.02, 0.01) == "inconclusive"
    assert classify_verdict(0.01, 0.03, 0.20) == "inconclusive"

    sup_rows = [
        {"contrast": "c1", "verdict": "superior"},
        {"contrast": "c1", "verdict": "inconclusive"},
    ]
    assert contrast_decision(sup_rows, "c1")[0] == "Supported"

    reg_rows = [
        {"contrast": "c1", "verdict": "superior"},
        {"contrast": "c1", "verdict": "regression"},
    ]
    assert contrast_decision(reg_rows, "c1")[0] == "Not supported"

    inc_rows = [{"contrast": "c1", "verdict": "inconclusive"}]
    assert contrast_decision(inc_rows, "c1")[0] == "Inconclusive"


def test_policy_agreement_and_seed_stability() -> None:
    """Verify state-wise greedy policy agreement and pairwise seed stability."""
    p1 = [[0, 1, 2, 3], [1, 1]]
    p2 = [[0, 1, 2, 3], [1, 1]]
    p3 = [[0, 0, 2, 0], [0, 1]]
    assert policy_agreement(p1, p2) == 1.0
    assert abs(policy_agreement(p1, p3) - 0.5) < 1e-12
    assert seed_stability([p1]) is None
    assert seed_stability([[], []]) is None
    stab = seed_stability([p1, p2, p3])
    assert stab is not None
    assert abs(stab - (1.0 + 0.5 + 0.5) / 3.0) < 1e-12


def test_render_svg_and_latex_escaping() -> None:
    """Verify SVG and LaTeX rendering on a synthetic summary and raw fixture."""
    assert escape_tex("a_b #241 50%") == "a\\_b \\#241 50\\%"
    summaries = [
        {
            "regime": "fixed_eval",
            "contrast": "binary_vs_magnitude_legacy",
            "family": "tsp",
            "pairs": 10,
            "wins": 5,
            "ties": 1,
            "losses": 4,
            "median_rel_gain": 0.002,
            "mean_rel_gain": 0.001,
            "ci_low": -0.004,
            "ci_high": 0.006,
            "sign_p": 0.7539,
            "median_time_ratio": 1.01,
            "median_eval_ratio": 1.0,
            "verified_pairs": 10,
            "load_flagged_pairs": 0,
            "median_q_entropy_a": 0.75,
            "median_q_entropy_b": 0.78,
            "median_q_unique_a": 0.50,
            "median_q_unique_b": 0.55,
            "median_q_self_a": 0.12,
            "median_q_self_b": 0.15,
            "q_stability_a": 0.31,
            "q_stability_b": 0.34,
            "verdict": "inconclusive",
        },
        {
            "regime": "equal_wall",
            "contrast": "binary_vs_fixed_default",
            "family": "mdkp",
            "pairs": 10,
            "wins": 0,
            "ties": 10,
            "losses": 0,
            "median_rel_gain": 0.0,
            "mean_rel_gain": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "sign_p": 1.0,
            "median_time_ratio": 1.0,
            "median_eval_ratio": 1.02,
            "verified_pairs": 10,
            "load_flagged_pairs": 2,
            "median_q_entropy_a": "",
            "median_q_entropy_b": 0.71,
            "median_q_unique_a": "",
            "median_q_unique_b": 0.48,
            "median_q_self_a": "",
            "median_q_self_b": 0.10,
            "q_stability_a": "",
            "q_stability_b": 0.29,
            "verdict": "inconclusive",
        },
    ]
    raw_rows = [
        {
            "regime": "fixed_eval",
            "contrast": "binary_vs_magnitude_legacy",
            "instance": "eil51",
            "rel_gain": 0.01,
            "verified_a": True,
            "verified_b": True,
            "load_flagged": False,
            "host_busy_max": 0.2,
        }
    ]
    svg = render_svg(summaries)
    assert "<svg" in svg and "</svg>" in svg
    tex = render_latex(
        summaries,
        raw_rows,
        {"machine": "x86_64", "cpu_count": 8, "kernel": "6.6_test"},
        "358420a",
    )
    assert "\\#279 / \\#241" in tex
    assert "x86\\_64" in tex
    assert "Action Diversity and Learned-State Stability" in tex
    assert "-- / 0.710" in tex
