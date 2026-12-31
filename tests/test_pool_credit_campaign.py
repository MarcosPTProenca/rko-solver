"""Offline unit tests for the #279 / #245 pool-credit qualification harness.

Objective:
- Verify command generation, audit checks, summary aggregation, #191 LOAO join, SVG/LaTeX
  table cell counts, and preregistered decision rules completely offline.

Technical approach:
- Exercise `benchmarks.pool_credit.run_campaign` and `benchmarks.pool_credit.report` with
  synthetic payloads and temporary files, with zero network calls or solver invocations.

Flow (pseudocode):
1. Verify `build_command` emits `--pool-credit on|off` and the correct regime flag.
2. Verify `_pair_row` captures parity, audit flags, and failed runs without raising.
3. Verify `contrast_decision` distinguishes Supported vs Not supported on overhead/integrity.
4. Verify `join_loao_comparison` joins committed-format #191 summary rows cleanly.
5. Verify `write_artifacts` produces valid SVG and LaTeX with exact column counts.

Important criteria:
- Zero network calls; deterministic outputs.

Inputs/Outputs:
- Input: synthetic rows and pytest `tmp_path`.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import csv
from benchmarks.pool_credit.report import contrast_decision
from benchmarks.pool_credit.report import escape_tex
from benchmarks.pool_credit.report import write_artifacts
from benchmarks.pool_credit.run_campaign import InstanceSpec
from benchmarks.pool_credit.run_campaign import RunSpec
from benchmarks.pool_credit.run_campaign import _pair_row
from benchmarks.pool_credit.run_campaign import build_command
from benchmarks.pool_credit.run_campaign import join_loao_comparison
from benchmarks.pool_credit.run_campaign import summarize_rows
from benchmarks.pool_credit.run_campaign import summarize_worker_shares
from pathlib import Path
from typing import Any


def _sample_payload(cost: float, elapsed: float, evals: int, with_credit: bool) -> dict[str, Any]:
    """Build one synthetic `rko-paper-set` payload for offline tests.

    Args:
        cost (float): Best cost.
        elapsed (float): Elapsed seconds.
        evals (int): Total evaluations.
        with_credit (bool): Whether to attach a valid `pool_credit` audit object.

    Returns:
        dict[str, Any]: Synthetic solver payload.
    """
    payload: dict[str, Any] = {
        "best_cost": cost,
        "elapsed_s": elapsed,
        "evaluations": {"total": evals},
        "feasible": True,
        "verified": True,
        "busy_fraction": 0.2,
        "load1": 0.5,
    }
    if with_credit:
        payload["pool_credit"] = {
            "initial_best": cost + 10.0,
            "final_best": cost,
            "trajectory_len": 2,
            "trajectory_dropped": 0,
            "strict_descent": True,
            "chained": True,
            "endpoints_match": True,
            "gain_conserved": True,
            "final_matches_best": True,
            "gain_sum": 10.0,
            "share_sum": 1.0,
            "workers": [
                {
                    "worker": 0,
                    "algorithm": "BRKGA",
                    "admitted": 5,
                    "best_updates": 2,
                    "gain": 10.0,
                    "share": 1.0,
                }
            ],
        }
    return payload


def test_build_command_wires_pool_credit_and_regimes() -> None:
    """Confirm CLI arguments switch `--pool-credit` and fixed vs wall regimes."""
    spec = InstanceSpec("tsp", "eil51", "eil51")
    fixed = build_command(
        RunSpec(Path("bin"), Path("eil51.tsp"), spec, "fixed_eval", "adaptive", 1, True, 3)
    )
    assert "--pool-credit" in fixed
    assert fixed[fixed.index("--pool-credit") + 1] == "on"
    assert "--total-evaluations" in fixed
    assert "--time-limit" not in fixed

    wall = build_command(
        RunSpec(Path("bin"), Path("eil51.tsp"), spec, "equal_wall", "fixed", 4, False, 7)
    )
    assert wall[wall.index("--pool-credit") + 1] == "off"
    assert "--time-limit" in wall
    assert wall[wall.index("--threads") + 1] == "4"


def test_pair_row_and_summary_track_parity_and_audit() -> None:
    """Confirm exact parity and reconstruction audit flags propagate into summaries."""
    spec = InstanceSpec("tsp", "eil51", "eil51")
    row = _pair_row(
        ("fixed_eval", "credit_on_vs_off_1t", spec, 0, "AB"),
        _sample_payload(100.0, 0.05, 10000, False),
        _sample_payload(100.0, 0.051, 10000, True),
    )
    assert row["exact_parity"] is True
    assert row["audit_ok"] is True
    summaries = summarize_rows([row])
    assert len(summaries) == 1
    assert summaries[0]["parity_pairs"] == 1
    assert summaries[0]["audit_pass_pairs"] == 1
    assert summaries[0]["verdict"] == "inconclusive"


def test_contrast_decision_enforces_overhead_and_integrity_rules() -> None:
    """Verify Supported vs Not supported classification under preregistered bounds."""
    good = [
        {
            "regime": "fixed_eval",
            "contrast": "credit_on_vs_off_1t",
            "family": "tsp",
            "pairs": 10,
            "parity_pairs": 10,
            "audit_pass_pairs": 10,
            "median_time_ratio": 1.02,
            "median_eval_ratio": 1.0,
            "verdict": "inconclusive",
        },
        {
            "regime": "equal_wall",
            "contrast": "credit_on_vs_off_1t",
            "family": "tsp",
            "pairs": 10,
            "parity_pairs": 2,
            "audit_pass_pairs": 10,
            "median_time_ratio": 1.0,
            "median_eval_ratio": 0.98,
            "verdict": "inconclusive",
        },
    ]
    assert contrast_decision(good, "credit_on_vs_off_1t")[0] == "Supported"

    slow = [dict(good[0], median_time_ratio=1.08), good[1]]
    assert contrast_decision(slow, "credit_on_vs_off_1t")[0] == "Not supported"

    parity_broken = [dict(good[0], parity_pairs=9), good[1]]
    assert contrast_decision(parity_broken, "credit_on_vs_off_1t")[0] == "Not supported"


def test_join_loao_and_latex_svg_rendering(tmp_path: Path) -> None:
    """Verify #191 LOAO join, LaTeX escaping, and exact tabular column counts."""
    loao_csv = tmp_path / "summary.csv"
    with loao_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["regime", "contrast", "family", "mean_rel_gain", "verdict"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "regime": "fixed_eval",
                "contrast": "loao_no_brkga_vs_coop",
                "family": "tsp",
                "mean_rel_gain": "0.0274",
                "verdict": "superior",
            }
        )
    worker_rows = summarize_worker_shares(
        [
            {
                "regime": "fixed_eval",
                "contrast": "credit_on_vs_off_1t",
                "family": "tsp",
                "algorithm": "BRKGA",
                "admitted": 5,
                "best_updates": 2,
                "gain": 10.0,
                "share": 0.4,
            }
        ]
    )
    joined = join_loao_comparison(worker_rows, loao_csv)
    assert len(joined) == 1
    assert joined[0]["algorithm"] == "BRKGA"
    assert abs(float(joined[0]["mean_credit_share"]) - 0.4) < 1e-12

    spec = InstanceSpec("tsp", "eil51", "eil51")
    raw = [
        _pair_row(
            ("fixed_eval", "credit_on_vs_off_1t", spec, 0, "AB"),
            _sample_payload(100.0, 0.05, 10000, False),
            _sample_payload(100.0, 0.051, 10000, True),
        )
    ]
    summaries = summarize_rows(raw)
    svg_path, tex_path = write_artifacts(
        tmp_path,
        summaries,
        raw,
        joined,
        {"machine": "x86_64", "cpu_count": 6, "kernel": "6.0_test"},
        "1875b39",
    )
    svg = svg_path.read_text(encoding="utf-8")
    tex = tex_path.read_text(encoding="utf-8")
    assert svg.startswith("<svg ")
    assert r"\_" in escape_tex("a_b")
    assert r"\#" in escape_tex("#245")
    primary_rows = [ln for ln in tex.splitlines() if ln.startswith(r"fixed\_eval & credit\_on")]
    assert len(primary_rows) == 1
    assert primary_rows[0].count("&") == 10
    loao_rows = [ln for ln in tex.splitlines() if ln.startswith(r"fixed\_eval & tsp & BRKGA")]
    assert len(loao_rows) == 1
    assert loao_rows[0].count("&") == 5
