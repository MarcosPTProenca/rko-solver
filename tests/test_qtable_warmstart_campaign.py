"""Offline unit tests for the #279 / #243 Q-table warm-start campaign harness.

Objective:
- Verify disjointness of training and confirmation cohorts, command construction, snapshot
  routing (in-family vs cross-family vs none), bootstrap CI / verdict classification, SVG
  generation, and LaTeX escaping/column counts completely offline.

Technical approach:
- Exercise `benchmarks.qtable_warmstart.run_campaign` and `report` on deterministic synthetic
  inputs without invoking the solver binary or network.

Flow (pseudocode):
1. Check strict disjointness between `TRAIN_INSTANCES` and `CONFIRM_INSTANCES`.
2. Check CLI commands for training export, cold adaptive, warm import, and fixed offline arms.
3. Check `classify_verdict`, `contrast_decision`, `render_svg`, and `render_latex` row counts.

Important criteria:
- Zero network calls and zero dependency on `rko-paper-set` binary execution.

Inputs/Outputs:
- Input: synthetic paired rows and temporary paths.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

from benchmarks.qtable_warmstart.report import CONTRAST_ORDER
from benchmarks.qtable_warmstart.report import contrast_decision
from benchmarks.qtable_warmstart.report import escape_tex
from benchmarks.qtable_warmstart.report import render_latex
from benchmarks.qtable_warmstart.report import render_svg
from benchmarks.qtable_warmstart.run_campaign import CONFIRM_INSTANCES
from benchmarks.qtable_warmstart.run_campaign import CONTRASTS
from benchmarks.qtable_warmstart.run_campaign import TRAIN_INSTANCES
from benchmarks.qtable_warmstart.run_campaign import ArmConfig
from benchmarks.qtable_warmstart.run_campaign import InstanceSpec
from benchmarks.qtable_warmstart.run_campaign import RunSpec
from benchmarks.qtable_warmstart.run_campaign import build_command
from benchmarks.qtable_warmstart.run_campaign import build_train_command
from benchmarks.qtable_warmstart.run_campaign import classify_verdict
from benchmarks.qtable_warmstart.run_campaign import relative_improvement
from benchmarks.qtable_warmstart.run_campaign import snapshot_for_arm
from benchmarks.qtable_warmstart.run_campaign import summarize_rows
from pathlib import Path
from typing import Any


def test_training_and_confirmation_cohorts_are_strictly_disjoint() -> None:
    """Confirm zero overlap between training and confirmation instances."""
    train_labels = {spec.label for spec in TRAIN_INSTANCES.values()}
    confirm_labels = {spec.label for spec in CONFIRM_INSTANCES}
    assert train_labels.isdisjoint(confirm_labels)
    assert len(TRAIN_INSTANCES) == 3
    assert len(CONFIRM_INSTANCES) == 9


def test_command_construction_and_snapshot_routing(tmp_path: Path) -> None:
    """Verify training export command, confirmation commands, and cross-family routing."""
    binary = tmp_path / "rko-paper-set"
    inst_path = tmp_path / "berlin52.tsp"
    export_path = tmp_path / "tsp.qtable"
    train_cmd = build_train_command(binary, inst_path, TRAIN_INSTANCES["tsp"], export_path)
    assert "--qtable-export-path" in train_cmd
    assert "--progress-schedule" in train_cmd
    assert "single:brkga" in train_cmd

    snaps = {
        "tsp": tmp_path / "tsp.qtable",
        "mdkp": tmp_path / "mdkp.qtable",
        "qap": tmp_path / "qap.qtable",
    }
    assert snapshot_for_arm(ArmConfig("c", "adaptive", "none"), "tsp", snaps) is None
    assert snapshot_for_arm(ArmConfig("w", "adaptive", "in_family"), "tsp", snaps) == snaps["tsp"]
    assert (
        snapshot_for_arm(ArmConfig("x", "adaptive", "cross_family"), "tsp", snaps) == snaps["qap"]
    )
    assert (
        snapshot_for_arm(ArmConfig("x", "adaptive", "cross_family"), "mdkp", snaps) == snaps["tsp"]
    )
    assert (
        snapshot_for_arm(ArmConfig("x", "adaptive", "cross_family"), "qap", snaps) == snaps["mdkp"]
    )

    spec = InstanceSpec("tsp", "berlin52", "berlin52")
    warm_run = RunSpec(
        binary,
        inst_path,
        spec,
        "fixed_eval",
        ArmConfig("warm", "adaptive", "in_family"),
        3,
        snaps["tsp"],
    )
    warm_cmd = build_command(warm_run)
    assert "--qtable-import" in warm_cmd
    assert "--progress-schedule" in warm_cmd
    assert "--total-evaluations" in warm_cmd

    fixed_run = RunSpec(
        binary,
        inst_path,
        spec,
        "equal_wall",
        ArmConfig("fixed", "fixed", "none"),
        3,
        None,
    )
    fixed_cmd = build_command(fixed_run)
    assert "--qtable-import" not in fixed_cmd
    assert "--progress-schedule" not in fixed_cmd
    assert "--time-limit" in fixed_cmd


def test_verdict_classification_and_relative_improvement() -> None:
    """Verify preregistered superiority, regression, and inconclusive rules."""
    assert relative_improvement(100.0, 95.0) == 0.05
    assert relative_improvement(-100.0, -105.0) == 0.05
    assert classify_verdict(0.01, 0.03, 0.01) == "superior"
    assert classify_verdict(0.01, 0.03, 0.20) == "inconclusive"
    assert classify_verdict(-0.03, -0.01, 0.01) == "regression"
    assert classify_verdict(-0.004, 0.004, 0.50) == "inconclusive"


def _synthetic_raw_rows() -> list[dict[str, Any]]:
    """Build deterministic synthetic raw rows covering all 18 summary cells.

    Returns:
        list[dict[str, Any]]: Synthetic paired rows.
    """
    rows: list[dict[str, Any]] = []
    for regime in ("fixed_eval", "equal_wall"):
        for contrast in CONTRASTS:
            for spec in CONFIRM_INSTANCES:
                for seed in range(10):
                    rows.append(
                        {
                            "regime": regime,
                            "contrast": contrast.name,
                            "family": spec.family,
                            "instance": spec.label,
                            "seed": seed,
                            "order": "AB" if seed % 2 == 0 else "BA",
                            "cost_a": 100.0,
                            "cost_b": 100.0,
                            "rel_gain": 0.0,
                            "evals_a": 10_000,
                            "evals_b": 10_000,
                            "elapsed_a": 0.05,
                            "elapsed_b": 0.05,
                            "import_io_s_b": 0.0002,
                            "qtable_bytes_b": 4096,
                            "verified_a": True,
                            "verified_b": True,
                            "feasible_a": True,
                            "feasible_b": True,
                            "host_busy_max": 0.4,
                            "load_flagged": False,
                        }
                    )
    return rows


def test_summary_svg_and_latex_rendering() -> None:
    """Verify summary aggregation, contrast decision, SVG structure, and LaTeX table columns."""
    raw = _synthetic_raw_rows()
    summaries = summarize_rows(raw)
    assert len(summaries) == 18
    for contrast in CONTRAST_ORDER:
        status, _ = contrast_decision(summaries, contrast)
        assert status == "Inconclusive"

    svg = render_svg(summaries)
    assert svg.startswith("<svg ")
    assert "Q-Table Warm Start" in svg

    train_meta = [
        {"family": "tsp", "instance": "eil51", "bytes": 4096, "export_s": 0.0003, "verified": True},
        {
            "family": "mdkp",
            "instance": "mknapcb1:0",
            "bytes": 4096,
            "export_s": 0.0003,
            "verified": True,
        },
        {"family": "qap", "instance": "nug12", "bytes": 4096, "export_s": 0.0003, "verified": True},
    ]
    tex = render_latex(
        summaries,
        raw,
        train_meta,
        {"machine": "x86_64", "cpu_count": 6, "kernel": "6.18.0_test"},
        "a30151b",
    )
    assert r"\_" in tex
    assert r"\#" in tex
    assert "a30151b" in tex
    assert escape_tex("a_b#c%d") == r"a\_b\#c\%d"
    primary_rows = [
        line
        for line in tex.splitlines()
        if line.startswith(("fixed\\_eval &", "equal\\_wall &")) and line.endswith(r"\\")
    ]
    assert len(primary_rows) == 18
    for line in primary_rows:
        assert line.count("&") == 10
