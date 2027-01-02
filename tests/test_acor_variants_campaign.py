"""Offline unit tests for the #279 / #249 ACOR qualification harness.

Objective:
- Check the ACOR contrasts, arm and budget wiring, AB/BA balance of the order seed, report
  wording, and that the shared DE report keeps its wording by default.

Technical approach:
- Hand-built fixtures and `tmp_path` directories; no network and no solver runs.

Flow (pseudocode):
1. Inspect `CONTRASTS` and `build_command` output for each arm.
2. Draw the preregistered order and count AB and BA pairs.
3. Render reports with the ACOR and default wording and inspect the text.

Important criteria:
- No dependence on committed campaign outputs.

Inputs/Outputs:
- Input: synthetic rows and temporary directories.
- Output: pytest assertions.
"""

from __future__ import annotations

import random
from benchmarks.acor_variants.run_campaign import ACOR_DESIGN
from benchmarks.acor_variants.run_campaign import CONTRASTS
from benchmarks.acor_variants.run_campaign import ORDER_SEED
from benchmarks.de_variants.report import write_artifacts
from benchmarks.de_variants.run_campaign import ArmOutcome
from benchmarks.de_variants.run_campaign import ResolvedInstance
from benchmarks.de_variants.run_campaign import build_command
from benchmarks.de_variants.run_campaign import make_pair_row
from benchmarks.measurement.paired import randomized_order
from pathlib import Path

TSP = ResolvedInstance("tsp", "eil51", Path("eil51.tsp"), 0)
HOST = {"kernel": "6.1", "machine": "x86_64", "cpu_count": 6}


def _outcome(objective: float) -> ArmOutcome:
    """Build a verified outcome with fixed timing.

    Args:
        objective (float): Objective value.

    Returns:
        ArmOutcome: Verified, feasible outcome.
    """
    return ArmOutcome(objective, 0.1, 10_000, True, True, 0.1)


def test_contrasts_put_online_acor_in_arm_b() -> None:
    """Every contrast has online ACOR as Arm B and a distinct baseline as Arm A."""
    assert [name for name, _, _ in CONTRASTS] == [
        "online_vs_fixed",
        "acor_vs_multistart",
        "acor_vs_brkga",
        "acor_vs_pso",
    ]
    assert all(arm_b == ("single:acor",) for _, _, arm_b in CONTRASTS)
    assert len({arm_a for _, arm_a, _ in CONTRASTS}) == len(CONTRASTS)
    assert ACOR_DESIGN.contrasts is CONTRASTS and ACOR_DESIGN.order_seed == 249279


def test_fixed_arm_wires_adaptation_flag_and_regime_budget() -> None:
    """The fixed arm passes `--adaptation fixed`; each regime sets exactly one budget flag."""
    fixed = build_command(Path("bin"), TSP, CONTRASTS[0][1], "fixed_eval", 4)
    mode = fixed.index("--mode")
    assert fixed[mode + 1 : mode + 4] == ["single:acor", "--adaptation", "fixed"]
    assert "--total-evaluations" in fixed and "--time-limit" not in fixed
    online = build_command(Path("bin"), TSP, CONTRASTS[0][2], "equal_wall", 4)
    assert "--adaptation" not in online
    assert online[online.index("--time-limit") + 1] == "0.1"
    assert "--total-evaluations" not in online


def test_order_seed_is_balanced() -> None:
    """Ten pairs split five AB and five BA and cover every seed once."""
    schedule = randomized_order(10, random.Random(ORDER_SEED))
    firsts = [arm for arm, _ in schedule[::2]]
    assert firsts.count("A") == 5 and firsts.count("B") == 5
    assert sorted(index for _, index in schedule[::2]) == list(range(10))


def test_report_uses_acor_wording_and_default_keeps_de(tmp_path: Path) -> None:
    """The ACOR design renders its own title and limits; the default still renders DE."""
    rows = [
        make_pair_row(("fixed_eval", "acor_vs_pso", TSP, 0, "AB"), _outcome(430.0), _outcome(420.0))
    ]
    write_artifacts(tmp_path / "acor", rows, HOST, "abc1234", ACOR_DESIGN.text)
    tex = (tmp_path / "acor" / "report.tex").read_text(encoding="utf-8")
    assert "Continuous Ant Colony Optimization" in tex
    assert "benchmarks/acor\\_variants/protocol.md" in tex
    assert "ACOR stays opt-in" in tex and "Differential Evolution" not in tex
    svg = (tmp_path / "acor" / "paired_differences.svg").read_text(encoding="utf-8")
    assert "RKO #279/#249 ACOR" in svg
    write_artifacts(tmp_path / "de", rows, HOST, "abc1234")
    default_tex = (tmp_path / "de" / "report.tex").read_text(encoding="utf-8")
    assert "Differential Evolution" in default_tex and "ACOR" not in default_tex
