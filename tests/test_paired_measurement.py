"""Contract tests for the paired, interleaved measurement harness.

Objective:
- Keep the null and known-effect checks of issue 176 deterministic and in CI.

Technical approach:
- Timings and `/proc/stat` texts are synthetic, so no check depends on the load of the host.
- The command arm runs the small calibration workload once to check the record it builds.

Flow (pseudocode):
1. Check the randomized order, the load summary and the sampler.
2. Check the null and known-effect verdicts, including a drifting and order-biased host.
3. Check the equal-work exclusion and the command arm.

Important criteria:
- A null comparison is inconclusive; a constant injected effect is detected.
- Pairs with different evaluation counts never enter the time ratio.

Inputs/Outputs:
- Input: synthetic runners, fixture counter texts and one child process.
- Output: assertions.
"""

from __future__ import annotations

import pytest
import random
import sys
from benchmarks.measurement.arms import ArmError
from benchmarks.measurement.arms import CommandArm
from benchmarks.measurement.load import LoadSampler
from benchmarks.measurement.load import summarize_load
from benchmarks.measurement.paired import bootstrap_ratio_ci
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import randomized_order
from benchmarks.measurement.paired import run_interleaved
from benchmarks.measurement.paired import sign_test_p
from benchmarks.measurement.paired import summarize_pairs
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _stat(busy0: int, idle0: int, busy1: int, idle1: int) -> str:
    """Build a two-CPU `/proc/stat` text.

    Args:
        busy0 (int): User jiffies of CPU 0.
        idle0 (int): Idle jiffies of CPU 0.
        busy1 (int): User jiffies of CPU 1.
        idle1 (int): Idle jiffies of CPU 1.

    Returns:
        str: Aggregate and per-CPU lines.
    """
    return (
        f"cpu {busy0 + busy1} 0 0 {idle0 + idle1} 0 0 0 0\n"
        f"cpu0 {busy0} 0 0 {idle0} 0 0 0 0\n"
        f"cpu1 {busy1} 0 0 {idle1} 0 0 0 0\n"
        "intr 1\n"
    )


def _runner(effect: float) -> Callable[[str, int], dict[str, Any]]:
    """Build a runner on a host that drifts and slows whatever runs second in a pair.

    Args:
        effect (float): Multiplicative slowdown of arm B.

    Returns:
        Callable[[str, int], dict[str, Any]]: Runner with a shared synthetic clock.
    """
    calls: list[str] = []

    def run(arm: str, seed: int) -> dict[str, Any]:
        """Return one synthetic run record.

        Args:
            arm (str): "A" or "B".
            seed (int): Seed of the pair.

        Returns:
            dict[str, Any]: Run record.
        """
        second = len(calls) % 2
        drift = 1.0 + 0.001 * len(calls)
        calls.append(arm)
        noise = random.Random(f"{seed}{arm}").uniform(-0.01, 0.01)
        elapsed = drift * (1.0 + noise + 0.05 * second) * (effect if arm == "B" else 1.0)
        return {"elapsed": elapsed, "evaluations": 100, "load_before": 3.0, "load_after": 4.0}

    return run


def test_order_is_balanced_randomized_and_keeps_pairs_adjacent() -> None:
    """Half the pairs run B first, and the same seed repeats the order."""
    order = randomized_order(20, random.Random(5))
    first = [arm for arm, _ in order[::2]]
    assert first.count("A") == first.count("B") == 10
    assert first != ["A", "B"] * 10
    assert [index for _, index in order] == [index for index in range(20) for _ in "AB"]
    assert order == randomized_order(20, random.Random(5))


def test_null_comparison_is_inconclusive_despite_drift_and_order_bias() -> None:
    """Identical arms give an interval that covers one."""
    rows = run_interleaved(_runner(1.0), 40, order_seed=1)
    summary = summarize_pairs(rows, random.Random(2))
    assert summary["covers_1"] is True
    assert summary["verdict"] == "inconclusive"
    assert {row["order"] for row in rows} == {"AB", "BA"}


def test_known_effect_is_detected() -> None:
    """A 37% injected slowdown is found with an interval that excludes one."""
    summary = summarize_pairs(run_interleaved(_runner(1.37), 40, order_seed=1), random.Random(2))
    assert summary["verdict"] == "b_slower"
    assert summary["ratio_geometric_mean"] == pytest.approx(1.37, rel=0.03)
    assert summary["ci95"][0] > 1.0


def test_pairs_with_unequal_work_are_excluded_from_the_ratio() -> None:
    """A faster run that did less work does not count, and no comparable pair means no ratio."""
    rows = run_interleaved(_runner(1.0), 3)
    rows[1]["b"].update(evaluations=99, elapsed=0.001)
    summary = summarize_pairs(rows, random.Random(2))
    assert (summary["comparable_pairs"], summary["equal_work"]) == (2, False)
    assert summary["ratio_geometric_mean"] == pytest.approx(1.0, rel=0.1)
    for row in rows:
        row["b"]["evaluations"] = 1
    summary = summarize_pairs(rows, random.Random(2))
    assert summary["ratio_geometric_mean"] is None
    assert summary["verdict"] == "inconclusive"


def test_statistics_match_known_values() -> None:
    """The busy share, sign test and interval match hand-computed values."""
    assert busy_fraction(_stat(0, 0, 0, 0), _stat(30, 70, 50, 50)) == pytest.approx(0.4)
    assert sign_test_p(10, 0) == pytest.approx(2 * 0.5**10)
    assert bootstrap_ratio_ci([2.0, 2.0], random.Random(0)) == pytest.approx((2.0, 2.0, 2.0))


def test_load_summary_shows_a_short_spike_per_cpu() -> None:
    """One saturated window stands out from the mean and names the busy CPU."""
    samples = [_stat(0, 0, 0, 0), _stat(100, 0, 0, 100), _stat(100, 300, 0, 400)]
    load = summarize_load(samples)
    assert (load["cpus"], load["windows"]) == (2, 2)
    assert load["busy_mean"] == pytest.approx(0.125)
    assert load["busy_peak"] == pytest.approx(0.5)
    assert load["per_cpu"]["cpu0"]["peak"] == 1.0
    assert load["per_cpu"]["cpu1"]["peak"] == 0.0


def test_sampler_reads_on_entry_and_exit() -> None:
    """A block shorter than the interval still has a window."""
    readings = iter([_stat(0, 0, 0, 0), _stat(50, 50, 50, 50)])
    with LoadSampler(interval=60.0, reader=lambda: next(readings)) as sampler:
        pass
    assert sampler.summary()["busy_mean"] == 0.5


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc/stat")
def test_command_arm_records_work_load_and_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    """The arm reads the work from JSON output and refuses a failing command."""
    monkeypatch.chdir(ROOT)
    module = (sys.executable, "-m", "benchmarks.measurement.calibration")
    arm = CommandArm((*module, "--evaluations", "{seed}", "--units", "10"))
    record = arm.run(7)
    assert record["evaluations"] == 7
    assert record["elapsed"] > 0
    assert record["load"]["cpus"] >= 1
    assert len(arm.provenance()["executable_sha256"]) == 64
    with pytest.raises(ArmError):
        CommandArm(module).run(0)
    with pytest.raises(ArmError):
        CommandArm((sys.executable, "-c", "print('{}')")).run(0)
