#!/usr/bin/env python3
"""Recompute the sealed confirmation statistics from the raw cells.

Objective:
- Check the study tool's comparison table independently and publish it in readable form.

Technical approach:
- Average the solver seeds of each instance and arm, pair evolved with each control per instance,
  and recompute the mean difference, wins, losses, ties, one-sided sign test and Holm correction.

Flow (pseudocode):
1. Read `cells.csv` and `comparisons.csv` from this directory.
2. Recompute every comparison and stop when it disagrees with the committed table.
3. Write `table.md` and print it.

Important criteria:
- Holm covers only the four primary comparisons (seed and random controls, two families).
- The bootstrap interval is copied from the study tool, because its random stream is not replicated.

Inputs/Outputs:
- Input: `cells.csv` and `comparisons.csv`.
- Output: `table.md`; a non-zero exit on any disagreement.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIMARY = ("seed", "random")
TOLERANCE = 1e-12


@dataclass(frozen=True)
class Comparison:
    """Recomputed paired comparison of the evolved arm against one control.

    Attributes:
        family (str): Problem family.
        control (str): Control arm.
        mean (float): Mean per-instance loss difference, evolved minus control.
        wins (int): Instances where the evolved arm has the lower loss.
        losses (int): Instances where the control has the lower loss.
        ties (int): Instances with equal loss.
        p_value (float): One-sided sign test with ties dropped.
    """

    family: str
    control: str
    mean: float
    wins: int
    losses: int
    ties: int
    p_value: float


def instance_losses(cells: list[dict[str, str]]) -> dict[tuple[str, str, str], float]:
    """Average the loss over solver seeds.

    Args:
        cells (list[dict[str, str]]): Raw cell rows.

    Returns:
        dict[tuple[str, str, str], float]: Mean loss by family, arm and instance.
    """
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for cell in cells:
        grouped[cell["family"], cell["arm"], cell["instance"]].append(float(cell["loss"]))
    return {key: math.fsum(values) / len(values) for key, values in grouped.items()}


def compare(losses: dict[tuple[str, str, str], float], family: str, control: str) -> Comparison:
    """Recompute one paired comparison.

    Args:
        losses (dict[tuple[str, str, str], float]): Mean loss by family, arm and instance.
        family (str): Problem family.
        control (str): Control arm.

    Returns:
        Comparison: The recomputed statistics.
    """
    differences = [
        value - losses[family, control, instance]
        for (owner, arm, instance), value in losses.items()
        if owner == family and arm == "evolved"
    ]
    wins = sum(difference < 0 for difference in differences)
    defeats = sum(difference > 0 for difference in differences)
    trials = wins + defeats
    tail = sum(math.comb(trials, count) for count in range(wins, trials + 1))
    return Comparison(
        family,
        control,
        math.fsum(differences) / len(differences),
        wins,
        defeats,
        len(differences) - trials,
        tail / 2**trials,
    )


def holm(comparisons: list[Comparison]) -> dict[tuple[str, str], float]:
    """Adjust the primary p-values with Holm's step-down method.

    Args:
        comparisons (list[Comparison]): All recomputed comparisons.

    Returns:
        dict[tuple[str, str], float]: Adjusted p-value of each primary comparison.
    """
    primary = sorted(
        (item for item in comparisons if item.control in PRIMARY), key=lambda item: item.p_value
    )
    adjusted: dict[tuple[str, str], float] = {}
    running = 0.0
    for rank, item in enumerate(primary):
        running = max(running, min(1.0, (len(primary) - rank) * item.p_value))
        adjusted[item.family, item.control] = running
    return adjusted


def check(item: Comparison, published: dict[str, str], adjusted: float | None) -> None:
    """Fail when a recomputed comparison disagrees with the published row.

    Args:
        item (Comparison): Recomputed statistics.
        published (dict[str, str]): Row written by the study tool.
        adjusted (float | None): Holm p-value, or None for a secondary comparison.

    Raises:
        SystemExit: On any disagreement.
    """
    expected = {
        "mean_difference": item.mean,
        "wins": item.wins,
        "losses": item.losses,
        "ties": item.ties,
        "sign_p": item.p_value,
    }
    if adjusted is not None:
        expected["holm_p"] = adjusted
    for column, value in expected.items():
        if not math.isclose(float(published[column]), value, rel_tol=1e-9, abs_tol=TOLERANCE):
            raise SystemExit(f"{item.family}/{item.control}: {column} differs: {value}")


def main() -> None:
    """Recompute, check and write the comparison table."""
    with (ROOT / "cells.csv").open(newline="", encoding="utf-8") as handle:
        losses = instance_losses(list(csv.DictReader(handle)))
    with (ROOT / "comparisons.csv").open(newline="", encoding="utf-8") as handle:
        published = list(csv.DictReader(handle))
    comparisons = [compare(losses, row["family"], row["control"]) for row in published]
    adjusted = holm(comparisons)
    lines = [
        "| Family | Control | Mean difference | 95% interval | Wins/losses/ties | Sign p "
        "| Holm p | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item, row in zip(comparisons, published, strict=True):
        corrected = adjusted.get((item.family, item.control))
        check(item, row, corrected)
        shown = "not tested" if corrected is None else f"{corrected:.2g}"
        lines.append(
            f"| {item.family} | {item.control} | {item.mean:.6f} "
            f"| [{float(row['low_95']):.6f}, {float(row['high_95']):.6f}] "
            f"| {item.wins}/{item.losses}/{item.ties} | {item.p_value:.2g} | {shown} "
            f"| {row['verdict']} |"
        )
    table = "\n".join(lines) + "\n"
    (ROOT / "table.md").write_text(table, encoding="utf-8")
    print(table, end="")


if __name__ == "__main__":
    main()
