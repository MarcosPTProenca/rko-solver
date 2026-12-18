"""Summarize the paired rows written by the Python-versus-Rust matched study.

Objective:
- Turn raw pair rows into one line per workload and mode, without hiding failed, contaminated or
  unmatched pairs.

Technical approach:
- Group rows by pair, classify each pair once, and compute medians only over clean pairs with one
  pair per seed.
- Report counters, feasibility, paired objective quality, the speed ratio and its range.

Flow (pseudocode):
1. Read JSONL files and group rows by pair index.
2. Group complete pairs by workload and mode.
3. Classify each pair, tally the used ones and print one JSON summary line per cell.

Important criteria:
- Fixed-work ratios are Python over Rust solve time; fixed-time ratios are Rust over Python
  completed evaluations. Larger means Rust is faster in both.
- Every pair lands in exactly one counter, so no pair disappears from the summary.

Inputs/Outputs:
- Input: paths of JSONL files written by `benchmarks.engines.ir_matched_study`.
- Output: one JSON summary line per workload and mode on stdout.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any


def summarize(paths: list[str]) -> None:
    """Print one summary per workload and mode without hiding failures or contamination.

    Args:
        paths (list[str]): JSONL row files written by `run_study`.
    """
    cells: dict[tuple[str, str], list[list[dict[str, Any]]]] = defaultdict(list)
    for path in paths:
        pairs: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            pairs[row["pair"]].append(row)
        for rows in pairs.values():
            if len(rows) == 2:
                cells[(rows[0]["name"], rows[0]["mode"])].append(rows)
    for (name, mode), pair_rows in sorted(cells.items()):
        print(json.dumps(summarize_cell(name, mode, pair_rows)))


def classify_pair(mode: str, rows: list[dict[str, Any]], seen: set[int]) -> str:
    """Classify one pair as failed, contaminated, unmatched, repeated or used.

    Args:
        mode (str): `work` or `time`.
        rows (list[dict[str, Any]]): The two arm rows of the pair.
        seen (set[int]): Seeds already used by an earlier clean pair.

    Returns:
        str: One of `failed`, `contaminated`, `unmatched_work`, `extra_clean_repeat`, `used`.
    """
    unmatched = mode == "work" and len({row["total_evaluations"] for row in rows}) > 1
    reasons = (
        ("failed", any(row["failure"] for row in rows)),
        ("contaminated", any(row["contaminated"] for row in rows)),
        ("unmatched_work", unmatched),
        ("extra_clean_repeat", rows[0]["seed"] in seen),
    )
    return next((reason for reason, hit in reasons if hit), "used")


def quality_verdict(python: dict[str, Any], rust: dict[str, Any]) -> str | None:
    """Compare the objectives of a pair when both arms are feasible.

    Args:
        python (dict[str, Any]): Python arm row.
        rust (dict[str, Any]): Rust arm row.

    Returns:
        str | None: `rust_better`, `python_better`, `tied`, or None when an arm is infeasible.
    """
    if not (python["feasible"] and rust["feasible"]):
        return None
    delta = rust["objective"] - python["objective"]
    return "rust_better" if delta < -1e-7 else "python_better" if delta > 1e-7 else "tied"


def pair_ratio(mode: str, python: dict[str, Any], rust: dict[str, Any]) -> float:
    """Return the Python-over-Rust time ratio at fixed work or Rust-over-Python work at fixed time.

    Args:
        mode (str): `work` or `time`.
        python (dict[str, Any]): Python arm row.
        rust (dict[str, Any]): Rust arm row.

    Returns:
        float: Ratio of the pair, where larger means Rust is faster.
    """
    if mode == "work":
        return float(python["solve_wall_seconds"] / rust["solve_wall_seconds"])
    return float(rust["search_evaluations"] / python["search_evaluations"])


def tally_rows(
    rows: list[dict[str, Any]],
    feasible: dict[str, int],
    objectives: dict[str, list[float]],
    memory: dict[str, list[int]],
) -> None:
    """Add the arms of one used pair to the per-engine feasibility, objective and memory tallies.

    Args:
        rows (list[dict[str, Any]]): The two arm rows of the pair.
        feasible (dict[str, int]): Feasible-arm count per engine, updated in place.
        objectives (dict[str, list[float]]): Feasible objectives per engine, updated in place.
        memory (dict[str, list[int]]): Peak resident memory per engine, updated in place.
    """
    for row in rows:
        feasible[row["engine"]] += row["feasible"]
        memory[row["engine"]].append(row["peak_rss_kib"])
        if row["feasible"]:
            objectives[row["engine"]].append(row["objective"])


def summarize_cell(name: str, mode: str, pair_rows: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Summarize the pairs of one workload and mode.

    Args:
        name (str): Workload name.
        mode (str): `work` or `time`.
        pair_rows (list[list[dict[str, Any]]]): Two arm rows per pair.

    Returns:
        dict[str, Any]: Counters, feasibility, medians, paired quality and ratio range.
    """
    counters: dict[str, int] = defaultdict(int)
    feasible: dict[str, int] = defaultdict(int)
    objectives: dict[str, list[float]] = defaultdict(list)
    memory: dict[str, list[int]] = defaultdict(list)
    quality: dict[str, int] = defaultdict(int)
    ratios: list[float] = []
    seen: set[int] = set()
    for rows in pair_rows:
        python, rust = sorted(rows, key=lambda row: row["engine"])
        verdict = classify_pair(mode, rows, seen)
        counters[verdict] += 1
        if verdict != "used":
            continue
        seen.add(python["seed"])
        tally_rows(rows, feasible, objectives, memory)
        ratios.append(pair_ratio(mode, python, rust))
        if (outcome := quality_verdict(python, rust)) is not None:
            quality[outcome] += 1
    return {
        "workload": name,
        "mode": mode,
        "pairs": len(pair_rows),
        "counters": dict(counters),
        "feasible": dict(feasible),
        "objective_median": {key: median(values) for key, values in objectives.items()},
        "paired_quality": dict(quality),
        "ratio": median(ratios) if ratios else None,
        "ratio_range": [min(ratios), max(ratios)] if ratios else [],
        "rss_kib_median": {key: median(values) for key, values in memory.items()},
    }
