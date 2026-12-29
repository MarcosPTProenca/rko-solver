"""Command line of the paired, interleaved fixed-work comparison.

Objective:
- Compare two commands, for example two native RKO packages or two settings of one, on a shared
  host, and keep the raw runs with their load and provenance.

Technical approach:
- Both arms run through `CommandArm`; the order inside each pair is randomized and balanced.

Flow (pseudocode):
1. Parse the two command lines.
2. Run the pairs and summarize them.
3. Write one JSON report with provenance, summary and every run.

Important criteria:
- This is a fixed-work design: it compares time for equal evaluations, never quality at equal time.

Inputs/Outputs:
- Input: `--a`, `--b`, `--pairs`, `--order-seed`, `--seed-start` and `--output`.
- Output: the report file and its summary on standard output.

Usage:
    python3 -m benchmarks.measurement.run --a "CMD --seed {seed}" --b "CMD --seed {seed}" \
        --pairs 20 --output report.json
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
from benchmarks.measurement.arms import CommandArm
from benchmarks.measurement.arms import host_provenance
from benchmarks.measurement.paired import run_interleaved
from benchmarks.measurement.paired import summarize_pairs
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> None:
    """Run one comparison and write its report.

    Args:
        argv (Sequence[str] | None): Command-line arguments; None reads the process arguments.
    """
    parser = argparse.ArgumentParser(description="Paired, interleaved fixed-work comparison.")
    parser.add_argument("--a", required=True, help="command of arm A; {seed} is substituted")
    parser.add_argument("--b", required=True, help="command of arm B; {seed} is substituted")
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--order-seed", type=int, default=0)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(argv)
    if options.pairs < 1:
        parser.error("--pairs must be positive")
    arms = {name: CommandArm(tuple(shlex.split(getattr(options, name.lower())))) for name in "AB"}
    provenance = {
        "host": host_provenance(),
        "arms": {name: arm.provenance() for name, arm in arms.items()},
        "order_seed": options.order_seed,
        "seed_start": options.seed_start,
    }
    rows = run_interleaved(
        lambda name, seed: arms[name].run(seed),
        options.pairs,
        options.seed_start,
        options.order_seed,
    )
    summary = summarize_pairs(rows, random.Random(options.order_seed))
    report = {"design": "fixed_work", "provenance": provenance, "summary": summary, "pairs": rows}
    options.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
