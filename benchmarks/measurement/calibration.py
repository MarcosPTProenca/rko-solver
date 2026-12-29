"""CPU-bound workload with a chosen cost per evaluation, for the known-effect check on a host.

Objective:
- Give the paired harness two arms whose true time ratio is known by construction.

Technical approach:
- Each evaluation spins a fixed number of integer additions. Raising that number in one arm
  injects a known extra cost while both arms report the same number of evaluations.

Flow (pseudocode):
1. Spin the requested units for each evaluation.
2. Print the completed evaluations as the JSON document the harness reads.

Important criteria:
- Interpreter startup is shared by both arms, so the observed ratio is below the units ratio.

Inputs/Outputs:
- Input: `--evaluations` and `--units`.
- Output: a JSON document with `evaluations.total` on standard output.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Run the workload and print the completed work.

    Args:
        argv (Sequence[str] | None): Command-line arguments; None reads the process arguments.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", type=int, required=True)
    parser.add_argument("--units", type=int, required=True)
    options = parser.parse_args(argv)
    completed = 0
    for _ in range(options.evaluations):
        total = 0
        for value in range(options.units):
            total += value
        completed += 1
    print(json.dumps({"evaluations": {"total": completed}}))


if __name__ == "__main__":
    main()
