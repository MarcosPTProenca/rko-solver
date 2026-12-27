"""Paired measurement grid for the opt-in blending kernel and mutation rate.

Objective:
- Measure, on one fixed Knapsack fixture, the dense and sparse blending kernels at the 1% and
  2% per-gene mutation rates under identical seeds and evaluation caps.
- Provide the reproducible harness that the deferred qualification in issue 279 will extend; it
  reports raw rows only and makes no solution-quality or speed claim.

Technical approach:
- Call the compiled native `run` with one LNS search per row, which exercises the cooperative
  Nelder-Mead blending path; the kernel and rate are the tenth and eleventh flags.
- Each row records the seed, kernel, rate, completed evaluations, best cost, the independent
  objective re-evaluation of the returned keys and wall-clock seconds.
- Seeds are paired across the four configurations, so differences are paired by construction.

Flow (pseudocode):
1. Build the Knapsack fixture and the fixed LNS specification.
2. For each seed, for each kernel and rate, run the native search with the evaluation cap.
3. Re-evaluate the returned keys with the native objective and verify equality with the cost.
4. Write one JSON row per run to the output path or standard output.

Important criteria:
- The evaluation cap is exact per search; a row whose evaluations exceed the cap is rejected.
- The dense 2% row is the legacy configuration; the study does not change any default.

Inputs/Outputs:
- Input: command-line seed count, evaluation cap and optional output path.
- Output: JSON lines with one row per (seed, kernel, rate) run.
"""

import argparse
import json
import numpy as np
import sys
import time
from pathlib import Path
from rko_solver import _native
from typing import Any
from typing import TextIO

PROFITS = [10 + (index * 37) % 91 for index in range(40)]
WEIGHTS = [5 + (index * 53) % 47 for index in range(40)]
CAPACITY = 500
LNS_OFFLINE = [0.1, 0.3, 1.0, 0.95]
KERNELS = ("dense", "sparse")
RATES = (0.01, 0.02)
TIME_LIMIT = 60.0


class BlendStudy:
    """Run the paired kernel-by-rate grid on the native LNS search and emit raw rows.

    Responsibilities:
    - Execute each configuration with the same seed and evaluation cap.
    - Verify that the returned cost matches the independent objective evaluation.
    - Serialize one JSON row per run.

    Attributes:
        max_evaluations (int): Exact evaluation cap of each native search.
        problem (Any): Native Knapsack objective shared by every run.
    """

    def __init__(self, max_evaluations: int) -> None:
        """Build the native fixture for the given evaluation cap.

        Args:
            max_evaluations (int): Exact evaluation cap of each native search; must be positive.

        Raises:
            ValueError: When `max_evaluations` is not positive.
        """
        if max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive")
        self.max_evaluations = max_evaluations
        self.problem = _native.KnapsackProblem(PROFITS, WEIGHTS, CAPACITY)

    def run_one(self, seed: int, kernel: str, rate: float) -> dict[str, Any]:
        """Run one native LNS search and return its verified raw row.

        Args:
            seed (int): Base seed of the single-worker search.
            kernel (str): Blending kernel, `dense` or `sparse`.
            rate (float): Per-gene blending mutation probability within `[0, 1]`.

        Returns:
            dict[str, Any]: Row with seed, kernel, rate, evaluations, cost, witness and seconds.

        Raises:
            RuntimeError: When a search exceeds the evaluation cap or the witness disagrees.
        """
        flags = (
            False,
            False,
            "current",
            "keep",
            False,
            "classic",
            0,
            False,
            "exhaustive",
            kernel,
            rate,
        )
        started = time.perf_counter()
        result = _native.run(
            self.problem,
            [("LNS", LNS_OFFLINE, [], False)],
            TIME_LIMIT,
            seed,
            8,
            1,
            0,
            1,
            flags,
            "rust",
            max_evaluations=self.max_evaluations,
            initial_keys=None,
        )
        seconds = time.perf_counter() - started
        evaluations = max(int(report["evaluations"]) for report in result["reports"])
        if evaluations > self.max_evaluations:
            raise RuntimeError(f"{kernel} at {rate}: {evaluations} evaluations exceed the cap")
        witness = float(self.problem.evaluate(np.asarray(result["keys"], dtype=float)))
        if not np.isclose(witness, float(result["cost"])):
            raise RuntimeError(f"{kernel} at {rate}: witness {witness} != cost {result['cost']}")
        return {
            "seed": seed,
            "kernel": kernel,
            "rate": rate,
            "evaluations": evaluations,
            "cost": float(result["cost"]),
            "witness": witness,
            "seconds": seconds,
        }

    def run_grid(self, seeds: range, sink: TextIO) -> int:
        """Run every paired configuration for each seed and write JSON lines.

        Args:
            seeds (range): Seeds shared by all kernel and rate configurations.
            sink (TextIO): Text stream receiving one JSON object per line.

        Returns:
            int: Number of rows written.

        Raises:
            RuntimeError: Propagated from `run_one` when a row fails its checks.
        """
        rows = 0
        for seed in seeds:
            for kernel in KERNELS:
                for rate in RATES:
                    sink.write(json.dumps(self.run_one(seed, kernel, rate)) + "\n")
                    rows += 1
        return rows


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    """Parse the study command-line options.

    Args:
        argv (list[str]): Command-line arguments without the program name.

    Returns:
        argparse.Namespace: Parsed `seeds`, `max_evaluations` and `output` values.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=10, help="number of paired seeds")
    parser.add_argument("--max-evaluations", type=int, default=200, help="exact cap per search")
    parser.add_argument("--output", type=Path, default=None, help="JSON lines path; default stdout")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the paired grid and write the raw rows.

    Args:
        argv (list[str] | None): Optional command-line arguments; `sys.argv[1:]` when omitted.

    Returns:
        int: Process exit status, zero on success.
    """
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    study = BlendStudy(arguments.max_evaluations)
    if arguments.output is None:
        study.run_grid(range(arguments.seeds), sys.stdout)
        return 0
    with arguments.output.open("w", encoding="utf-8") as sink:
        study.run_grid(range(arguments.seeds), sink)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
