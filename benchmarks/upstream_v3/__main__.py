"""Command-line entry point for the upstream RKO C++ 3.0 qualification study.

Objective:
- Expose the stages of the study as commands: run the paired experiment for one or both regimes,
  merge regime runs from separate sessions, re-analyze raw rows, and render the LaTeX report.

Technical approach:
- `argparse` maps each subcommand to one function in `study` or `report`; the study never reads
  the archive without verifying its digest first.

Flow (pseudocode):
1. Parse the subcommand and its paths.
2. `run`: execute the preregistered study for the chosen regimes into a new work folder.
3. `merge`: concatenate raw rows from several runs of the same archive and analyze them.
4. `analyze`: rebuild `summary.json` and `convergence.csv` from `raw.csv`.
5. `report`: write the LaTeX document for a results folder.

Important criteria:
- Paths are explicit; nothing is written outside the given work, results or output folders.

Inputs/Outputs:
- Input: subcommand and its arguments.
- Output: exit status 0 on success; the written paths are printed.
"""

from __future__ import annotations

import argparse
from benchmarks.upstream_v3.analysis import write_analysis
from benchmarks.upstream_v3.merge import merge_results
from benchmarks.upstream_v3.protocol import Protocol
from benchmarks.upstream_v3.report import write_report
from benchmarks.upstream_v3.study import run_study
from pathlib import Path

REGIMES = ("fixed_work", "equal_time")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with its subcommands.

    Returns:
        argparse.ArgumentParser: Parser for `run`, `merge`, `analyze` and `report`.
    """
    parser = argparse.ArgumentParser(prog="python -m benchmarks.upstream_v3")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute the preregistered paired study")
    run.add_argument("--archive", type=Path, required=True, help="owner-supplied zip archive")
    run.add_argument("--work", type=Path, required=True, help="new folder for builds, cache, runs")
    run.add_argument("--repo", type=Path, default=Path("."), help="checkout with target/release")
    run.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
    merge = commands.add_parser("merge", help="combine regime runs into one analysed folder")
    merge.add_argument("--sources", type=Path, nargs="+", required=True)
    merge.add_argument("--output", type=Path, required=True)
    analyze = commands.add_parser("analyze", help="rebuild summary and convergence from raw.csv")
    analyze.add_argument("--results", type=Path, required=True)
    report = commands.add_parser("report", help="write the LaTeX report")
    report.add_argument("--results", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the parsed subcommand.

    Args:
        argv (list[str] | None): Arguments without the program name; `None` reads `sys.argv`.

    Returns:
        int: Process exit status, 0 on success.
    """
    arguments = build_parser().parse_args(argv)
    if arguments.command == "run":
        results = run_study(
            arguments.archive,
            arguments.work,
            arguments.repo,
            Protocol(),
            tuple(arguments.regimes),
        )
        print(results)
    elif arguments.command == "merge":
        print(merge_results(arguments.sources, arguments.output))
    elif arguments.command == "analyze":
        write_analysis(arguments.results, Protocol())
        print(arguments.results / "summary.json")
    else:
        print(write_report(arguments.results, arguments.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
