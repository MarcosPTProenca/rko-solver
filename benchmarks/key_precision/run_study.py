"""Executable driver of the #414 stage 1 key-precision study.

Objective:
- Produce the diagnostics, kernel samples, memory and decode costs named in `protocol.md`, and
  apply its preregistered thresholds.

Technical approach:
- Fetches the digest-verified #178 files and runs the `rko-key-precision` binary.
- Statistics reuse the paired helpers of `benchmarks.measurement`.

Flow (pseudocode):
1. `diagnostics`: fetch instances and write `diagnostics.csv`.
2. `timing`: write `kernels.csv`, `memory.csv`, `decode_cost.csv` and `host.json`.
3. `control`: write the post-hoc `control.csv` and `control_host.json`.
4. `report`: derive summaries, verdicts, the SVG figure and the LaTeX report.

Important criteria:
- Run `timing` only when no other measured study shares the host.
- Thresholds are constants copied from the protocol and are never tuned from results.

Inputs/Outputs:
- Input: command, instance cache directory and built binary.
- Output: CSV, JSON, SVG and TeX files beside this script.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from benchmarks.key_precision import report
from benchmarks.measurement.arms import host_provenance
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import verify_or_fetch
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUNDS = 15
ARMS = ("f64", "f32", "u32", "u16")


def fetch(cache: Path) -> None:
    """Fetch every pinned instance file into the cache.

    Args:
        cache (Path): Local cache directory.
    """
    for source in all_sources():
        verify_or_fetch(source, cache)


def capture(binary: Path, *arguments: str) -> str:
    """Run the study binary and return its CSV output.

    Args:
        binary (Path): Built `rko-key-precision` executable.
        *arguments (str): Command and its arguments.

    Returns:
        str: Standard output of the command.

    Raises:
        subprocess.CalledProcessError: If the command fails.
    """
    return subprocess.run(
        [str(binary), *arguments], check=True, text=True, stdout=subprocess.PIPE
    ).stdout


def memory_rows(binary: Path) -> list[dict[str, str]]:
    """Measure resident growth of each arm and cell in a fresh process.

    Args:
        binary (Path): Built study executable.

    Returns:
        list[dict[str, str]]: One row per arm and cell.
    """
    rows: list[dict[str, str]] = []
    for dimension in report.DIMENSIONS:
        for population in report.POPULATIONS:
            for arm in ARMS:
                text = capture(binary, "memory", arm, str(dimension), str(population))
                rows.extend(csv.DictReader(io.StringIO(text)))
    return rows


def run_diagnostics(binary: Path, cache: Path) -> None:
    """Write `diagnostics.csv`.

    Args:
        binary (Path): Built study executable.
        cache (Path): Instance cache directory.
    """
    fetch(cache)
    (HERE / "diagnostics.csv").write_text(
        capture(binary, "diagnostics", str(cache)), encoding="utf-8"
    )


def run_timing(binary: Path, cache: Path) -> None:
    """Write the kernel, memory, decode-cost and host files.

    Args:
        binary (Path): Built study executable.
        cache (Path): Instance cache directory.
    """
    fetch(cache)
    host = host_provenance()
    (HERE / "kernels.csv").write_text(capture(binary, "kernels", str(ROUNDS)), encoding="utf-8")
    report.write_rows(HERE / "memory.csv", memory_rows(binary))
    (HERE / "decode_cost.csv").write_text(
        capture(binary, "decode-cost", str(cache), str(ROUNDS)), encoding="utf-8"
    )
    (HERE / "host.json").write_text(json.dumps(host, indent=2) + "\n", encoding="utf-8")


def run_control(binary: Path) -> None:
    """Write `control.csv` and `control_host.json` for the post-hoc control.

    Args:
        binary (Path): Built study executable.
    """
    host = host_provenance()
    (HERE / "control.csv").write_text(capture(binary, "control", str(ROUNDS)), encoding="utf-8")
    (HERE / "control_host.json").write_text(json.dumps(host, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    """Run one study command.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("diagnostics", "timing", "control", "report"))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/rko-paper-set"))
    parser.add_argument(
        "--binary", type=Path, default=HERE / "target" / "release" / "rko-key-precision"
    )
    options = parser.parse_args()
    if options.command == "diagnostics":
        run_diagnostics(options.binary, options.cache)
    elif options.command == "timing":
        run_timing(options.binary, options.cache)
    elif options.command == "control":
        run_control(options.binary)
    else:
        report.write_outputs(HERE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
