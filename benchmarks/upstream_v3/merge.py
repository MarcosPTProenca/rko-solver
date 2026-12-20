"""Merge the raw rows of study folders that ran their regimes in separate sessions.

Objective:
- Combine regimes that were measured in different sessions into one study folder, refusing any
  combination whose rows or builds could not have come from the same protocol.

Technical approach:
- Each source must share the raw CSV header and the archive digest recorded in its manifest.
  Rows are concatenated in source order, the manifest of the first source is copied with the list
  of sources, and the analysis is re-run on the merged rows.

Flow (pseudocode):
1. Refuse an empty source list or an existing output folder.
2. Compare archive digests across the manifests.
3. Read every raw CSV under one header and concatenate the data rows.
4. Write the merged raw CSV, the manifest and the analysis.

Important criteria:
- Mixed archives or mismatched headers raise before any file is written to the output.
- The merged analysis uses the default protocol, which must match the sources.

Inputs/Outputs:
- Input: result folders written by `run_study`, and a new output folder.
- Output: the output folder with merged `raw.csv`, `summary.json`, `convergence.csv` and
  `manifest.json`.
"""

from __future__ import annotations

import csv
import json
from benchmarks.upstream_v3.analysis import write_analysis
from benchmarks.upstream_v3.protocol import Protocol
from pathlib import Path


def merge_results(sources: list[Path], output: Path) -> Path:
    """Concatenate the raw rows of several study folders and re-run the analysis on them.

    The regimes of one study may run in separate sessions, for example when the equal-time regime
    must wait for a quiet host. Every source must share the raw header and the archive digest, so
    that rows from different builds never mix silently.

    Args:
        sources (list[Path]): Result folders written by `run_study`, each with `raw.csv`.
        output (Path): Folder to create; it must not exist.

    Returns:
        Path: The output folder with merged `raw.csv`, `summary.json`, `convergence.csv` and
            `manifest.json` that lists its sources.

    Raises:
        ValueError: If no source is given, a header differs, or archive digests differ.
        FileExistsError: If the output folder already exists.
    """
    if not sources:
        raise ValueError("at least one source folder is required")
    if output.exists():
        raise FileExistsError(f"output folder already exists: {output}")
    manifests = [
        json.loads((source / "manifest.json").read_text(encoding="utf-8")) for source in sources
    ]
    if len({item["archive"]["sha256"] for item in manifests}) != 1:
        raise ValueError("sources were built from different archives")
    output.mkdir(parents=True)
    header, rows = _concatenate(sources)
    with (output / "raw.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    merged = dict(manifests[0])
    merged["merged_from"] = [str(source) for source in sources]
    (output / "manifest.json").write_text(
        json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8"
    )
    write_analysis(output, Protocol())
    return output


def _concatenate(sources: list[Path]) -> tuple[list[str], list[list[str]]]:
    """Read the raw CSV of every source under one shared header.

    Args:
        sources (list[Path]): Result folders, each with `raw.csv`.

    Returns:
        tuple[list[str], list[list[str]]]: The shared header and all data rows in source order.

    Raises:
        ValueError: If a source header differs from the first one.
    """
    header: list[str] | None = None
    rows: list[list[str]] = []
    for source in sources:
        with (source / "raw.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            current = next(reader)
            if header is None:
                header = current
            elif current != header:
                raise ValueError(f"raw header differs in {source}")
            rows.extend(list(reader))
    return header or [], rows
