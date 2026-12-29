"""Run the #178 paper set at one equal evaluation budget and report every reference gap.

Objective:
- Report, for every instance of the pinned set and every requested seed, the gap between the
  objective found by `rko-paper-set` and the pinned reference value. The report is descriptive
  and is not a scientific qualification.

Technical approach:
- Reuses the digest-verified sources, references and `run_native_solve` of
  `benchmarks.paper_set.catalog`. Every solve gets the same total evaluation budget, mode and
  single thread. TSP references come from the catalog because the binary does not carry them.

Flow (pseudocode):
1. Fetch and verify the sources of the requested families.
2. For every instance and seed, solve once and classify the outcome as `gap`,
   `unknown_reference`, `infeasible` or `failed`.
3. Print one table and optionally write the same rows as JSON.

Important criteria:
- A gap is only computed for a verified, feasible result with a known reference.
- A binary reference that disagrees with the catalog marks the row `failed`.
- Exits non-zero if any row is `infeasible` or `failed`.

Inputs/Outputs:
- Input: native binary path, cache directory, families, mode, budget, seeds and output path.
- Output: a text table on stdout and an optional JSON document.
"""

from __future__ import annotations

import argparse
import json
from benchmarks.paper_set.catalog import QAP_DIGESTS
from benchmarks.paper_set.catalog import REFERENCE_VALUES
from benchmarks.paper_set.catalog import TSPLIB_DIGESTS
from benchmarks.paper_set.catalog import all_sources
from benchmarks.paper_set.catalog import relative_gap
from benchmarks.paper_set.catalog import run_native_solve
from benchmarks.paper_set.catalog import verify_or_fetch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LABEL = "Reference gap report, not a qualification: no paired design and no statistical claim."
MDKP_FILES: dict[str, int] = {"mknap1": 7, "mknapcb1": 30}
FAMILIES: tuple[str, ...] = ("tsp", "mdkp", "qap")


@dataclass(frozen=True, slots=True)
class Instance:
    """Identify one instance of the paper set.

    Attributes:
        family (str): `tsp`, `mdkp` or `qap`.
        label (str): Key into `REFERENCE_VALUES[family]`.
        source (str): Name of the pinned source file.
        index (int): 0-based position inside a multi-instance file.
    """

    family: str
    label: str
    source: str
    index: int = 0


@dataclass(frozen=True, slots=True)
class Settings:
    """Hold the solve settings shared by every instance.

    Attributes:
        binary (Path): Compiled `rko-paper-set` executable.
        mode (str): `default` or `multistart`.
        total_evaluations (int): Equal total evaluation budget of every solve.
        seeds (tuple[int, ...]): Seeds solved for every instance.
    """

    binary: Path
    mode: str
    total_evaluations: int
    seeds: tuple[int, ...]


def paper_instances(families: tuple[str, ...]) -> tuple[Instance, ...]:
    """List every instance of the requested families in a stable order.

    Args:
        families (tuple[str, ...]): Subset of `FAMILIES`.

    Returns:
        tuple[Instance, ...]: TSP, MDKP and QAP instances.
    """
    found: list[Instance] = []
    if "tsp" in families:
        found.extend(Instance("tsp", name, name) for name in TSPLIB_DIGESTS)
    if "mdkp" in families:
        found.extend(
            Instance("mdkp", f"{stem}:{index}", f"{stem}.txt", index)
            for stem, count in MDKP_FILES.items()
            for index in range(count)
        )
    if "qap" in families:
        found.extend(Instance("qap", name, name) for name in QAP_DIGESTS)
    return tuple(found)


def classify(instance: Instance, payload: dict[str, Any]) -> dict[str, Any]:
    """Turn one verified solver payload into a report row.

    Args:
        instance (Instance): Solved instance.
        payload (dict[str, Any]): JSON document returned by `run_native_solve`.

    Returns:
        dict[str, Any]: Status, objective, reference, gap and evaluation count.
    """
    entry = REFERENCE_VALUES[instance.family].get(instance.label)
    reference = None if entry is None else entry["value"]
    row: dict[str, Any] = {
        "status": "gap",
        "objective": payload["best_objective"],
        "reference": reference,
        "reference_kind": None if entry is None else entry["kind"],
        "reference_source": None if entry is None else entry["source"],
        "gap": None,
        "evaluations": payload["evaluations"]["total"],
    }
    header = payload.get("header_reference")
    if header is not None and reference is not None and header != reference:
        row["status"] = "failed"
        row["error"] = f"instance header reference {header} differs from catalog {reference}"
    elif not payload["feasible"]:
        row["status"] = "infeasible"
    elif reference is None:
        row["status"] = "unknown_reference"
    else:
        row["gap"] = relative_gap(instance.family, payload["best_objective"], reference)
    return row


def run_report(
    instances: tuple[Instance, ...], paths: dict[str, Path], settings: Settings
) -> list[dict[str, Any]]:
    """Solve every instance with every seed and keep failures as rows.

    Args:
        instances (tuple[Instance, ...]): Instances to solve.
        paths (dict[str, Path]): Verified local file of every source name.
        settings (Settings): Shared solve settings.

    Returns:
        list[dict[str, Any]]: One row per instance and seed.
    """
    rows: list[dict[str, Any]] = []
    for instance in instances:
        for seed in settings.seeds:
            key = {"family": instance.family, "instance": instance.label, "seed": seed}
            try:
                payload = run_native_solve(
                    settings.binary,
                    instance.family,
                    paths[instance.source],
                    settings.mode,
                    settings.total_evaluations,
                    seed,
                    instance.index,
                )
            except RuntimeError as error:
                rows.append({**key, "status": "failed", "gap": None, "error": str(error)})
                continue
            rows.append({**key, **classify(instance, payload)})
    return rows


def format_table(rows: list[dict[str, Any]]) -> str:
    """Render the report rows as a fixed-width text table.

    Args:
        rows (list[dict[str, Any]]): Rows produced by `run_report`.

    Returns:
        str: Header line followed by one line per row.
    """
    lines = ["family instance seed status objective reference kind gap_percent"]
    for row in rows:
        gap = row["gap"]
        cells = (
            row["family"],
            row["instance"],
            row["seed"],
            row["status"],
            row.get("objective", "-"),
            "unknown" if row.get("reference") is None else row["reference"],
            row.get("reference_kind") or "-",
            "-" if gap is None else f"{100.0 * gap:.3f}",
        )
        lines.append(" ".join(str(cell) for cell in cells))
        if "error" in row:
            lines.append(f"  error: {row['error']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Fetch the set, solve it at the requested budget and report every gap.

    Args:
        argv (list[str] | None): Command-line arguments; defaults to `sys.argv`.

    Returns:
        int: Zero when every row is a gap or an unknown reference, one otherwise.

    Raises:
        ValueError: If a source digest or family name is invalid.
    """
    parser = argparse.ArgumentParser(description=LABEL)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--mode", choices=("default", "multistart"), default="default")
    parser.add_argument("--total-evaluations", type=int, default=10_000)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    families = tuple(part.strip() for part in args.families.split(",") if part.strip())
    sources = all_sources(families)
    paths = {source.name: verify_or_fetch(source, args.cache_dir) for source in sources}
    settings = Settings(
        args.binary,
        args.mode,
        args.total_evaluations,
        tuple(int(part) for part in args.seeds.split(",")),
    )
    rows = run_report(paper_instances(families), paths, settings)
    print(LABEL)
    print(f"mode={settings.mode} total_evaluations={settings.total_evaluations} threads=1")
    print(format_table(rows))
    if args.output is not None:
        document = {
            "schema_version": 1,
            "qualification": False,
            "label": LABEL,
            "mode": settings.mode,
            "total_evaluations": settings.total_evaluations,
            "seeds": list(settings.seeds),
            "sources": {
                f"{s.family}:{s.name}": {"url": s.url, "sha256": s.sha256} for s in sources
            },
            "rows": rows,
        }
        args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return int(any(row["status"] in ("failed", "infeasible") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
