"""Run the #178 paper set at a size-scaled evaluation budget and report every reference gap.

Objective:
- Report, for every instance of the pinned set and every requested seed, the gap between the
  objective found by `rko-paper-set` and the pinned reference value. The report is descriptive
  and is not a scientific qualification.

Technical approach:
- Reuses the digest-verified sources, references and `run_native_solve` of
  `benchmarks.paper_set.catalog`. Every solve gets a total budget of `1000 * n` evaluations,
  where `n` is the number of cities, items or facilities, with one mode and a single thread.
  TSP references come from the catalog because the binary does not carry them.

Flow (pseudocode):
1. Fetch and verify the sources of the requested families.
2. For every instance, read its size; for every seed, solve once and classify the outcome as `gap`,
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
        evaluations_per_element (int): Budget multiplier applied to the instance size.
        seeds (tuple[int, ...]): Seeds solved for every instance.
    """

    binary: Path
    mode: str
    evaluations_per_element: int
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


def instance_size(instance: Instance, path: Path) -> int:
    """Read the number of cities, items or facilities of one instance.

    Args:
        instance (Instance): Instance to size.
        path (Path): Verified source file of the instance.

    Returns:
        int: The size that scales the evaluation budget.

    Raises:
        ValueError: If a TSPLIB file declares no dimension.
    """
    tokens = path.read_text(encoding="utf-8").replace(":", " ").split()
    if instance.family == "tsp":
        return int(tokens[tokens.index("DIMENSION") + 1])
    if instance.family == "qap":
        return int(tokens[0])
    position = 1
    for _ in range(instance.index):
        items, constraints = int(tokens[position]), int(tokens[position + 1])
        position += 3 + items + items * constraints + constraints
    return int(tokens[position])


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
        try:
            size = instance_size(instance, paths[instance.source])
        except (OSError, ValueError, IndexError) as error:
            key = {"family": instance.family, "instance": instance.label}
            failure = {"status": "failed", "size": None, "budget": None, "gap": None}
            rows.extend(
                {**key, **failure, "seed": seed, "error": str(error)} for seed in settings.seeds
            )
            continue
        budget = settings.evaluations_per_element * size
        for seed in settings.seeds:
            key = {
                "family": instance.family,
                "instance": instance.label,
                "seed": seed,
                "size": size,
                "budget": budget,
            }
            try:
                payload = run_native_solve(
                    settings.binary,
                    instance.family,
                    paths[instance.source],
                    settings.mode,
                    budget,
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
    lines = ["family instance size budget seed status objective reference kind gap_percent"]
    for row in rows:
        gap = row["gap"]
        cells = (
            row["family"],
            row["instance"],
            row["size"],
            row["budget"],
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
    parser.add_argument("--evaluations-per-element", type=int, default=1_000)
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    families = tuple(part.strip() for part in args.families.split(",") if part.strip())
    sources = all_sources(families)
    paths = {source.name: verify_or_fetch(source, args.cache_dir) for source in sources}
    settings = Settings(
        args.binary,
        args.mode,
        args.evaluations_per_element,
        tuple(int(part) for part in args.seeds.split(",")),
    )
    rows = run_report(paper_instances(families), paths, settings)
    print(LABEL)
    print(
        f"mode={settings.mode} evaluations_per_element={settings.evaluations_per_element} threads=1"
    )
    print(format_table(rows))
    if args.output is not None:
        document = {
            "schema_version": 2,
            "qualification": False,
            "label": LABEL,
            "mode": settings.mode,
            "evaluations_per_element": settings.evaluations_per_element,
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
