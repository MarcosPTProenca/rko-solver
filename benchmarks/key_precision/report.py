"""Summaries, preregistered verdicts, figure and LaTeX report of the key-precision study.

Objective:
- Turn the raw CSV files into the decision that `protocol.md` defines.

Technical approach:
- Each threshold is one function over the rows it judges.

Flow (pseudocode):
1. Pair kernel samples by round and summarize the ratio of each arm to `f64`.
2. Judge R1 to R3, G1, G2 and H2 per arm.
3. Write `kernel_summary.csv`, `verdicts.csv`, `pipeline_ratios.svg` and `report.tex`.

Important criteria:
- R4 is established by the Rust fixtures and is not recomputed here.

Inputs/Outputs:
- Input: the directory holding the raw files.
- Output: the derived files in the same directory.
"""

from __future__ import annotations

import csv
import json
import random
import statistics
from benchmarks.measurement.paired import bootstrap_ratio_ci
from benchmarks.measurement.paired import sign_test_p
from pathlib import Path

Row = dict[str, str]

DIMENSIONS = (100, 783, 5000)
POPULATIONS = (100, 1000)
CANDIDATES = ("f32", "u32")
TIMED = ("f32", "u32", "u16")
PIPELINES = ("pipeline_sort", "pipeline_threshold")
CONTROL_PIPELINES = (
    "pipeline_sort_unpredictable",
    "pipeline_threshold_unpredictable",
    "pipeline_sort_masked",
    "pipeline_threshold_masked",
    "pipeline_sort_indexed",
    "pipeline_threshold_indexed",
)
TOLERANCE = 0.001
SPEED_RATIO = 0.90
SPEED_UPPER = 0.95
MEMORY_BYTES = 64 * 1024 * 1024
PAPER_DIMENSION = 783
PRESET_POPULATION = 200
COLORS = {"f32": "#0072b2", "u32": "#e69f00", "u16": "#009e73"}


def read_rows(path: Path) -> list[Row]:
    """Read one CSV file.

    Args:
        path (Path): CSV file with a header row.

    Returns:
        list[Row]: Rows keyed by column name.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[Row]) -> None:
    """Write rows that share one set of columns.

    Args:
        path (Path): Destination CSV file.
        rows (list[Row]): Non-empty list of rows.
    """
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_kernels(rows: list[Row]) -> list[Row]:
    """Summarize the paired time ratio of every arm to `f64` in every cell.

    Args:
        rows (list[Row]): Raw kernel samples.

    Returns:
        list[Row]: One row per kernel, cell and non-baseline arm.
    """
    times: dict[tuple[str, int, int, str], dict[str, float]] = {}
    for row in rows:
        key = (row["kernel"], int(row["dimension"]), int(row["population"]), row["arm"])
        times.setdefault(key, {})[row["round"]] = int(row["nanoseconds"]) / int(row["genes"])
    rng = random.Random(414)
    summary = []
    for (kernel, dimension, population, arm), samples in sorted(times.items()):
        if arm == "f64":
            continue
        baseline = times[(kernel, dimension, population, "f64")]
        ratios = [samples[index] / baseline[index] for index in samples]
        centre, low, high = bootstrap_ratio_ci(ratios, rng)
        wins = sum(1 for value in ratios if value < 1.0)
        losses = sum(1 for value in ratios if value > 1.0)
        summary.append(
            {
                "kernel": kernel,
                "dimension": str(dimension),
                "population": str(population),
                "arm": arm,
                "f64_ns_per_key": f"{statistics.median(baseline.values()):.4f}",
                "arm_ns_per_key": f"{statistics.median(samples.values()):.4f}",
                "ratio": f"{centre:.4f}",
                "ci_low": f"{low:.4f}",
                "ci_high": f"{high:.4f}",
                "sign_p": f"{sign_test_p(wins, losses):.2e}",
            }
        )
    return summary


def phenotype_holds(rows: list[Row], arm: str) -> bool:
    """Judge R1 for one arm.

    Args:
        rows (list[Row]): Diagnostic rows.
        arm (str): Candidate arm.

    Returns:
        bool: Whether every cell changed at most the tolerated share of phenotypes.
    """
    return all(
        int(row["phenotype_changes"]) <= TOLERANCE * int(row["chromosomes"])
        for row in rows
        if row["arm"] == arm
    )


def _rate(row: Row, part: str, whole: str) -> float:
    """Return one counter of a row as a share of another.

    Args:
        row (Row): Diagnostic row.
        part (str): Numerator column.
        whole (str): Denominator column.

    Returns:
        float: The share, or zero when the denominator is zero.
    """
    total = int(row[whole])
    return int(row[part]) / total if total else 0.0


def _paired_rows(rows: list[Row], arm: str) -> list[tuple[Row, Row]]:
    """Pair each row of an arm with the `f64` row of the same cell.

    Args:
        rows (list[Row]): Diagnostic rows.
        arm (str): Candidate arm.

    Returns:
        list[tuple[Row, Row]]: Baseline and arm rows.
    """
    baseline = {(row["instance"], row["source"]): row for row in rows if row["arm"] == "f64"}
    return [(baseline[(row["instance"], row["source"])], row) for row in rows if row["arm"] == arm]


def incremental_holds(rows: list[Row], arm: str) -> bool:
    """Judge R2 for one arm.

    Args:
        rows (list[Row]): Diagnostic rows.
        arm (str): Candidate arm.

    Returns:
        bool: Whether the exact-swap rate fell by at most the tolerance in every cell.
    """
    return all(
        _rate(base, "exact_swaps", "swaps") - _rate(row, "exact_swaps", "swaps") <= TOLERANCE
        for base, row in _paired_rows(rows, arm)
    )


def neutrality_holds(rows: list[Row], arm: str) -> bool:
    """Judge R3 for one arm.

    Args:
        rows (list[Row]): Diagnostic rows.
        arm (str): Candidate arm.

    Returns:
        bool: Whether both neutral-move rates stay within the tolerance in every cell.
    """
    return all(
        abs(_rate(base, column, "moves") - _rate(row, column, "moves")) <= TOLERANCE
        for base, row in _paired_rows(rows, arm)
        for column in ("neutral_large", "neutral_small")
    )


def speed_cells(summary: list[Row], arm: str, pipelines: tuple[str, ...] = PIPELINES) -> list[str]:
    """List the pipeline cells that pass G1 for one arm.

    Args:
        summary (list[Row]): Kernel summary rows.
        arm (str): Candidate arm.
        pipelines (tuple[str, ...]): Kernels that count as candidate pipelines.

    Returns:
        list[str]: Labels of the passing cells.
    """
    return [
        f"{row['kernel']} {row['dimension']}x{row['population']}"
        for row in summary
        if row["arm"] == arm
        and row["kernel"] in pipelines
        and float(row["ratio"]) <= SPEED_RATIO
        and float(row["ci_high"]) < SPEED_UPPER
    ]


def memory_saving(arm_bytes: int) -> int:
    """Return the key-buffer saving of the largest paper-set-scale configuration.

    Args:
        arm_bytes (int): Stored bytes per key of the arm.

    Returns:
        int: Bytes saved over two `f64` population buffers.
    """
    return 2 * PAPER_DIMENSION * PRESET_POPULATION * (8 - arm_bytes)


def verdicts(diagnostics: list[Row], summary: list[Row]) -> list[Row]:
    """Apply the go rule to each candidate arm.

    Args:
        diagnostics (list[Row]): Diagnostic rows.
        summary (list[Row]): Kernel summary rows.

    Returns:
        list[Row]: One verdict row per candidate.
    """
    result = []
    for arm in CANDIDATES:
        representation = [
            phenotype_holds(diagnostics, arm),
            incremental_holds(diagnostics, arm),
            neutrality_holds(diagnostics, arm),
        ]
        cells = speed_cells(summary, arm)
        memory = memory_saving(4) >= MEMORY_BYTES
        go = all(representation) and bool(cells or memory)
        result.append(
            {
                "arm": arm,
                "R1": str(representation[0]),
                "R2": str(representation[1]),
                "R3": str(representation[2]),
                "G1": str(bool(cells)),
                "G1_cells": "; ".join(cells),
                "G2": str(memory),
                "decision": "go" if go else "no-go",
            }
        )
    return result


def render_figure(summary: list[Row]) -> str:
    """Draw the pipeline time ratios with their intervals as an SVG.

    Args:
        summary (list[Row]): Kernel summary rows.

    Returns:
        str: SVG document.
    """
    rows = [row for row in summary if row["kernel"] in PIPELINES]
    cells = sorted({(row["kernel"], int(row["dimension"]), int(row["population"])) for row in rows})
    top = max(1.2, *(float(row["ci_high"]) for row in rows))
    height = 40 + 46 * len(cells)

    def place(value: float) -> float:
        """Map a ratio to a horizontal pixel position.

        Args:
            value (float): Time ratio.

        Returns:
            float: Pixel position.
        """
        return 230 + 500 * value / top

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" '
        'font-family="sans-serif" font-size="11" style="background:#fff">',
        '<text x="10" y="18">Pipeline time, arm / f64 (95% interval; lower is faster)</text>',
    ]
    for value, dash in ((SPEED_RATIO, "4 3"), (1.0, "none")):
        parts.append(
            f'<line x1="{place(value):.1f}" y1="26" x2="{place(value):.1f}" y2="{height}" '
            f'stroke="#888" stroke-dasharray="{dash}"/>'
            f'<text x="{place(value) - 10:.1f}" y="34">{value:g}</text>'
        )
    for row in rows:
        cell = (row["kernel"], int(row["dimension"]), int(row["population"]))
        y = 46 + 46 * cells.index(cell) + 11 * TIMED.index(row["arm"])
        color = COLORS[row["arm"]]
        parts.append(
            f'<line x1="{place(float(row["ci_low"])):.1f}" y1="{y}" '
            f'x2="{place(float(row["ci_high"])):.1f}" y2="{y}" stroke="{color}" '
            'stroke-width="2"/>'
            f'<circle cx="{place(float(row["ratio"])):.1f}" cy="{y}" r="3.5" fill="{color}"/>'
            f'<text x="742" y="{y + 4}" fill="{color}">{row["arm"]}</text>'
        )
    for index, (kernel, dimension, population) in enumerate(cells):
        parts.append(f'<text x="10" y="{60 + 46 * index}">{kernel} {dimension}x{population}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def tex_table(columns: tuple[str, ...], rows: list[Row]) -> str:
    """Render selected columns as a LaTeX tabular.

    Args:
        columns (tuple[str, ...]): Column names to print.
        rows (list[Row]): Rows to print.

    Returns:
        str: A `longtable` environment.
    """
    escape = str.maketrans({"_": r"\_", "%": r"\%"})
    lines = [r"\begin{longtable}{" + "l" * len(columns) + "}", r"\hline"]
    lines.append(" & ".join(name.translate(escape) for name in columns) + r" \\ \hline")
    lines.extend(
        " & ".join(row[name].translate(escape) for name in columns) + r" \\" for row in rows
    )
    lines.extend([r"\hline", r"\end{longtable}"])
    return "\n".join(lines)


def copy_saving(summary: list[Row], arm: str) -> float:
    """Return the largest per-key time a narrower copy saved in any cell.

    Args:
        summary (list[Row]): Kernel summary rows.
        arm (str): Candidate arm.

    Returns:
        float: Nanoseconds per key.
    """
    return max(
        float(row["f64_ns_per_key"]) - float(row["arm_ns_per_key"])
        for row in summary
        if row["arm"] == arm and row["kernel"] == "copy"
    )


def render_interpretation(summary: list[Row]) -> str:
    """State the post-hoc reading of the speed result beside the preregistered verdict.

    Args:
        summary (list[Row]): Kernel summary rows.

    Returns:
        str: LaTeX fragment.
    """
    cheapest = min(float(row["f64_ns_per_key"]) for row in summary if row["kernel"] in PIPELINES)
    return "\n".join(
        [
            r"\subsection*{Interpretation (post hoc)}",
            "Disassembly of the built kernels shows a conditional move selecting the parent gene "
            "for u32 and a conditional branch for f64 and u16, also in the indexed control, whose "
            "f64 code did not change. No control therefore separated code generation from stored "
            "width, and the preregistered u32 speed pass is not evidence of a storage benefit. "
            f"A narrower u32 copy saved at most {copy_saving(summary, 'u32'):.2f} ns per key, "
            f"against {cheapest:.1f} ns per key for the cheapest f64 pipeline. "
            "Recommendation: do not start stage 2; retain f64.",
        ]
    )


def _kernels(kind: str) -> tuple[str, ...]:
    """Return the control pipelines of one selection kind.

    Args:
        kind (str): `unpredictable`, `masked` or `indexed`.

    Returns:
        tuple[str, ...]: Kernel names ending in that kind.
    """
    return tuple(name for name in CONTROL_PIPELINES if name.endswith(kind))


def render_control(control: list[Row]) -> str:
    """Render the post-hoc control section, or nothing when the control did not run.

    Args:
        control (list[Row]): Control summary rows.

    Returns:
        str: LaTeX fragment.
    """
    if not control:
        return ""
    passing = ", ".join(
        f"{arm} {kind}: {len(speed_cells(control, arm, _kernels(kind)))}"
        for arm in CANDIDATES
        for kind in ("unpredictable", "masked", "indexed")
    )
    rows = [row for row in control if row["kernel"] in CONTROL_PIPELINES]
    return "\n".join(
        [
            r"\subsection*{Post-hoc control (not preregistered)}",
            "Every arm selects parents through an unpredictable-branch hint, a bit mask and a "
            "two-element index; only the index control is read for attribution. "
            f"Pipeline cells still meeting the G1 numbers: {passing}.",
            tex_table(
                ("kernel", "dimension", "population", "arm", "ratio", "ci_low", "ci_high"), rows
            ),
        ]
    )


def render_report(
    diagnostics: list[Row], summary: list[Row], decisions: list[Row], appendix: str
) -> str:
    """Build the standalone LaTeX report.

    Args:
        diagnostics (list[Row]): Diagnostic rows.
        summary (list[Row]): Kernel summary rows.
        decisions (list[Row]): Verdict rows.
        appendix (str): Control and host sections.

    Returns:
        str: LaTeX document.
    """
    changed = [
        row for row in diagnostics if row["arm"] != "f64" and row["phenotype_changes"] != "0"
    ]
    pipelines = [row for row in summary if row["kernel"] in PIPELINES]
    return "\n".join(
        [
            r"\documentclass{article}",
            r"\usepackage[margin=2cm]{geometry}",
            r"\usepackage{longtable}",
            r"\begin{document}",
            r"\section*{Lower-precision random keys, stage 1 (\#414)}",
            "Thresholds were committed in protocol.md before any run. These are read-only views "
            "and isolated kernels: no claim is made about solution quality or solver speed.",
            r"\subsection*{Decisions}",
            tex_table(("arm", "R1", "R2", "R3", "G1", "G2", "decision"), decisions),
            r"\subsection*{Cells with a changed phenotype}",
            tex_table(
                ("instance", "source", "arm", "chromosomes", "collided", "phenotype_changes"),
                changed,
            ),
            r"\subsection*{Candidate pipelines}",
            tex_table(
                ("kernel", "dimension", "population", "arm", "ratio", "ci_low", "ci_high"),
                pipelines,
            ),
            appendix,
            r"\end{document}",
            "",
        ]
    )


def write_outputs(directory: Path) -> None:
    """Derive every summary file from the raw files of a directory.

    Args:
        directory (Path): Directory holding the raw files.
    """
    diagnostics = read_rows(directory / "diagnostics.csv")
    summary = summarize_kernels(read_rows(directory / "kernels.csv"))
    decisions = verdicts(diagnostics, summary)
    host = json.dumps(json.loads((directory / "host.json").read_text(encoding="utf-8")), indent=1)
    control: list[Row] = []
    if (directory / "control.csv").is_file():
        control = summarize_kernels(read_rows(directory / "control.csv"))
        write_rows(directory / "control_summary.csv", control)
    appendix = "\n".join(
        [
            render_control(control),
            r"\subsection*{Host}",
            r"\begin{verbatim}",
            host,
            r"\end{verbatim}",
        ]
    )
    write_rows(directory / "kernel_summary.csv", summary)
    write_rows(directory / "verdicts.csv", decisions)
    (directory / "pipeline_ratios.svg").write_text(render_figure(summary), encoding="utf-8")
    (directory / "report.tex").write_text(
        render_report(diagnostics, summary, decisions, appendix), encoding="utf-8"
    )
