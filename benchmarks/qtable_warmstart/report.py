r"""SVG plot and standalone LaTeX report generator for #279 / #243 Q-table warm-start qualification.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #243 Q-table warm-start campaign summary and raw rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`\`, `_`, `#`, `%`) so `pdflatex` compiles cleanly.
- Reuse `benchmarks.measurement.report_sections` for host provenance and per-instance
  wins/ties/losses tables.
- Classify each contrast (`warm_in_family_vs_cold`, `warm_cross_family_vs_cold`,
  `warm_in_family_vs_fixed`) under preregistered superiority and regression margins.

Flow (pseudocode):
1. Classify each contrast from summary rows across both budget regimes and all families.
2. Render `paired_differences.svg` with 95% bootstrap CIs and the +/-0.5% margin band.
3. Render and write `report.tex` including training export stats, primary table, I/O overhead,
   and per-instance W/T/L tables.

Important criteria:
- Report negative, transfer-regression, and inconclusive outcomes identically to positive ones.
- Every tabular row matches its column specification exactly.

Inputs/Outputs:
- Input: summary rows, raw pair rows, training metadata, host provenance, protocol commit hash.
- Output: `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import statistics
from benchmarks.measurement.report_sections import host_text
from benchmarks.measurement.report_sections import instance_tables
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONTRAST_COLORS: dict[str, str] = {
    "warm_in_family_vs_cold": "#0f766e",
    "warm_cross_family_vs_cold": "#b45309",
    "warm_in_family_vs_fixed": "#1d4ed8",
}
CONTRAST_ORDER: tuple[str, ...] = (
    "warm_in_family_vs_cold",
    "warm_cross_family_vs_cold",
    "warm_in_family_vs_fixed",
)


def escape_tex(text: str) -> str:
    """Escape LaTeX special characters in plain text cells.

    Args:
        text (str): Raw text string.

    Returns:
        str: Escaped string safe for LaTeX body and table cells.
    """
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("%", r"\%")
    )


def contrast_decision(summaries: list[dict[str, Any]], contrast: str) -> tuple[str, str]:
    """Classify one contrast under the preregistered #243 decision rules.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all regimes and families.
        contrast (str): Contrast identifier.

    Returns:
        tuple[str, str]: `(status_label, action_recommendation)`.
    """
    rows = [row for row in summaries if row["contrast"] == contrast]
    if any(row["verdict"] == "regression" for row in rows):
        return (
            "Not supported",
            "Reject for default promotion; retain opt-in snapshot I/O with negative evidence",
        )
    if any(row["verdict"] == "superior" for row in rows):
        return (
            "Supported",
            "Retain opt-in; eligible for independent #115 confirmation before promotion",
        )
    return (
        "Inconclusive",
        "Keep opt-in only; preserve qtable_import = None and qtable_export = false as defaults",
    )


def _svg_row(
    idx: int,
    row: dict[str, Any],
    top: int,
    row_h: int,
    x_fn: Callable[[float], float],
) -> list[str]:
    """Render one forest-plot row as SVG primitives.

    Args:
        idx (int): Zero-based row index.
        row (dict[str, Any]): Summary row dictionary.
        top (int): Vertical offset in pixels.
        row_h (int): Row height in pixels.
        x_fn (Callable[[float], float]): Coordinate mapper from relative gain to x pixel.

    Returns:
        list[str]: SVG element lines for the row.
    """
    y = top + idx * row_h + 12
    color = CONTRAST_COLORS.get(str(row["contrast"]), "#334155")
    label = f"{row['regime']} | {row['contrast']} | {row['family']}"
    x1 = x_fn(float(row["ci_low"]))
    x2 = x_fn(float(row["ci_high"]))
    xm = x_fn(float(row["mean_rel_gain"]))
    return [
        f'<text x="16" y="{y + 4}" font-family="monospace" font-size="10.0" '
        f'fill="#111827">{label}</text>',
        f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" '
        f'stroke="{color}" stroke-width="2.2"/>',
        f'<circle cx="{xm:.1f}" cy="{y}" r="3.6" fill="{color}"/>',
    ]


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render a forest-style SVG plot of paired relative objective gains and 95% CIs.

    Args:
        summaries (list[dict[str, Any]]): Ordered summary rows.

    Returns:
        str: Complete UTF-8 SVG document.
    """
    width = 920
    row_h = 26
    top = 60
    height = top + len(summaries) * row_h + 60
    left = 370
    right = 860
    max_abs = max(
        0.02,
        max(max(abs(float(r["ci_low"])), abs(float(r["ci_high"]))) for r in summaries),
    )

    def x_pos(val: float) -> float:
        return left + (val + max_abs) / (2.0 * max_abs) * (right - left)

    zero_x = x_pos(0.0)
    margin_lo = x_pos(-0.005)
    margin_hi = x_pos(0.005)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="16" y="28" font-family="monospace" font-size="14.5" font-weight="bold">'
        "RKO #279/#243 Q-Table Warm Start: Mean Relative Gain (95% CI)</text>",
        '<text x="16" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors warm-started adaptive BRKGA over baseline A; "
        "shaded band is [-0.5%, +0.5%]</text>",
        f'<rect x="{margin_lo:.1f}" y="{top - 8}" width="{margin_hi - margin_lo:.1f}" '
        f'height="{len(summaries) * row_h + 10}" fill="#f1f5f9"/>',
        f'<line x1="{zero_x:.1f}" y1="{top - 8}" x2="{zero_x:.1f}" '
        f'y2="{top + len(summaries) * row_h + 2}" stroke="#334155" stroke-dasharray="4,3"/>',
    ]
    for idx, row in enumerate(summaries):
        lines.extend(_svg_row(idx, row, top, row_h, x_pos))
    axis_y = top + len(summaries) * row_h + 22
    for tick in (-max_abs, -0.005, 0.0, 0.005, max_abs):
        tx = x_pos(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{axis_y}" text-anchor="middle" font-family="monospace" '
            f'font-size="10" fill="#475569">{tick * 100:+.1f}%</text>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _table_row(row: dict[str, Any]) -> str:
    """Format one summary dictionary as an 11-column LaTeX tabular row.

    Args:
        row (dict[str, Any]): Summary row dictionary.

    Returns:
        str: Single LaTeX table line ending with a double backslash.
    """
    ci_text = f"[{row['ci_low'] * 100:+.3f}\\%, {row['ci_high'] * 100:+.3f}\\%]"
    wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
    io_ms = float(row["median_import_io_ms"])
    return (
        f"{escape_tex(str(row['regime']))} & {escape_tex(str(row['contrast']))} & "
        f"{escape_tex(str(row['family']))} & {wtl} & "
        f"{row['mean_rel_gain'] * 100:+.3f}\\% & {ci_text} & "
        f"{row['sign_p']:.4f} & {row['median_time_ratio']:.3f}x & "
        f"{row['median_eval_ratio']:.3f}x & {io_ms:.3f}\\,ms & "
        f"{escape_tex(str(row['verdict']))} \\\\"
    )


def _train_bullets(train_meta: list[dict[str, Any]]) -> str:
    """Format training snapshot export provenance as LaTeX list items.

    Args:
        train_meta (list[dict[str, Any]]): Training export metadata records.

    Returns:
        str: Newline-joined LaTeX item lines.
    """
    items: list[str] = []
    for rec in train_meta:
        items.append(
            f"  \\item \\texttt{{{escape_tex(str(rec['family']))}}} "
            f"(\\texttt{{{escape_tex(str(rec['instance']))}}}): "
            f"{int(rec['bytes'])}\\,bytes, export I/O {float(rec['export_s']) * 1000.0:.3f}\\,ms, "
            f"verified={str(bool(rec['verified'])).lower()}."
        )
    return "\n".join(items)


def _decision_bullets(summaries: list[dict[str, Any]]) -> str:
    """Format preregistered per-contrast verdicts as LaTeX list items.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all contrasts.

    Returns:
        str: Newline-joined LaTeX item lines.
    """
    items: list[str] = []
    for contrast in CONTRAST_ORDER:
        status, rec = contrast_decision(summaries, contrast)
        items.append(
            f"  \\item \\texttt{{{escape_tex(contrast)}}}: "
            f"\\textbf{{{escape_tex(status)}}} --- {escape_tex(rec)}."
        )
    return "\n".join(items)


def render_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    train_meta: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render the standalone LaTeX scientific report for #279 / #243.

    Args:
        summaries (list[dict[str, Any]]): Aggregated summary rows.
        raw_rows (list[dict[str, Any]]): Per-pair raw records.
        train_meta (list[dict[str, Any]]): Training snapshot export records.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        str: Complete LaTeX document compilable by `pdflatex`.
    """
    total_pairs = len(raw_rows)
    verified_pairs = sum(1 for r in raw_rows if r["verified_a"] and r["verified_b"])
    flagged_pairs = sum(1 for r in raw_rows if r["load_flagged"])
    med_busy = statistics.median([float(r["host_busy_max"]) for r in raw_rows]) if raw_rows else 0.0
    max_busy = max((float(r["host_busy_max"]) for r in raw_rows), default=0.0)
    table_body = "\n".join(_table_row(row) for row in summaries)
    decisions = _decision_bullets(summaries)
    train_lines = _train_bullets(train_meta)
    per_instance = instance_tables(raw_rows)
    measured_on = host_text(host)
    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[margin=1.3cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{RKO \\#279 / \\#243 Scientific Qualification: "
        "Versioned Q-Table Warm Start}\n"
        f"\\date{{Protocol commit \\texttt{{{escape_tex(protocol_commit)}}}}}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        f"Preregistered protocol: \\texttt{{benchmarks/qtable\\_warmstart/protocol.md}} "
        f"(commit \\texttt{{{escape_tex(protocol_commit)}}}).\n"
        "Three paired contrasts evaluate opt-in \\texttt{Config::qtable\\_import} / "
        "\\texttt{qtable\\_export} (\\texttt{RKO-QTABLE 1}) on native Rust "
        "\\texttt{single:brkga} (\\texttt{pool\\_size = 10}, \\texttt{threads = 1}, "
        "\\texttt{progress\\_schedule = true} for adaptive arms) across strictly disjoint "
        "training and confirmation cohorts.\n"
        "Training snapshots (20,000 evaluations, seed 243): TSP \\texttt{eil51}, "
        "MDKP \\texttt{mknapcb1:0}, QAP \\texttt{nug12}.\n"
        "Confirmation instances (9 digest-verified \\#178 instances): "
        "TSP \\texttt{berlin52}, \\texttt{st70}, \\texttt{kroA100}; "
        "MDKP \\texttt{mknapcb1:1..3}; QAP \\texttt{had12}, \\texttt{chr12a}, \\texttt{tai12a}.\n"
        "10 paired seeds in balanced interleaved AB/BA order, two separate budget regimes "
        "(fixed work 10,000 evaluations; equal wall 0.08\\,s): "
        f"{total_pairs} pairs ({verified_pairs}/{total_pairs} independently verified).\n"
        f"Measuring host: {measured_on}; median pair max CPU busy {med_busy:.3f}, "
        f"max {max_busy:.3f}, load-flagged pairs ($>0.85$): {flagged_pairs}/{total_pairs}.\n"
        "\\subsection*{Training Snapshot Exports}\n"
        "\\begin{itemize}\n"
        f"{train_lines}\n"
        "\\end{itemize}\n"
        "\\section*{Primary Optimization and I/O Results}\n"
        "Positive gains favor candidate B (warm-started adaptive \\texttt{BRKGA}). "
        "Practical margin is $\\pm 0.5\\%$; per-cell sign-test $p$-values are uncorrected.\n"
        "\\begin{center}\n"
        "\\scriptsize\n"
        "\\begin{tabular}{@{}lllrrrrrrrl@{}}\n"
        "\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Mean $\\Delta$ & 95\\% CI & Sign $p$ & "
        "Time B/A & Eval B/A & Import I/O & Verdict \\\\\n"
        "\\midrule\n"
        f"{table_body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n"
        "\\section*{Preregistered Verdicts}\n"
        "\\begin{itemize}\n"
        f"{decisions}\n"
        "\\end{itemize}\n"
        f"{per_instance}"
        "\\section*{Limitations}\n"
        "Each family cell pools 30 pairs from three confirmation instances; per-cell sign-test "
        "$p$-values are uncorrected. Equal-wall time ratios and throughput are sensitive to "
        "shared-host background load; all load-flagged pairs are retained and reported above. "
        "Training used one instance per family (20,000 evaluations) and isolated "
        "\\texttt{single:brkga}; multi-algorithm portfolio transfer is not evaluated here. "
        "The intervals span several percent, far wider than the margin, so these data rule out "
        "neither a material gain nor a material regression in any cell. "
        "Snapshot import runs before the time limit starts and is not charged to the equal-wall "
        "budget. The equal-wall regime performs far more evaluations (cell medians of roughly "
        "15,000 to 216,000) than the fixed-work regime. "
        "Post-hoc review of regenerated snapshots: training changed only 63 (TSP), 27 (MDKP) "
        "and 21 (QAP) of 729 Q-values from their random initial range, so the imported "
        "treatment is weak and these results say little about warm start with longer training. "
        "The campaign seeded its AB/BA block order with Python's per-process string hash, "
        "contrary to the protocol's deterministic seed 243; the order column of "
        "\\texttt{raw\\_pairs.csv} is the authoritative record (5 AB and 5 BA pairs in every "
        "block), and the committed runner now uses a deterministic hash. "
        "\\texttt{qtable\\_import = None} and \\texttt{qtable\\_export = false} remain the "
        "defaults.\n"
        "\\end{document}\n"
    )


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    train_meta: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> None:
    """Write SVG plot and standalone LaTeX report into `out_dir`.

    Args:
        out_dir (Path): Output directory.
        summaries (list[dict[str, Any]]): Ordered summary rows.
        raw_rows (list[dict[str, Any]]): Per-pair raw records.
        train_meta (list[dict[str, Any]]): Training snapshot export records.
        host (dict[str, Any]): Host provenance mapping.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, train_meta, host, protocol_commit),
        encoding="utf-8",
    )
