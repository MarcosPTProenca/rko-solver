r"""SVG plot and standalone LaTeX report generator for #279 / #239 boundary qualification.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #239 reflected-boundary campaign summary rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`\`, `_`, `#`, `%`) so `pdflatex` compiles with zero errors.
- Classify each contrast (`reflect_vs_reject_pso_adaptive`, `reflect_vs_reject_pso_fixed`,
  `reflect_vs_reject_portfolio`) under preregistered superiority and regression margins.

Flow (pseudocode):
1. Classify each contrast from summary rows across both budget regimes.
2. Render `paired_differences.svg` with 95% bootstrap CIs and practical margin band.
3. Render and write `report.tex` ready for `pdflatex`.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Include winning-key boundary-mass statistics alongside objective gain, timing, and throughput.

Inputs/Outputs:
- Input: summary rows, raw pair rows, host provenance, and protocol commit hash.
- Output: `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import statistics
from benchmarks.measurement.report_sections import host_text
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONTRAST_COLORS: dict[str, str] = {
    "reflect_vs_reject_pso_adaptive": "#0f766e",
    "reflect_vs_reject_pso_fixed": "#1d4ed8",
    "reflect_vs_reject_portfolio": "#9333ea",
}
CONTRAST_ORDER: tuple[str, ...] = (
    "reflect_vs_reject_pso_adaptive",
    "reflect_vs_reject_pso_fixed",
    "reflect_vs_reject_portfolio",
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
    """Classify one contrast under the preregistered #239 decision rules.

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
            "Reject for default promotion; retain Boundary::Reflect opt-in as negative evidence",
        )
    if any(row["verdict"] == "superior" for row in rows):
        return (
            "Supported",
            "Retain opt-in; eligible for independent #115 confirmation before promotion",
        )
    return (
        "Inconclusive",
        "Keep opt-in only; preserve Boundary::Reject as default",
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
        "RKO #279/#239 Reflected Boundary: Mean Relative Gain (95% CI)</text>",
        '<text x="16" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors Boundary::Reflect over Boundary::Reject; "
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
    """Format one summary dictionary as a LaTeX tabular row.

    Args:
        row (dict[str, Any]): Summary row dictionary.

    Returns:
        str: Single LaTeX table line ending with a double backslash.
    """
    ci_text = f"[{row['ci_low'] * 100:+.3f}\\%, {row['ci_high'] * 100:+.3f}\\%]"
    wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
    bmass = f"{row['median_bmass_a']:.3f}/{row['median_bmass_b']:.3f}"
    return (
        f"{escape_tex(str(row['regime']))} & {escape_tex(str(row['contrast']))} & "
        f"{escape_tex(str(row['family']))} & {row['mean_rel_gain'] * 100:+.3f}\\% & "
        f"{ci_text} & {row['sign_p']:.4f} & {wtl} & "
        f"{row['median_time_ratio']:.3f}x & {row['median_eval_ratio']:.3f}x & "
        f"{bmass} & {escape_tex(str(row['verdict']))} \\\\"
    )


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
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render the standalone LaTeX scientific report for #279 / #239.

    Args:
        summaries (list[dict[str, Any]]): Aggregated summary rows.
        raw_rows (list[dict[str, Any]]): Per-pair raw records.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        str: Complete LaTeX document compilable by `pdflatex`.
    """
    total_pairs = len(raw_rows)
    verified_pairs = sum(1 for r in raw_rows if r["verified_a"] and r["verified_b"])
    flagged_pairs = sum(1 for r in raw_rows if r["load_flagged"])
    med_busy = statistics.median([float(r["host_busy_max"]) for r in raw_rows]) if raw_rows else 0.0
    table_body = "\n".join(_table_row(row) for row in summaries)
    decisions = _decision_bullets(summaries)
    measured_on = host_text(host)
    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[margin=1.4cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{RKO \\#279 / \\#239 Scientific Qualification: Reflected-Boundary Operator}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        f"Preregistered protocol commit: \\texttt{{{escape_tex(protocol_commit)}}} "
        "(\\texttt{benchmarks/reflected\\_boundary/protocol.md}).\n"
        "Three paired contrasts compare opt-in \\texttt{Boundary::Reflect} (candidate B) against\n"
        "legacy \\texttt{Boundary::Reject} (baseline A) on the native Rust core\n"
        "(\\texttt{pool\\_size = 10}, \\texttt{pool\\_replacement = current},\n"
        "\\texttt{pso\\_velocity\\_init = unit}, \\texttt{pso\\_reflect\\_velocity = false},\n"
        "\\texttt{threads = 1}): isolated adaptive PSO, isolated fixed PSO, and the default\n"
        "10-algorithm adaptive portfolio.\n"
        "Nine digest-verified instances from \\#178 (TSP: \\texttt{eil51}, \\texttt{berlin52},\n"
        "\\texttt{st70}; MDKP: \\texttt{mknap1:0..2}; QAP: \\texttt{nug12}, \\texttt{had12},\n"
        "\\texttt{chr12a}) were evaluated across 10 paired seeds in balanced randomized AB/BA\n"
        "order under two separate regimes: fixed work (10,000 total evaluations) and equal\n"
        "wall time (0.08\\,s).\n"
        f"Total pairs: {total_pairs} ({verified_pairs}/{total_pairs} independently verified).\n"
        f"Host: {measured_on}; median max host busy fraction {med_busy:.3f};\n"
        f"load-flagged pairs ($>0.85$): {flagged_pairs}.\n"
        "\\section*{Summary Table}\n"
        "\\small\n"
        "\\begin{tabular}{@{}lllrrrrrrrl@{}}\n"
        "\\toprule\n"
        "Regime & Contrast & Family & Mean $\\Delta$ & 95\\% CI & Sign $p$ & W/T/L & "
        "Time B/A & Evals B/A & BMass A/B & Verdict \\\\\n"
        "\\midrule\n"
        f"{table_body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\section*{Preregistered Verdicts}\n"
        "Practical superiority margin: $+0.5\\%$ (CI low $>+0.5\\%$ and sign $p<0.05$ with no\n"
        "material regression in either regime). Material regression: CI high $<-0.5\\%$.\n"
        "BMass A/B reports median winning-key boundary mass in $[0, 0.05) \\cup [0.95, 1)$.\n"
        "\\begin{itemize}\n"
        f"{decisions}\n"
        "\\end{itemize}\n"
        f"{LIMITATIONS}"
        "\\end{document}\n"
    )


LIMITATIONS = r"""
\section*{Limitations Found in Review (Post Hoc)}
\textbf{Host load.} 500 of 540 pairs exceeded the load flag and the median pair maximum busy
fraction is 1.000, so time ratios and equal-wall results are strongly confounded by
background load.

\textbf{Protocol deviation.} The protocol names bootstrap seed 239; the runner used 239 plus
the summary row index. An independent bootstrap with another seed and 20,000 resamples gives
the same verdict in all 18 rows.

\textbf{Other limits.} Each family cell pools 30 pairs from three instances. No multiplicity
correction was preregistered; no cell has a raw sign-test $p$ below 0.05.
"""


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> None:
    """Write SVG plot and standalone LaTeX report into `out_dir`.

    Args:
        out_dir (Path): Output directory.
        summaries (list[dict[str, Any]]): Ordered summary rows.
        raw_rows (list[dict[str, Any]]): Per-pair raw records.
        host (dict[str, Any]): Host provenance mapping.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, host, protocol_commit),
        encoding="utf-8",
    )
