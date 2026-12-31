r"""SVG plot and standalone LaTeX report generator for #279 / #242 exploration schedule.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #242 improvement-schedule campaign summary rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`\`, `_`, `#`, `%`) so `pdflatex` compiles with zero errors.
- Reuse `benchmarks.measurement.report_sections` for host provenance and per-instance W/T/L tables.

Flow (pseudocode):
1. Classify each contrast (`improvement_vs_legacy`, `improvement_vs_progress`,
   `improvement_vs_fixed_default`) from summary rows across both budget regimes.
2. Render `paired_differences.svg` with 95% bootstrap CIs and practical margin band.
3. Render and write `report.tex` ready for `pdflatex`.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Include host-load admissibility diagnostics transparently without dropping pairs.

Inputs/Outputs:
- Input: summary rows, raw pair rows, host provenance, and protocol commit hash.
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
    "improvement_vs_legacy": "#0f766e",
    "improvement_vs_progress": "#1d4ed8",
    "improvement_vs_fixed_default": "#9333ea",
}
CONTRAST_ORDER: tuple[str, ...] = (
    "improvement_vs_legacy",
    "improvement_vs_progress",
    "improvement_vs_fixed_default",
)


LIMITATIONS = r"""\begin{itemize}
\item The legacy baseline is uniform random action selection. The legacy schedule restarts on whole
seconds and these runs last far less than one second, so $\epsilon = 1$ at every decision in both
regimes. A review diagnostic that logged $\epsilon$ at each decision (seed 0, \texttt{eil51},
\texttt{st70}, \texttt{nug12}, \texttt{mknap1:0}) confirmed this, and saw the candidate's mean
$\epsilon$ between 0.80 and 0.94. The candidate is therefore also mostly random, and
\texttt{improvement\_vs\_legacy} is a weak test of learned behaviour.
\item \texttt{improvement\_vs\_progress} does not hold the reward fixed.
\texttt{progress\_schedule = true} also switches to the scale-free reward, so that contrast compares
two schedule-and-reward modes.
\item \texttt{improvement\_vs\_fixed\_default} changes both adaptation and schedule.
Its differences,
including the negative fixed-evaluation TSP interval (mean $-2.74\%$, 11 wins, 19 losses,
sign $p = 0.20$) and the higher wall time, cannot be attributed to the improvement schedule alone.
\item Family cells pool 30 pairs across three instances, with uncorrected per-cell sign tests.
MDKP ties almost everywhere and gives little information.
\item Independent confirmation and \#115 qualification are required before changing any default.
\end{itemize}
"""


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
    """Classify one contrast under the preregistered #242 decision rules.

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
            "Reject for default promotion; retain improvement_schedule opt-in as negative evidence",
        )
    if any(row["verdict"] == "superior" for row in rows):
        return (
            "Supported",
            "Retain opt-in; eligible for independent #115 confirmation before promotion",
        )
    return (
        "Inconclusive",
        "Keep opt-in only; preserve improvement_schedule = false as default",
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
        "RKO #279/#242 Improvement Schedule: Mean Relative Gain (95% CI)</text>",
        '<text x="16" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors Config::improvement_schedule = true; "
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
    return (
        f"{escape_tex(str(row['regime']))} & {escape_tex(str(row['contrast']))} & "
        f"{escape_tex(str(row['family']))} & {wtl} & "
        f"{row['median_rel_gain'] * 100:+.3f}\\% & {row['mean_rel_gain'] * 100:+.3f}\\% & "
        f"{ci_text} & {row['sign_p']:.4f} & "
        f"{row['median_time_ratio']:.3f}x & {row['median_eval_ratio']:.3f}x & "
        f"{escape_tex(str(row['verdict']))} \\\\"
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
    """Render the standalone LaTeX scientific report for #279 / #242.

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
    max_busy = max((float(r["host_busy_max"]) for r in raw_rows), default=0.0)
    busy_pairs = sum(1 for r in raw_rows if float(r["host_busy_max"]) > 0.25)
    table_body = "\n".join(_table_row(row) for row in summaries)
    decisions = _decision_bullets(summaries)
    per_instance = instance_tables(raw_rows)
    measured_on = host_text(host)
    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[margin=1.3cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{RKO \\#279 / \\#242 Scientific Qualification: "
        "Improvement-Dependent Exploration Schedule}\n"
        f"\\date{{Protocol commit \\texttt{{{escape_tex(protocol_commit)}}}}}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        f"Preregistered protocol: \\texttt{{benchmarks/improvement\\_schedule/protocol.md}} "
        f"(commit \\texttt{{{escape_tex(protocol_commit)}}}).\n"
        "Three paired contrasts evaluate opt-in \\texttt{Config::improvement\\_schedule = true} "
        "(candidate B) on the native Rust canonical 10-algorithm portfolio\n"
        "(\\texttt{pool\\_size = 10}, \\texttt{pool\\_replacement = current},\n"
        "\\texttt{prefill = false}, \\texttt{binary\\_epoch\\_reward = false},\n"
        "\\texttt{ActionSpace::Unrestricted}, \\texttt{threads = 1}) against the legacy "
        "clock/whole-second restart schedule, against the progress-driven cosine-restart "
        "schedule (\\texttt{progress\\_schedule = true}), and against the fixed offline default "
        "portfolio (\\texttt{--adaptation fixed}).\n"
        "Nine digest-verified \\#178 instances (TSP: \\texttt{eil51}, \\texttt{berlin52},\n"
        "\\texttt{st70}; MDKP: \\texttt{mknap1:0..2}; QAP: \\texttt{nug12}, \\texttt{had12},\n"
        "\\texttt{chr12a}), 10 paired seeds in balanced interleaved AB/BA order, two separate\n"
        "budget regimes (fixed work 10,000 evaluations; equal wall 0.08\\,s): "
        f"{total_pairs} pairs ({verified_pairs}/{total_pairs} independently verified).\n"
        f"Measuring host: {measured_on}; median pair max CPU busy {med_busy:.3f}, "
        f"max {max_busy:.3f}, load-flagged pairs ($>0.85$): {flagged_pairs}/{total_pairs}.\n"
        "\\section*{Primary Optimization Results}\n"
        "Positive gains favor \\texttt{improvement\\_schedule = true}. Practical margin is "
        "$\\pm 0.5\\%$; per-cell sign-test $p$-values are uncorrected.\n"
        "\\begin{center}\n"
        "\\scriptsize\n"
        "\\begin{tabular}{@{}lllrrrrrrrl@{}}\n"
        "\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Median & Mean & 95\\% CI & Sign $p$ & "
        "Time B/A & Eval B/A & Verdict \\\\\n"
        "\\midrule\n"
        f"{table_body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n"
        "\\section*{Preregistered Verdicts}\n"
        "\\begin{itemize}\n"
        f"{decisions}\n"
        "\\end{itemize}\n"
        f"{per_instance}\n"
        "\\section*{Limitations and Confounds}\n"
        f"{busy_pairs} of {total_pairs} pairs ran with a host busy fraction above 0.25, so "
        "equal-wall outcomes and wall-time ratios carry shared-host noise.\n"
        f"{LIMITATIONS}"
        "\\end{document}\n"
    )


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
