r"""SVG plot and standalone LaTeX report generator for #279 / #244 multiplicity qualification.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #244 same-method multiplicity campaign summary rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`\\`, `_`, `#`, `%`) so `pdflatex` compiles with zero errors.
- Classify each contrast (`repeat4_vs_single_1t`, `repeat4_vs_single_4t`,
  `repeat4_vs_diverse4_4t`, `repeat10_vs_default_4t`) under preregistered superiority and
  material-regression margins.

Flow (pseudocode):
1. Classify each contrast from summary rows across both budget regimes.
2. Render `paired_differences.svg` with 95% bootstrap CIs and practical margin band.
3. Render and write `report.tex` ready for `pdflatex`.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Record host load against both the 0.85 flag threshold and the 0.25 calm-host threshold.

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
    "repeat4_vs_single_1t": "#0f766e",
    "repeat4_vs_single_4t": "#0284c7",
    "repeat4_vs_diverse4_4t": "#9333ea",
    "repeat10_vs_default_4t": "#1d4ed8",
}

CONTRAST_ORDER: tuple[str, ...] = (
    "repeat4_vs_single_1t",
    "repeat4_vs_single_4t",
    "repeat4_vs_diverse4_4t",
    "repeat10_vs_default_4t",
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
    """Classify one contrast under the preregistered #244 decision rules.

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
            "Material regression detected; retain canonical diverse portfolio as default",
        )
    if any(row["verdict"] == "superior" for row in rows):
        return (
            "Supported",
            "Positive signal; eligible for independent #115 confirmation before default change",
        )
    return (
        "Inconclusive",
        "Keep same-method multiplicity opt-in; preserve canonical diverse portfolio as default",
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
    val = f"{float(row['mean_rel_gain']) * 100:+.2f}% (p={float(row['sign_p']):.3f})"
    return [
        f'<text x="12" y="{y + 4}" font-size="11" fill="#1e293b">{label}</text>',
        (
            f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        ),
        f'<circle cx="{xm:.1f}" cy="{y}" r="4" fill="{color}"/>',
        f'<text x="{max(x2 + 6, 755):.1f}" y="{y + 4}" font-size="10" fill="#334155">{val}</text>',
    ]


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render paired relative-gain 95% bootstrap CIs as a deterministic SVG forest plot.

    Args:
        summaries (list[dict[str, Any]]): Summary rows from the #244 campaign.

    Returns:
        str: Complete SVG document text.
    """
    width = 960
    row_h = 24
    top = 56
    bottom = 44
    height = top + max(len(summaries), 1) * row_h + bottom
    left = 365
    right = 745
    values = [float(r[k]) for r in summaries for k in ("ci_low", "ci_high", "mean_rel_gain")]
    bound = max([0.02] + [abs(v) for v in values]) * 1.15

    def x_fn(val: float) -> float:
        return left + ((val + bound) / (2.0 * bound)) * (right - left)

    x0 = x_fn(0.0)
    xm_lo = x_fn(-0.005)
    xm_hi = x_fn(0.005)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="monospace">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="12" y="24" font-size="14" font-weight="bold" fill="#0f172a">'
        "RKO #279 / #244 Same-Method Multiplicity: Paired Relative Gain (95% Bootstrap CI)</text>",
        '<text x="12" y="40" font-size="11" fill="#475569">'
        "Positive favors Arm B (same-method multiplicity); shaded band is +-0.5% margin</text>",
        f'<rect x="{xm_lo:.1f}" y="{top - 6}" width="{xm_hi - xm_lo:.1f}" '
        f'height="{height - top - bottom + 12}" fill="#e2e8f0" opacity="0.65"/>',
        f'<line x1="{x0:.1f}" y1="{top - 8}" x2="{x0:.1f}" y2="{height - bottom + 6}" '
        'stroke="#64748b" stroke-dasharray="4 3" stroke-width="1.2"/>',
    ]
    for idx, row in enumerate(summaries):
        lines.extend(_svg_row(idx, row, top, row_h, x_fn))
    for tick in (-bound, -0.005, 0.0, 0.005, bound):
        tx = x_fn(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{height - 14}" text-anchor="middle" '
            f'font-size="10" fill="#475569">{tick * 100:+.1f}%</text>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _tex_summary_row(row: dict[str, Any]) -> str:
    """Format one summary row as a 10-column LaTeX tabular line.

    Args:
        row (dict[str, Any]): Summary row dictionary.

    Returns:
        str: Formatted LaTeX table row.
    """
    regime = escape_tex(str(row["regime"]))
    contrast = escape_tex(str(row["contrast"]))
    family = escape_tex(str(row["family"]))
    wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
    mean_pct = f"{float(row['mean_rel_gain']) * 100:+.3f}\\%"
    ci_pct = f"[{float(row['ci_low']) * 100:+.3f}\\%, {float(row['ci_high']) * 100:+.3f}\\%]"
    sign_p = f"{float(row['sign_p']):.4f}"
    t_ratio = f"{float(row['median_time_ratio']):.3f}x"
    e_ratio = f"{float(row['median_eval_ratio']):.3f}x"
    verdict = escape_tex(str(row["verdict"]))
    return (
        f"{regime} & {contrast} & {family} & {wtl} & {mean_pct} & {ci_pct} & "
        f"{sign_p} & {t_ratio} & {e_ratio} & {verdict} \\\\"
    )


def render_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render a standalone LaTeX qualification report for #279 / #244.

    Args:
        summaries (list[dict[str, Any]]): Aggregated summary rows.
        raw_rows (list[dict[str, Any]]): Raw paired execution rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Git commit hash of the preregistered protocol.

    Returns:
        str: Standalone LaTeX document source.
    """
    total_pairs = len(raw_rows)
    verified_pairs = sum(1 for r in raw_rows if r["verified_both"])
    flagged_85 = sum(1 for r in raw_rows if r["load_flagged"])
    wall_rows = [r for r in raw_rows if r["regime"] == "equal_wall"]
    wall_above_25 = sum(1 for r in wall_rows if max(float(r["busy_a"]), float(r["busy_b"])) > 0.25)
    busy_vals = [max(float(r["busy_a"]), float(r["busy_b"])) for r in raw_rows] or [0.0]
    med_busy = statistics.median(busy_vals)
    max_busy = max(busy_vals)
    host_desc = host_text(host)
    table_lines = "\n".join(_tex_summary_row(r) for r in summaries)
    verdict_items = "\n".join(
        f"  \\item \\texttt{{{escape_tex(name)}}}: \\textbf{{{escape_tex(status)}}} --- "
        f"{escape_tex(action)}."
        for name in CONTRAST_ORDER
        for status, action in [contrast_decision(summaries, name)]
    )
    per_instance = instance_tables(raw_rows)
    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[margin=1.3cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{RKO \\#279 / \\#244 Scientific Qualification: Same-Method Multiplicity}\n"
        f"\\date{{Protocol commit \\texttt{{{escape_tex(protocol_commit)}}}}}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        f"Preregistered protocol: \\texttt{{benchmarks/multiplicity/protocol.md}} "
        f"(commit \\texttt{{{escape_tex(protocol_commit)}}}).\n"
        "Four paired contrasts evaluate multiple independent workers of the same metaheuristic "
        "(\\texttt{repeat:brkga:4}, \\texttt{repeat:brkga:10}) against single-worker "
        "\\texttt{single:brkga} and diverse cooperative portfolios "
        "(\\texttt{subset:brkga,sa,ils,vns}, canonical 10-algorithm \\texttt{default}) "
        "with matched total work in the fixed-evaluation regime only and non-oversubscribed "
        "thread counts (\\texttt{threads} $\\in \\{1, 4\\} \\le 6$ CPUs). The single-worker "
        "4-thread contrast gives arm B four times the cores of arm A.\n"
        "Nine digest-verified \\#178 instances: TSP \\texttt{eil51}, \\texttt{berlin52}, "
        "\\texttt{st70}; MDKP \\texttt{mknapcb1:0..2}; QAP \\texttt{nug12}, \\texttt{had12}, "
        "\\texttt{chr12a}.\n"
        f"10 paired seeds in balanced interleaved AB/BA order, two separate budget regimes "
        f"(fixed work 10,000 evaluations; equal wall 0.08\\,s): {total_pairs} pairs "
        f"({verified_pairs}/{total_pairs} independently verified).\n"
        f"Measuring host: {host_desc}; CPU busy shares are whole-host values that include the "
        "solver's own threads (four busy threads alone are about 0.67 of 6 CPUs), so they do not "
        f"isolate background load; median pair max CPU busy {med_busy:.3f}, "
        f"max {max_busy:.3f}, load-flagged pairs ($>0.85$): {flagged_85}/{total_pairs}; "
        f"equal-wall pairs exceeding the 0.25 calm-host threshold: "
        f"{wall_above_25}/{len(wall_rows)}.\n"
        "\\section*{Primary Optimization and Scaling Results}\n"
        "Positive gains favor Arm B (same-method multiplicity). Practical margin is "
        "$\\pm 0.5\\%$; per-cell sign-test $p$-values are uncorrected.\n"
        "\\begin{center}\n"
        "\\scriptsize\n"
        "\\begin{tabular}{@{}lllrrrrrrl@{}}\n"
        "\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Mean $\\Delta$ & 95\\% CI & Sign $p$ & "
        "Time B/A & Eval B/A & Verdict \\\\\n"
        "\\midrule\n"
        f"{table_lines}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n"
        "\\section*{Preregistered Decisions}\n"
        "\\begin{itemize}\n"
        f"{verdict_items}\n"
        "\\end{itemize}\n"
        f"{per_instance}"
        "\\section*{Limitations}\n"
        "\\begin{itemize}\n"
        "  \\item Same-method multiplicity is tested with adaptive \\texttt{BRKGA} only. The "
        "diverse "
        "arms change both the diversity and the algorithms used, so these contrasts do not "
        "separate diversity from the strength of \\texttt{BRKGA} relative to the other "
        "algorithms.\n"
        "  \\item Multi-threaded runs (\\texttt{threads = 4}) are timing-dependent: each row "
        "is one "
        "sample and cell verdicts near a margin may change on a rerun.\n"
        "  \\item Wall-time and evaluation-throughput ratios depend on host load. The host was not "
        "idle and background load was not measured apart from the solver, so these ratios "
        "describe this run only; calm-host equal-wall qualification is not met.\n"
        "  \\item With \\texttt{threads = 1} the copies run one after another on split "
        "budgets, not "
        "concurrently.\n"
        "  \\item Each family cell pools 30 pairs from 3 small instances and resamples pairs, not "
        "instances; $p$-values are uncorrected across 24 cells.\n"
        "  \\item The protocol also rejects a contrast with no superior family and net degradation "
        "without defining net degradation. The generator does not apply that clause, so "
        "\\texttt{Inconclusive} must not be read as evidence of no loss.\n"
        "  \\item The canonical 10-algorithm diverse portfolio remains the default unless an "
        "independent \\#115 confirmation study supports promotion.\n"
        "\\end{itemize}\n"
        "\\end{document}\n"
    )


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> None:
    """Write `paired_differences.svg` and `report.tex` into `out_dir`.

    Args:
        out_dir (Path): Target output directory.
        summaries (list[dict[str, Any]]): Summary rows.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Git commit hash of the preregistered protocol.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, host, protocol_commit),
        encoding="utf-8",
    )
