r"""SVG plot and standalone LaTeX report generator for #279 / #238 blend qualification.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #238 blending crossover campaign summary rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`\\`, `_`, `#`, `%`) so `pdflatex` compiles with zero errors.
- Classify each contrast (`sparse_vs_dense_p02`, `sparse_vs_dense_p01`, `p01_vs_p02_dense`,
  `v3_blend_vs_legacy`) under preregistered superiority and material-regression margins.

Flow (pseudocode):
1. Classify each contrast from summary rows across both budget regimes.
2. Render `paired_differences.svg` with 95% bootstrap CIs and practical margin band.
3. Render and write `report.tex` ready for `pdflatex`.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Distinguish kernel-only speed/quality effects at matched mutation rate from the
  1% vs 2% mutation-rate change.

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
    "sparse_vs_dense_p02": "#0f766e",
    "sparse_vs_dense_p01": "#0284c7",
    "p01_vs_p02_dense": "#9333ea",
    "v3_blend_vs_legacy": "#1d4ed8",
}

CONTRAST_ORDER: tuple[str, ...] = (
    "sparse_vs_dense_p02",
    "sparse_vs_dense_p01",
    "p01_vs_p02_dense",
    "v3_blend_vs_legacy",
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
    """Classify one contrast under the preregistered #238 decision rules.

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
            "Reject for default promotion; retain opt-in only as negative evidence",
        )
    if any(row["verdict"] == "superior" for row in rows):
        return (
            "Supported",
            "Retain opt-in; eligible for independent confirmation study before promotion",
        )
    return (
        "Inconclusive",
        "Keep opt-in only; preserve BlendKernel::Dense and mutation_rate=0.02 as defaults",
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
        f'<text x="16" y="{y + 4}" font-family="monospace" font-size="10.5" '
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
    width = 900
    row_h = 26
    top = 60
    height = top + len(summaries) * row_h + 60
    left = 330
    right = 840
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
        "RKO #279/#238 Blend Crossover Kernel &amp; Mutation Rate: Mean Gain (95% CI)</text>",
        '<text x="16" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors candidate B over baseline A; shaded band is [-0.5%, +0.5%] margin</text>",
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
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _latex_summary_rows(summaries: list[dict[str, Any]]) -> str:
    """Format summary rows into LaTeX tabular rows.

    Args:
        summaries (list[dict[str, Any]]): Aggregated family summary rows.

    Returns:
        str: Newline-delimited LaTeX table body rows.
    """
    rows: list[str] = []
    for r in summaries:
        regime = "Fixed eval" if r["regime"] == "fixed_eval" else "Equal wall"
        contrast = escape_tex(str(r["contrast"]))
        family = str(r["family"]).upper()
        wtl = f"{r['wins']}/{r['ties']}/{r['losses']}"
        med = f"{float(r['median_rel_gain']) * 100:+.3f}\\%"
        mean = f"{float(r['mean_rel_gain']) * 100:+.3f}\\%"
        ci = f"[{float(r['ci_low']) * 100:+.3f}, {float(r['ci_high']) * 100:+.3f}]\\%"
        pval = f"{float(r['sign_p']):.4g}"
        tratio = f"{float(r['median_time_ratio']):.3f}x"
        eratio = f"{float(r['median_eval_ratio']):.3f}x"
        verdict = escape_tex(str(r["verdict"]))
        rows.append(
            f"{regime} & \\texttt{{{contrast}}} & {family} & {wtl} & {med} & {mean} "
            f"& {ci} & {pval} & {tratio} & {eratio} & {verdict} \\\\"
        )
    return "\n".join(rows)


def _decision_bullets(summaries: list[dict[str, Any]]) -> str:
    """Build LaTeX itemize lines summarizing per-contrast decisions.

    Args:
        summaries (list[dict[str, Any]]): Aggregated family summary rows.

    Returns:
        str: LaTeX bullet lines.
    """
    items: list[str] = []
    for contrast in CONTRAST_ORDER:
        status, rec = contrast_decision(summaries, contrast)
        items.append(
            f"  \\item \\textbf{{\\texttt{{{escape_tex(contrast)}}}}}: "
            f"\\textbf{{{escape_tex(status)}}} --- {escape_tex(rec)}."
        )
    return "\n".join(items)


def _load_summary(raw_pairs: list[dict[str, Any]]) -> tuple[int, int, float, int]:
    """Compute verification and host-load summary counters across all raw pairs.

    Args:
        raw_pairs (list[dict[str, Any]]): All paired execution records.

    Returns:
        tuple[int, int, float, int]: `(n_pairs, n_verified, median_busy, n_flagged)`.
    """
    n_pairs = len(raw_pairs)
    n_verified = sum(1 for r in raw_pairs if r["verified_a"] and r["verified_b"])
    busy_vals = [max(float(r["busy_a"]), float(r["busy_b"])) for r in raw_pairs]
    median_busy = statistics.median(busy_vals) if busy_vals else 0.0
    n_flagged = sum(1 for r in raw_pairs if r["load_flagged"])
    return n_pairs, n_verified, median_busy, n_flagged


def render_latex(
    summaries: list[dict[str, Any]],
    raw_pairs: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render a standalone LaTeX qualification report for #279 / #238.

    Args:
        summaries (list[dict[str, Any]]): Aggregated family summary rows.
        raw_pairs (list[dict[str, Any]]): Raw paired execution records.
        provenance (dict[str, Any]): Host CPU, OS, and Python provenance.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        str: Complete standalone LaTeX source document.
    """
    n_pairs, n_verified, median_busy, n_flagged = _load_summary(raw_pairs)
    table_rows = _latex_summary_rows(summaries)
    decisions = _decision_bullets(summaries)
    measured_on = host_text(provenance)
    proto = escape_tex(protocol_commit)
    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[margin=0.6in]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{hyperref}\n"
        "\\title{Scientific Qualification Report: RKO 3.0 Sparse Blending Crossover "
        "Kernel and 1\\% Mutation Rate (\\#279 / \\#238)}\n"
        "\\author{RKO Qualification Harness}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section{Protocol and Experimental Setup}\n"
        f"Preregistered protocol commit: \\texttt{{{proto}}} "
        "(\\texttt{benchmarks/blend\\_crossover/protocol.md}).\n"
        f"Host provenance: {measured_on}. Total paired runs: {n_pairs} "
        f"({n_verified}/{n_pairs} independently verified); median pair max CPU busy "
        f"fraction: {median_busy:.3f}; load-flagged pairs ($>0.85$): {n_flagged}.\n\n"
        "Four paired contrasts were evaluated on the native Rust default 10-algorithm "
        "adaptive portfolio (\\texttt{pool\\_size = 10}, \\texttt{pool\\_replacement = current}, "
        "\\texttt{threads = 1}) across 12 instances spanning small and larger dimensions "
        "(TSP \\texttt{eil51}, \\texttt{berlin52}, \\texttt{st70}, \\texttt{a280}; "
        "MDKP \\texttt{mknap1:0..2}, \\texttt{mknapcb1:0}; QAP \\texttt{nug12}, "
        "\\texttt{had12}, \\texttt{chr12a}, \\texttt{nug20}) and 10 paired seeds "
        "in randomized AB/BA order: \\texttt{sparse\\_vs\\_dense\\_p02} (kernel at 2\\%), "
        "\\texttt{sparse\\_vs\\_dense\\_p01} (kernel at 1\\%), \\texttt{p01\\_vs\\_p02\\_dense} "
        "(1\\% vs 2\\% rate on dense), and \\texttt{v3\\_blend\\_vs\\_legacy} "
        "(sparse@1\\% vs legacy dense@2\\%). Equal-evaluation ($10{,}000$ total "
        "evaluations) and equal-wall-time ($0.08$\\,s) regimes are reported separately.\n\n"
        "\\section{Paired Summary Results}\n"
        "\\begin{table}[h!]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{lllrrrrrrrl}\n"
        "\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Median & Mean & 95\\% CI & Sign $p$ & "
        "Time B/A & Eval B/A & Verdict \\\\\n"
        "\\midrule\n"
        f"{table_rows}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{Paired relative objective gain $(c_A - c_B)/\\max(|c_A|, 10^{-12})$ "
        "(positive favors candidate B). Practical superiority margin: $+0.5\\%$; "
        "material regression margin: $-0.5\\%$.}\n"
        "\\end{table}\n\n"
        "\\section{Preregistered Decisions}\n"
        "\\begin{itemize}\n"
        f"{decisions}\n"
        "\\end{itemize}\n\n"
        "\\section{Limitations}\n"
        "All runs were executed single-threaded on the paper benchmark set; multi-threaded "
        "scaling, larger problem suites (\\#115), and extreme high-dimensional continuous "
        "benchmarks remain separate confirmation work. Default settings "
        "(\\texttt{BlendKernel::Dense}, \\texttt{mutation\\_rate = 0.02}) remain unchanged.\n\n"
        "Found in review (post hoc): each family cell pools 40 pairs from four instances, and "
        "no multiplicity correction was preregistered; the single raw sign-test $p<0.05$ "
        "(\\texttt{sparse\\_vs\\_dense\\_p01}, QAP, equal wall) has a Holm-adjusted value of "
        "0.71 over 24 cells.\n"
        f"{instance_tables(raw_pairs)}"
        "\\end{document}\n"
    )


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_pairs: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
) -> tuple[Path, Path]:
    """Write `paired_differences.svg` and `report.tex` into `out_dir`.

    Args:
        out_dir (Path): Target directory.
        summaries (list[dict[str, Any]]): Aggregated family summary rows.
        raw_pairs (list[dict[str, Any]]): Raw paired execution records.
        provenance (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        tuple[Path, Path]: Paths to `(svg_path, tex_path)`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "paired_differences.svg"
    tex_path = out_dir / "report.tex"
    svg_path.write_text(render_svg(summaries), encoding="utf-8")
    tex_path.write_text(
        render_latex(summaries, raw_pairs, provenance, protocol_commit),
        encoding="utf-8",
    )
    return svg_path, tex_path
