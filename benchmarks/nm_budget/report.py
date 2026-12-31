"""SVG plot and standalone LaTeX report generator for #279 / #233 NM budget qualification.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #233 Nelder-Mead budget campaign summary rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`#`, `_`, `%`) so `pdflatex` compiles with zero errors.
- Classify each contrast (`dim_vs_legacy`, `cap20_vs_legacy`, `dim_vs_cap20`) under
  preregistered superiority and material-regression margins.

Flow (pseudocode):
1. Classify each contrast from summary rows across both budget regimes.
2. Render `paired_differences.svg` with 95% bootstrap CIs and practical margin band.
3. Render and write `report.tex` ready for `pdflatex`.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Record fixed-work timing ratios and equal-wall evaluation ratios explicitly.

Inputs/Outputs:
- Input: summary rows, raw pair rows, host provenance, and protocol commit hash.
- Output: `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONTRAST_COLORS: dict[str, str] = {
    "dim_vs_legacy": "#0f766e",
    "cap20_vs_legacy": "#1d4ed8",
    "dim_vs_cap20": "#9333ea",
}
LIMITATIONS: tuple[str, ...] = (
    (
        "MDKP uses the small \\texttt{mknap1} instances ($n = 6, 10, 15$), not the "
        "\\texttt{mknapcb} set named by the project protocol, and all its pairs tie, so this study"
        " says nothing about MDKP. All fixed-evaluation QAP pairs tie as well."
    ),
    (
        "Most pairs ran above the $0.85$ busy-fraction flag, so the equal-wall results come from "
        "a loaded host."
    ),
    (
        "The second preregistered Not-supported clause (no family superior while showing net "
        "degradation) defines no net-degradation statistic and the report script does not apply "
        "it. Read as any negative family mean, every contrast here would be Not supported instead"
        " of Inconclusive; the default stays unchanged under either reading."
    ),
    "Sign-test $p$-values are per cell and are not corrected for multiple comparisons.",
    ("The committed artifacts record neither the host nor the source commit of the solver binary."),
)


def escape_tex(text: str) -> str:
    """Escape LaTeX special characters in plain text cells.

    Args:
        text (str): Raw text string.

    Returns:
        str: Escaped string safe for LaTeX body and table cells.
    """
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("#", r"\#")


def host_text(host: dict[str, Any]) -> str:
    """Describe the measuring host from `host_provenance` fields.

    Args:
        host (dict[str, Any]): Host provenance dictionary.

    Returns:
        str: LaTeX-safe description, or `not recorded` when the fields are absent.
    """
    if "kernel" not in host:
        return "not recorded"
    text = f"{host['machine']}, {host['cpu_count']} CPUs, kernel {host['kernel']}"
    return escape_tex(text)


def limitations_tex() -> str:
    """Render the study limitations as a LaTeX section.

    Returns:
        str: LaTeX section ending with a newline.
    """
    items = "".join(f"  \\item {text}\n" for text in LIMITATIONS)
    return f"\\section{{Limitations}}\n\\begin{{itemize}}\n{items}\\end{{itemize}}\n"


def contrast_decision(summaries: list[dict[str, Any]], contrast: str) -> tuple[str, str]:
    """Classify one contrast under the preregistered #233 decision rules.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all regimes and families.
        contrast (str): Contrast identifier (`dim_vs_legacy`, `cap20_vs_legacy`, `dim_vs_cap20`).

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
        "Keep opt-in only; preserve nelder_mead_budget=None as default",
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
    width = 860
    row_h = 26
    top = 60
    height = top + len(summaries) * row_h + 60
    left = 300
    right = 800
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
        "RKO #279/#233 Bounded Nelder-Mead Budget: Mean Relative Gain (95% CI)</text>",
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


def _format_table_rows(rows: list[dict[str, Any]], ratio_key: str) -> str:
    """Format summary rows as LaTeX tabular lines.

    Args:
        rows (list[dict[str, Any]]): Summary rows for one regime.
        ratio_key (str): Secondary ratio column (`median_time_ratio` or `median_eval_ratio`).

    Returns:
        str: Joined LaTeX table body lines.
    """
    out: list[str] = []
    for row in rows:
        contrast = escape_tex(str(row["contrast"]))
        family = escape_tex(str(row["family"]).upper())
        wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
        med = f"{float(row['median_rel_gain']) * 100:+.2f}\\%"
        mean = f"{float(row['mean_rel_gain']) * 100:+.2f}\\%"
        ci = f"[{float(row['ci_low']) * 100:+.2f}, {float(row['ci_high']) * 100:+.2f}]\\%"
        pval = f"{float(row['sign_p']):.3f}"
        ratio = f"{float(row[ratio_key]):.3f}"
        verdict = escape_tex(str(row["verdict"]))
        out.append(
            f"{contrast} & {family} & {wtl} & {med} & {mean} & {ci} & "
            f"{pval} & {ratio} & {verdict} \\\\"
        )
    return "\n".join(out)


def render_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render the standalone LaTeX scientific report for #279 / #233.

    Args:
        summaries (list[dict[str, Any]]): Aggregated summary rows.
        raw_rows (list[dict[str, Any]]): Individual paired run records.
        host (dict[str, Any]): Host provenance metadata.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        str: Standalone LaTeX source document.
    """
    fixed_rows = _format_table_rows(
        [r for r in summaries if r["regime"] == "fixed_eval"],
        "median_time_ratio",
    )
    wall_rows = _format_table_rows(
        [r for r in summaries if r["regime"] == "equal_wall"],
        "median_eval_ratio",
    )
    d_dl = contrast_decision(summaries, "dim_vs_legacy")
    d_cl = contrast_decision(summaries, "cap20_vs_legacy")
    d_dc = contrast_decision(summaries, "dim_vs_cap20")
    n_pairs = len(raw_rows)
    verified = sum(1 for r in raw_rows if r["verified_a"] and r["verified_b"])
    flagged = sum(1 for r in raw_rows if r["load_flagged"])
    busy_vals = [float(r["busy_a"]) for r in raw_rows] + [float(r["busy_b"]) for r in raw_rows]
    med_busy = statistics.median(busy_vals) if busy_vals else 0.0
    proto_text = escape_tex(protocol_commit)
    return (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=0.8in]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{RKO 3.0 Scientific Qualification: Bounded Nelder--Mead\n"
        "Cooperative Evaluation Budget (\\#279 / \\#233)}\n"
        "\\author{RKO Qualification Harness}\n"
        f"\\date{{Protocol commit \\texttt{{{proto_text}}}}}\n"
        "\\begin{document}\n"
        "\\maketitle\n\n"
        "\\section{Experimental Design}\n"
        "This report qualifies issue \\#233 (\\texttt{Config::nelder\\_mead\\_budget}) under "
        "\\#279 using the native Rust default 10-algorithm portfolio (\\texttt{threads = 1}, "
        "\\texttt{pool\\_size = 10}, \\texttt{pool\\_replacement = current}, "
        "\\texttt{prefill = false}). Three arms were compared: \\texttt{legacy} "
        "(\\texttt{nelder\\_mead\\_budget = None}), \\texttt{dim} "
        "(\\texttt{Some(dimension)}, RKO 3.0 candidate), and \\texttt{cap20} "
        "(\\texttt{Some(20)}). Nine digest-verified \\#178 instances (TSP: "
        "\\texttt{eil51}, \\texttt{berlin52}, \\texttt{st70}; MDKP: \\texttt{mknap1:0--2}; "
        "QAP: \\texttt{nug12}, \\texttt{had12}, \\texttt{chr12a}) were evaluated across 10 "
        "interleaved paired seeds (AB/BA randomized order) in two strictly separated regimes: "
        "equal evaluation budget (exact 10,000 total evaluations for all arms) and equal wall "
        "time (0.08\\,s per run).\n\n"
        f"Host: {host_text(host)}. Total paired runs: {n_pairs}; "
        f"independently verified pairs: {verified}/{n_pairs}; median host busy fraction: "
        f"{med_busy:.2f}; high-load flagged pairs ($>0.85$): {flagged}.\n\n"
        "\\section{Equal Evaluation Budget (10,000 Evaluations)}\n"
        "\\begin{center}\n"
        "\\small\n"
        "\\begin{tabular}{llrrrrrrl}\n"
        "\\toprule\n"
        "Contrast & Fam & W/T/L & Med $\\Delta$ & Mean $\\Delta$ & 95\\% CI & "
        "Sign $p$ & Time B/A & Verdict \\\\\n"
        "\\midrule\n"
        f"{fixed_rows}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n\n"
        "\\section{Equal Wall Time (0.08\\,s per Run)}\n"
        "\\begin{center}\n"
        "\\small\n"
        "\\begin{tabular}{llrrrrrrl}\n"
        "\\toprule\n"
        "Contrast & Fam & W/T/L & Med $\\Delta$ & Mean $\\Delta$ & 95\\% CI & "
        "Sign $p$ & Eval B/A & Verdict \\\\\n"
        "\\midrule\n"
        f"{wall_rows}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n\n"
        "\\section{Preregistered Decisions}\n"
        "Using the preregistered $\\pm 0.5\\%$ practical margin and two-sided sign test "
        "($p < 0.05$):\n"
        "\\begin{itemize}\n"
        f"  \\item \\textbf{{\\texttt{{dim}} vs \\texttt{{legacy}}:}} "
        f"{escape_tex(d_dl[0])} --- {escape_tex(d_dl[1])}.\n"
        f"  \\item \\textbf{{\\texttt{{cap20}} vs \\texttt{{legacy}}:}} "
        f"{escape_tex(d_cl[0])} --- {escape_tex(d_cl[1])}.\n"
        f"  \\item \\textbf{{\\texttt{{dim}} vs \\texttt{{cap20}}:}} "
        f"{escape_tex(d_dc[0])} --- {escape_tex(d_dc[1])}.\n"
        "\\end{itemize}\n"
        "All options remain opt-in; no default promotion is performed without independent "
        "confirmation under \\#115.\n\n"
        f"{limitations_tex()}"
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
        raw_rows (list[dict[str, Any]]): Raw pair rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, host, protocol_commit),
        encoding="utf-8",
    )
