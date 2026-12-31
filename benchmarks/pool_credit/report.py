r"""SVG plot and standalone LaTeX report generator for #279 / #245 pool-credit qualification.

Objective:
- Render a deterministic paired-difference SVG forest plot and a standalone LaTeX scientific
  report from the #245 elite-pool improvement credit campaign outputs and #191 LOAO reference.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`\\`, `_`, `#`, `%`) so `pdflatex` compiles with zero errors.
- Classify each contrast (`credit_on_vs_off_1t`, `credit_on_vs_off_4t`,
  `credit_on_vs_off_fixed_1t`) under preregistered overhead non-inferiority, parity, and
  reconstruction-integrity rules.

Flow (pseudocode):
1. Classify each contrast across both budget regimes and all problem families.
2. Render `paired_differences.svg` with 95% bootstrap CIs and the practical margin band.
3. Render `report.tex` with primary overhead/parity results, reconstruction audit, #191 LOAO
   comparison table, and per-instance W/T/L tables.

Important criteria:
- Report negative, regression, and inconclusive outcomes identically to positive ones.
- Never label per-worker credit share as causal attribution; explicitly juxtapose with #191 LOAO.

Inputs/Outputs:
- Input: summary rows, raw pair rows, LOAO comparison rows, host provenance, protocol commit.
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
    "credit_on_vs_off_1t": "#0f766e",
    "credit_on_vs_off_4t": "#0284c7",
    "credit_on_vs_off_fixed_1t": "#7c3aed",
}

CONTRAST_ORDER: tuple[str, ...] = (
    "credit_on_vs_off_1t",
    "credit_on_vs_off_4t",
    "credit_on_vs_off_fixed_1t",
)

OVERHEAD_TIME_LIMIT = 1.05
OVERHEAD_EVAL_LIMIT = 0.95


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
    """Classify one contrast under the preregistered #245 overhead and integrity rules.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all regimes and families.
        contrast (str): Contrast identifier.

    Returns:
        tuple[str, str]: `(status_label, action_recommendation)`.
    """
    rows = [row for row in summaries if row["contrast"] == contrast]
    if not rows:
        return ("Inconclusive", "Keep opt-in; no summary rows available")
    has_audit_fail = any(int(row["audit_pass_pairs"]) < int(row["pairs"]) for row in rows)
    has_parity_fail = any(
        row["regime"] == "fixed_eval"
        and contrast in {"credit_on_vs_off_1t", "credit_on_vs_off_fixed_1t"}
        and int(row["parity_pairs"]) < int(row["pairs"])
        for row in rows
    )
    has_regression = any(row["verdict"] == "regression" for row in rows)
    has_overhead_fail = any(
        (row["regime"] == "fixed_eval" and float(row["median_time_ratio"]) > OVERHEAD_TIME_LIMIT)
        or (row["regime"] == "equal_wall" and float(row["median_eval_ratio"]) < OVERHEAD_EVAL_LIMIT)
        for row in rows
    )
    if has_audit_fail or has_parity_fail or has_regression or has_overhead_fail:
        return (
            "Not supported",
            "Keep opt-in only; overhead, quality, or integrity exceeded preregistered bounds",
        )
    return (
        "Supported",
        "Low-overhead opt-in bookkeeping verified; keep pool_credit=false as default",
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
    mean_pct = 100.0 * float(row["mean_rel_gain"])
    val = f"{mean_pct:+.2f}% | t={float(row['median_time_ratio']):.3f}x"
    line = (
        f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" stroke="{color}" stroke-width="2.5"/>'
    )
    return [
        f'<text x="12" y="{y + 4}" font-size="11" fill="#1e293b">{label}</text>',
        line,
        f'<circle cx="{xm:.1f}" cy="{y}" r="4" fill="{color}"/>',
        f'<text x="{max(x2 + 6, 760):.1f}" y="{y + 4}" font-size="10" fill="#334155">{val}</text>',
    ]


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render a deterministic SVG forest plot of paired differences and 95% CIs.

    Args:
        summaries (list[dict[str, Any]]): Summary rows from the campaign.

    Returns:
        str: Complete SVG document text.
    """
    width = 960
    row_h = 26
    top = 54
    bottom = 44
    height = top + max(len(summaries), 1) * row_h + bottom
    left = 340
    right = 745
    values = [0.005, -0.005]
    for row in summaries:
        values.extend([float(row["ci_low"]), float(row["ci_high"]), float(row["mean_rel_gain"])])
    span = max(max(abs(v) for v in values) * 1.15, 0.015)

    def x_fn(val: float) -> float:
        return left + ((val + span) / (2.0 * span)) * (right - left)

    x_zero = x_fn(0.0)
    x_lo = x_fn(-0.005)
    x_hi = x_fn(0.005)
    body_top = top - 8
    body_bot = height - bottom + 4
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="12" y="24" font-size="14" font-weight="bold" fill="#0f172a">'
        "RKO #279 / #245 Pool Credit Overhead: Paired Relative Difference (95% CI)</text>",
        f'<rect x="{x_lo:.1f}" y="{body_top}" width="{x_hi - x_lo:.1f}" '
        f'height="{body_bot - body_top}" fill="#f1f5f9"/>',
        f'<line x1="{x_zero:.1f}" y1="{body_top}" x2="{x_zero:.1f}" y2="{body_bot}" '
        'stroke="#64748b" stroke-dasharray="4,3"/>',
    ]
    for idx, row in enumerate(summaries):
        lines.extend(_svg_row(idx, row, top, row_h, x_fn))
    for tick in (-span, -0.005, 0.0, 0.005, span):
        tx = x_fn(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{height - 16}" text-anchor="middle" '
            f'font-size="10" fill="#475569">{100.0 * tick:+.1f}%</text>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _tex_summary_row(row: dict[str, Any]) -> str:
    """Format one primary summary row for the LaTeX tabular.

    Args:
        row (dict[str, Any]): Summary row dictionary.

    Returns:
        str: One LaTeX table row ending in a line break.
    """
    wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
    mean_s = f"{100.0 * float(row['mean_rel_gain']):+.3f}\\%"
    ci_s = f"[{100.0 * float(row['ci_low']):+.3f}\\%, {100.0 * float(row['ci_high']):+.3f}\\%]"
    audit_s = f"{row['audit_pass_pairs']}/{row['pairs']}"
    return (
        f"{escape_tex(str(row['regime']))} & {escape_tex(str(row['contrast']))} & "
        f"{escape_tex(str(row['family']))} & {wtl} & {mean_s} & {ci_s} & "
        f"{float(row['sign_p']):.4f} & {float(row['median_time_ratio']):.3f}x & "
        f"{float(row['median_eval_ratio']):.3f}x & {audit_s} & "
        f"{escape_tex(str(row['verdict']))} \\\\"
    )


def _tex_loao_row(row: dict[str, Any]) -> str:
    """Format one #191 leave-one-out vs pool-credit share comparison row.

    Args:
        row (dict[str, Any]): Joined LOAO comparison dictionary.

    Returns:
        str: One LaTeX table row ending in a line break.
    """
    share_s = f"{100.0 * float(row['mean_credit_share']):.1f}\\%"
    drop_s = f"{100.0 * float(row['loao_mean_rel_gain']):+.2f}\\%"
    return (
        f"{escape_tex(str(row['regime']))} & {escape_tex(str(row['family']))} & "
        f"{escape_tex(str(row['algorithm']))} & {share_s} & {drop_s} & "
        f"{escape_tex(str(row['loao_verdict']))} \\\\"
    )


def _load_stats(raw_rows: list[dict[str, Any]]) -> tuple[float, float, int, int, int]:
    """Compute host load summary counts from raw paired rows.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired campaign rows.

    Returns:
        tuple[float, float, int, int, int]:
            `(median_busy, max_busy, flagged_85, eq_wall_over_25, eq_wall_total)`.
    """
    busy_vals = [float(r["pair_max_busy"]) for r in raw_rows]
    med_busy = statistics.median(busy_vals) if busy_vals else 0.0
    max_busy = max(busy_vals) if busy_vals else 0.0
    flagged = sum(1 for r in raw_rows if bool(r["load_flagged"]))
    eq_rows = [r for r in raw_rows if r["regime"] == "equal_wall"]
    over_25 = sum(1 for r in eq_rows if float(r["pair_max_busy"]) > 0.25)
    return (med_busy, max_busy, flagged, over_25, len(eq_rows))


def render_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    loao_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render the standalone LaTeX report for #279 / #245.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across regimes, contrasts, and families.
        raw_rows (list[dict[str, Any]]): Raw paired campaign rows.
        loao_rows (list[dict[str, Any]]): Joined credit-share vs #191 LOAO rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Short commit hash of the preregistered protocol.

    Returns:
        str: Complete standalone LaTeX source document.
    """
    total_pairs = len(raw_rows)
    verified = sum(1 for r in raw_rows if bool(r["verified_a"]) and bool(r["verified_b"]))
    audit_ok = sum(1 for r in raw_rows if bool(r["audit_ok"]))
    dropped = sum(int(r["trajectory_dropped"]) for r in raw_rows)
    med_busy, max_busy, flagged, over_25, eq_total = _load_stats(raw_rows)
    one_t_fixed = [
        r
        for r in raw_rows
        if r["regime"] == "fixed_eval"
        and r["contrast"] in {"credit_on_vs_off_1t", "credit_on_vs_off_fixed_1t"}
    ]
    parity_ok = sum(1 for r in one_t_fixed if bool(r["exact_parity"]))
    summary_lines = "\n".join(_tex_summary_row(r) for r in summaries)
    loao_lines = "\n".join(_tex_loao_row(r) for r in loao_rows)
    decision_lines = "\n".join(
        f"  \\item \\texttt{{{escape_tex(c)}}}: \\textbf{{{escape_tex(lbl)}}} --- "
        f"{escape_tex(rec)}."
        for c in CONTRAST_ORDER
        for lbl, rec in [contrast_decision(summaries, c)]
    )
    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[margin=1.3cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{RKO \\#279 / \\#245 Scientific Qualification: Per-Worker Pool Credit}\n"
        f"\\date{{Protocol commit \\texttt{{{escape_tex(protocol_commit)}}}}}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        f"Preregistered protocol: \\texttt{{benchmarks/pool\\_credit/protocol.md}} "
        f"(commit \\texttt{{{escape_tex(protocol_commit)}}}).\n"
        "Three paired contrasts evaluate opt-in \\texttt{Config::pool\\_credit} "
        "(\\texttt{true} vs \\texttt{false}) on the canonical 10-algorithm portfolio "
        "(\\texttt{threads} $\\in \\{1, 4\\}$ adaptive, plus \\texttt{threads = 1} fixed).\n"
        "Nine digest-verified \\#178 instances: TSP \\texttt{eil51}, \\texttt{berlin52}, "
        "\\texttt{st70}; MDKP \\texttt{mknapcb1:0..2}; QAP \\texttt{nug12}, "
        "\\texttt{had12}, \\texttt{chr12a}.\n"
        f"10 paired seeds in balanced interleaved AB/BA order, two separate budget regimes "
        f"(fixed work 10,000 evaluations; equal wall 0.08\\,s): {total_pairs} pairs "
        f"({verified}/{total_pairs} independently verified).\n"
        f"Measuring host: {host_text(host)}; median pair max CPU busy {med_busy:.3f}, "
        f"max {max_busy:.3f}, load-flagged pairs ($>0.85$): {flagged}/{total_pairs}; "
        f"equal-wall pairs exceeding the 0.25 calm-host threshold: {over_25}/{eq_total}.\n"
        f"Single-thread fixed-work trajectory parity: {parity_ok}/{len(one_t_fixed)}; "
        f"global-best trajectory and gain reconstruction audit: {audit_ok}/{total_pairs}; "
        f"total dropped trajectory events beyond cap 4096: {dropped}.\n"
        "\\section*{Primary Overhead, Parity, and Integrity Results}\n"
        "Positive gains favor Arm B (\\texttt{pool\\_credit = true}). Practical quality margin "
        "is $\\pm 0.5\\%$; overhead non-inferiority bounds are Time B/A $\\le 1.05$x "
        "and Eval B/A $\\ge 0.95$x; per-cell sign-test $p$-values are uncorrected.\n"
        "\\begin{center}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lllrrrrrrrl@{}}\n\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Mean $\\Delta$ & 95\\% CI & Sign $p$ & "
        "Time B/A & Eval B/A & Audit & Verdict \\\\\n\\midrule\n"
        f"{summary_lines}\n"
        "\\bottomrule\n\\end{tabular}\n\\end{center}\n"
        "\\section*{Preregistered Decisions}\n"
        "\\begin{itemize}\n"
        f"{decision_lines}\n"
        "\\end{itemize}\n"
        "\\section*{Bookkeeping Share vs \\#191 Leave-One-Out Ablation (Non-Causal)}\n"
        "Pool credit measures publication bookkeeping, not causal necessity. Positive \\#191 "
        "Drop $\\Delta$ means dropping the algorithm \\emph{improved} the portfolio.\n"
        "\\begin{center}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lllrrl@{}}\n\\toprule\n"
        "Regime & Family & Algorithm & Mean Credit Share & \\#191 Drop $\\Delta$ & "
        "\\#191 Verdict \\\\\n\\midrule\n"
        f"{loao_lines}\n"
        "\\bottomrule\n\\end{tabular}\n\\end{center}\n"
        f"{instance_tables(raw_rows)}"
        "\\end{document}\n"
    )


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    loao_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
) -> tuple[Path, Path]:
    """Write `paired_differences.svg` and `report.tex` into `out_dir`.

    Args:
        out_dir (Path): Output directory.
        summaries (list[dict[str, Any]]): Aggregated summary rows.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        loao_rows (list[dict[str, Any]]): Joined credit-share vs #191 LOAO rows.
        host (dict[str, Any]): Host provenance mapping.
        protocol_commit (str): Short commit hash of the preregistered protocol.

    Returns:
        tuple[Path, Path]: Paths to `(svg_path, tex_path)`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "paired_differences.svg"
    tex_path = out_dir / "report.tex"
    svg_path.write_text(render_svg(summaries), encoding="utf-8")
    tex_path.write_text(
        render_latex(summaries, raw_rows, loao_rows, host, protocol_commit),
        encoding="utf-8",
    )
    return (svg_path, tex_path)
