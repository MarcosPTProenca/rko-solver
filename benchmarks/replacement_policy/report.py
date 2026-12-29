"""SVG plot and standalone LaTeX report generator for #274 replacement policies.

Objective:
- Render a crisp, deterministic paired-difference confidence-interval SVG plot and a
  standalone LaTeX scientific report directly from the #274 campaign summary rows.

Technical approach:
- Generate pure SVG without third-party plotting dependencies so the pipeline runs anywhere.
- Format all tables, 95% intervals, sign-test p-values, wins/ties/losses, load flags,
  key-direction caveats, and explicit keep/reject/extend policy decisions into `report.tex`.

Flow (pseudocode):
1. Compute overall policy decisions from the preregistered margins across both regimes.
2. Render `paired_differences.svg` showing mean relative gain and 95% bootstrap CIs per cell.
3. Write `report.tex` ready for `pdflatex`.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Preserve the caveat that cosine similarity measures key-vector direction, not decoded similarity.

Inputs/Outputs:
- Input: summary rows, raw pair rows, host provenance, and protocol commit hash.
- Output: `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any


def policy_decision(summaries: list[dict[str, Any]], contrast: str) -> tuple[str, str]:
    """Classify one candidate replacement policy under the preregistered criteria.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all regimes, capacities, and families.
        contrast (str): Policy name (`rank` or `rank_cosine`).

    Returns:
        tuple[str, str]: `(status_label, action_recommendation)`.
    """
    rows = [row for row in summaries if row["contrast"] == contrast]
    has_regression = any(row["verdict"] == "regression" for row in rows)
    has_superior = any(row["verdict"] == "superior" for row in rows)
    if has_regression:
        return (
            "Not supported",
            "Reject for default promotion; keep opt-in only as negative evidence",
        )
    if has_superior:
        return (
            "Supported",
            "Retain opt-in; eligible for confirmation study before default promotion",
        )
    return ("Inconclusive", "Keep opt-in only; preserve `current` as default")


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
    left = 290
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
        '<text x="20" y="28" font-family="monospace" font-size="15" font-weight="bold">'
        "RKO #274 Replacement Policy: Mean Relative Objective Gain (95% Bootstrap CI)</text>",
        '<text x="20" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors candidate over current; shaded band is [-0.5%, +0.5%] margin</text>",
        f'<rect x="{margin_lo:.1f}" y="{top - 8}" width="{margin_hi - margin_lo:.1f}" '
        f'height="{len(summaries) * row_h + 10}" fill="#f1f5f9"/>',
        f'<line x1="{zero_x:.1f}" y1="{top - 8}" x2="{zero_x:.1f}" '
        f'y2="{top + len(summaries) * row_h + 2}" stroke="#334155" stroke-dasharray="4,3"/>',
    ]
    for idx, row in enumerate(summaries):
        y = top + idx * row_h + 12
        color = "#0f766e" if row["contrast"] == "rank" else "#1d4ed8"
        label = f"{row['regime']} | cap={row['capacity']} | {row['contrast']} | {row['family']}"
        x1 = x_pos(float(row["ci_low"]))
        x2 = x_pos(float(row["ci_high"]))
        xm = x_pos(float(row["mean_rel_gain"]))
        lines.append(
            f'<text x="18" y="{y + 4}" font-family="monospace" font-size="10.5" fill="#111827">'
            f"{label}</text>"
        )
        lines.append(
            f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" '
            f'stroke="{color}" stroke-width="2.2"/>'
        )
        lines.append(f'<circle cx="{xm:.1f}" cy="{y}" r="3.6" fill="{color}"/>')
    axis_y = top + len(summaries) * row_h + 22
    for tick in (-max_abs, -0.005, 0.0, 0.005, max_abs):
        tx = x_pos(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{axis_y}" text-anchor="middle" font-family="monospace" '
            f'font-size="10" fill="#475569">{tick * 100:+.1f}%</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _latex_table_rows(summaries: list[dict[str, Any]], regime: str) -> str:
    """Format LaTeX tabular rows for one budget regime.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all regimes.
        regime (str): `fixed_eval` or `equal_wall`.

    Returns:
        str: LaTeX table body lines.
    """
    out: list[str] = []
    for row in summaries:
        if row["regime"] != regime:
            continue
        contrast = str(row["contrast"]).replace("_", r"\_")
        ratio = row["median_time_ratio"] if regime == "fixed_eval" else row["median_eval_ratio"]
        out.append(
            f"{row['capacity']} & {contrast} & {row['family'].upper()} & "
            f"{row['wins']}/{row['ties']}/{row['losses']} & "
            f"{float(row['median_rel_gain']) * 100:+.3f}\\% & "
            f"{float(row['mean_rel_gain']) * 100:+.3f}\\% & "
            f"[{float(row['ci_low']) * 100:+.3f}\\%, {float(row['ci_high']) * 100:+.3f}\\%] & "
            f"{float(row['sign_p']):.4f} & {float(ratio):.3f} & {row['verdict']} \\\\"
        )
    return "\n".join(out)


def render_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Build the standalone LaTeX report for #274.

    Args:
        summaries (list[dict[str, Any]]): Per-family summary rows.
        raw_rows (list[dict[str, Any]]): All paired execution records.
        provenance (dict[str, Any]): Host and git provenance dictionary.
        protocol_commit (str): Short commit SHA of the preregistered protocol.

    Returns:
        str: Complete LaTeX source document.
    """
    rank_status, rank_action = policy_decision(summaries, "rank")
    cos_status, cos_action = policy_decision(summaries, "rank_cosine")
    verified_total = sum(1 for r in raw_rows if r["verified_a"] and r["verified_b"])
    high_load_total = sum(1 for r in raw_rows if r["high_load"])
    median_load = statistics.median(float(r["load_1m_max"]) for r in raw_rows)
    fixed_rows = _latex_table_rows(summaries, "fixed_eval")
    wall_rows = _latex_table_rows(summaries, "equal_wall")
    commit = str(provenance.get("git_commit") or "unknown")[:12]
    kernel = str(provenance.get("kernel") or "unknown").replace("_", r"\_")
    return (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=0.8in]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{amsmath}\n"
        "\\title{RKO 3.0 Elite Replacement-Policy Qualification Campaign (\\#274)}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section{Protocol and Provenance}\n"
        f"Preregistered protocol commit: \\texttt{{{protocol_commit}}}. "
        f"Measurement revision: \\texttt{{{commit}}} on kernel \\texttt{{{kernel}}} "
        f"({provenance.get('cpu_count', 'unknown')} CPUs, single-worker \\texttt{{threads=1}}). "
        "Upstream RKO 3.0 provenance is pinned in "
        "\\texttt{benchmarks/references/upstream-v3-230/manifest.json} "
        "(MIT, SHA-256 \\texttt{878e6d5d...}). "
        f"Total paired runs: {len(raw_rows)} ({verified_total}/{len(raw_rows)} verified; "
        f"{high_load_total} pairs exceeded the 0.85 host CPU busy flag; "
        f"median 1-minute load {median_load:.2f}).\n\n"
        "\\textbf{Cosine similarity caveat:} \\texttt{rank\\_cosine} computes cosine similarity "
        "between random-key vectors, not decoded solutions (phenotypes). "
        "No claim of decoded-solution diversity is made.\n\n"
        "\\section{Equal-Evaluation Budget (10{,}000 Evaluations)}\n"
        "Positive relative gain favors the candidate policy over \\texttt{current}. "
        "The ratio column reports median wall-time ratio ($t_B / t_A$).\n\n"
        "\\begin{center}\n\\scriptsize\n"
        "\\begin{tabular}{rllrrrrrrl}\n\\toprule\n"
        "Cap & Policy & Fam & W/T/L & Med $\\Delta$ & Mean $\\Delta$ & "
        "95\\% CI & Sign $p$ & $t_B/t_A$ & Verdict \\\\\n"
        "\\midrule\n"
        f"{fixed_rows}\n"
        "\\bottomrule\n\\end{tabular}\n\\end{center}\n\n"
        "\\section{Equal Wall-Clock Budget (0.08 s)}\n"
        "The ratio column reports median completed-evaluation ratio "
        "($\\text{eval}_B / \\text{eval}_A$).\n\n"
        "\\begin{center}\n\\scriptsize\n"
        "\\begin{tabular}{rllrrrrrrl}\n\\toprule\n"
        "Cap & Policy & Fam & W/T/L & Med $\\Delta$ & Mean $\\Delta$ & "
        "95\\% CI & Sign $p$ & $e_B/e_A$ & Verdict \\\\\n"
        "\\midrule\n"
        f"{wall_rows}\n"
        "\\bottomrule\n\\end{tabular}\n\\end{center}\n\n"
        "\\section{Decisions}\n"
        "\\begin{itemize}\n"
        f"\\item \\textbf{{rank}}: \\textbf{{{rank_status}}}. {rank_action}.\n"
        f"\\item \\textbf{{rank\\_cosine}}: \\textbf{{{cos_status}}}. {cos_action}.\n"
        "\\end{itemize}\n"
        "\\end{document}\n"
    )


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
) -> None:
    """Write the SVG plot and LaTeX report into `out_dir`.

    Args:
        out_dir (Path): Destination directory.
        summaries (list[dict[str, Any]]): Aggregated per-family summary rows.
        raw_rows (list[dict[str, Any]]): All paired records.
        provenance (dict[str, Any]): Host and git metadata.
        protocol_commit (str): Short commit SHA of `protocol.md`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, provenance, protocol_commit),
        encoding="utf-8",
    )
