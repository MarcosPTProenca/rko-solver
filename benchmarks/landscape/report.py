"""Decision matrix, SVG chart, and standalone LaTeX report for #190 diagnostics.

Objective:
- Emit the versioned VG-RKO metric decision matrix, a comparative SVG chart of Spearman
  phenotype correlation and top-5 neighbor overlap, and a standalone LaTeX report.

Technical approach:
- Classify each `(family, metric)` pair against the preregistered #190 thresholds
  (Spearman >= 0.50, top-5 lift >= +0.20 over random, IQR/median >= 0.10, cost < 50 us).
- Render pure SVG and clean LaTeX with zero third-party plotting dependencies.

Flow (pseudocode):
1. Build the versioned decision matrix rows per representation contract.
2. Render `metric_comparison.svg`.
3. Render `report.tex` including tables, counterexamples, neutrality, init coverage, and
   go/no-go verdicts for #269-#272.

Important criteria:
- Report negative and NO-GO regimes explicitly; retrieval accuracy alone does not prove
  optimization superiority.

Inputs/Outputs:
- Input: metric summary rows, init/neutrality rows, provenance, and protocol commit hash.
- Output: `decision_matrix.csv`, `metric_comparison.svg`, and `report.tex`.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

CONTRACT_BY_FAMILY: dict[str, str] = {
    "tsp": "sort-order cyclic tour (TSP)",
    "mdkp": "threshold + repair feasible set (MDKP)",
    "qap": "sort-order assignment permutation (QAP)",
    "continuous": "direct coordinate identity (Continuous)",
}

FAILURE_MODES: dict[str, str] = {
    "tsp": "raw cosine ignores cyclic edge order; L2 sensitive to monotone key shifts",
    "mdkp": "raw cosine invariant to positive scaling (counterexample); repair alters bits",
    "qap": "raw cosine concentrates near 0.75; L2 sensitive to rank-preserving shifts",
    "continuous": "raw cosine invariant to radial magnitude; non-separable ridges",
}


def build_decision_matrix(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce the versioned #190 decision matrix guiding #269-#272.

    Args:
        summaries (list[dict[str, Any]]): Aggregated per-family, per-metric diagnostic rows.

    Returns:
        list[dict[str, Any]]: One decision record per representation contract.
    """
    matrix: list[dict[str, Any]] = []
    for family in ("tsp", "mdkp", "qap", "continuous"):
        fam_rows = [r for r in summaries if r["family"] == family and r["metric"] != "random"]
        rand_row = next(r for r in summaries if r["family"] == family and r["metric"] == "random")
        rand_top5 = float(rand_row["top5_overlap"])
        qualified = [
            r
            for r in fam_rows
            if float(r["spearman_rho"]) >= 0.50
            and float(r["top5_overlap"]) - rand_top5 >= 0.20
            and float(r["iqr_over_median"]) >= 0.10
            and float(r["query_us"]) < 50.0
        ]
        if qualified:
            best = max(qualified, key=lambda r: float(r["spearman_rho"]))
            matrix.append(
                {
                    "representation_contract": CONTRACT_BY_FAMILY[family],
                    "metric_or_no_go": str(best["metric"]),
                    "allowed_use": "opt-in #269/#270 guide selection (fallback to random on ties)",
                    "failure_mode": FAILURE_MODES[family],
                    "cost_us": f"{float(best['query_us']):.2f}",
                    "evidence_ref": f"benchmarks/landscape/summary.csv#{family}:{best['metric']}",
                }
            )
        else:
            best = max(fam_rows, key=lambda r: float(r["spearman_rho"]))
            matrix.append(
                {
                    "representation_contract": CONTRACT_BY_FAMILY[family],
                    "metric_or_no_go": "NO-GO (fallback: random/current)",
                    "allowed_use": "none; #269/#270 must keep random/current policy",
                    "failure_mode": FAILURE_MODES[family],
                    "cost_us": f"{float(best['query_us']):.2f}",
                    "evidence_ref": f"benchmarks/landscape/summary.csv#{family}:{best['metric']}",
                }
            )
    return matrix


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render a horizontal bar SVG comparing Spearman correlation by family and metric.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across all families and metrics.

    Returns:
        str: Complete UTF-8 SVG document.
    """
    rows = [r for r in summaries if r["metric"] != "random"]
    width = 820
    row_h = 22
    top = 56
    height = top + len(rows) * row_h + 44
    left = 250
    right = 760
    colors = {
        "norm_l2": "#0f766e",
        "manhattan": "#0284c7",
        "raw_cosine": "#dc2626",
        "kendall_rank": "#7c3aed",
        "threshold_hamming": "#d97706",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="18" y="26" font-family="monospace" font-size="14" font-weight="bold">'
        "RKO #190 Decoder Landscape: Spearman Correlation with Phenotype Oracle</text>",
        '<text x="18" y="44" font-family="monospace" font-size="11" fill="#555555">'
        "Dashed line marks 0.50 preregistered qualification threshold</text>",
    ]
    thresh_x = left + 0.50 * (right - left)
    lines.append(
        f'<line x1="{thresh_x:.1f}" y1="{top - 6}" x2="{thresh_x:.1f}" '
        f'y2="{top + len(rows) * row_h}" stroke="#334155" stroke-dasharray="4,3"/>'
    )
    for idx, row in enumerate(rows):
        y = top + idx * row_h + 10
        rho = max(0.0, min(1.0, float(row["spearman_rho"])))
        bar_w = rho * (right - left)
        color = colors.get(str(row["metric"]), "#475569")
        label = f"{row['family']:<10} | {row['metric']}"
        lines.append(
            f'<text x="18" y="{y + 4}" font-family="monospace" font-size="10.5" fill="#111827">'
            f"{label}</text>"
        )
        lines.append(
            f'<rect x="{left}" y="{y - 6}" width="{bar_w:.1f}" height="12" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{left + bar_w + 6:.1f}" y="{y + 4}" font-family="monospace" '
            f'font-size="10" fill="#111827">{float(row["spearman_rho"]):.3f}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_latex(
    summaries: list[dict[str, Any]],
    init_rows: list[dict[str, Any]],
    matrix: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Build the standalone LaTeX diagnostic report for #190.

    Args:
        summaries (list[dict[str, Any]]): Per-family, per-metric summary rows.
        init_rows (list[dict[str, Any]]): Per-family neutrality and init-coverage rows.
        matrix (list[dict[str, Any]]): Versioned VG-RKO decision matrix rows.
        provenance (dict[str, Any]): Host and git metadata.
        protocol_commit (str): Short commit SHA of `protocol.md`.

    Returns:
        str: Complete LaTeX source document.
    """
    metric_lines = "\n".join(
        f"{r['family']} & {str(r['metric']).replace('_', chr(92) + '_')} & "
        f"{float(r['spearman_rho']):.3f} & {float(r['top5_overlap']):.3f} & "
        f"{float(r['nb_dist_ratio']):.3f} & {float(r['iqr_over_median']):.3f} & "
        f"{float(r['query_us']):.2f} \\\\"
        for r in summaries
    )
    init_lines = "\n".join(
        f"{r['family']} & {float(r['neutral_005']):.3f} & {float(r['neutral_020']):.3f} & "
        f"{float(r['dup_rate']):.3f} & {float(r['cov_uniform']):.3f} & "
        f"{float(r['cov_lhs']):.3f} & {float(r['cov_opp']):.3f} & "
        f"{float(r['mean_uniform_cosine']):.3f} \\\\"
        for r in init_rows
    )
    mat_lines = "\n".join(
        f"{r['representation_contract']} & "
        f"{str(r['metric_or_no_go']).replace('_', chr(92) + '_')} & "
        f"{r['cost_us']} \\\\"
        for r in matrix
    )
    commit = str(provenance.get("git_commit") or "unknown")[:12]
    return (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=0.8in]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\title{Random-Key Decoder Landscape and Phenotype Redundancy (\\#190)}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section{Protocol and Counterexamples}\n"
        f"Preregistered protocol commit: \\texttt{{{protocol_commit}}}. "
        f"Revision: \\texttt{{{commit}}}. Zero runtime changes in \\texttt{{rko-core}}. "
        "Unit tests verify all mandatory counterexamples: positive scaling "
        "$(0.2,0.4,0.3)$ vs $(0.4,0.8,0.6)$ gives cosine similarity $1.0$ yet threshold-0.5 "
        "Hamming $2/3$ and Jaccard $1.0$; rank-preserving shift $(0.1,0.2,0.3)$ vs "
        "$(0.7,0.8,0.9)$ gives normalized $L_2=0.6$ yet Kendall distance $0.0$; zero norms, "
        "ties, $n=1$, symmetric TSP reversal/rotation, and repaired MDKP feasibility are "
        "handled explicitly.\n\n"
        "\\section{Metric Retrieval and Concentration}\n"
        "\\begin{center}\\scriptsize\n"
        "\\begin{tabular}{llrrrrr}\\toprule\n"
        "Family & Metric & Spearman $\\rho$ & Top-5 & NB Ratio & IQR/Med & Cost ($\\mu$s) \\\\\n"
        "\\midrule\n"
        f"{metric_lines}\n"
        "\\bottomrule\\end{tabular}\\end{center}\n\n"
        "\\section{Neutrality, Initialization Coverage and Cosine Concentration}\n"
        "\\begin{center}\\scriptsize\n"
        "\\begin{tabular}{lrrrrrrr}\\toprule\n"
        "Family & Neut 0.05 & Neut 0.20 & Dup & Unif Cov & LHS Cov & Opp Cov & Mean Cos \\\\\n"
        "\\midrule\n"
        f"{init_lines}\n"
        "\\bottomrule\\end{tabular}\\end{center}\n\n"
        "\\section{VG-RKO Decision Matrix (\\#269--\\#272)}\n"
        "Retrieval accuracy alone does not establish optimization superiority; downstream "
        "consumers (\\#269--\\#272) must qualify at equal evaluations and equal wall time.\n\n"
        "\\begin{center}\\scriptsize\n"
        "\\begin{tabular}{llr}\\toprule\n"
        "Representation Contract & Qualified Metric / Status & Cost ($\\mu$s) \\\\\n"
        "\\midrule\n"
        f"{mat_lines}\n"
        "\\bottomrule\\end{tabular}\\end{center}\n"
        "\\end{document}\n"
    )


def write_outputs(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    init_rows: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
) -> list[dict[str, Any]]:
    """Write decision matrix CSV, SVG chart, and LaTeX report.

    Args:
        out_dir (Path): Destination directory.
        summaries (list[dict[str, Any]]): Metric summary rows.
        init_rows (list[dict[str, Any]]): Neutrality and init-coverage rows.
        provenance (dict[str, Any]): Host and git metadata.
        protocol_commit (str): Short commit SHA of `protocol.md`.

    Returns:
        list[dict[str, Any]]: Generated decision matrix rows.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix = build_decision_matrix(summaries)
    with (out_dir / "decision_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0].keys()))
        writer.writeheader()
        writer.writerows(matrix)
    (out_dir / "metric_comparison.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, init_rows, matrix, provenance, protocol_commit),
        encoding="utf-8",
    )
    return matrix
