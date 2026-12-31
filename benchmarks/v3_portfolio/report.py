"""SVG forest plot and standalone LaTeX report renderer for #268 integrated v3 portfolio.

Objective:
- Render a paired-difference 95% CI forest plot in SVG and a standalone LaTeX report
  synthesizing the #268 native Rust campaign alongside the pinned #230 upstream C++ 3.0
  reference summary.

Technical approach:
- Generate pure SVG without external plotting dependencies and format LaTeX tables with
  exact wins/ties/losses, bootstrap intervals, sign-test p-values, resource metrics, and
  explicit retain/reject decisions.

Flow (pseudocode):
1. Classify the primary `integrated_vs_default` contrast across all regimes and families.
2. Render `paired_differences.svg` and `report.tex` (including pinned #230 reference rows).

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Never omit high-load flags or decoder-equivalence limitations.

Inputs/Outputs:
- Input: summary rows, raw pair rows, host provenance, protocol commit, and #230 summary.
- Output: `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


def integrated_decision(summaries: list[dict[str, Any]]) -> tuple[str, str]:
    """Classify the integrated v3 portfolio against the frozen default baseline.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across regimes, contrasts, and families.

    Returns:
        tuple[str, str]: `(status_label, recommendation)`.
    """
    rows = [row for row in summaries if row["contrast"] == "integrated_vs_default"]
    has_regression = any(row["verdict"] == "regression" for row in rows)
    has_superior = any(row["verdict"] == "superior" for row in rows)
    if has_regression:
        return (
            "Not supported",
            "Keep all v3 components opt-in; do not promote over Default due to family regression",
        )
    if has_superior:
        return (
            "Supported",
            "Keep opt-in pending independent #115 confirmation across disjoint cohorts",
        )
    return (
        "Inconclusive",
        "Keep all v3 components opt-in; preserve existing Default portfolio unchanged",
    )


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render an SVG forest plot of mean relative objective gains and 95% CIs.

    Args:
        summaries (list[dict[str, Any]]): Ordered summary rows.

    Returns:
        str: Complete UTF-8 SVG document.
    """
    width = 920
    row_h = 22
    top = 60
    height = top + len(summaries) * row_h + 60
    left = 360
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
        '<text x="20" y="28" font-family="monospace" font-size="14" font-weight="bold">'
        "RKO #268 Integrated v3 Portfolio &amp; LOCO Ablations: Mean Gain (95% CI)</text>",
        '<text x="20" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors arm B over arm A; shaded band is [-0.5%, +0.5%] margin</text>",
        f'<rect x="{margin_lo:.1f}" y="{top - 6}" width="{margin_hi - margin_lo:.1f}" '
        f'height="{len(summaries) * row_h + 8}" fill="#f1f5f9"/>',
        f'<line x1="{zero_x:.1f}" y1="{top - 6}" x2="{zero_x:.1f}" '
        f'y2="{top + len(summaries) * row_h + 2}" stroke="#334155" stroke-dasharray="4,3"/>',
    ]
    for idx, row in enumerate(summaries):
        y = top + idx * row_h + 12
        color = _row_color(str(row["contrast"]))
        label = f"{row['regime']} | {row['contrast']} | {row['family']}"
        x1 = x_pos(float(row["ci_low"]))
        x2 = x_pos(float(row["ci_high"]))
        xm = x_pos(float(row["mean_rel_gain"]))
        lines.append(
            f'<text x="16" y="{y + 4}" font-family="monospace" font-size="10" fill="#111827">'
            f"{label}</text>"
        )
        lines.append(
            f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" '
            f'stroke="{color}" stroke-width="2.0"/>'
        )
        lines.append(f'<circle cx="{xm:.1f}" cy="{y}" r="3.2" fill="{color}"/>')
    axis_y = top + len(summaries) * row_h + 22
    for tick in (-max_abs, -0.005, 0.0, 0.005, max_abs):
        tx = x_pos(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{axis_y}" text-anchor="middle" font-family="monospace" '
            f'font-size="10" fill="#475569">{tick * 100:+.1f}%</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _row_color(contrast: str) -> str:
    """Return a consistent stroke color for a contrast group.

    Args:
        contrast (str): Contrast identifier.

    Returns:
        str: Hex color code.
    """
    if contrast == "integrated_vs_default":
        return "#0f766e"
    if contrast.startswith("loco_"):
        return "#7c3aed"
    return "#b45309"


def _tex_escape(text: str) -> str:
    """Escape underscores for LaTeX table cells.

    Args:
        text (str): Plain text label.

    Returns:
        str: Escaped LaTeX string.
    """
    return text.replace("_", r"\_")


def load_upstream_reference(path: Path) -> list[dict[str, Any]]:
    """Load key family rows from the pinned #230 upstream C++ 3.0 summary JSON.

    Args:
        path (Path): Path to `benchmarks/references/upstream-v3-230/summary.json`.

    Returns:
        list[dict[str, Any]]: Selected reference comparison rows, or empty if absent.
    """
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    decisions = payload.get("decisions", {})
    keys = (
        "rko_main|upstream_v3_repo_decoder|fixed_work|tsp",
        "rko_main|upstream_v3_repo_decoder|fixed_work|kp",
        "rko_main|upstream_v3|fixed_work|tsp",
        "rko_main|upstream_v3|fixed_work|kp",
    )
    rows: list[dict[str, Any]] = []
    for key in keys:
        if key in decisions:
            entry = dict(decisions[key])
            entry["key"] = key
            rows.append(entry)
    return rows


def render_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
    upstream_rows: list[dict[str, Any]],
) -> str:
    """Render a standalone LaTeX qualification report for issue #268.

    Args:
        summaries (list[dict[str, Any]]): Summary rows per `(regime, contrast, family)`.
        raw_rows (list[dict[str, Any]]): Raw pair rows for verification and load stats.
        provenance (dict[str, Any]): Host provenance metadata.
        protocol_commit (str): Git commit hash of `benchmarks/v3_portfolio/protocol.md`.
        upstream_rows (list[dict[str, Any]]): Pinned #230 upstream C++ 3.0 reference rows.

    Returns:
        str: Complete LaTeX source document.
    """
    status, recommendation = integrated_decision(summaries)
    total_pairs = len(raw_rows)
    verified_pairs = sum(1 for row in raw_rows if row["verified_a"] and row["verified_b"])
    high_load = sum(1 for row in raw_rows if row["high_load"])
    median_busy = statistics.median(float(row["busy_mean"]) for row in raw_rows)
    median_cpu_ratio = statistics.median(float(row["cpu_ratio"]) for row in raw_rows)
    table_lines = [
        (
            f"{_tex_escape(str(row['regime']))} & {_tex_escape(str(row['contrast']))} & "
            f"{str(row['family']).upper()} & "
            f"{row['wins']}/{row['ties']}/{row['losses']} & "
            f"{float(row['mean_rel_gain']) * 100:+.2f}\\% & "
            f"[{float(row['ci_low']) * 100:+.2f}\\%, {float(row['ci_high']) * 100:+.2f}\\%] & "
            f"{float(row['sign_p']):.3f} & {float(row['median_eval_ratio']):.2f} & "
            f"{row['verdict']} \\\\"
        )
        for row in summaries
    ]
    ref_lines = [
        (
            f"{_tex_escape(str(r['key']))} & {r['wins']}/{r['losses']} & "
            f"{float(r['geomean_ratio']):.3f} & "
            f"[{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}] & "
            f"{float(r['sign_p']):.3f} & {_tex_escape(str(r['decision']))} \\\\"
        )
        for r in upstream_rows
    ]
    ref_block = (
        "\n".join(ref_lines)
        if ref_lines
        else "No pinned reference file found & -- & -- & -- & -- & unavailable \\\\"
    )
    return "\n".join(
        [
            r"\documentclass[10pt]{article}",
            r"\usepackage[margin=0.8in]{geometry}",
            r"\usepackage{booktabs}",
            r"\title{RKO Issue \#268: Integrated v3-Capable Portfolio Qualification}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\section{Protocol and Verification}",
            (
                f"Protocol commit: \\texttt{{{protocol_commit}}}. "
                f"Host: \\texttt{{{provenance.get('cpu_model', 'unknown')}}} "
                f"({provenance.get('cpu_count', '?')} logical CPUs). "
                f"Total paired runs: {total_pairs} ({verified_pairs}/{total_pairs} independently "
                f"verified; {high_load} high-load pairs above 0.85 busy fraction; "
                f"median host busy fraction {median_busy:.3f}; "
                f"median B/A CPU-seconds ratio {median_cpu_ratio:.3f})."
            ),
            r"\section{Native Rust Integrated Portfolio and LOCO Results}",
            r"\begin{center}",
            r"\scriptsize",
            r"\begin{tabular}{lllrrrrrl}",
            r"\toprule",
            (
                r"Regime & Contrast & Family & W/T/L & Mean Gain & "
                r"95\% CI & Sign $p$ & Eval B/A & Verdict \\"
            ),
            r"\midrule",
            *table_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{center}",
            r"\section{Pinned RKO C++ 3.0 Reference (\#230)}",
            (
                "The owner-supplied RKO C++ 3.0 archive is not locally present; the pinned "
                "\\#230 reference (\\texttt{benchmarks/references/upstream-v3-230/summary.json}) "
                "provides fixed-work comparisons (20,000 evaluations, 4 workers) on TSP and KP. "
                "Upstream C++ 3.0 ships no MDKP or QAP decoder and uses cheapest-insertion TSP "
                "versus the repository's sorted-keys TSP decoder. The \\texttt{rko\\_main} arm "
                "there is the repository engine at commit 15bc1f9 running BRKGA, SA, ILS and VNS, "
                "not the integrated portfolio of this study, so these rows are context only."
            ),
            r"\begin{center}",
            r"\scriptsize",
            r"\begin{tabular}{lrrrrl}",
            r"\toprule",
            r"Pinned \#230 Contrast & W/L & Geomean Ratio & 95\% CI & Sign $p$ & Decision \\",
            r"\midrule",
            ref_block,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{center}",
            r"\section{Decision}",
            f"\\textbf{{Integrated v3 portfolio vs Default:}} {status}. {recommendation}.",
            r"\end{document}",
            "",
        ]
    )


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
    upstream_summary_path: Path,
) -> None:
    """Write `paired_differences.svg` and `report.tex` into `out_dir`.

    Args:
        out_dir (Path): Destination directory for report artifacts.
        summaries (list[dict[str, Any]]): Summary rows per `(regime, contrast, family)`.
        raw_rows (list[dict[str, Any]]): Raw pair rows.
        provenance (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Git commit hash of the preregistered protocol.
        upstream_summary_path (Path): Path to pinned #230 upstream C++ 3.0 summary JSON.
    """
    upstream_rows = load_upstream_reference(upstream_summary_path)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, provenance, protocol_commit, upstream_rows),
        encoding="utf-8",
    )
