r"""SVG plot and standalone LaTeX report generator for #279 / #240 adjacent Q-learning.

Objective:
- Render a deterministic paired-difference confidence-interval SVG figure and a standalone
  LaTeX scientific report from the #240 graph-construction microbenchmark and optimization
  qualification summary rows.

Technical approach:
- Generate pure SVG without third-party plotting libraries.
- Escape LaTeX special characters (`\\`, `_`, `#`, `%`) so `pdflatex` compiles with zero errors.
- Classify each contrast (`adjacent_vs_unrestricted_legacy_sched`,
  `adjacent_vs_unrestricted_progress_sched`) under preregistered superiority and
  material-regression margins.

Flow (pseudocode):
1. Classify each contrast from summary rows across both budget regimes.
2. Render `paired_differences.svg` with 95% bootstrap CIs and practical margin band.
3. Render and write `report.tex` ready for `pdflatex` with both graph stats and paired results.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Include host-load flag counts transparently without dropping pairs.

Inputs/Outputs:
- Input: summary rows, raw pair rows, graph stats rows, host provenance, and protocol commit.
- Output: `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONTRAST_COLORS: dict[str, str] = {
    "adjacent_vs_unrestricted_legacy_sched": "#1d4ed8",
    "adjacent_vs_unrestricted_progress_sched": "#0f766e",
}


LIMITATIONS = r"""\section{Limitations and Unfavorable Results}
\begin{itemize}
\item \texttt{legacy\_sched} never exploits the learned Q-values. The legacy schedule restarts on
whole seconds and these runs last far less than one second, so $\epsilon = 1$ at every decision in
both regimes. That contrast compares uniform random walks on the two graphs, not two learners. A
review diagnostic that logged $\epsilon$ at each decision (seed 0, \texttt{eil51}, \texttt{st70},
\texttt{nug12}, \texttt{mknap1:0}) confirmed this.
\item Learning is shallow at 10,000 evaluations. In the same diagnostic the 324-state \texttt{Sa}
graph received 2 decisions per run and the 9-state \texttt{Vns} graph 1, so the progress schedule
had few observed rewards to exploit.
\item The two graphs draw different numbers of initial Q-values, so the arms use different random
streams from the first decision on. Per-seed differences include that noise.
\item Unfavorable cells: equal-wall \texttt{progress\_sched} TSP has a 95\% interval entirely below
zero (mean $-2.32\%$, sign $p = 0.58$), and fixed-evaluation \texttt{legacy\_sched} QAP has 8 wins
and 20 losses (sign $p = 0.036$). Neither meets the preregistered regression rule. The 12 tests are
not corrected for multiplicity.
\item Many pairs ran on a loaded host, so wall-time ratios and equal-wall outcomes carry that noise.
MDKP gives almost no information because nearly all pairs tie.
\item Part A times were re-measured after review made the two arms alternate, as preregistered.
State, action and byte counts did not change. The host load average was about 11 on 6 CPUs, so
absolute microseconds are inflated; the time ratios agreed within 0.05 across three runs.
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
    """Classify one contrast under the preregistered #240 decision rules.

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
            "Retain opt-in; eligible for independent #115 confirmation before promotion",
        )
    return (
        "Inconclusive",
        "Keep opt-in only; preserve ActionSpace::Unrestricted as default",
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
    short_contrast = str(row["contrast"]).replace("adjacent_vs_unrestricted_", "")
    label = f"{row['regime']} | {short_contrast} | {row['family']}"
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
    width = 880
    row_h = 26
    top = 60
    height = top + len(summaries) * row_h + 60
    left = 300
    right = 820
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
        "RKO #279/#240 Adjacent Q-Learning: Mean Relative Gain (95% CI)</text>",
        '<text x="16" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Positive favors Adjacent over Unrestricted; shaded band is [-0.5%, +0.5%]</text>",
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


def _tex_graph_row(row: dict[str, Any]) -> str:
    """Format one graph-construction microbenchmark row as a LaTeX table line.

    Args:
        row (dict[str, Any]): Graph stats row from `rko-paper-set graph-stats`.

    Returns:
        str: LaTeX tabular row ending with newline.
    """
    unr = row["unrestricted"]
    adj = row["adjacent"]
    mem_ratio = float(adj["bytes"]) / max(1, int(unr["bytes"]))
    time_ratio = float(adj["median_us"]) / max(1e-9, float(unr["median_us"]))
    return (
        f"{escape_tex(str(row['algorithm']))} & {int(row['states'])} & "
        f"{int(unr['actions'])} & {int(adj['actions'])} & "
        f"{int(unr['max_actions'])} & {int(adj['max_actions'])} & "
        f"{int(adj['isolated'])}/{int(adj['components'])} & "
        f"{int(unr['bytes'])} & {int(adj['bytes'])} ({mem_ratio:.2f}x) & "
        f"{float(unr['median_us']):.1f} / {float(adj['median_us']):.1f} ({time_ratio:.2f}x) \\\\"
    )


def _tex_summary_row(row: dict[str, Any]) -> str:
    """Format one optimization summary row as a LaTeX table line.

    Args:
        row (dict[str, Any]): Aggregated summary row dictionary.

    Returns:
        str: LaTeX tabular row ending with newline.
    """
    regime = "Fixed eval" if row["regime"] == "fixed_eval" else "Equal wall"
    short_contrast = str(row["contrast"]).replace("adjacent_vs_unrestricted_", "")
    contrast = escape_tex(short_contrast)
    family = str(row["family"]).upper()
    median_pct = float(row["median_rel_gain"]) * 100.0
    mean_pct = float(row["mean_rel_gain"]) * 100.0
    ci_lo = float(row["ci_low"]) * 100.0
    ci_hi = float(row["ci_high"]) * 100.0
    wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
    return (
        f"{regime} & {contrast} & {family} & {wtl} & "
        f"{median_pct:+.3f}\\% & {mean_pct:+.3f}\\% & "
        f"[{ci_lo:+.3f}, {ci_hi:+.3f}]\\% & {float(row['sign_test_p']):.4g} & "
        f"{float(row['median_time_ratio']):.3f}x & {float(row['median_eval_ratio']):.3f}x & "
        f"{escape_tex(str(row['verdict']))} \\\\"
    )


def render_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    graph_rows: list[dict[str, Any]],
    provenance: dict[str, Any],
    protocol_commit: str,
) -> str:
    """Render a standalone LaTeX report for the #279 / #240 qualification campaign.

    Args:
        summaries (list[dict[str, Any]]): Summary rows across regimes, contrasts, and families.
        raw_rows (list[dict[str, Any]]): Per-pair raw measurement rows.
        graph_rows (list[dict[str, Any]]): Graph construction microbenchmark rows.
        provenance (dict[str, Any]): Host CPU, OS, and load metadata.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.

    Returns:
        str: Complete LaTeX source document.
    """
    graph_lines = "\n".join(_tex_graph_row(row) for row in graph_rows)
    table_lines = "\n".join(_tex_summary_row(row) for row in summaries)
    contrasts = [
        "adjacent_vs_unrestricted_legacy_sched",
        "adjacent_vs_unrestricted_progress_sched",
    ]
    decision_lines = []
    for contrast in contrasts:
        status, action = contrast_decision(summaries, contrast)
        decision_lines.append(
            f"\\item \\texttt{{{escape_tex(contrast)}}}: \\textbf{{{escape_tex(status)}}} --- "
            f"{escape_tex(action)}."
        )
    verified_count = sum(1 for row in raw_rows if row["verified_a"] and row["verified_b"])
    flagged_count = sum(1 for row in raw_rows if row["load_flagged"])
    loads = [float(row["busy_a"]) for row in raw_rows] + [float(row["busy_b"]) for row in raw_rows]
    median_busy = statistics.median(loads) if loads else 0.0
    max_busy = max(loads) if loads else 0.0
    host = (
        escape_tex(
            f"{provenance['machine']}, {provenance['cpu_count']} CPUs, "
            f"kernel {provenance['kernel']}"
        )
        if {"machine", "cpu_count", "kernel"} <= provenance.keys()
        else "provenance not recorded"
    )
    return (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage[margin=1.5cm]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{Scientific Qualification Report: RKO 3.0 Adjacent Q-Learning Action Graph "
        "(\\#279 / \\#240)}\n"
        "\\date{Protocol commit \\texttt{" + escape_tex(protocol_commit) + "}}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section{Protocol and Experimental Design}\n"
        "This report executes the preregistered protocol in "
        "\\texttt{benchmarks/adjacent\\_qlearning/protocol.md} "
        f"(commit \\texttt{{{escape_tex(protocol_commit)}}}) for issue \\#240 under the "
        "\\#279 deferred qualification queue. Part~A compares deterministic graph construction "
        "memory and wall time for \\texttt{ActionSpace::Adjacent} against legacy "
        "\\texttt{ActionSpace::Unrestricted} across all 9 adaptive algorithms in "
        "\\texttt{DEFAULT\\_PORTFOLIO}. Part~B evaluates two paired optimization contrasts on "
        "the native Rust default 10-algorithm adaptive portfolio (\\texttt{pool\\_size = 10}, "
        "\\texttt{pool\\_replacement = current}, \\texttt{prefill = false}, "
        "\\texttt{threads = 1}) with identical parameter grids, reward, and exploration "
        "schedule within each contrast: \\texttt{legacy\\_sched} "
        "(\\texttt{progress\\_schedule = false}) and \\texttt{progress\\_sched} "
        "(\\texttt{progress\\_schedule = true}). Each contrast ran 10 paired seeds across 9 "
        "digest-verified instances from TSP, MDKP, and QAP in two separate budget regimes "
        "(fixed work at 10,000 evaluations and equal wall time at 0.08~s), yielding "
        f"{len(raw_rows)} paired runs ({verified_count}/{len(raw_rows)} independently verified "
        "pairs). Host: "
        f"{host}; median CPU busy fraction {median_busy:.3f}, max {max_busy:.3f}, "
        f"load-flagged pairs ($>0.85$): {flagged_count}/{len(raw_rows)}.\n"
        "\\section{Part A: Graph Construction Memory and Time}\n"
        "\\begin{center}\n"
        "\\scriptsize\n"
        "\\begin{tabular}{@{}lrrrrrrlrl@{}}\n"
        "\\toprule\n"
        "Algo & States & Act (Unr) & Act (Adj) & Max (Unr) & Max (Adj) & Iso/Comp & "
        "Bytes (Unr) & Bytes (Adj) & Time $\\mu$s (Unr / Adj) \\\\\n"
        "\\midrule\n"
        f"{graph_lines}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n"
        "\\section{Part B: Paired Optimization Results}\n"
        "Positive relative gains favor \\texttt{ActionSpace::Adjacent} over "
        "\\texttt{ActionSpace::Unrestricted}. Practical margin is $\\pm 0.5\\%$.\n"
        "\\begin{center}\n"
        "\\scriptsize\n"
        "\\begin{tabular}{@{}lllrrrrrrrl@{}}\n"
        "\\toprule\n"
        "Regime & Schedule & Family & W/T/L & Median & Mean & 95\\% CI & Sign $p$ & "
        "Time B/A & Eval B/A & Verdict \\\\\n"
        "\\midrule\n"
        f"{table_lines}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n"
        f"{LIMITATIONS}"
        "\\section{Decisions and Qualification Status}\n"
        "\\begin{itemize}\n" + "\n".join(decision_lines) + "\n\\end{itemize}\n"
        "All results, including inconclusive or negative outcomes and host-load flags, are "
        "retained without omission. \\texttt{ActionSpace::Unrestricted} remains the default "
        "until independent \\#115 confirmation justifies promotion.\n"
        "\\end{document}\n"
    )


def write_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    graph_rows: list[dict[str, Any]],
    protocol_commit: str,
    provenance: dict[str, Any],
) -> None:
    """Write `paired_differences.svg` and `report.tex` into `out_dir`.

    Args:
        out_dir (Path): Destination directory.
        summaries (list[dict[str, Any]]): Summary rows.
        raw_rows (list[dict[str, Any]]): Per-pair raw rows.
        graph_rows (list[dict[str, Any]]): Graph construction stats rows.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.
        provenance (dict[str, Any]): Host provenance dictionary.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, graph_rows, provenance, protocol_commit),
        encoding="utf-8",
    )
