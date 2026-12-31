r"""SVG and LaTeX report generation for #279 / #241 binary epoch-reward qualification.

Objective:
- Classify per-contrast outcomes and render `paired_differences.svg` and `report.tex`
  covering primary paired cost gains, timing/evaluation ratios, action diversity, and
  learned-state stability.

Technical approach:
- Applies the preregistered practical margin (`+-0.5%`), 95% bootstrap confidence intervals,
  and two-sided exact sign tests (`p < 0.05`) without dropping any pair or omitting negative
  or inconclusive outcomes.
- Reuses `benchmarks.measurement.report_sections` for host provenance and per-instance
  wins/ties/losses tables.

Flow (pseudocode):
1. Determine per-contrast verdicts (`Supported`, `Not supported`, `Inconclusive`).
2. Render a paired-difference SVG forest plot across regimes, contrasts, and families.
3. Render a standalone LaTeX report with primary outcomes, Q-table diversity/stability
   diagnostics, per-instance tables, host provenance, and qualification decisions.

Important criteria:
- Output `report.tex` must compile cleanly under `pdflatex -interaction=nonstopmode -halt-on-error`.
- Every LaTeX special character (`\`, `_`, `#`, `%`) in interpolated text is escaped.

Inputs/Outputs:
- Input: Summary rows, raw paired rows, host provenance dictionary, and protocol commit hash.
- Output: `paired_differences.svg` and `report.tex` in the target output directory.
"""

from __future__ import annotations

import statistics
from benchmarks.measurement.report_sections import host_text
from benchmarks.measurement.report_sections import instance_tables
from pathlib import Path
from typing import Any

CONTRAST_ORDER: tuple[str, ...] = (
    "binary_vs_magnitude_legacy",
    "binary_vs_magnitude_progress",
    "binary_vs_fixed_default",
)

CONTRAST_SHORT: dict[str, str] = {
    "binary_vs_magnitude_legacy": "bin vs mag (leg)",
    "binary_vs_magnitude_progress": "bin vs mag (prog)",
    "binary_vs_fixed_default": "bin vs fixed",
}


def escape_tex(text: str) -> str:
    """Escape LaTeX special characters in plain text fragments.

    Args:
        text (str): Raw text string.

    Returns:
        str: LaTeX-safe escaped string.
    """
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("#", "\\#")
        .replace("%", "\\%")
    )


def contrast_decision(summaries: list[dict[str, Any]], contrast: str) -> tuple[str, str]:
    """Classify one contrast from its aggregated family/regime verdicts.

    Args:
        summaries (list[dict[str, Any]]): All summary rows across regimes and families.
        contrast (str): Contrast identifier to classify.

    Returns:
        tuple[str, str]: `(status, recommendation)` pair.
    """
    rows = [r for r in summaries if r["contrast"] == contrast]
    verdicts = {str(r["verdict"]) for r in rows}
    if "regression" in verdicts:
        return (
            "Not supported",
            "Keep opt-in only; preserve binary_epoch_reward = false as default",
        )
    if "superior" in verdicts:
        return (
            "Supported",
            "Eligible for independent #115 confirmation; keep default unchanged until confirmed",
        )
    return (
        "Inconclusive",
        "Keep opt-in only; preserve binary_epoch_reward = false as default",
    )


def _svg_color(verdict: str) -> str:
    """Select an SVG stroke/fill color for a cell verdict.

    Args:
        verdict (str): Cell verdict (`superior`, `regression`, or `inconclusive`).

    Returns:
        str: Hex color code.
    """
    if verdict == "superior":
        return "#15803d"
    if verdict == "regression":
        return "#b91c1c"
    return "#334155"


def render_svg(summaries: list[dict[str, Any]]) -> str:
    """Render a paired-difference forest plot across regimes, contrasts, and families.

    Args:
        summaries (list[dict[str, Any]]): Aggregated summary rows.

    Returns:
        str: Complete SVG markup.
    """
    width = 920
    row_h = 26
    top = 54
    bottom = 44
    height = top + max(1, len(summaries)) * row_h + bottom
    x_left = 360
    x_right = 880
    span = x_right - x_left
    bound = max(
        0.02,
        max(
            (max(abs(float(r["ci_low"])), abs(float(r["ci_high"]))) for r in summaries),
            default=0.05,
        )
        * 1.15,
    )

    def x_pos(val: float) -> float:
        clamped = max(-bound, min(bound, val))
        return x_left + (clamped + bound) / (2.0 * bound) * span

    zero_x = x_pos(0.0)
    m_lo = x_pos(-0.005)
    m_hi = x_pos(0.005)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="16" y="24" font-family="monospace" font-size="14" font-weight="bold" '
        'fill="#0f172a">RKO #279/#241 Binary Epoch Reward: Paired Mean Gain (95% CI)</text>',
        '<text x="16" y="42" font-family="monospace" font-size="10" fill="#475569">'
        "Positive favors binary_epoch_reward = true (shaded band = +-0.5% margin)</text>",
        f'<rect x="{m_lo:.1f}" y="{top - 8}" width="{m_hi - m_lo:.1f}" '
        f'height="{height - top - bottom + 12}" fill="#e2e8f0" opacity="0.6"/>',
        f'<line x1="{zero_x:.1f}" y1="{top - 8}" x2="{zero_x:.1f}" '
        f'y2="{height - bottom + 4}" stroke="#64748b" stroke-dasharray="4,3"/>',
    ]
    for idx, row in enumerate(summaries):
        cy = top + idx * row_h + 12
        regime = "FE" if row["regime"] == "fixed_eval" else "EW"
        short = CONTRAST_SHORT.get(str(row["contrast"]), str(row["contrast"]))
        label = f"{regime} | {short} | {str(row['family']).upper()}"
        color = _svg_color(str(row["verdict"]))
        x1 = x_pos(float(row["ci_low"]))
        x2 = x_pos(float(row["ci_high"]))
        xm = x_pos(float(row["mean_rel_gain"]))
        lines.append(
            f'<text x="16" y="{cy + 4}" font-family="monospace" font-size="11" '
            f'fill="#1e293b">{label}</text>'
        )
        lines.append(
            f'<line x1="{x1:.1f}" y1="{cy}" x2="{x2:.1f}" y2="{cy}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        lines.append(f'<circle cx="{xm:.1f}" cy="{cy}" r="3.5" fill="{color}"/>')
    axis_y = height - 16
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        tick = frac * bound
        tx = x_pos(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{axis_y}" text-anchor="middle" font-family="monospace" '
            f'font-size="10" fill="#475569">{tick * 100:+.1f}%</text>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _fmt_opt(value: float | str | None, decimals: int = 3) -> str:
    """Format an optional float value or return `--` when absent.

    Args:
        value (float | str | None): Float value, numeric string, or None/empty.
        decimals (int): Number of decimal places.

    Returns:
        str: Formatted numeric string or `--`.
    """
    if value is None or value == "":
        return "--"
    return f"{float(value):.{decimals}f}"


def _primary_row(row: dict[str, Any]) -> str:
    """Format one primary summary row as a LaTeX tabular line.

    Args:
        row (dict[str, Any]): Summary row dictionary.

    Returns:
        str: Single LaTeX table line ending with double backslash.
    """
    regime = "Fixed eval" if row["regime"] == "fixed_eval" else "Equal wall"
    short = escape_tex(CONTRAST_SHORT.get(str(row["contrast"]), str(row["contrast"])))
    family = str(row["family"]).upper()
    wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
    ci_text = f"[{float(row['ci_low']) * 100:+.3f}, {float(row['ci_high']) * 100:+.3f}]\\%"
    return (
        f"{regime} & {short} & {family} & {wtl} & "
        f"{float(row['median_rel_gain']) * 100:+.3f}\\% & "
        f"{float(row['mean_rel_gain']) * 100:+.3f}\\% & {ci_text} & "
        f"{float(row['sign_p']):.4f} & {float(row['median_time_ratio']):.3f}x & "
        f"{float(row['median_eval_ratio']):.3f}x & {escape_tex(str(row['verdict']))} \\\\"
    )


def _qtable_row(row: dict[str, Any]) -> str:
    """Format one Q-table diversity and stability diagnostic row as a LaTeX line.

    Args:
        row (dict[str, Any]): Summary row dictionary containing Q-table metrics.

    Returns:
        str: Single LaTeX table line ending with double backslash.
    """
    regime = "Fixed eval" if row["regime"] == "fixed_eval" else "Equal wall"
    short = escape_tex(CONTRAST_SHORT.get(str(row["contrast"]), str(row["contrast"])))
    family = str(row["family"]).upper()
    ent = f"{_fmt_opt(row['median_q_entropy_a'])} / {_fmt_opt(row['median_q_entropy_b'])}"
    uniq = f"{_fmt_opt(row['median_q_unique_a'])} / {_fmt_opt(row['median_q_unique_b'])}"
    self_f = f"{_fmt_opt(row['median_q_self_a'])} / {_fmt_opt(row['median_q_self_b'])}"
    stab = f"{_fmt_opt(row['q_stability_a'])} / {_fmt_opt(row['q_stability_b'])}"
    return f"{regime} & {short} & {family} & {ent} & {uniq} & {self_f} & {stab} \\\\"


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
    """Render the standalone LaTeX scientific report for #279 / #241.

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
    primary_body = "\n".join(_primary_row(row) for row in summaries)
    qtable_body = "\n".join(_qtable_row(row) for row in summaries)
    decisions = _decision_bullets(summaries)
    measured_on = host_text(host)
    per_instance = instance_tables(raw_rows)
    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[margin=1.3cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\title{RKO \\#279 / \\#241 Scientific Qualification: Binary Epoch-Improvement Rewards}\n"
        f"\\date{{Protocol commit \\texttt{{{escape_tex(protocol_commit)}}}}}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        f"Preregistered protocol: \\texttt{{benchmarks/binary\\_epoch\\_reward/protocol.md}} "
        f"(commit \\texttt{{{escape_tex(protocol_commit)}}}).\n"
        "Three paired contrasts evaluate opt-in \\texttt{Config::binary\\_epoch\\_reward = true} "
        "(candidate B) on the native Rust default 10-algorithm portfolio "
        "(\\texttt{pool\\_size = 10}, \\texttt{pool\\_replacement = current}, "
        "\\texttt{prefill = false}, \\texttt{threads = 1}) against legacy magnitude reward "
        "(\\texttt{legacy} and \\texttt{progress} schedules) and against the fixed offline "
        "default portfolio (\\texttt{--adaptation fixed}).\n"
        f"Nine digest-verified \\#178 instances (TSP: \\texttt{{eil51}}, \\texttt{{berlin52}}, "
        "\\texttt{st70}; MDKP: \\texttt{mknap1:0..2}; QAP: \\texttt{nug12}, \\texttt{had12}, "
        f"\\texttt{{chr12a}}), 10 paired seeds in interleaved AB/BA order, two separate budget "
        f"regimes (fixed work 10,000 evaluations; equal wall 0.08~s): {total_pairs} pairs "
        f"({verified_pairs}/{total_pairs} independently verified).\n"
        f"Measuring host: {measured_on}; median pair max CPU busy {med_busy:.3f}, max "
        f"{max_busy:.3f}, load-flagged pairs ($>0.85$): {flagged_pairs}/{total_pairs}.\n"
        "\\section*{Primary Optimization Results}\n"
        "Positive gains favor \\texttt{binary\\_epoch\\_reward = true}. "
        "Practical margin is $\\pm 0.5\\%$; per-cell sign-test $p$-values are uncorrected.\n"
        "\\begin{center}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lllrrrrrrrl@{}}\n\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Median & Mean & 95\\% CI & Sign $p$ & "
        "Time B/A & Eval B/A & Verdict \\\\\n\\midrule\n"
        f"{primary_body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{center}}\n"
        "\\section*{Action Diversity and Learned-State Stability (A / B)}\n"
        "Computed from exported final \\texttt{QTableSnapshot}s across the 9 adaptive algorithms "
        "in \\texttt{DEFAULT\\_PORTFOLIO} (\\texttt{--} for the non-adaptive fixed baseline): "
        "median normalized greedy-target entropy, median distinct-target fraction, median "
        "self-action fraction, and mean pairwise seed-to-seed greedy-policy agreement.\n"
        "\\begin{center}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lllcccc@{}}\n\\toprule\n"
        "Regime & Contrast & Family & Entropy (A / B) & Unique (A / B) & "
        "Self (A / B) & Seed Stability (A / B) \\\\\n\\midrule\n"
        f"{qtable_body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{center}}\n"
        f"{per_instance}"
        "\\section*{Decisions and Limitations}\n\\begin{itemize}\n"
        f"{decisions}\n\\end{{itemize}}\n"
        "Limitations: MDKP \\texttt{mknap1:0..2} are small instances that frequently tie; "
        "equal-wall comparisons on a loaded workstation are sensitive to background load "
        "(recorded via \\texttt{load\\_flagged}); per-cell $p$-values are uncorrected across "
        "18 cells. "
        "Post-hoc review found that the treatment was inactive under the legacy schedule: "
        "exploration stays at 1.0 during the first elapsed second and every run here ended in "
        "under 0.15\\,s, so actions were uniformly random and the reward never changed the "
        "search. \\texttt{binary\\_vs\\_magnitude\\_legacy} is therefore an A/A "
        "comparison and tests nothing about hypothesis H1 (with a 0.9\\,s horizon and 10,000 "
        "evaluations, all 90 instance and seed pairs return identical keys). Its equal-wall "
        "differences (43 of 90 pairs; TSP mean -2.66\\%, interval excluding zero) come from "
        "timing alone and show the noise level of the equal-wall cells. "
        "\\texttt{binary\\_vs\\_fixed\\_default} also uses the legacy schedule, so it "
        "compares random parameter selection with the fixed configuration and says nothing "
        "about the binary reward (H3). Only "
        "\\texttt{binary\\_vs\\_magnitude\\_progress} can exercise the reward; its "
        "fixed-work runs returned equal costs in 89 of 90 pairs, and its equal-wall "
        "differences are not separable from timing noise. "
        "Greedy targets differed between the two rewards in only 136 of 123,840 entries of the "
        "fixed-work reruns, so the diversity and stability tables cannot discriminate between "
        "them. The reward remains unqualified. "
        "All results are retained without omission, and "
        "\\texttt{binary\\_epoch\\_reward = false} remains the default.\n"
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
        out_dir (Path): Destination directory.
        summaries (list[dict[str, Any]]): Summary rows.
        raw_rows (list[dict[str, Any]]): Per-pair raw rows.
        host (dict[str, Any]): Host provenance dictionary.
        protocol_commit (str): Short Git hash of the preregistered protocol commit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_latex(summaries, raw_rows, host, protocol_commit),
        encoding="utf-8",
    )
