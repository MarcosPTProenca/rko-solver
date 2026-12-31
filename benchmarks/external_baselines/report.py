"""SVG plots and standalone LaTeX report generator for #191.

Objective:
- Render a paired-difference 95% CI forest plot (`paired_differences.svg`), an anytime gap
  plot (`anytime_curves.svg`), and a standalone LaTeX report (`report.tex`) synthesizing
  calibration, confirmation ablations, external specialized/exact baselines, pinned `#230`
  C++ v2/v3 references, and the go/no-go verdict for `#121` and `#122-#124`.

Technical approach:
- Pure Python SVG generation and LaTeX formatting with zero external plotting dependencies.
- Report negative, neutral, and positive results identically.

Flow (pseudocode):
1. Compute the go/no-go recommendation for `#121` and `#122-#124` from confirmation summaries.
2. Render `paired_differences.svg`, `anytime_curves.svg`, and `report.tex`.

Important criteria:
- Distinguish specialized competitiveness from random-key engine parity.
- Never extrapolate to untested families (continuous BBOB explicitly recorded as not run).

Inputs/Outputs:
- Input: calibration rows, confirmation summary rows, raw pair rows, external baseline rows,
  anytime curve rows, host provenance, protocol commit, and pinned `#230` summary path.
- Output: `paired_differences.svg`, `anytime_curves.svg`, and `report.tex`.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


def go_nogo_decision(summaries: list[dict[str, Any]]) -> tuple[str, str]:
    """Derive the preregistered go/no-go recommendation for #121 and #122-#124.

    Args:
        summaries (list[dict[str, Any]]): Confirmation summary rows.

    Returns:
        tuple[str, str]: `(label, rationale)`.
    """
    key_contrasts = ("independent_vs_coop", "best_single_vs_coop")
    coop_beaten = [
        row
        for row in summaries
        if row["contrast"] in key_contrasts and row["verdict"] == "superior"
    ]
    loao_drag = [
        row
        for row in summaries
        if row["contrast"].startswith("loao_") and row["verdict"] == "superior"
    ]
    if coop_beaten or loao_drag:
        return (
            "GO for #121 (bounded coordination/reallocation) before #122-#124",
            "Cooperative portfolio does not dominate calibrated single/independent baselines or "
            "shows LOAO drag in at least one family; prioritize bounded budget/stagnation "
            "reallocation (#121) over adding new metaheuristics (#122-#124).",
        )
    coop_wins = [
        row
        for row in summaries
        if row["contrast"] in key_contrasts and row["verdict"] == "regression"
    ]
    if len(coop_wins) >= 6:
        return (
            "NO-GO for urgent #121 changes",
            "Cooperative portfolio beats independent and best-single baselines across families.",
        )
    return (
        "CONDITIONAL GO for #121 (family-scoped)",
        "Cooperation effects are family-dependent and partly inconclusive; keep current "
        "portfolio as default and evaluate bounded family-aware coordination (#121) before "
        "adding new metaheuristics (#122-#124).",
    )


def _row_color(contrast: str) -> str:
    """Select an SVG stroke color by contrast group.

    Args:
        contrast (str): Contrast identifier.

    Returns:
        str: Hex color string.
    """
    if contrast == "independent_vs_coop":
        return "#0f766e"
    if contrast in ("best_single_vs_coop", "multistart_vs_coop"):
        return "#1d4ed8"
    return "#7c3aed"


def render_forest_svg(summaries: list[dict[str, Any]]) -> str:
    """Render an SVG forest plot of mean relative gain vs cooperative portfolio.

    Args:
        summaries (list[dict[str, Any]]): Confirmation summary rows.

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
        "RKO #191 Ablations: Mean Relative Gain of Arm B vs Cooperative Portfolio (95% CI)</text>",
        '<text x="20" y="46" font-family="monospace" font-size="11" fill="#555555">'
        "Negative favors Cooperative; positive favors Arm B; band is [-0.5%, +0.5%]</text>",
        f'<rect x="{margin_lo:.1f}" y="{top - 8}" width="{margin_hi - margin_lo:.1f}" '
        f'height="{len(summaries) * row_h + 10}" fill="#f1f5f9"/>',
        f'<line x1="{zero_x:.1f}" y1="{top - 8}" x2="{zero_x:.1f}" '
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


def render_anytime_svg(anytime_rows: list[dict[str, Any]]) -> str:
    """Render a 3-panel SVG anytime gap curve (TSP, MDKP, QAP) over fixed-eval budget.

    Args:
        anytime_rows (list[dict[str, Any]]): Aggregated anytime gap rows.

    Returns:
        str: Complete UTF-8 SVG document.
    """
    width = 900
    height = 300
    families = ("tsp", "mdkp", "qap")
    arm_colors = {
        "cooperative": "#0f766e",
        "independent": "#1d4ed8",
        "best_single": "#b45309",
        "multistart": "#dc2626",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="20" y="26" font-family="monospace" font-size="14" font-weight="bold">'
        "RKO #191 Anytime Median Gap to Reference (Fixed-Eval Confirmation)</text>",
    ]
    legend_x = 20
    for arm, color in arm_colors.items():
        lines.append(
            f'<line x1="{legend_x}" y1="42" x2="{legend_x + 18}" y2="42" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
        lines.append(
            f'<text x="{legend_x + 24}" y="46" font-family="monospace" font-size="11" '
            f'fill="#111827">{arm}</text>'
        )
        legend_x += 150
    for panel_idx, family in enumerate(families):
        x0 = 40 + panel_idx * 290
        y0 = 70
        pw = 250
        ph = 180
        lines.append(
            f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>'
        )
        lines.append(
            f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" '
            f'font-family="monospace" font-size="12" font-weight="bold">{family.upper()}</text>'
        )
        fam_rows = [r for r in anytime_rows if r["family"] == family]
        max_gap = max(0.05, max((float(r["median_gap"]) for r in fam_rows), default=0.05))
        max_ev = max(1, max((int(r["eval_bin"]) for r in fam_rows), default=9990))
        for arm, color in arm_colors.items():
            pts = sorted(
                (r for r in fam_rows if r["arm"] == arm),
                key=lambda r: int(r["eval_bin"]),
            )
            if not pts:
                continue
            coords = [
                f"{x0 + int(p['eval_bin']) / max_ev * pw:.1f},"
                f"{y0 + ph - min(float(p['median_gap']), max_gap) / max_gap * ph:.1f}"
                for p in pts
            ]
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.0" '
                f'points="{" ".join(coords)}"/>'
            )
        lines.append(
            f'<text x="{x0}" y="{y0 + ph + 16}" font-family="monospace" font-size="9" '
            f'fill="#475569">0 evals (max gap {max_gap * 100:.1f}%)</text>'
        )
        lines.append(
            f'<text x="{x0 + pw}" y="{y0 + ph + 16}" text-anchor="end" font-family="monospace" '
            f'font-size="9" fill="#475569">{max_ev}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _tex_escape(text: str) -> str:
    """Escape underscores and hash characters for LaTeX text and table cells.

    Args:
        text (str): Raw text.

    Returns:
        str: Escaped string.
    """
    return text.replace("_", r"\_").replace("#", r"\#")


def load_upstream_reference(summary_path: Path) -> list[dict[str, Any]]:
    """Extract pinned `#230` C++ v2/v3 reference rows from `summary.json`.

    Args:
        summary_path (Path): Path to `benchmarks/references/upstream-v3-230/summary.json`.

    Returns:
        list[dict[str, Any]]: Compact reference rows.
    """
    if not summary_path.exists():
        return []
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    decisions = doc.get("decisions", {})
    keys = (
        ("rko_main|upstream_v3|fixed_work|tsp", "rko_main vs upstream_v3 (TSP)"),
        ("rko_main|upstream_v3_repo_decoder|fixed_work|tsp", "rko_main vs v3 repo-dec (TSP)"),
        ("rko_main|upstream_v3|fixed_work|kp", "rko_main vs upstream_v3 (KP)"),
        ("rko_v2_cpp|upstream_v3_repo_decoder|fixed_work|tsp", "rko_v2_cpp vs v3 repo-dec (TSP)"),
    )
    rows: list[dict[str, Any]] = []
    for key, label in keys:
        if key in decisions:
            entry = decisions[key]
            rows.append(
                {
                    "label": label,
                    "ratio": float(entry["geomean_ratio"]),
                    "ci_low": float(entry["ci_low"]),
                    "ci_high": float(entry["ci_high"]),
                    "decision": str(entry["decision"]),
                }
            )
    return rows


def _median_time(values: list[str]) -> str:
    """Format the median time-to-target of the runs that reached the target.

    Args:
        values (list[str]): Time-to-target cells; an empty string marks a censored run.

    Returns:
        str: Median seconds, or `--` when every run was censored.
    """
    reached = [float(v) for v in values if v]
    return f"{statistics.median(reached):.4f}s" if reached else "--"


def _supplement_lines(raw_rows: list[dict[str, Any]]) -> list[str]:
    """Render instance-level means, time-to-target, censoring, feasibility and deviations.

    Args:
        raw_rows (list[dict[str, Any]]): Confirmation raw pair rows; rows without grouping
            keys (synthetic fixtures) are skipped.

    Returns:
        list[str]: LaTeX lines of the supplementary sections.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        if "instance" in row:
            key = (str(row["regime"]), str(row["contrast"]), str(row["family"]))
            groups.setdefault(key, []).append(row)
    instance_lines: list[str] = []
    target_lines: list[str] = []
    for key, rows in groups.items():
        gains: dict[str, list[float]] = {}
        for row in rows:
            gains.setdefault(str(row["instance"]), []).append(float(row["rel_gain"]))
        means = {name: statistics.fmean(values) for name, values in gains.items()}
        cells = ", ".join(
            f"{_tex_escape(name)} {value * 100:+.2f}\\%" for name, value in means.items()
        )
        label = " & ".join(_tex_escape(part) for part in key)
        instance_lines.append(
            f"{label} & {statistics.fmean(means.values()) * 100:+.2f}\\% & {cells} \\\\"
        )
        reached_a = sum(1 for r in rows if r["ttt_a"])
        reached_b = sum(1 for r in rows if r["ttt_b"])
        target_lines.append(
            f"{label} & {reached_a}/{len(rows)} & {reached_b}/{len(rows)} & "
            f"{_median_time([r['ttt_a'] for r in rows])} & "
            f"{_median_time([r['ttt_b'] for r in rows])} \\\\"
        )
    feasible = sum(1 for r in raw_rows if r.get("feasible_a") and r.get("feasible_b"))
    return [
        r"\section{Instance-Level Means}",
        "Each family has three confirmation instances; the intervals above resample 30 pairs "
        "and do not measure variation between instances.",
        r"{\scriptsize",
        r"\begin{longtable}{lllrl}",
        r"\toprule",
        r"Regime & Contrast & Family & Instance Mean & Per Instance \\",
        r"\midrule",
        *instance_lines,
        r"\bottomrule",
        r"\end{longtable}}",
        r"\section{Feasibility and Time to Target (within 5\% of Reference)}",
        f"Pairs with both arms feasible: {feasible}/{len(raw_rows)}. A run that never reached "
        "the target is censored. Times come from a thinned history of at most 32 samples per "
        "search, so they are upper bounds. A is the cooperative portfolio and B the other arm.",
        r"{\scriptsize",
        r"\begin{longtable}{lllrrrr}",
        r"\toprule",
        r"Regime & Contrast & Family & Reached A & Reached B & Median A & Median B \\",
        r"\midrule",
        *target_lines,
        r"\bottomrule",
        r"\end{longtable}}",
        r"\section{Deviations and Limitations}",
        r"Bootstrap seeds are \texttt{191 + group index} and order seeds "
        r"\texttt{19100 + block index}, not the single seeds written in the protocol. "
        "The sign tests are not corrected for multiple comparisons. Calibration runs, "
        "external-baseline runs and anytime traces are stored only as aggregates. "
        "The study ran from a dirty worktree at the protocol commit, before later changes "
        "on main. MDKP uses HiGHS through scipy 1.18.1, which is not a product dependency. "
        r"In the \#230 table, \texttt{rko\_main} is an older repository engine running four "
        "algorithms, not the portfolio of this study.",
    ]


def render_latex(context: dict[str, Any]) -> str:
    """Render the standalone LaTeX scientific report for issue #191.

    Args:
        context (dict[str, Any]): Structured report inputs (`summaries`, `calibration`,
            `external_rows`, `raw_rows`, `provenance`, `protocol_commit`, `upstream_rows`).

    Returns:
        str: Complete LaTeX source document.
    """
    summaries: list[dict[str, Any]] = context["summaries"]
    calibration: list[dict[str, Any]] = context["calibration"]
    external_rows: list[dict[str, Any]] = context["external_rows"]
    raw_rows: list[dict[str, Any]] = context["raw_rows"]
    provenance: dict[str, Any] = context["provenance"]
    protocol_commit: str = context["protocol_commit"]
    upstream_rows: list[dict[str, Any]] = context["upstream_rows"]
    verdict, rationale = go_nogo_decision(summaries)
    total_pairs = len(raw_rows)
    verified_pairs = sum(1 for r in raw_rows if r["verified_a"] and r["verified_b"])
    flagged_pairs = sum(1 for r in raw_rows if r["high_load"])
    busy_vals = [float(r["busy_mean"]) for r in raw_rows if r["busy_mean"] is not None]
    med_busy = statistics.median(busy_vals) if busy_vals else 0.0
    startup_vals = [float(r["startup_ms_a"]) for r in raw_rows]
    med_startup = statistics.median(startup_vals) if startup_vals else 0.0

    cal_lines = [
        f"{_tex_escape(str(r['regime']))} & {_tex_escape(str(r['family']))} & "
        f"{_tex_escape(str(r['selected_algo']))} & {float(r['mean_gap']) * 100:.2f}\\% \\\\"
        for r in calibration
    ]
    main_lines = [
        f"{_tex_escape(str(r['regime']))} & {_tex_escape(str(r['contrast']))} & "
        f"{_tex_escape(str(r['family']))} & {r['wins']}/{r['ties']}/{r['losses']} & "
        f"{float(r['mean_rel_gain']) * 100:+.2f}\\% & "
        f"[{float(r['ci_low']) * 100:+.2f}\\%, {float(r['ci_high']) * 100:+.2f}\\%] & "
        f"{float(r['sign_p']):.4g} & {_tex_escape(str(r['verdict']))} \\\\"
        for r in summaries
    ]
    ext_lines = [
        f"{_tex_escape(str(r['family']))} & {_tex_escape(str(r['instance']))} & "
        f"{_tex_escape(str(r['solver']))} & {float(r['median_gap']) * 100:.2f}\\% & "
        f"{float(r['coop_wall_gap']) * 100:.2f}\\% & "
        f"{float(r['median_elapsed_s']):.4f}s & {_tex_escape(str(r['status']))} \\\\"
        for r in external_rows
    ]
    up_lines = [
        f"{_tex_escape(str(r['label']))} & {r['ratio']:.3f} & "
        f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] & {_tex_escape(str(r['decision']))} \\\\"
        for r in upstream_rows
    ]
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=0.8in]{geometry}",
        r"\usepackage{booktabs}",
        r"\usepackage{longtable}",
        r"\title{RKO \#191: External Baselines and Cooperative Portfolio Ablation}",
        r"\date{Protocol commit \texttt{" + protocol_commit + r"}}",
        r"\begin{document}",
        r"\maketitle",
        r"\section{Go/No-Go Verdict for \#121 and \#122--\#124}",
        f"\\textbf{{{_tex_escape(verdict)}}}: {_tex_escape(rationale)}",
        r"\section{Experimental Provenance and Resource Accounting}",
        f"Host CPU: {_tex_escape(str(provenance.get('cpu_model', 'unknown')))} "
        f"({provenance.get('cpu_count', 'unknown')} logical cores). "
        f"Total confirmation pairs: {total_pairs} ({verified_pairs} independently verified, "
        f"{flagged_pairs} flagged at host busy $> 0.85$, median busy {med_busy:.3f}, "
        f"median process startup overhead {med_startup:.2f}\\,ms). "
        r"Continuous BBOB CMA-ES/DE is outside the \#178 paper set and was not run.",
        r"\section{Calibration Selection (Disjoint Cohort)}",
        r"\begin{tabular}{lllr}",
        r"\toprule",
        r"Regime & Family & Selected Single & Cal. Mean Gap \\",
        r"\midrule",
        *cal_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\section{Confirmation Contrasts and LOAO Ablations}",
        r"\begin{longtable}{llllrrrl}",
        r"\toprule",
        r"Regime & Contrast & Family & W/T/L & Mean Gain & 95\% CI & Sign $p$ & Verdict \\",
        r"\midrule",
        *main_lines,
        r"\bottomrule",
        r"\end{longtable}",
        r"\section{External Specialized and Exact Baselines}",
        r"\begin{tabular}{lllrrrl}",
        r"\toprule",
        r"Family & Instance & External Solver & Ext. Gap & Coop. Wall Gap & Time & Status \\",
        r"\midrule",
        *ext_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\section{Pinned C++ v2/v3 RKO Reference (\#230)}",
        r"\begin{tabular}{lrrl}",
        r"\toprule",
        r"Comparison & Geomean Ratio & 95\% CI & Decision \\",
        r"\midrule",
        *up_lines,
        r"\bottomrule",
        r"\end{tabular}",
        *_supplement_lines(raw_rows),
        r"\end{document}",
    ]
    return "\n".join(lines) + "\n"


def write_artifacts(out_dir: Path, context: dict[str, Any]) -> None:
    """Write SVG plots and standalone LaTeX report to disk.

    Args:
        out_dir (Path): Destination directory.
        context (dict[str, Any]): Structured report inputs.
    """
    (out_dir / "paired_differences.svg").write_text(
        render_forest_svg(context["summaries"]), encoding="utf-8"
    )
    (out_dir / "anytime_curves.svg").write_text(
        render_anytime_svg(context["anytime_rows"]), encoding="utf-8"
    )
    (out_dir / "report.tex").write_text(render_latex(context), encoding="utf-8")
