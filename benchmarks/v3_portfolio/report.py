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
3. For the follow-up study, also render `convergence.svg`, each pair's gain behind its interval, and
   one decision per preregistered hypothesis.

Important criteria:
- Report negative and inconclusive outcomes identically to positive ones.
- Never omit high-load flags or decoder-equivalence limitations.

Inputs/Outputs:
- Input: summary rows, raw pair rows, host provenance, protocol commit, and #230 summary.
- Output: `paired_differences.svg` and `report.tex`, plus `convergence.svg` for the follow-up.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

HYPOTHESES: tuple[tuple[str, str, str], ...] = (
    ("F1", "default_vs_single_brkga", "Default portfolio beats one BRKGA"),
    ("F2", "default_vs_fixed_default", "Adaptive parameters beat fixed ones"),
    ("F3", "default_sharing", "Shared pool helps the default portfolio"),
    ("F4", "v3_sharing", "Shared pool helps the v3 portfolio"),
    ("F5", "integrated_vs_default", "v3 configuration beats the default (confirmation)"),
    ("F6", "v3_vs_single_brkga", "v3 portfolio beats one BRKGA (confirmation)"),
    ("F7", "v3_vs_fixed_default", "v3 portfolio beats fixed parameters (confirmation)"),
    ("F8", "v3_vs_upstream_matched", "v3 portfolio beats C++ 3.0, same decoder"),
    ("F9", "default_vs_upstream_matched", "Default portfolio beats C++ 3.0, same decoder"),
    ("F10", "v3_vs_upstream_native", "v3 portfolio beats C++ 3.0, its own decoder"),
)
ARM_STYLES: tuple[tuple[str, str, str], ...] = (
    ("baseline_default", "#0f766e", ""),
    ("independent_default", "#0f766e", "6,4"),
    ("v3_integrated", "#7c3aed", ""),
    ("independent_v3", "#7c3aed", "6,4"),
    ("fixed_default", "#64748b", ""),
    ("single_brkga", "#b45309", ""),
)
EXCESS_FLOOR = 1e-4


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


def render_svg(
    summaries: list[dict[str, Any]],
    title: str = "RKO #268 Integrated v3 Portfolio &amp; LOCO Ablations: Mean Gain (95% CI)",
    gains: list[list[float]] | None = None,
    limit: float | None = None,
) -> str:
    """Render an SVG forest plot of mean relative objective gains and 95% CIs.

    Args:
        summaries (list[dict[str, Any]]): Ordered summary rows.
        title (str): Plot title, already escaped for XML.
        gains (list[list[float]] | None): Gain of every pair per summary row, drawn as dots; a dot
            beyond the axis is drawn at its edge.
        limit (float | None): Half-width of the axis; None fits the widest interval.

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

    max_abs = limit or max_abs

    def x_pos(val: float) -> float:
        val = min(max_abs, max(-max_abs, val))
        return left + (val + max_abs) / (2.0 * max_abs) * (right - left)

    zero_x = x_pos(0.0)
    margin_lo = x_pos(-0.005)
    margin_hi = x_pos(0.005)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="20" y="28" font-family="monospace" font-size="14" font-weight="bold">'
        f"{title}</text>",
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
        if "cohort" in row:
            label = f"{str(row['cohort'])[:6]} | {label}"
        lines += [
            f'<circle cx="{x_pos(gain):.1f}" cy="{y}" r="2" fill="{color}" fill-opacity="0.18"/>'
            for gain in (gains[idx] if gains else [])
        ]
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
    ticks = (-max_abs, -max_abs / 2, 0.0, max_abs / 2, max_abs)
    for tick in ticks if limit else (-max_abs, -0.005, 0.0, 0.005, max_abs):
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


def decide(summaries: list[dict[str, Any]], contrast: str) -> tuple[str, str]:
    """Apply the preregistered follow-up decision rule to one contrast.

    Args:
        summaries (list[dict[str, Any]]): Follow-up summary rows.
        contrast (str): Contrast identifier.

    Returns:
        tuple[str, str]: Decision and the cells that caused it.
    """
    rows = [row for row in summaries if row["contrast"] == contrast]
    cells = {
        verdict: [
            f"{row['cohort']} {row['regime']} {str(row['family']).upper()}"
            for row in rows
            if row["verdict"] == verdict
        ]
        for verdict in ("superior", "regression")
    }
    detail = "; ".join(f"{name}: {', '.join(found)}" for name, found in cells.items() if found)
    if cells["regression"]:
        return "Not supported", detail
    return ("Supported", detail) if cells["superior"] else ("Inconclusive", "no decisive cell")


def convergence_curves(
    rows: list[dict[str, str]], best: dict[str, float]
) -> dict[tuple[str, str, str], list[tuple[int, float]]]:
    """Average the excess over the best known cost per cohort, family and arm.

    Args:
        rows (list[dict[str, str]]): Rows of `convergence.csv`.
        best (dict[str, float]): Best cost any arm reached, by instance.

    Returns:
        dict[tuple[str, str, str], list[tuple[int, float]]]: Curves of `(evaluations, mean excess)`;
            a checkpoint some run had not reached yet is left out.
    """
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["cohort"], row["family"], row["arm"]), []).append(row)
    limits = [int(name[1:]) for name in rows[0] if name[0] == "e" and name[1:].isdigit()]
    curves: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
    for key, members in groups.items():
        points = []
        for limit in limits:
            excess = statistics.mean(
                (float(row[f"e{limit}"]) - best[row["instance"]]) / abs(best[row["instance"]])
                for row in members
            )
            if math.isfinite(excess):
                points.append((limit, excess))
        curves[key] = points
    return curves


def render_convergence(curves: dict[tuple[str, str, str], list[tuple[int, float]]]) -> str:
    """Render one convergence panel per cohort and family, on a logarithmic excess axis.

    Args:
        curves (dict[tuple[str, str, str], list[tuple[int, float]]]): Output of
            `convergence_curves`.

    Returns:
        str: Complete UTF-8 SVG document.
    """
    wide, tall, gap = 300, 210, 62
    panels = sorted({key[:2] for key in curves}, key=lambda key: (key[0] != "frozen", key[1]))
    width = 3 * (wide + gap) + 20
    height = 2 * (tall + gap) + 110
    text = '<text font-family="monospace" font-size="{}" x="{:.1f}" y="{:.1f}"{}>{}</text>'
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text.format(14, 20, 26, "", "RKO #268 follow-up: convergence at one thread"),
        text.format(
            11,
            20,
            44,
            "",
            "Mean excess over the best cost reached by any arm, log scale fitted from 500 "
            "evaluations "
            "on; portfolios switch search every 1,000",
        ),
    ]
    for index, (name, color, dash) in enumerate(ARM_STYLES):
        x = 20 + index * 180
        lines.append(
            f'<line x1="{x}" y1="62" x2="{x + 26}" y2="62" stroke="{color}" stroke-width="2" '
            f'stroke-dasharray="{dash}"/>'
        )
        lines.append(text.format(10, x + 32, 66, "", name))
    for index, panel in enumerate(panels):
        left = 50 + (index % 3) * (wide + gap)
        top = 100 + (index // 3) * (tall + gap)
        drawn = {key[2]: points for key, points in curves.items() if key[:2] == panel}
        late = [
            max(EXCESS_FLOOR, value)
            for points in drawn.values()
            for limit, value in points
            if limit >= min(500, points[-1][0])
        ]
        steps = [factor * 10.0**power for power in range(-4, 3) for factor in (1, 2, 5)]
        low = math.log10(max((step for step in steps if step <= min(late)), default=steps[0]))
        high = math.log10(min((step for step in steps if step > max(late)), default=steps[-1]))
        lines.append(text.format(12, left, top - 8, "", f"{panel[0]} {panel[1].upper()}"))
        for step in steps:
            if not low - 1e-9 <= math.log10(step) <= high + 1e-9:
                continue
            if high - low > 2 and f"{step:e}"[0] != "1":
                continue
            y = top + (high - math.log10(step)) / (high - low) * tall
            lines.append(f'<path d="M{left} {y:.1f}h{wide}" stroke="#e2e8f0"/>')
            lines.append(text.format(10, left - 4, y + 3, ' text-anchor="end"', f"{100 * step:g}%"))
        for limit in (0, 2500, 5000, 7500, 10000):
            x = left + limit / 10000 * wide
            lines.append(text.format(10, x, top + tall + 14, ' text-anchor="middle"', limit))
        middle = left + wide / 2
        span = high - low
        lines.append(
            text.format(10, middle, top + tall + 28, ' text-anchor="middle"', "evaluations")
        )
        for name, color, dash in ARM_STYLES:
            path = " ".join(
                f"{left + limit / 10000 * wide:.1f},"
                f"{top + tall * max(0.0, high - math.log10(max(EXCESS_FLOOR, value))) / span:.1f}"
                for limit, value in drawn.get(name, [])
            )
            lines.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="1.8" '
                f'stroke-dasharray="{dash}"/>'
            )
    return "\n".join([*lines, "</svg>"]) + "\n"


def repeat_checks(
    raw_rows: list[dict[str, Any]], original_rows: list[dict[str, Any]]
) -> tuple[int, int, int, int]:
    """Count repeated deterministic runs and how many returned the same cost.

    Args:
        raw_rows (list[dict[str, Any]]): Follow-up pairs.
        original_rows (list[dict[str, Any]]): Pairs of the original study.

    Returns:
        tuple[int, int, int, int]: Repeats and matches inside the follow-up, then runs shared with
            the original study and matches with it.
    """
    costs: dict[tuple[str, ...], list[float]] = {}
    for row in raw_rows:
        if row["regime"] == "fixed_eval":
            for side in ("a", "b"):
                key = (row[f"arm_{side}"], row["instance"], str(row["seed"]))
                costs.setdefault(key, []).append(float(row[f"cost_{side}"]))
    repeats = [value == found[0] for found in costs.values() for value in found[1:]]
    earlier = {
        (row[f"arm_{side}"], row["instance"], str(row["seed"])): float(row[f"cost_{side}"])
        for row in original_rows
        if row["regime"] == "fixed_eval"
        for side in ("a", "b")
    }
    shared = [costs[key][0] == value for key, value in earlier.items() if key in costs]
    return len(repeats), sum(repeats), len(shared), sum(shared)


def render_followup_latex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    checks: tuple[int, int, int, int],
    manifest: dict[str, Any],
) -> str:
    """Render the standalone LaTeX report of the follow-up study.

    Args:
        summaries (list[dict[str, Any]]): Follow-up summary rows.
        raw_rows (list[dict[str, Any]]): Follow-up pairs.
        checks (tuple[int, int, int, int]): Output of `repeat_checks`.
        manifest (dict[str, Any]): Host, binary and archive provenance.

    Returns:
        str: Complete LaTeX source document.
    """
    timed = [row for row in raw_rows if "equal_wall" in str(row["regime"])]
    contended = sum(1 for row in timed if row["high_load"])
    decisions = []
    for name, contrast, claim in HYPOTHESES:
        status, detail = decide(summaries, contrast)
        decisions.append(f"{name} & {claim} & {status} & {_tex_escape(detail)} \\\\")
    body = []
    for row in summaries:
        calm = row["calm_mean_gain"]
        body.append(
            f"{str(row['cohort'])[:6]} & {_tex_escape(str(row['regime']))} & "
            f"{_tex_escape(str(row['contrast']))} & {str(row['family']).upper()} & "
            f"{row['wins']}/{row['ties']}/{row['losses']} & {row['instances_favoring_b']} & "
            f"{100 * float(row['mean_rel_gain']):+.2f} & "
            f"{100 * float(row['median_rel_gain']):+.2f} & "
            f"[{100 * float(row['ci_low']):+.2f}, {100 * float(row['ci_high']):+.2f}] & "
            f"{float(row['sign_p']):.2g} & {float(row['holm_p']):.2g} & "
            f"{float(row['median_eval_ratio']):.2f} & {row['high_load_pairs']} & "
            f"{'--' if calm == '' else f'{100 * float(calm):+.2f}'} & "
            f"{_tex_escape(str(row['verdict']))} \\\\"
        )
    resources = []
    for cohort, regime in dict.fromkeys((row["cohort"], row["regime"]) for row in raw_rows):
        arms: dict[str, list[tuple[float, ...]]] = {}
        for row in raw_rows:
            for side in ("a", "b") if (row["cohort"], row["regime"]) == (cohort, regime) else ():
                sample = (f"wall_{side}", f"cpu_{side}", f"rss_{side}_kib", f"outside_{side}_s")
                arms.setdefault(str(row[f"arm_{side}"]), []).append(
                    tuple(float(row[name]) for name in sample)
                )
        for arm, samples in arms.items():
            wall, cpu, rss, outside = (
                statistics.median(column) for column in zip(*samples, strict=True)
            )
            resources.append(
                f"{cohort} & {_tex_escape(regime)} & {_tex_escape(arm)} & {1000 * wall:.0f} & "
                f"{1000 * cpu:.0f} & {rss / 1024:.1f} & {1000 * outside:.1f} \\\\"
            )
    start = [float(row["start_external"]) for row in timed]
    return "\n".join(
        [
            r"\documentclass[10pt]{article}",
            r"\usepackage[margin=0.6in,landscape]{geometry}",
            r"\usepackage{booktabs,longtable}",
            r"\title{RKO Issue \#268 follow-up: sharing, baselines, confirmation and C++ 3.0}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\section{Protocol and verification}",
            (
                f"Protocol commit \\texttt{{{manifest['protocol_commit'][:12]}}}, solver source "
                "commit "
                f"\\texttt{{{str(manifest['git_commit'])[:12]}}}. Host: {manifest['cpu_model']}, "
                f"{manifest['cpu_count']} logical CPUs, shared with other work. "
                f"{len(raw_rows)} pairs ({2 * len(raw_rows)} runs); every incumbent was verified "
                "and "
                "every TSP tour was also re-scored by a separate Python verifier."
            ),
            (
                f"Repeated one-thread fixed-evaluation runs matched in {checks[1]} of {checks[0]} "
                f"cases. Of {checks[2]} runs shared with the original study, {checks[3]} returned "
                "the "
                "same cost."
            ),
            (
                f"Of {len(timed)} equal-wall pairs, {contended} were contended (other processes "
                "above "
                "25\\% of the host in either run). Median busy share just before an equal-wall "
                f"contrast: {statistics.median(start):.2f}."
            ),
            r"\section{Host contamination}",
            (
                "From 01:38:24 to 01:59:50 on 2 January 2027 another worker ran cargo builds, "
                "clippy and "
                "tests on this host (load 12 to 15). By run-folder timestamps, 1,205 pairs fall in "
                "that "
                "window, all frozen-cohort: 360 \\texttt{fixed\\_eval}, 360 "
                "\\texttt{equal\\_wall\\_1t}, 180 \\texttt{fixed\\_eval\\_4t}, 180 "
                "\\texttt{equal\\_wall\\_4t}, 90 \\texttt{upstream\\_fixed\\_eval} and 35 "
                "\\texttt{upstream\\_equal\\_wall}. Every one is kept and counted as contended "
                "where "
                "the registered rule says so. The protocol runs the campaign once and has no rerun "
                "provision, so nothing was rerun; this was decided before any outcome was read. "
                "The "
                "frozen equal-wall cells are therefore weak evidence. One-thread fixed-evaluation "
                "costs "
                "are deterministic and unaffected. No decision below changes when every frozen "
                "cell "
                "whose result can depend on timing is left out. That check was added after the "
                "results."
            ),
            (
                "Contention was not limited to that window: 585 of the 990 confirmation equal-wall "
                "pairs "
                "were also contended, including 85 of the 90 "
                "\\texttt{default\\_vs\\_single\\_brkga} "
                "pairs, so that timed gain is weak evidence too. The "
                "\\texttt{v3\\_vs\\_single\\_brkga} "
                "timed gains rest on 13 contended pairs of 90 and keep their size without them. No "
                "decision below changes when every equal-wall cell is left out. This check was "
                "added in "
                "review."
            ),
            r"\section{Decisions}",
            r"\begin{longtable}{lp{5.5cm}lp{13cm}}",
            r"\toprule",
            r"ID & Claim & Decision & Decisive cells \\",
            r"\midrule",
            *decisions,
            r"\bottomrule",
            r"\end{longtable}",
            r"\section{Reading}",
            (
                "At 10,000 evaluations one BRKGA beats both portfolios on TSP and on the larger "
                "MDKP "
                "confirmation instances. On QAP the default portfolio is superior on the original "
                "cohort "
                "only; the confirmation means favor both portfolios but fail the Holm-adjusted "
                "test. At "
                "equal wall time both portfolios beat it on confirmation TSP and QAP. "
                "Part of that reversal is throughput: portfolios complete 1.16 to 1.71 times as "
                "many "
                "evaluations as BRKGA on the confirmation cohort."
            ),
            (
                "Sharing the elite pool is supported only by the fixed-evaluation MDKP cells of "
                "the "
                "confirmation cohort. No equal-wall cell shows a superior result for sharing, so "
                "this "
                "study does not show a benefit per unit of time."
            ),
            (
                "Against C++ 3.0 with the same decoder, the native portfolios are clearly worse at "
                "equal "
                "evaluations and not separable from it at equal wall time on the confirmation "
                "cohort. "
                "The budgets are split differently: C++ 3.0 draws from one global counter, so fast "
                "searches take more of it, while each native search gets exactly 1,000 "
                "evaluations. The "
                "study cannot tell how much of the gap this explains. With its own "
                "cheapest-insertion "
                "decoder, C++ 3.0 wins in both regimes; that compares decoders as much as searches."
            ),
            r"\section{Paired results}",
            (
                "Gain is the paired relative improvement of arm B in percent. ``Inst'' counts the "
                "three "
                "instances whose mean favors B. ``Cont'' counts contended pairs and ``Calm'' is "
                "the mean "
                "gain without them. Holm covers every cell of this table."
            ),
            r"{\scriptsize",
            r"\begin{longtable}{llllrrrrrrrrrrl}",
            r"\toprule",
            (
                r"Cohort & Regime & Contrast & Family & W/T/L & Inst & Mean & Median & 95\% CI & "
                r"Sign $p$ & Holm $p$ & Eval B/A & Cont & Calm & Verdict \\"
            ),
            r"\midrule",
            r"\endhead",
            *body,
            r"\bottomrule",
            r"\end{longtable}}",
            r"\section{Resources}",
            (
                "Medians per run over all instances of the cohort. ``Outside'' is process time "
                "outside "
                "the search for native arms and time to the first evaluation for C++ 3.0, so the "
                "two "
                "are not the same quantity."
            ),
            r"{\scriptsize",
            r"\begin{longtable}{lllrrrr}",
            r"\toprule",
            r"Cohort & Regime & Arm & Wall (ms) & CPU (ms) & Peak RSS (MiB) & Outside (ms) \\",
            r"\midrule",
            r"\endhead",
            *resources,
            r"\bottomrule",
            r"\end{longtable}}",
            r"\section{Limits}",
            (
                "Three instances per family support no claim about a family in general. Small QAP "
                "and "
                "\\texttt{mknap1} instances are often solved by every arm, so ties and "
                "non-inferior "
                "verdicts there are ceiling effects. C++ 3.0 was compared on TSP only, because it "
                "ships no "
                "MDKP or QAP decoder, and its Nelder--Mead and temperature schedules follow wall "
                "time, "
                "which a 60\\,s guard stretches in its fixed-evaluation runs. Its ALNS replaces "
                "the "
                "native LNS. No continuous family was run. The convergence plot is descriptive."
            ),
            r"\section{Consequence}",
            ("No default changes. All v3 components stay opt-in; \\#115 decides any promotion."),
            r"\end{document}",
            "",
        ]
    )


def write_followup_artifacts(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    original_rows: list[dict[str, Any]],
) -> None:
    """Write both plots and the LaTeX report of the follow-up study.

    Args:
        out_dir (Path): Folder holding `convergence.csv` and `manifest.json`.
        summaries (list[dict[str, Any]]): Follow-up summary rows.
        raw_rows (list[dict[str, Any]]): Follow-up pairs.
        original_rows (list[dict[str, Any]]): Pairs of the original study.
    """
    with (out_dir / "convergence.csv").open(newline="", encoding="utf-8") as handle:
        traces = list(csv.DictReader(handle))
    best: dict[str, float] = {}
    for row in raw_rows:
        cost = min(float(row["cost_a"]), float(row["cost_b"]))
        best[row["instance"]] = min(cost, best.get(row["instance"], math.inf))
    keys = ("cohort", "regime", "contrast", "family")
    gains = [
        [float(r["rel_gain"]) for r in raw_rows if all(r[key] == row[key] for key in keys)]
        for row in summaries
    ]
    title = "RKO #268 follow-up: every paired gain, mean, 95% CI; beyond 40% drawn at edge"
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    checks = repeat_checks(raw_rows, original_rows)
    documents = {
        "paired_differences.svg": render_svg(summaries, title, gains, 0.4),
        "convergence.svg": render_convergence(convergence_curves(traces, best)),
        "report.tex": render_followup_latex(summaries, raw_rows, checks, manifest),
    }
    for name, text in documents.items():
        (out_dir / name).write_text(text, encoding="utf-8")
