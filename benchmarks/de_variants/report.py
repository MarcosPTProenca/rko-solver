"""Summary, decision and report rendering for the #279 / #248 differential evolution qualification.

Objective:
- Turn raw paired rows into per-cell statistics, preregistered decisions, a forest plot and a
  standalone LaTeX report, with every number computed from the raw rows.

Technical approach:
- Reuses the relative-gain, bootstrap and cell-classification rules shared with the #246 study
  (`benchmarks.nm_exchange.report`), which apply the same `+-0.5%` margin and sign test.
- Adds the DE-specific parts: four contrasts decided per regime, with equal-wall admissibility.
- `ReportText` carries the study-specific title, protocol path and limitations, so other
  single-search qualifications (the #249 ACOR study) reuse the same statistics and layout.

Flow (pseudocode):
1. Group raw rows by `(regime, contrast, family)` and compute cell statistics.
2. Decide each contrast per regime.
3. Write `summary.csv`, `paired_differences.svg` and `report.tex`.

Important criteria:
- Failed runs stay in every count; they never enter the gain statistics as zeros.
- Admissibility uses the `0.25` CPU busy limit of the #230/#279 rules.

Inputs/Outputs:
- Input: raw pair dicts, host provenance, protocol commit and output directory.
- Output: `summary.csv`, `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

import csv
import math
import statistics
from benchmarks.measurement.paired import sign_test_p
from benchmarks.measurement.report_sections import host_text
from benchmarks.measurement.report_sections import instance_tables
from benchmarks.nm_exchange.report import TIE_TOL
from benchmarks.nm_exchange.report import bootstrap_ci
from benchmarks.nm_exchange.report import classify_cell
from benchmarks.nm_exchange.report import relative_gain
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CALM_HOST_LIMIT = 0.25
BOOTSTRAP_SEED = 248001
REGIMES = ("fixed_eval", "equal_wall")
TIMED_REGIME = "equal_wall"

SUMMARY_FIELDS = (
    "regime",
    "contrast",
    "family",
    "pairs",
    "verified_pairs",
    "admissible_pairs",
    "wins",
    "ties",
    "losses",
    "mean_rel_gain",
    "median_rel_gain",
    "ci_low",
    "ci_high",
    "sign_p",
    "median_time_ratio",
    "median_eval_ratio",
    "verdict",
)

__all__ = ["DE_TEXT", "ReportText", "relative_gain", "summarize_rows", "write_artifacts"]


@dataclass(frozen=True)
class ReportText:
    """Study-specific wording of the LaTeX report and the forest plot.

    Attributes:
        title (str): LaTeX-escaped report title.
        protocol_path (str): LaTeX-escaped path of the preregistered protocol.
        limitations (tuple[str, ...]): LaTeX-escaped limitation items.
        svg_title (str): Plain-text forest-plot heading.
    """

    title: str
    protocol_path: str
    limitations: tuple[str, ...]
    svg_title: str


DE_TEXT = ReportText(
    title="RKO \\#279 / \\#248 Scientific Qualification: Differential Evolution",
    protocol_path="benchmarks/de\\_variants/protocol.md",
    limitations=(
        "One thread, one parameter profile and one time budget of 0.1 s; results do "
        "not extend to longer runs.",
        "The mixed-strategy probability is fixed at 0.5, so pure rand/1 and pure "
        "current-to-best/1 are not isolated.",
        "No comparison against the pinned upstream RKO C++ 3.0 reference (\\#275).",
        "Sign-test $p$-values are uncorrected across cells.",
        "BRKGA and PSO run their default Nelder-Mead refinement and greedy DE runs no "
        "local search, so \\texttt{de\\_vs\\_brkga} and \\texttt{de\\_vs\\_pso} compare whole "
        "methods as configured and do not isolate differential evolution.",
        "DE stays opt-in and outside the default portfolio pending \\#115.",
    ),
    svg_title="RKO #279/#248 DE: mean relative gain, 95% bootstrap CI (+/-8% axis)",
)


def _finite(rows: list[dict[str, Any]], key: str) -> list[float]:
    """Collect the finite float values of one column.

    Args:
        rows (list[dict[str, Any]]): Raw paired rows.
        key (str): Column name.

    Returns:
        list[float]: Finite values in row order.
    """
    values = [float(row[key]) for row in rows]
    return [value for value in values if math.isfinite(value)]


def _median(values: list[float]) -> float:
    """Return the median of a list, or NaN when it is empty.

    Args:
        values (list[float]): Finite values.

    Returns:
        float: Median or NaN.
    """
    return statistics.median(values) if values else math.nan


def _admissible(row: dict[str, Any]) -> bool:
    """Tell whether a pair ran on a host calm enough for wall-time claims.

    Args:
        row (dict[str, Any]): Raw paired row.

    Returns:
        bool: True when the pair's maximum CPU busy fraction is finite and at most `0.25`.
    """
    busy = float(row["max_cpu_busy"])
    return math.isfinite(busy) and busy <= CALM_HOST_LIMIT


def _cell(key: tuple[str, str, str], items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the statistics of one `(regime, contrast, family)` cell.

    Args:
        key (tuple[str, str, str]): Regime, contrast and family.
        items (list[dict[str, Any]]): Raw rows of the cell.

    Returns:
        dict[str, Any]: One summary row matching `SUMMARY_FIELDS`.
    """
    gains = _finite(items, "rel_gain")
    wins = sum(1 for gain in gains if gain > TIE_TOL)
    losses = sum(1 for gain in gains if gain < -TIE_TOL)
    ci_low, ci_high = bootstrap_ci(gains, BOOTSTRAP_SEED)
    sign_p = sign_test_p(wins, losses)
    return {
        "regime": key[0],
        "contrast": key[1],
        "family": key[2],
        "pairs": len(items),
        "verified_pairs": sum(1 for r in items if bool(r["verified_a"]) and bool(r["verified_b"])),
        "admissible_pairs": sum(1 for r in items if _admissible(r)),
        "wins": wins,
        "ties": len(gains) - wins - losses,
        "losses": losses,
        "mean_rel_gain": statistics.fmean(gains) if gains else math.nan,
        "median_rel_gain": _median(gains),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "sign_p": sign_p,
        "median_time_ratio": _median(_finite(items, "time_ratio")),
        "median_eval_ratio": _median(_finite(items, "eval_ratio")),
        "verdict": classify_cell(ci_low, ci_high, sign_p),
    }


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw paired rows into per-cell summary rows in first-seen order.

    Args:
        raw_rows (list[dict[str, Any]]): Raw paired rows.

    Returns:
        list[dict[str, Any]]: Summary rows matching `SUMMARY_FIELDS`.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        groups.setdefault(
            (str(row["regime"]), str(row["contrast"]), str(row["family"])), []
        ).append(row)
    return [_cell(key, items) for key, items in groups.items()]


def contrast_decision(rows: list[dict[str, Any]]) -> tuple[str, str]:
    """Decide one contrast in one regime under the preregistered rule.

    Args:
        rows (list[dict[str, Any]]): Summary rows of one `(regime, contrast)`; admissibility only
            gates promotion in the equal-wall regime.

    Returns:
        tuple[str, str]: Decision label and a short reason with the admissible share.
    """
    verdicts = [str(row["verdict"]) for row in rows]
    pairs = sum(int(row["pairs"]) for row in rows)
    timed = all(str(row["regime"]) == TIMED_REGIME for row in rows)
    admissible = sum(int(row["admissible_pairs"]) for row in rows)
    share = f"{admissible}/{pairs} pairs admissible" if timed else f"{pairs} pairs"
    if "regression" in verdicts:
        return ("Not supported", f"at least one family regressed beyond -0.5%; {share}")
    if "superior" in verdicts:
        if timed and 2 * admissible < pairs:
            return ("Supported, not admissible", f"superior family found on a loaded host; {share}")
        return ("Supported", f"superior family and no regression; {share}")
    return ("Inconclusive", f"no family's whole 95% interval lies beyond +-0.5%; {share}")


def _tex(text: str) -> str:
    """Escape LaTeX special characters in plain text.

    Args:
        text (str): Raw text.

    Returns:
        str: Escaped text.
    """
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("%", r"\%")
    )


def _num(value: float, pattern: str) -> str:
    """Format a finite number or return `--`.

    Args:
        value (float): Number to format.
        pattern (str): Format specification, for example `+.3f`.

    Returns:
        str: Formatted number or `--`.
    """
    return format(value, pattern) if math.isfinite(value) else "--"


def _table(summaries: list[dict[str, Any]]) -> str:
    """Build the 10-column LaTeX table of primary cells.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.

    Returns:
        str: LaTeX tabular block.
    """
    lines = []
    for row in summaries:
        ci = (
            f"[{_num(float(row['ci_low']) * 100, '+.3f')}, "
            f"{_num(float(row['ci_high']) * 100, '+.3f')}]"
        )
        cells = [
            _tex(str(row["regime"])),
            _tex(str(row["contrast"])),
            str(row["family"]),
            f"{row['wins']}/{row['ties']}/{row['losses']}",
            _num(float(row["mean_rel_gain"]) * 100, "+.3f"),
            ci,
            _num(float(row["sign_p"]), ".4f"),
            _num(float(row["median_eval_ratio"]), ".3f"),
            _num(float(row["median_time_ratio"]), ".3f"),
            str(row["verdict"]),
        ]
        lines.append(" & ".join(cells) + " \\\\")
    return (
        "\\begin{center}\n\\scriptsize\n\\begin{tabular}{@{}lllrrrrrrl@{}}\n\\toprule\n"
        "Regime & Contrast & Family & W/T/L & Mean $\\Delta$ (\\%) & 95\\% CI (\\%) & Sign $p$ & "
        "Eval B/A & Time B/A & Verdict \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{center}\n"
    )


def _decision_items(summaries: list[dict[str, Any]]) -> str:
    """Render the preregistered decisions as LaTeX list items.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.

    Returns:
        str: LaTeX list-item lines.
    """
    items = []
    contrasts = list(dict.fromkeys(str(row["contrast"]) for row in summaries))
    for regime in REGIMES:
        for contrast in contrasts:
            rows = [r for r in summaries if r["regime"] == regime and r["contrast"] == contrast]
            if rows:
                label, reason = contrast_decision(rows)
                items.append(
                    f"  \\item \\texttt{{{_tex(contrast)}}} in \\texttt{{{_tex(regime)}}}: "
                    f"\\textbf{{{_tex(label)}}} --- {_tex(reason)}."
                )
    return "\n".join(items)


def render_tex(
    summaries: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
    text: ReportText = DE_TEXT,
) -> str:
    """Render the standalone LaTeX report.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance mapping.
        protocol_commit (str): Git hash of the preregistered protocol commit.
        text (ReportText): Study-specific wording.

    Returns:
        str: LaTeX document compilable by `pdflatex` without extra packages beyond booktabs.
    """
    verified = sum(1 for r in raw_rows if bool(r["verified_a"]) and bool(r["verified_b"]))
    timed = [r for r in raw_rows if str(r["regime"]) == TIMED_REGIME]
    admissible = sum(1 for r in timed if _admissible(r))
    busy = _median(_finite(raw_rows, "max_cpu_busy"))
    commit = _tex(protocol_commit)
    limitations = "".join(f"  \\item {item}\n" for item in text.limitations)
    return (
        "\\documentclass[10pt]{article}\n\\usepackage[margin=1.3cm,landscape]{geometry}\n"
        "\\usepackage{booktabs}\n\\usepackage{array}\n"
        f"\\title{{{text.title}}}\n"
        f"\\date{{Protocol commit \\texttt{{{commit}}}}}\n\\begin{{document}}\n\\maketitle\n"
        "\\section*{Protocol and Provenance}\n"
        f"Preregistered protocol: \\texttt{{{text.protocol_path}}} "
        f"(commit \\texttt{{{commit}}}). "
        "Each arm is one search (\\texttt{--mode single:<algo>}); positive gains favor Arm B, "
        "the second name of each contrast label.\n"
        f"Total pairs: {len(raw_rows)} ({verified} with both runs verified). "
        f"Equal-wall pairs admissible at CPU busy $\\le 0.25$: {admissible}/{len(timed)}; "
        f"median pair max CPU busy {_num(busy, '.3f')}. Host: {host_text(host)}.\n"
        "\\section*{Results}\n"
        f"{_table(summaries)}"
        "\\section*{Preregistered Decisions}\n\\begin{itemize}\n"
        f"{_decision_items(summaries)}\n\\end{{itemize}}\n"
        "\\section*{Limitations}\n\\begin{itemize}\n"
        f"{limitations}"
        "\\end{itemize}\n"
        f"{instance_tables(raw_rows)}\\end{{document}}\n"
    )


def render_svg(summaries: list[dict[str, Any]], text: ReportText = DE_TEXT) -> str:
    """Render a forest plot of mean relative gain with 95% bootstrap intervals.

    Args:
        summaries (list[dict[str, Any]]): Summary rows.
        text (ReportText): Study-specific wording.

    Returns:
        str: Standalone SVG document.
    """
    top, row_h, left, right, limit = 48, 24, 300, 820, 0.08
    height = top + max(len(summaries), 1) * row_h + 36

    def x_pos(value: float) -> float:
        clamped = max(-limit, min(limit, value)) if math.isfinite(value) else 0.0
        return left + (clamped + limit) / (2 * limit) * (right - left)

    colors = {"superior": "#1b7f3a", "regression": "#b42318"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="860" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="16" y="24" font-family="monospace" font-size="13">{text.svg_title}</text>',
        f'<line x1="{x_pos(0):.1f}" y1="{top - 8}" x2="{x_pos(0):.1f}" y2="{height - 24}" '
        'stroke="#444444" stroke-dasharray="4,3"/>',
    ]
    for index, row in enumerate(summaries):
        y = top + index * row_h + 12
        color = colors.get(str(row["verdict"]), "#344054")
        lines.append(
            f'<text x="12" y="{y + 4}" font-family="monospace" font-size="10">'
            f"{row['regime']} | {row['contrast']} | {row['family']}</text>"
        )
        lines.append(
            f'<line x1="{x_pos(float(row["ci_low"])):.1f}" y1="{y}" '
            f'x2="{x_pos(float(row["ci_high"])):.1f}" y2="{y}" stroke="{color}" stroke-width="2"/>'
        )
        lines.append(
            f'<circle cx="{x_pos(float(row["mean_rel_gain"])):.1f}" cy="{y}" r="3.5" '
            f'fill="{color}"/>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def write_artifacts(
    out_dir: Path,
    raw_rows: list[dict[str, Any]],
    host: dict[str, Any],
    protocol_commit: str,
    text: ReportText = DE_TEXT,
) -> list[dict[str, Any]]:
    """Write `summary.csv`, `paired_differences.svg` and `report.tex`.

    Args:
        out_dir (Path): Destination directory.
        raw_rows (list[dict[str, Any]]): Raw paired rows.
        host (dict[str, Any]): Host provenance mapping.
        protocol_commit (str): Git hash of the preregistered protocol commit.
        text (ReportText): Study-specific wording.

    Returns:
        list[dict[str, Any]]: The summary rows that were written.
    """
    summaries = summarize_rows(raw_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(summaries)
    (out_dir / "paired_differences.svg").write_text(render_svg(summaries, text), encoding="utf-8")
    (out_dir / "report.tex").write_text(
        render_tex(summaries, raw_rows, host, protocol_commit, text), encoding="utf-8"
    )
    return summaries
